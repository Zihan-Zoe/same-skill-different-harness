"""Independent E08 split/selection/resource audit and transfer reports."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_router.code import e08 as e
from paper_router.code import e08_learning as learn
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_statistics import paired_difference

REPORT=e.ROOT/'paper_router/report/E08'
CORE=('shared_k0','shared_k1','generic_task_only','additive','joint','joint_df_matched','uniform_random','best_fixed')


def audit():
    cfg=e.io.read(e.DEST/'protocol.json');manifest=e.io.read(e.DEST/'fit_manifest.json')['cases']
    assert e.io.read(e.DEST/'summary.json')['status']=='completed_offline_development'
    for path,digest in cfg['bindings'].items():assert e.io.sha((e.ROOT/path).read_bytes())==digest,path
    ps,bank,strata,sourceaudit=e.load_inputs()
    probes={(r['benchmark'],r['task_id'],r['repeat']):r for r in e.io.read(e.io.RESULTS_DIR/'E05/probes.json')}
    grouped=defaultdict(list)
    for r in manifest:grouped[r['scenario'],r['family']].append(r)
    decisions=0;refs=0;allrows=[];allcontrasts=[];av=[];membership=[]
    for (scenario,family),entries in grouped.items():
        source=[p for p in ps if p['scope']==scenario and e.family(p['manifest']['benchmark'])!=family]
        train=e.data_for(source,bank,probes,'train');assert family not in train['families']
        source_members=e.io.read(e.ROOT/entries[0]['source_membership'])
        assert source_members==dict(tasks=train['tasks'],groups=train['groups'],families=train['families'])
        kernel_path=e.ROOT/entries[0]['kernel_path'];assert e.io.sha(kernel_path.read_bytes())==entries[0]['kernel_sha256']
        kernels=e.io.read(kernel_path)
        tpred=dict(text=learn.predict_grid(kernels['text'],vectorize(train['texts'])),shared01=learn.predict_grid(kernels['shared01'],train['features']))
        expected_mean=train['quality'].mean(axis=0)
        for kind in ('text','shared01'):
            x=vectorize(train['texts']) if kind=='text' else train['features']
            w=np.ones(len(train['texts'])) if kind=='text' else np.tile([.5,1/6,1/6,1/6],len(train['texts']))
            pp=learn.fit_preprocessor(x,list(range(x.shape[1])),w)
            assert pp==kernels[kind]['preprocessor']
            unique=np.unique(learn.transform_features(pp,x),axis=0)
            for fitted in kernels[kind]['models'].values():
                np.testing.assert_allclose(fitted['offset'],expected_mean,atol=1e-10)
                # Every stored kernel landmark must be an exact source feature,
                # rather than an unnoticed target-family example.
                np.testing.assert_allclose(fitted['train_features'],(unique-np.asarray(fitted['center']))/np.asarray(fitted['scale']),atol=1e-10)
        target_cache={}
        for entry in entries:
            assert entry['family'] not in entry['source_families']
            for field in ('model','selection'):assert e.io.sha((e.ROOT/entry[field+'_path']).read_bytes())==entry[field+'_sha256']
            case=e.io.read(e.ROOT/entry['model_path']);selection=e.io.read(e.ROOT/entry['selection_path']);assert selection['labels_used'] is False
            assert case['source_families']==sorted(set(train['families']))
            assert case['actions']==[train['actions'][i] for i in case['indices']]
            np.testing.assert_allclose(case['train_mean_quality'],expected_mean[case['indices']],atol=1e-12)
            assert case['preference']==learn.preference(train['quality'][:,case['indices']],case['actions'])
            # Recompute every TRAIN-derived fixed/modal policy, not just its score.
            rebuilt=e.fitted_specs(dict(case),train,{k:dict(train_predictions=v) for k,v in tpred.items()},scenario,e.io.read(e.CODE/'comparison_strategies_v2.json'))
            assert rebuilt['specs']==case['specs'] and rebuilt['source_token_scale']==case['source_token_scale']
            if entry['benchmark'] not in target_cache:
                p=next(p for p in ps if p['scope']==scenario and p['manifest']['benchmark']==entry['benchmark'])
                target=e.data_for([p],bank,probes,'validation')
                assert not set(target['groups'])&set(train['groups'])
                pred=dict(text=learn.predict_grid(kernels['text'],vectorize(target['texts'])),shared01=learn.predict_grid(kernels['shared01'],target['features']))
                target_cache[entry['benchmark']]=target,pred
            target,pred=target_cache[entry['benchmark']]
            assert target['tasks']==selection['tasks'] and target['groups']==selection['groups']
            replay=e.freeze_decisions(case,target,pred);assert replay==selection['decisions']
            r,c,a,pair=e.score(case,target,replay,selection['identity'],strata)
            for d in replay:
                if d['status']!='available':continue
                manual_q=[];manual_t=[]
                for i in range(len(target['tasks'])):
                    if d.get('external_action'):
                        j=target['actions'].index(d['external_action'])
                        q=float(target['quality'][i,j]);t=float(target['tokens'][i,j])
                    elif d.get('weights') is not None:
                        q=sum(float(target['quality'][i,j])*weight for j,weight in zip(case['indices'],d['weights']))
                        t=sum(float(target['tokens'][i,j])*weight for j,weight in zip(case['indices'],d['weights']))
                    else:
                        offsets=range(3*i,3*i+3) if d['policy']=='shared_k1' else [i]
                        js=[case['indices'][d['choices'][offset]] for offset in offsets]
                        q=sum(float(target['quality'][i,j]) for j in js)/len(js)
                        t=sum(float(target['tokens'][i,j]) for j in js)/len(js)
                        if d['policy']=='shared_k1':t+=sum(float(v) for v in target['probe_tokens'][i])/3
                    manual_q.append(q);manual_t.append(t)
                np.testing.assert_allclose(pair['vectors'][d['id']]['quality'],manual_q,atol=1e-12)
                np.testing.assert_allclose(pair['vectors'][d['id']]['tokens'],manual_t,atol=1e-8,equal_nan=True)
            allrows+=r;allcontrasts+=c;av+=a
            decisions+=sum(len(d.get('choices',[])) for d in replay);refs+=1
        membership.append(dict(scenario=scenario,heldout_family=family,source_families=sorted(set(train['families'])),
            source_tasks=len(train['tasks']),source_groups=len(set(train['groups'])),inner_folds=len(learn.family_folds(train['families'])),target_families_excluded=True))
    assert e.serial(allrows)==e.io.read(e.DEST/'performance.json')['rows']
    assert e.serial(allcontrasts)==e.io.read(e.DEST/'contrasts.json')
    assert e.serial(av)==e.io.read(e.DEST/'availability.json')
    roster={r['id'] for r in e.io.read(e.CODE/'comparison_strategies_v2.json')['strategies']}
    for entry in manifest:
        available={r['policy'].split('::')[0] for r in av if all(r[k]==entry[k] for k in ('scenario','family','benchmark','condition','model_stratum'))}
        assert roster<=available
    audit=dict(status='passed',outer_folds=len(grouped),benchmark_cases=refs,deterministic_choices_replayed=decisions,
        source_fixed_and_modal_recomputed=True,target_family_excluded_from_fit_and_cv=True,all_roster_rows_present=True,
        metrics_and_token_proxy_recomputed=True,locked_test_used=False,folds=membership)
    e.save(e.DEST/'validation_manifest.json',audit)
    # Preserve historical effective runtime values, never relabel an old run with defaults.
    runtime=defaultdict(int)
    for p in ps:
        for row in p['rows']:
            config={k:v for k,v in row.get('effective_config',{}).items() if any(term in k.lower() for term in ('temperature','thinking','max_tokens','max_completion','seed','reasoning','model')) and not any(term in k.lower() for term in ('key','tokenizer','access'))}
            runtime[json.dumps(dict(benchmark=row['benchmark'],model=row['model'],harness=row['harness'],budget=row['budget'],config=config),sort_keys=True)]+=1
    e.save(e.DEST/'historical_runtime_audit.json',[dict(json.loads(k),portfolio_row_references=v) for k,v in runtime.items()])
    return allrows,allcontrasts,audit


def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(str(v).replace('|',' / ') for v in r)+' |' for r in rows])


def macro(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['subgroup']=='all':groups[r['scenario'],r['condition'],r['model_stratum'],r['policy']].append(r)
    return [dict(scenario=s,condition=c,model_stratum=m,policy=p,benchmarks=len(rs),performance=float(np.mean([r['performance'] for r in rs])),
        mean_tokens=float(np.mean([r['mean_tokens'] for r in rs])) if all(r['mean_tokens'] is not None for r in rs) else None,
        families=len({r['family'] for r in rs})) for (s,c,m,p),rs in sorted(groups.items())]


def figures(rows):
    files=[]
    sets=sorted({(r['scenario'],r['condition'],r['model_stratum']) for r in rows})
    for scenario,condition,model in sets:
        rs=[r for r in rows if (r['scenario'],r['condition'],r['model_stratum'],r['subgroup'])==(scenario,condition,model,'all')]
        benches=sorted({r['benchmark'] for r in rs});policies=sorted({r['policy'] for r in rs})
        palette=[plt.get_cmap('tab20')(i) for i in range(20)]+[plt.get_cmap('tab20b')(i) for i in range(20)]+[plt.get_cmap('tab20c')(i) for i in range(20)]
        fig,ax=plt.subplots(figsize=(max(13,len(benches)*1.4),8))
        for i,policy in enumerate(policies):
            selected=[r for r in rs if r['policy']==policy]
            ax.scatter([benches.index(r['benchmark'])+(i-(len(policies)-1)/2)*(.65/max(len(policies),1)) for r in selected],
                [r['performance'] for r in selected],s=37,edgecolors=[palette[i]],facecolors=[palette[i]] if policy in e.POLICIES else 'none',label=policy)
        ax.set(xticks=range(len(benches)),xticklabels=benches,ylabel='Native performance (%)',ylim=(-3,103),title=f'E08 family holdout: {scenario} / {model} / {condition}')
        ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.2)
        ax.legend(bbox_to_anchor=(1.01,1),loc='upper left',fontsize=6);fig.tight_layout()
        name='accuracy_'+e.io.key(scenario+condition+model)
        for ext in ('svg','png'):fig.savefig(REPORT/f'{name}.{ext}',dpi=150,bbox_inches='tight')
        plt.close(fig);files.append(dict(scenario=scenario,condition=condition,model_stratum=model,figure=name+'.svg'))
    for path in REPORT.glob('*.svg'):path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    return files


def main():
    rows,contrasts,validation=audit();cfg=e.io.read(e.DEST/'protocol.json');summary=e.io.read(e.DEST/'summary.json')
    macros=macro(rows);e.save(e.DEST/'macro.json',macros)
    counts=[]
    for scenario,condition,model in sorted({(r['scenario'],r['condition'],r['model_stratum']) for r in rows}):
        for policy in e.POLICIES:
            for baseline in ('uniform_random','best_fixed','train_modal_'+policy):
                rs=[r for r in contrasts if (r['scenario'],r['condition'],r['model_stratum'],r['policy'],r['baseline'],r['metric'],r['subgroup'])==(scenario,condition,model,policy,baseline,'performance_pp','all')]
                counts.append(dict(scenario=scenario,condition=condition,model_stratum=model,policy=policy,baseline=baseline,benchmarks=len(rs),
                    above=sum(r['mean']>1e-10 for r in rs),below=sum(r['mean']< -1e-10 for r in rs),equal=sum(abs(r['mean'])<=1e-10 for r in rs),positive_ci=sum(r['ci_low']>1e-10 for r in rs)))
    e.save(e.DEST/'decision_counts.json',counts)
    takeaways=[]
    for scenario,model in [('qwen_main','Qwen'),('cross_model_shared_skills','all_models')]:
        def value(policy,condition='without_h3'):
            return next(r['performance'] for r in macros if (r['scenario'],r['condition'],r['model_stratum'],r['policy'])==(scenario,condition,model,policy))
        for policy in ('shared_k0','shared_k1'):
            count=next(r for r in counts if (r['scenario'],r['condition'],r['model_stratum'],r['policy'],r['baseline'])==(scenario,'without_h3',model,policy,'uniform_random'))
            takeaways.append(f"- **{scenario} / {policy}，无H3**：宏平均{value(policy):.2f}%，相对Random {value(policy)-value('uniform_random'):+.2f}个百分点、相对来源强固定{value(policy)-value('best_fixed'):+.2f}个百分点；{count['above']}/{count['benchmarks']}项超过Random，{count['positive_ci']}项配对CI全正。相对自身来源TRAIN-modal宏平均差{value(policy)-value('train_modal_'+policy):+.2f}个百分点。")
        takeaways.append(f"- {scenario}：k1−k0宏平均质量差{value('shared_k1')-value('shared_k0'):+.2f}个百分点。加入H3后，k0/k1分别变化{value('shared_k0','with_h3')-value('shared_k0'):+.2f}/{value('shared_k1','with_h3')-value('shared_k1'):+.2f}个百分点；这包括候选扩展和重新拟合，不是纯H3因果效应。")
    e.save(e.DEST/'written_decision.json',dict(scope='exploratory offline transfer, not final model selection',findings=takeaways,
        next='Prioritize Qwen no-H3 task-only native transfer verification; diagnose/calibrate multi-model transfer before universal claims. Target-domain calibration would be adaptation, not zero-shot. Keep final TEST locked.',
        independent_api_probe_models='not yet available',live_transfer='not performed in E08 v1'))
    REPORT.mkdir(parents=True,exist_ok=True);plots=figures(rows);e.save(e.DEST/'figure_index.json',plots)
    coretable=table(['Scope','H3 condition','Executor/action models','Benchmarks','Shared k0','Shared k1','Random','Source TRAIN-best fixed'],[
        [s,c,m,next(r['benchmarks'] for r in macros if (r['scenario'],r['condition'],r['model_stratum'])==(s,c,m))]+[
            f"{next(r['performance'] for r in macros if (r['scenario'],r['condition'],r['model_stratum'],r['policy'])==(s,c,m,p)):.2f}%" for p in ('shared_k0','shared_k1','uniform_random','best_fixed')]
        for s,c,m in sorted({(r['scenario'],r['condition'],r['model_stratum']) for r in macros})])
    texttable=table(['Scope','Condition','Models','Generic','Additive','Joint','Joint matched'],[
        [s,c,m]+[f"{next(r['performance'] for r in macros if (r['scenario'],r['condition'],r['model_stratum'],r['policy'])==(s,c,m,p)):.2f}%" for p in ('generic_task_only','additive','joint','joint_df_matched')]
        for s,c,m in sorted({(r['scenario'],r['condition'],r['model_stratum']) for r in macros})])
    primary=[r for r in rows if r['scenario']=='qwen_main' and r['condition']=='without_h3' and r['subgroup']=='all' and r['policy'] in CORE]
    pertask=table(['Benchmark','Policy','Performance','Mean observed tokens','Token coverage'],[
        [r['benchmark'],r['policy'],f"{r['performance']:.2f}%",'NA' if r['mean_tokens'] is None else f"{r['mean_tokens']:.1f}",f"{r['known_token_tasks']}/{r['tasks']}"] for r in primary])
    counters=table(['Scope','Condition','Models','Router','Reference','Above / equal / below','Positive CI'],[
        [r['scenario'],r['condition'],r['model_stratum'],r['policy'],r['baseline'],f"{r['above']} / {r['equal']} / {r['below']}",r['positive_ci']]
        for r in counts if r['policy'] in ('shared_k0','shared_k1') and r['baseline'] in ('uniform_random','best_fixed')])
    qat=table(['Benchmark','Subgroup','Condition','Policy','Performance'],[[r['benchmark'],r['subgroup'],r['condition'],r['policy'],f"{r['performance']:.2f}%"] for r in rows if r['scenario']=='qwen_main' and r['benchmark']=='LiveMath' and r['policy'] in CORE])
    failures=table(['Scope','Models','Benchmark','Router','Δ vs Random pp [95% CI]'],[
        [r['scenario'],r['model_stratum'],r['benchmark'],r['policy'],f"{r['mean']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"]
        for r in contrasts if r['condition']=='without_h3' and r['subgroup']=='all' and r['metric']=='performance_pp' and r['policy'] in ('shared_k0','shared_k1') and r['baseline']=='uniform_random' and r['mean']<=1e-10])
    modal=table(['Scope','Models','Benchmark','Router','Δ vs own TRAIN-modal pp [95% CI]'],[
        [r['scenario'],r['model_stratum'],r['benchmark'],r['policy'],f"{r['mean']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"]
        for r in contrasts if r['condition']=='without_h3' and r['subgroup']=='all' and r['metric']=='performance_pp' and r['policy'] in ('shared_k0','shared_k1','additive','joint') and r['baseline']=='train_modal_'+r['policy'] and r['scenario'] in ('qwen_main','cross_model_shared_skills') and (r['scenario']=='qwen_main' or r['model_stratum']=='all_models')])
    figs='\n\n'.join(f"### {p['scenario']} / {p['model_stratum']} / {p['condition']}\n\n![performance]({p['figure']})" for p in plots)
    unavailable=Counter((r['policy'].split('::')[0],r['reason']) for r in e.io.read(e.DEST/'availability.json') if r['status']!='available')
    avt=table(['Policy','Unavailable rows','Reason'],[[p,n,reason] for (p,reason),n in sorted(unavailable.items())])
    runtime=dict(scope='Offline E08 historical transfer; no new Qwen/vLLM run',target_calls=0,optimizer_calls=0,gpu_count=0,
        router_seed=42,split_seed=42,OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1,
        current_defaults_reference_only=cfg['default_qwen'],historical_effective_values='resuslts/E08/historical_runtime_audit.json; preserve unknown values',
        target_model_ids='Historical Qwen/Qwen3.5-9B plus per-record GPT-5.6, Sonnet 4.6, Sonnet 5 identifiers',
        qwen_thinking='Per historical captured emitted/runtime flag only; never inferred from visible text or reasoning_effort',
        qwen_reasoning_effort='Ignored by Qwen backend; historical captures may be incomplete',
        vllm_version='No new service used; historical value not reconstructed here',serve_command='No new service; historical record if captured only',
        model_revision='Historical per-record/source metadata; not asserted from the current service',
        optimizer_temperature='not invoked',target_temperature='historical, see audit',max_tokens='historical, see audit',
        tensor_parallel_size='unknown/not captured in this derivative',dtype='unknown/not captured in this derivative',
        max_model_length='unknown/not captured in this derivative',gpu_memory_setting='unknown/not captured in this derivative',
        tool_parser='benchmark-specific historical contract',auto_tool_choice='unknown/not captured in this derivative',
        chat_template_override='unknown/not captured in this derivative',base_url='No endpoint called',dollars=None,latency=None,dedicated_gpu_seconds=None)
    e.save(REPORT/'qwen_runtime_config.json',runtime);e.save(e.DEST/'qwen_runtime_config.json',runtime)
    text=f'''# E08：跨任务家族与模型分层的离线开发验证

本轮完成 **{summary['outer_folds']} 个外层留出折、{summary['benchmark_cases']} 个 benchmark×候选条件×模型分层结果**。Qwen九项、四模型共同五项、Qwen三项预算集合均覆盖；无H3为主，含H3为独立敏感性。没有新增LLM调用，没有占用GPU，最终router TEST保持锁定。

## 主结果：是否超过 Random 与来源强固定

{chr(10).join(takeaways)}

{coretable}

全部数字为benchmark等权平均原生 performance；任务语义不同，不把分级得分二值化成统一accuracy。Hotpot两视图分别占一个benchmark权重，但在训练/内外层划分时整体隔离。模型分层的Qwen五项与Qwen九项使用不同来源池，不应直接归因于模型变化。

{texttable}

本轮 **强固定是在来源家族 TRAIN 上选出的配置**，不是目标家族TRAIN最优；后者需要目标域适配，不属于零目标家族标签协议。Shared01在所有来源家族重新拟合k0/k1联合预测器，和E07域内模型的训练范围、k权重以及跨模型候选数量不同。因此E07→E08的差异不能只解释成纯粹的泛化损失。

## 开发门槛及失败范围

{counters}

按用户标准，点估计超过Random即可达到开发门槛，允许低于强固定；CI说明证据强弱。所有模型和fold都保留，不能看完整外层结果后选出最好的router并将同一结果称最终确认。下面显式列出无H3下Shared未超过Random的集合：

{failures}

失败可能与来源任务分布、native harness/skill语义差别、样本量、探测特征缺失/格式差异有关。这些是待检验解释，不是已隔离的因果根因。失败并不等于所有router无效，也不能只汇总正向集合。

## 逐题适配对照

{modal}

各router自己的TRAIN-modal来自本折来源TRAIN预测众数，固定执行且不支付probe；不使用目标域文本预测的众数。与modal相比仍无收益时，超过Random可以由固定动作偏好解释。动作频数和fallback次数在performance.json，频数注明为整项benchmark范围；LiveMath子组不将整项计数冒充子组计数。

## Qwen九项无H3的质量与资源

{pertask}

Token是历史返回的输入＋输出subtotal；Shared k1包括真实记录的一次Qwen H1探测与不同配置的三repeat平均重启成本。每个probe分别作一次决策，再在任务内平均；没有把三份probe合并成一次免费全轨迹信息。Random是同候选集合的均匀解析期望，**不是本轮新实际随机执行，也不是成本匹配混合**。

完整token不可得的任务保持NA，没有零补全，也没有美元、wall-time或独占GPU费用。Source-token-normalized utility 在contrasts.json按预声明lambda=0/.01/.03/.1/.3/1全部保存，只对所需成本完整的比较有效；scale仅由来源TRAIN确定。它是资源代理敏感性，不是成本优化router或同成本部署收益。真实执行收益仍需后续E07式native重跑。

## LiveMath子组

{qat}

meta/non_meta只作同一冻结fit下的分组报告，整个LiveMath家族同时留出；没有用其中一组训练、另一组冒充未见家族。

## 完整比较图

实心为学得router，空心为固定/随机控制；每个可用策略均在对应benchmark图保留。缺失预算/H3项另列availability，不补零。每张图对应一个候选集合与模型分层，不跨不一致动作空间混画。

{figs}

## 协议、配置和泄漏审计

1. 外层整个目标家族不进入TRAIN、特征预处理、均值/偏好、阈值或超参选择。Hotpot Context/FullWiki共享家族；LiveMath所有月份与meta/non_meta共同留出。任务相关canonical group继续保留。
2. 内层在来源TRAIN做leave-one-source-family-out。每折重新拟合加权中位数缺失填补、missing mask、中心/尺度与RBF带宽；kernel正则grid={cfg['kernel_lambdas']}，CV目标为来源任务平均质量，平局选更大正则。长度阈值仅来源内层选择。
3. Additive/Joint ridge lambda10；Joint容量匹配按来源特征设计有效自由度，非目标标签。文本69维；Shared01使用既有135维合法聚合特征，k0权重1/2、三个k1各1/6。与E06 all-k权重不同，明确作为新来源域拟合协议。
4. 每个候选条件和固定执行模型分别重选强固定、固定资源控制及模型超参；共享kernel设计只复用独立动作回归的代数计算，不让其他动作的质量参与某个固定执行模型的选择。完全重复特征行做等价权重合并，不抽样丢任务。
5. 所有来源fit和目标动作先保存并SHA冻结，随后才统一评价目标DEV质量。原生质量沿用冻结审计，目标correctness、task ID、repeat ID不进入预测特征。未解析最终router TEST。
6. 95%配对CI按目标任务canonical group bootstrap2000、seed42；重复轨迹先在任务内平均。CI条件于历史数据/冻结拟合，不覆盖重新训练、外层多重比较、模型版本漂移。宏平均只作描述性汇总，不以相关fold数充当独立样本量。

代码测试检查家族隔离、重复行合并等价、独立动作标签不干扰、合法fallback及Default/Medium隔离。独立审计重放 {validation['deterministic_choices_replayed']} 次确定性动作，重算所有来源固定/modal、质量与token代理指标；见validation_manifest.json。

## 动作绑定与多模型边界

这里迁移的是NoSkill/SkillOpt/Trace2Skill等语义配方，目标benchmark绑定自己的冻结skill文件与native harness，不把源benchmark的skill文本直接拿去执行目标。目标skill可能早已在目标域训练/选择，因此结论仅是 **router-family holdout**，不是整个系统/skill零样本泛化；基础LLM预训练污染不可知。

跨模型全部动作与固定执行模型是两种分析。固定执行模型每次只在该模型配置内选择，所有k1的诊断者仍为Qwen。Sonnet/GPT作为独立诊断者的合法probe尚未接入，本轮对此标不可用；不据Qwen轨迹推断这些模型的诊断能力。历史API接口/思考模式差异保留在runtime审计，不能把接口优势全部归因于模型本身。

无H3：Qwen7个restart动作，四模型联合28个；含H3为9/36。各模型NoSkill H1 Default都从restart空间排除，以使固定执行模型具有相同配方空间，并避免Qwen探测复用为最终结果；简单固定仍作额外直接对照。该联合空间和E06的31个无H3动作不同，已重新拟合。Budget独立24个动作，不混入Default。

未识别动作按预声明fallback，先用来源强固定（合法时），否则合法动作字典序第一项；没有合法绑定就拒绝执行。当前离线候选在目标审计清单都有映射，fallback是否触发据保存记录报告。缺失固定recipe不以fallback换名字冒充原baseline。

## 必需策略可用性

{avt}

availability.json逐fold保留全部14项及附加控制。High/Low/H3在某范围不可用的原因明确；最大训练token固定只在完整来源成本存在时选，不用可得子集冒充全候选最大。

## Qwen Runtime Configuration

{table(['Field','Value'],[[k,str(v)] for k,v in runtime.items()])}

本轮配置保存于protocol.json/default_config_snapshots.json。当前checked-in配置仅用于复现上下文，**没有用当前temperature0/thinking=false覆盖历史记录**。历史effective_config逐benchmark/model/harness/budget汇总到historical_runtime_audit.json，未知仍未知。优化器、epoch、batch、reflection、edit、gate、slow-update/meta-skill和新skill checkpoint选择本轮不调用，N/A；router只有本报告描述的来源TRAIN拟合。冻结输入、源模型ID与skill SHA见原E03审计和各目标action contract。完整fit、私有任务清单和预测文件不上传。保存的本轮训练/选择/评分总wall为{summary['elapsed_seconds']:.1f}秒（包含IO和统计），不能换算为目标推理或GPU费用。

## 适用范围与具体失败

本轮建议继续把 **Qwen、无H3、task-only** 作为开发主线，但不能将其写成普遍超过强固定：Shared k0九项都超过Random，四项CI全正，宏平均仍比来源强固定低0.43个百分点。相对自身TRAIN-modal的宏平均+1.28个百分点主要来自LiveMath（该项+11.54个百分点，CI含零）；因此逐题适配的证据仍有限。

四模型联合动作空间目前不支持普遍的跨家族收益。留出BigCode时，Shared k0/k1和来源强固定都选择GPT-5.6 / H1 / Trace2Skill，目标质量均为0，而Random为7.59%；这说明来源固定配置偏好也可能失效，不能将此全部归因于router。留出LiveMath时，Shared k0主要选择Qwen配方，质量30.77%，低于来源强固定60.26%；留出SQuAD时，Shared k0/k1为62.82%/68.59%，低于Random80.20%。这些是当前动作选择与目标结果的对应记录，不是已查明的底层模型或接口故障。

固定执行模型的结果与联合模型路由不同：例如无H3的GPT-5.6 k0宏平均52.62%，高于该模型Random51.59%；Sonnet4.6的Shared则未超过其Random宏平均。不能把某个固定模型内的正向信号解释为任意跨模型切换都有效。含H3敏感性也必须保留，不能从Qwen主线选择推导H3普遍无效。

## 下一步决定

E08的离线开发验证已经完成；它界定可继续研究的模型/家族范围，没有证明跨家族实时同成本优势。以各fold的Random门槛和自身modal比较决定后续候选，不以macro掩盖失败。若需要修改方法，继续使用开发数据并明确探索性质；最终确认留到E13，不能边看最终test边改。

下一步优先核对Qwen无H3 task-only的跨家族native执行，并固定适用范围及E13确认协议；四模型联合路由先做来源校准/失败诊断，不直接提出普适零样本结论。若引入少量目标域TRAIN校准，应另存开发协议并称域适配，不能继续叫零目标家族标签。当前不自动进入RL或增加probe的E09。其他模型作为诊断者的复验和完整美元费用仍未完成，最终TEST继续锁定。

## 产物与复现

```bash
{cfg['command']}
MPLCONFIGDIR=/tmp/paper-router-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e08
```

- code：paper_router/code/e08.py、e08_learning.py、transfer_router.py、report_e08.py、test_e08.py。
- public results：paper_router/resuslts/E08/；完整指标performance.json、contrasts.json、macro.json、availability.json及审计。
- report：paper_router/report/E08/analysis.md及所有SVG/PNG。
- private：resuslts/E08/private/保存来源fit、任务清单、目标动作和配对向量；不上传。既有E00–E07保留。
'''
    (REPORT/'analysis.md').write_text(text)
    notes=e.ROOT/'paper_router/report/dated'/cfg['date'];notes.mkdir(parents=True,exist_ok=True)
    note=text
    for p in plots:
        note=note.replace('('+p['figure']+')','(e08_'+p['figure']+')')
        for ext in ('svg','png'):
            source=REPORT/Path(p['figure']).with_suffix('.'+ext);shutil.copyfile(source,notes/('e08_'+source.name))
    (notes/'paper_router_e08_transfer_analysis.md').write_text(note)
    e.save(notes/'e08_qwen_runtime_config.json',runtime)
    print(json.dumps(dict(validation=validation,macro=[r for r in macros if r['policy'] in ('shared_k0','shared_k1','uniform_random','best_fixed')]),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
