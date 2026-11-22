"""Add reproducible E08 main tables without refitting or executing models."""
import json
from pathlib import Path
import numpy as np
from paper_router.code import e08 as e

D=e.DEST/'main_table_v3'
R=e.ROOT/'paper_router/report/E08'
COMMAND='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python -m paper_router.code.e08_main_table'


def num(x):
    return 'NA' if x is None else f'{x:.2f}'


def table(rows):
    lines=['| Benchmark | Strategy | n | Performance % | Mean total tokens | Known-task mean tokens (coverage) | 上下文超限 executions / total (tasks) | Status / interpretation |',
           '|---|---|---:|---:|---:|---:|---|---|']
    labels={'shared_k0':'Router k=0', 'shared_k1':'Router k=1', 'shared_k0_calibrated':'Router k=0 calibrated', 'shared_k1_calibrated':'Router k=1 calibrated', 'uniform_random':'Random', 'best_fixed':'TRAIN-best 强固定'}
    for r in rows:
        label=labels.get(r['policy'], r['policy'])
        if r['policy'].startswith('always_hybrid_max_budget::'):
            label='H2 + High / SkillOpt / '+r['policy'].split('::')[1]
        partial=(num(r.get('known_task_mean_tokens'))+f" ({r['known_token_tasks']}/{r['tasks']})") if 'known_token_tasks' in r else '—'
        context=f"{r['context_limit_executions']}/{r['evaluated_executions']} ({r['context_limit_tasks']} tasks)" if 'context_limit_executions' in r else '未审计 / NA'
        lines.append(f"| {r['benchmark']} | {label} | {r['tasks']} | {num(r.get('performance'))} | {num(r.get('mean_tokens'))} | {partial} | {context} | {r.get('note','')} |")
    return '\n'.join(lines)


def attach(path, body):
    start='<!-- E08_MAIN_TABLE_START -->';end='<!-- E08_MAIN_TABLE_END -->'
    s=path.read_text()
    block=start+'\n\n'+body+'\n\n'+end
    if start in s:
        a,rest=s.split(start,1);_,b=rest.split(end,1);s=a+block+b
    else:
        first,sep,rest=s.partition('\n');s=first+'\n\n'+block+'\n'+rest
    path.write_text(s)


def run():
    cfg=dict(command=COMMAND,seed=42,operation='Post-hoc DEV summary only; no fits, API calls or GPU use; no final TEST evaluation.',
        oracle='Per task max over the SAME frozen candidate set, AFTER averaging each action over repeats 1,2,3. No best-repeat selection. Finite-sample optimistic diagnostic, not a deployable policy or true population ceiling.',
        oracle_cost='Selected-action observed execution tokens; quality ties choose lexicographically first action, independent of cost. Includes failed-task actions. Excludes omniscient selection and exhaustive measurement costs; not deployable cost. Missing preserved with coverage.',
        high='Per-model SkillOpt H2 High. Add audited Qwen High as external fixed control on identical DEV IDs without expanding or refitting frozen routers. Historical collection differences explicitly retained. Other models remain unavailable unless measured.',
        costs='Historical observed token subtotals, including probe for k1. Unknown remains NA. No dollars or historical wall time. Live metrics kept separate.',
        baseline='Frozen source-TRAIN best fixed and frozen routers unchanged. All original 14 strategy rows remain in original reports.',
        runtime='No new Qwen runtime. Historical runtime/config retained in parent E08 protocol and runtime audit.')
    print(json.dumps(cfg,ensure_ascii=False),flush=True)
    ps,bank,strata,audit=e.load_inputs()
    old=e.io.read(e.DEST/'performance.json')['rows']
    from paper_router.code.e08_high_reference import collect,summarize
    high,high_audit=collect(ps)
    e.save(D/'high_source_audit.json',high_audit)
    e.save(D/'qwen_runtime_config.json',dict(scope='Historical external H2 High references; no new execution',cells=high_audit))
    e.save(D/'private/high_records.json',high)
    rows=[];oracles={};oraclecost={};oraclechoices=[];checks=[];bindings={}
    for f in e.io.read(e.DEST/'fit_manifest.json')['cases']:
        p=next(p for p in ps if p['scope']==f['scenario'] and p['manifest']['benchmark']==f['benchmark'])
        base=e.partition(p,bank,'validation')
        case=e.io.checked(f['model_path'],f['model_sha256'])
        e.io.checked(f['selection_path'],f['selection_sha256'])
        bindings[f['model_path']]=f['model_sha256'];bindings[f['selection_path']]=f['selection_sha256']
        ids=[base['actions'].index(a) for a in case['actions']]
        y=base['quality'][:,ids];assert np.isfinite(y).all()
        oracle=y.max(axis=1)
        assert case['actions']==sorted(case['actions'])
        choices=np.argmax(y,axis=1)  # deterministic lexicographic tie; never choose by held-out cost
        chosen_tokens=base['tokens'][:,ids][np.arange(len(y)),choices]
        known=np.isfinite(chosen_tokens)
        cost=float(chosen_tokens.mean()) if known.all() else None
        identity={k:f[k] for k in ('scenario','benchmark','condition','model_stratum')}
        key=tuple(identity.values());oracles[key]=float(100*oracle.mean());oraclecost[key]=dict(mean_tokens=cost,known_token_tasks=int(known.sum()),known_task_mean_tokens=float(chosen_tokens[known].mean()) if known.any() else None)
        oraclechoices.append(dict(**identity,tasks=base['tasks'],actions=[case['actions'][i] for i in choices],quality=oracle,tokens=chosen_tokens))
        matching=[r for r in old if all(r[k]==v for k,v in identity.items()) and r['subgroup']=='all']
        selected=[r for r in matching if r['policy'] in ('shared_k0','shared_k1','uniform_random','best_fixed') or r['policy'].startswith('always_hybrid_max_budget')]
        for r in selected:
            assert r['tasks']==len(oracle)
            if r['policy']=='uniform_random':
                assert np.isclose(r['performance'], 100*y.mean()), 'Candidate/task mismatch in Random replay'
            if r['policy']=='best_fixed':
                a=next(iter(r['action_counts']));assert np.isclose(r['performance'],100*base['quality'][:,base['actions'].index(a)].mean())
            assert r['performance']<=100*oracle.mean()+1e-8, (identity,r['policy'])
            rows.append(dict(**identity,policy=r['policy'],tasks=r['tasks'],performance=r['performance'],mean_tokens=r['mean_tokens'],note='deployable; historical resource proxy',actions=r['action_counts']))
            if r['policy'].startswith('always_hybrid_max_budget'):
                hs=summarize(high[f['benchmark']],base['tasks'])
                assert np.isclose(hs['performance'],r['performance'])
                if r['mean_tokens'] is not None:assert np.isclose(hs['mean_tokens'],r['mean_tokens'])
                rows[-1].update({k:hs[k] for k in ('context_limit_executions','context_limit_tasks','evaluated_executions')})
        if not any(r['policy'].startswith('always_hybrid_max_budget') for r in selected):
            models=e.MODELS if f['model_stratum']=='all_models' else [f['model_stratum']]
            for model in models:
                values=summarize(high[f['benchmark']],base['tasks']) if model=='Qwen' else dict(performance=None,mean_tokens=None,note='unavailable: no audited High sweep for this API model')
                rows.append(dict(**identity,policy='H2 + High / SkillOpt / '+model,tasks=len(oracle),**values))
        rows.append(dict(**identity,policy='Observed per-task Oracle [post-hoc]',tasks=len(oracle),performance=100*oracle.mean(),**oraclecost[key],note=f'post-hoc selected-action cost only; known cost {known.sum()}/{len(y)}; {len(ids)} candidates; lexical ties; excludes all-candidate evaluation'))
        checks.append(dict(**identity,tasks=len(oracle),candidates=len(ids),oracle_dominates_all_selected_policies=True))
    cfg['input_audit']=audit;cfg['frozen_bindings']=bindings
    e.save(D/'config.json',cfg);e.save(D/'performance.json',rows)
    e.save(D/'private/oracle_choices.json',oraclechoices)
    # New calibration shares exactly the original all-model no-H3 candidate set.
    cal=e.io.read(e.DEST/'calibration_v1/performance.json');calrows=[]
    for bench in sorted({r['benchmark'] for r in cal}):
        for r in cal:
            if r['benchmark']==bench and r['policy'] in ('shared_k0_calibrated','shared_k1_calibrated','uniform_random','best_fixed'):
                assert r['performance'] <= oracles['cross_model_shared_skills',bench,'without_h3','all_models']+1e-8
                calrows.append(dict(r,note='historical; k1 includes one Qwen probe'))
        n=next(r['tasks'] for r in cal if r['benchmark']==bench)
        calrows.extend([dict(benchmark=bench,policy='H2 + High (SkillOpt; per model)',tasks=n,performance=None,mean_tokens=None,note='unavailable: Default candidate set'),
            dict(benchmark=bench,policy='Observed per-task Oracle [post-hoc]',tasks=n,performance=oracles['cross_model_shared_skills',bench,'without_h3','all_models'],**oraclecost['cross_model_shared_skills',bench,'without_h3','all_models'],note='same 28 candidates; selected-action execution cost only; non-deployable')])
    calrows=[r for r in calrows if r['policy']!='H2 + High (SkillOpt; per model)']
    for r in rows:
        if r['scenario']=='cross_model_shared_skills' and r['condition']=='without_h3' and r['model_stratum']=='all_models' and r['policy'].startswith('H2 + High'):
            calrows.append(r)
    calrows.sort(key=lambda r:r['benchmark'])
    e.save(D/'calibration_main_table.json',calrows)
    live=e.io.read(e.DEST/'live_v1/performance.json');liverows=[]
    for bench in sorted({r['benchmark'] for r in live}):
        for r in live:
            if r['benchmark']==bench and r['policy'] in ('shared_k0','uniform_random','best_fixed'):
                liverows.append(dict(r,note='fresh measured execution; Random is sampled'))
        n=next(r['tasks'] for r in live if r['benchmark']==bench)
        for label,reason in [('H2 + High (SkillOpt; Qwen)','unavailable: no live High execution'),('Observed per-task Oracle [post-hoc]','unavailable: live schedule does not exhaust every task × candidate; historical Oracle is not substituted')]:
            liverows.append(dict(benchmark=bench,policy=label,tasks=n,performance=None,mean_tokens=None,note=reason))
    for bench in sorted({r['benchmark'] for r in live}):
        tasks=high[bench]['tasks']
        liverows.append(dict(benchmark=bench,policy='H2 + High / Qwen [historical DEV supplement]',tasks=len(tasks),**summarize(high[bench],tasks)))
        liverows.append(dict(benchmark=bench,policy='Oracle [historical DEV supplement, NOT live]',tasks=len(tasks),performance=oracles['qwen_main',bench,'without_h3','Qwen'],**oraclecost['qwen_main',bench,'without_h3','Qwen'],note='historical repeat means and selected-action cost; not live execution'))
    liverows.sort(key=lambda r:r['benchmark'])
    e.save(D/'live_main_table.json',liverows)
    intro='## 主表：质量、资源与事后选择空间\n\nRouter 同时保留 k=0/k=1；TRAIN-best 只用来源 TRAIN 选择。H2＋High 固定 SkillOpt 和模型，不从评估得分选择模型。前四类是可部署策略，Oracle 单独作为事后参照，不参与训练、调参或模型选择。原 14 项比较及 availability 全部保留。\n\nPerformance 保留 benchmark 原生指标，并非所有 benchmark 都是二元 accuracy。历史 token 是已观察资源代理，缺失为 NA，不是完整美元成本。Oracle 先对每个动作的三个 repeats 求均值，再逐题取最大，仍含有限样本选择乐观性，不能视为严格理论上限或与保守 crossfit reference 混用。Oracle 的 token 为事后选中动作本身的执行消耗；质量并列时固定按动作名称字典序选择，不按评估成本挑最低值。它不包括获取全部候选得分的开销，不代表可部署路由成本；成本缺失仍为 NA，并报告覆盖率。H2＋High 可作为同题外部固定参照，不要求已纳入冻结路由候选集合；因此 Oracle 不保证高于外部 High 控制。\n'
    # Use exactly the same complete benchmarks for every policy's cost aggregate.
    qr=[r for r in rows if r['scenario']=='qwen_main' and r['condition']=='without_h3']
    policies=('shared_k0','shared_k1','uniform_random','best_fixed','H2 + High / SkillOpt / Qwen','Observed per-task Oracle [post-hoc]')
    complete_benchmarks=sorted(b for b in {r['benchmark'] for r in qr} if all(any(r['benchmark']==b and r['policy']==p and r['mean_tokens'] is not None for r in qr) for p in policies))
    aggregate=[]
    for policy in policies:
        rr=[r for r in qr if r['benchmark'] in complete_benchmarks and r['policy']==policy]
        aggregate.append(dict(policy=policy,benchmarks=len(rr),tasks=sum(r['tasks'] for r in rr),macro_mean_tokens=float(np.mean([r['mean_tokens'] for r in rr])),task_weighted_mean_tokens=sum(r['tasks']*r['mean_tokens'] for r in rr)/sum(r['tasks'] for r in rr)))
    e.save(D/'cost_aggregate.json',dict(scope='Qwen no H3; same complete-case benchmarks for all policies; historical observed token proxy',benchmarks=complete_benchmarks,rows=aggregate,all_nine_complete=False))
    cost_text='\n## H2 High 是否实际成本最高\n\n仅在各策略成本都完整的同一子集比较：'+', '.join(complete_benchmarks)+'。以下为历史已观察 token，不能外推九项总体或美元成本；benchmark 等权会给予小样本 Amazon 相同权重，故同时报告逐题加权均值。\n\n| Strategy | Benchmark 等权 token | 逐题加权 token |\n|---|---:|---:|\n'
    for a in aggregate:cost_text+=f"| {a['policy']} | {a['macro_mean_tokens']:.2f} | {a['task_weighted_mean_tokens']:.2f} |\n"
    cost_text+='\n在此完整子集的两种汇总口径中，H2＋High 均不是最高，Router k=0 和 k=1 都高于它。九项总体因成本缺失不能可靠排序。High 是单请求输出、轮数和超时上限，不是固定消费量。\n\n## 上下文超限与实际成本\n\n主表新增上下文超限执行数/总执行数及受影响题数；这是 task-repeat 层面的最终错误标记，不是服务端拒绝请求次数。BigCode High 为 1/24 executions（1/8 题），SimpleQA High 为 1/192（1/64 题）。其他未逐条审计的策略标为未审计，而不是零。\n\n上下文超限是输入长度加预留输出上限超过服务端上下文窗口，并不表示实际生成或整条执行成本达到最大。两条错误均要求至少 32769 输入＋32768 预留输出，大于 65536 上下文上限。请求可在生成前被拒绝，已发生的早期调用成本仍须保留；缺失 usage 不填 0，也不填 max budget。质量保留原失败得分并计入分母，成本列保留完整性标记。\n'
    body=intro+cost_text
    groups=sorted({(r['scenario'],r['condition'],r['model_stratum']) for r in rows})
    for scope,condition,model in groups:
        body+=f'\n### {scope} / {condition} / {model}\n\n'+table([r for r in rows if (r['scenario'],r['condition'],r['model_stratum'])==(scope,condition,model)])+'\n'
    body+='\n## 配置与验证\n\n命令：`'+COMMAND+'`。本次仅重算冻结 DEV 结果，无新训练、推理、采样覆盖或 GPU 使用。split seed=42；保留原 E08 配置和历史 Qwen runtime，不把历史参数改写为当前默认。来源配置：`paper_router/resuslts/E08/protocol.json`、`historical_runtime_audit.json`、`qwen_runtime_config.json`；本次配置及输入哈希：`paper_router/resuslts/E08/main_table_v3/config.json`。最终 TEST 未评估。逐项核验候选集合、样本数、冻结模型/决策哈希以及 Oracle 不低于同集合策略。\n'
    body+='\n## 解读\n\nOracle 与强固定的差距描述已观察配置互补空间，不证明任务文本可预测这种互补。Router 与强固定的差距衡量当前逐题选择的额外价值；现补入同一 DEV 任务上的 Qwen H2＋High 外部测量；原 Router/Random/强固定及 Oracle 的候选集合保持冻结，没有加入 High 重训。跨采集批次、实现、旧 skill 绑定和 runtime 不确定性见 high_source_audit.json，故不是严格只改变预算的因果对照。最大上限不保证实际 token 最多或质量最好。其他 API 模型 High 仍无已审计结果。真实执行的 Oracle 缺少全候选覆盖，不用历史结果补齐。保守 reference 保留在原 E02 报告，未被这里的乐观 Oracle 替代。\n'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(12,8))
    for ax,scope in zip(axes,('qwen_main','cross_model_shared_skills')):
        subset=[r for r in rows if r['scenario']==scope and r['condition']=='without_h3' and r['model_stratum'] in ('Qwen' if scope=='qwen_main' else 'all_models',)]
        benches=sorted({r['benchmark'] for r in subset})
        for policy,marker in [('shared_k0','o'),('shared_k1','s'),('uniform_random','^'),('best_fixed','D'),('Observed per-task Oracle [post-hoc]','x')]:
            vals=[next(r['performance'] for r in subset if r['benchmark']==b and r['policy']==policy) for b in benches]
            ax.plot(benches,vals,marker=marker,linestyle='none',label=policy,markerfacecolor='none' if policy in ('uniform_random','best_fixed') else None)
        ax.set_title(scope+' / no H3 (frozen candidates)');ax.set_ylabel('Performance (%)');ax.tick_params(axis='x',rotation=20);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,ncol=3);fig.tight_layout();fig.savefig(R/'main_table_v1.svg');plt.close(fig)
    svg=R/'main_table_v1.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    body+='\n![同候选集合质量比较，Oracle 为事后参照](main_table_v1.svg)\n'
    body+='\n## H2 High 的 Qwen Runtime Configuration\n\n| 来源 | max tokens / max turns / timeout | Temperature / seed / thinking | 运行记录与可比性 |\n|---|---|---|---|\n| 新 sweep：BigCode、Hotpot Context、Hotpot FullWiki、SQuAD、SimpleQA | 32768 / 60 / 720s | 0 / 42 / false | 已检查 effective_config、skill hash、完成记录；精确 config 保存在 high_source_audit.json |\n| 历史 S9：Amazon、LiveMath、Spreadsheet、UCSB | High 预算见逐 cell manifest | 使用历史实际记录；未捕获项 unknown | 不用当前默认覆盖历史；旧实现与 skill 同一性不在本次完全证明 |\n\n模型 Qwen/Qwen3.5-9B；本次没有启动 vLLM，没有新增模型调用。vLLM serve flags、模型 revision 等未被这些历史 cell 捕获的值保持 unknown。完整来源配置另存 main_table_v3/qwen_runtime_config.json。\n'
    body+='\n## 成本缺失的实际范围\n\nQwen 九项 H2＋High 的 performance 均有三次重复和同 DEV 题目结果；完整平均 token 可得 5/9 项。BigCode 缺 1/8 题、SimpleQA 缺 1/64 题的完整 token，表中单列已知任务均值和覆盖率，不能把它当全体均值；Spreadsheet、UCSB 未捕获可恢复的完整 token。Oracle 的 Qwen 无 H3 成本可得 7/9 项，Spreadsheet、UCSB 仍缺原始测量。其他三模型没有已审计 High sweep，本次不虚构补齐。\n'
    fig,ax=plt.subplots(figsize=(12,5))
    subset=[r for r in rows if r['scenario']=='qwen_main' and r['condition']=='without_h3']
    benches=sorted({r['benchmark'] for r in subset})
    for policy,marker in [('shared_k0','o'),('uniform_random','^'),('best_fixed','D'),('H2 + High / SkillOpt / Qwen','s'),('Observed per-task Oracle [post-hoc]','x')]:
        vals=[next(r['mean_tokens'] for r in subset if r['benchmark']==b and r['policy']==policy) for b in benches]
        ax.plot(benches,[v if v is not None else np.nan for v in vals],marker=marker,linestyle='none',label=policy,markerfacecolor='none' if policy in ('uniform_random','best_fixed','H2 + High / SkillOpt / Qwen') else None)
    ax.set_yscale('log');ax.set_ylabel('Mean observed tokens (log scale)');ax.set_title('Qwen no H3; High external control; Oracle selected-action cost only')
    ax.tick_params(axis='x',rotation=25);ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2);fig.tight_layout()
    fig.savefig(R/'main_table_cost.svg');plt.close(fig)
    svg=R/'main_table_cost.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    body+='\n![资源比较：缺失值不画点；Oracle 仅选中动作成本](main_table_cost.svg)\n'

    (R/'main_table_v1.md').write_text('# E08 五类主比较\n\n'+body)
    attach(R/'analysis.md',cost_text+'\n## 五类主表\n\n已补齐 Router / Random / TRAIN-best / H2＋High / Observed Oracle 的全部历史候选集合主表，见 [主表与配置说明](main_table_v1.md)。补入同 DEV 任务 Qwen H2＋High 外部基线及 Oracle 所选动作 token；Oracle 仍不可部署，其他模型缺失保持 NA。\n\n'+table([r for r in rows if r['scenario']=='qwen_main' and r['condition']=='without_h3']))
    attach(R/'calibration_v1/analysis.md',intro+'\n'+table(calrows))
    attach(R/'live_v1/analysis.md',intro+'\n'+table(liverows)+'\n\n实跑报告另列 historical DEV supplement 的 H2＋High，它不是新的 live 执行，不能混称同批实跑；其他实时主表的 token 为实际记录；原文详细表另含 mean/p95 wall，wall 含排队且不含预计算路由准备，不是完整端到端时间。不能把历史 Oracle 填到实跑质量列。')
    note=e.ROOT/'paper_router/report/dated/20260910/paper_router_e08_main_table.md'
    note.write_text('# E08 主表补全\n\n'+body.replace('(main_table_v1.svg)','(paper_router_e08_main_table.svg)').replace('(main_table_cost.svg)','(paper_router_e08_main_table_cost.svg)'))
    (note.parent/'paper_router_e08_main_table.svg').write_bytes((R/'main_table_v1.svg').read_bytes())
    (note.parent/'paper_router_e08_main_table_cost.svg').write_bytes((R/'main_table_cost.svg').read_bytes())
    e.save(D/'validation.json',dict(status='passed',cases=checks,rows=len(rows),calibration_rows=len(calrows),live_rows=len(liverows),final_test_evaluated=False))
    print(json.dumps(dict(status='passed',cases=len(checks),rows=len(rows),high=[dict(benchmark=b,complete=v['complete'],issues=v['issues']) for b,v in high.items()])))

if __name__=='__main__':run()
