"""Retrain on nine actions, retaining both SkillOpt and Trace2Skill H2 High."""
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
from paper_router.code import e08 as e, e08_high_candidate as old
from paper_router.code.e08_high_sources import collect
from paper_router.code.e03_features import INPUTS
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e04_baselines import quality_or_resource
from paper_router.code.cost_audit import extract_measurements

D=e.DEST/'high_candidate_v2'
R=e.ROOT/'paper_router/report/E08/high_candidate_v2'
HIGHS=['Qwen|H2|skillopt|High','Qwen|H2|trace2skill|High']
BASELINES={'SkillOpt H2 High':HIGHS[0],'Trace2Skill H2 High':HIGHS[1]}
TRACE_POLICY='trace2skill_h2_high::Qwen'
CMD='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python -m paper_router.code.e08_two_high'


def matrix(p,bank,high,split,actions):
    base=e.partition(p,bank,split);bench=p['manifest']['benchmark'];lookup={}
    for a in HIGHS:
        cell=high[a][split][bench];assert cell['complete'] and cell['tasks']==base['tasks']
        lookup[a]={(r['task_id'],r['repeat']):r for r in cell['records']}
    y=[];cost=[]
    for i,t in enumerate(base['tasks']):
        yy=[];cc=[]
        for a in actions:
            if a in lookup:
                rr=[lookup[a][t,r] for r in (1,2,3)]
                yy.append(np.mean([r['score'] for r in rr]));cc.append(np.mean([r['tokens'] for r in rr]) if all(r['tokens'] is not None for r in rr) else np.nan)
            else:
                j=base['actions'].index(a);yy.append(base['quality'][i,j]);cc.append(base['tokens'][i,j])
        y.append(yy);cost.append(cc)
    return dict(texts=base['texts'],tasks=[bench+'::'+t for t in base['tasks']],groups=base['groups'],families=[e.family(bench)]*len(y),benchmarks=[bench]*len(y),quality=np.asarray(y),tokens=np.asarray(cost),base=base)


def estimate_costs(target,high,bench,actions):
    c=target['tokens'].copy();fills=[]
    for action in HIGHS:
        rr=high[action]['validation'][bench]['records'];missing=[r for r in rr if r['tokens'] is None]
        if not missing:continue
        if len({r['task_id'] for r in missing})!=1 or not all(r['context_limit_exceeded'] for r in missing):continue
        complete=[r['tokens'] for r in rr if r['tokens'] is not None]
        if not complete:continue
        maximum=max(complete);replacements={}
        for r in missing:
            m=extract_measurements(bench,e.io.read(e.ROOT/r['source']));subtotal=sum(x for x in (m['observed_input_tokens'],m['observed_output_tokens']) if x is not None)
            value=max(32768,subtotal,maximum);replacements[r['task_id'],r['repeat']]=value
            fills.append(dict(benchmark=bench,action=action,repeat=r['repeat'],source_sha256=r['sha256'],observed_subtotal=subtotal,largest_complete_repeat=maximum,estimated_total=value))
        lookup={(r['task_id'],r['repeat']):r for r in rr}
        for i,t in enumerate(target['base']['tasks']):
            values=[lookup[t,r]['tokens'] if lookup[t,r]['tokens'] is not None else replacements.get((t,r)) for r in (1,2,3)]
            c[i,actions.index(action)]=np.mean(values) if all(v is not None for v in values) else np.nan
    return c,fills


def run():
    if (D/'summary.json').exists():raise RuntimeError('Completed immutable run; use a new version')
    start=time.time();D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True)
    cfg=dict(command=CMD,seed=42,split_seed=42,bootstrap_seed=42,bootstrap_samples=2000,
      candidate_change='v1 eight candidates plus Qwen Trace2Skill H2 High, nine total; both High recipes are selectable, fixed baselines and Oracle candidates. Retain supplemental NoSkill H1 Default and all14 roster.',
      protocol='Same pure-text learner, source family split and eligibility policy as v1. No diagnostics or model calls. Refit all learned policies, reselect all TRAIN controls; freeze decisions before DEV scoring.',
      tuning='RBF lambda [.1,1,10,100], source inner leave-one-family-out; quality ties larger lambda. Additive/Joint lambda10; matched Joint by source design.',
      costs='Observed complete-returned-response token proxy. No separate H0/H1 charges. Missing stays NA; explicitly labeled maximum-based imputation for isolated one-task High context-limit failures only. Imputation never enters quality, tuning or selection.',
      max_fill='max(32768 output cap, recorded usage subtotal, largest complete same benchmark/arm High DEV repeat total); per missing repeat then average 3 repeats. Not measured or a whole-run upper bound.',
      oracle='Max per-task three-repeat mean quality over same 9 candidates; lexical ties, not cheapest; execution-only costs omit exhaustive search.',
      goal='Compare all policies to BOTH predeclared High baselines; no choosing best router on DEV and treating it as prespecified.',
      final_TEST_evaluated=False,new_target_calls=0,gpu_count=0)
    e.save(D/'protocol.json',cfg);print(json.dumps(cfg),flush=True)
    ps,bank,strata,inputaudit=e.load_inputs();ps=[p for p in ps if p['scope']=='qwen_main']
    high={};audits={}
    for a in HIGHS:
        high[a]={};audits[a]={}
        for split in ('train','validation'):
            high[a][split],audits[a][split]=collect(ps,split=split,arm=a.split('|')[2]);print('AUDIT '+a+' '+split,flush=True)
    e.save(D/'private/high.json',high);e.save(D/'high_source_audit.json',audits)
    eligible=[];eligibility=[]
    for p in ps:
        b=p['manifest']['benchmark'];reasons=[];checks=[]
        for a in HIGHS:
            for split in ('train','validation'):
                if not high[a][split][b]['complete']:reasons.extend(high[a][split][b]['issues'])
                entry=next(r for r in audits[a][split] if r['benchmark']==b)
                for cell in entry['cells']:
                    if 'resolved_runtime' in cell:
                        path=INPUTS[b][0];path=e.ROOT/path if path.startswith('outputs/') else e.ROOT/'data'/path
                        digest=e.io.sha(json.dumps(e.io.read(path),sort_keys=True).encode());ok=digest==cell['resolved_runtime']['tasks_sha256']
                        checks.append(dict(action=a,split=split,repeat=cell['repeat'],task_content_hash_matches=ok))
                        if not ok:reasons.append('task_content_hash_mismatch')
                    elif b=='LiveMath':
                        cov=e.io.read(e.io.RESULTS_DIR/'E02/refinement/budget_coverage.json');assert all(cov['livemath_old_new_input_checks'].values())
                        freeze=e.io.read(e.ROOT/'outputs/paper1_final/livemathematicianbench/qwen35_9b_seed42_eval42_final_v1/S1/freeze_manifest.json')
                        arm=a.split('|')[2];expected={r['skill_sha256'] for r in p['rows'] if r['skill']==arm};assert expected=={freeze['arms'][arm]['sha256']}
                        checks.append(dict(action=a,split=split,repeat=cell['repeat'],frozen_input_skill_linkage=True))
                    else:reasons.append('historical_High_skill_and_task_content_linkage_not_established')
        if not reasons:eligible.append(p)
        eligibility.append(dict(benchmark=b,eligible=not reasons,reasons=sorted(set(reasons)),checks=checks,train_tasks=len(high[HIGHS[0]]['train'][b]['tasks']),DEV_tasks=len(high[HIGHS[0]]['validation'][b]['tasks'])))
    e.save(D/'eligibility.json',eligibility)
    oldsummary=e.io.read(old.D/'summary.json');benches=[p['manifest']['benchmark'] for p in eligible];assert benches==oldsummary['benchmarks'],'Changed eligible scope needs explicit version/protocol review'
    actions=sorted(e.io.read(old.D/'candidate_manifest.json')['actions']+[HIGHS[1]]);assert len(actions)==9
    factors={a:dict(zip(('model','harness','skill','budget'),a.split('|'))) for a in actions};e.save(D/'candidate_manifest.json',dict(actions=actions,factors=factors,input_audit=inputaudit))
    data={split:{p['manifest']['benchmark']:matrix(p,bank,high,split,actions) for p in eligible} for split in ('train','validation')}
    roster=e.io.read(e.CODE/'comparison_strategies_v2.json');pending=[];bindings={};availability=[]
    for fam in sorted({e.family(b) for b in benches}):
        source=old.join([v for b,v in data['train'].items() if e.family(b)!=fam]);fit=old.fit_source(source,actions,factors,roster)
        fit['specs'].append(dict(policy='trace2skill_h2_high',model='Qwen',status='available',choice=actions.index(HIGHS[1]),weights=None,reason='predeclared second High baseline'))
        folder=D/'private'/e.io.key(fam);e.save(folder/'fit.json',fit);bindings[str((folder/'fit.json').relative_to(e.ROOT))]=e.io.sha((folder/'fit.json').read_bytes())
        for b,target in data['validation'].items():
            if e.family(b)!=fam:continue
            assert fam not in fit['source_families'] and not set(source['groups'])&set(target['groups'])
            dd,av=old.decisions(fit,target,actions);availability.extend(dict(benchmark=b,**r) for r in av)
            frozen=dict(benchmark=b,family=fam,tasks=target['tasks'],groups=target['groups'],decisions=dd,source_families=fit['source_families'],source_train_tasks=len(source['tasks']),uses_DEV_outcomes=False)
            path=folder/(e.io.key(b)+'_decisions.json');e.save(path,frozen);bindings[str(path.relative_to(e.ROOT))]=e.io.sha(path.read_bytes());pending.append(frozen)
        print('FIT '+fam+' done',flush=True)
    e.save(D/'frozen_manifest.json',dict(bindings=bindings,all_decisions_frozen_before_scoring=True));e.save(D/'availability.json',availability)
    metrics=[];contrasts=[];vectors=[];allfills=[]
    for f in pending:
        b=f['benchmark'];target=data['validation'][b];y=target['quality'];c=target['tokens'];n=len(y);estimated,fills=estimate_costs(target,high,b,actions);allfills+=fills
        vs={};costs={};estcosts={};choicebank={}
        for policy,d in f['decisions'].items():
            if 'external_action' in d:
                j=target['base']['actions'].index(d['external_action']);vs[policy]=target['base']['quality'][:,j];costs[policy]=target['base']['tokens'][:,j];estcosts[policy]=costs[policy];choicebank[policy]=[d['external_action']]*n
            elif 'weights' in d:
                vs[policy]=quality_or_resource(y,weights=d['weights']);costs[policy]=quality_or_resource(c,weights=d['weights']);estcosts[policy]=quality_or_resource(estimated,weights=d['weights']);choicebank[policy]=None
            else:
                choices=np.asarray(d['choices'],int);vs[policy]=y[np.arange(n),choices];costs[policy]=c[np.arange(n),choices];estcosts[policy]=estimated[np.arange(n),choices];choicebank[policy]=[actions[j] for j in choices]
        choices=y.argmax(axis=1);vs['observed_oracle']=y.max(axis=1);costs['observed_oracle']=c[np.arange(n),choices];estcosts['observed_oracle']=estimated[np.arange(n),choices];choicebank['observed_oracle']=[actions[j] for j in choices]
        subsets={'all':np.arange(n)}
        if b=='LiveMath':
            for label in ('meta','non_meta'):subsets[label]=np.asarray([i for i,t in enumerate(target['base']['tasks']) if strata[t]==label])
        for subgroup,ix in subsets.items():
            groups=[target['groups'][i] for i in ix]
            for policy,q in vs.items():
                tok=costs[policy][ix];est=estcosts[policy][ix];known=np.isfinite(tok);counts=dict(Counter(choicebank[policy][i] for i in ix)) if choicebank[policy] is not None else {a:len(ix)/len(actions) for a in actions}
                context=None;repeats=None
                if policy in ('always_hybrid_max_budget::Qwen',TRACE_POLICY):
                    action=HIGHS[0] if policy.startswith('always_') else HIGHS[1];ts={target['base']['tasks'][i] for i in ix};rr=[r for r in high[action]['validation'][b]['records'] if r['task_id'] in ts];context=sum(r['context_limit_exceeded'] for r in rr);repeats=len(rr)
                metrics.append(dict(benchmark=b,subgroup=subgroup,policy=policy,tasks=len(ix),performance=100*q[ix].mean(),mean_tokens=tok.mean() if known.all() else None,estimated_mean_tokens=est.mean() if np.isfinite(est).all() else None,cost_is_estimated=bool(np.any(~known&np.isfinite(est))),known_token_tasks=int(known.sum()),actions=counts,context_limit_executions=context,evaluated_executions=repeats))
                for label,action in BASELINES.items():
                    j=actions.index(action);contrasts.append(dict(benchmark=b,subgroup=subgroup,policy=policy,baseline=label,metric='performance_pp',**paired_difference(100*(q[ix]-y[ix,j]),groups)))
                    for name,arr,basecost in [('tokens',tok,c[ix,j]),('estimated_tokens',est,estimated[ix,j])]:
                        if np.isfinite(arr).all() and np.isfinite(basecost).all():contrasts.append(dict(benchmark=b,subgroup=subgroup,policy=policy,baseline=label,metric=name,**paired_difference(arr-basecost,groups)))
            assert np.all(vs['observed_oracle'][ix,None]>=y[ix]-1e-12)
        vectors.append(dict(benchmark=b,tasks=target['tasks'],groups=target['groups'],quality=vs,tokens=costs,estimated_tokens=estcosts,candidate_quality=y,candidate_tokens=c,estimated_candidate_tokens=estimated))
    e.save(D/'performance.json',metrics);e.save(D/'contrasts.json',contrasts);e.save(D/'max_fill.json',allfills);e.save(D/'private/vectors.json',vectors)
    e.save(D/'default_config_snapshots.json',e.io.read(old.D/'default_config_snapshots.json'));e.save(D/'qwen_runtime_config.json',dict(scope='historical source snapshots only; no new GPU calls',sources=audits))
    paths=[Path(__file__),e.ROOT/'paper_router/code/e08_high_sources.py',e.ROOT/'paper_router/code/e08_high_candidate.py',e.ROOT/'paper_router/code/e08_learning.py']
    cfg['code_sha256']={str(p.relative_to(e.ROOT)):e.io.sha(p.read_bytes()) for p in paths};e.save(D/'protocol.json',cfg)
    e.save(D/'summary.json',dict(status='completed',benchmarks=benches,actions=9,elapsed_seconds=time.time()-start,new_target_calls=0,final_TEST_evaluated=False,comparison_to_v1='Same learner, source membership and original action outcomes; added Trace2Skill High and refit source-only. DEV previously inspected, exploratory not new untouched confirmation.'))
    report()


def report():
    rows=e.io.read(D/'performance.json');cc=e.io.read(D/'contrasts.json');summary=e.io.read(D/'summary.json');elig=e.io.read(D/'eligibility.json');av=e.io.read(D/'availability.json')
    def fmt(x):return 'NA' if x is None else f'{x:.2f}'
    labels={'router_k0':'RBF k=0','additive':'Additive','joint':'Joint','joint_df_matched':'Joint capacity matched','best_fixed':'TRAIN-best','uniform_random':'Random','observed_oracle':'Observed Oracle','always_hybrid_max_budget::Qwen':'SkillOpt H2 High',TRACE_POLICY:'Trace2Skill H2 High','train_modal_router_k0':'TRAIN-modal RBF'}
    text='# E08：加入 Trace2Skill＋H2＋High 的九候选实验\n\n两种 High 都进入共同候选集合，重训全部文本策略并重选 TRAIN-best。主要比较现在明确区分 SkillOpt High 和 Trace2Skill High，不再用含混的“H2 High”指代。原八候选版本保留。最终 TEST 未评估，无新 GPU/API 调用；这是历史 DEV 的探索性重训与评价。\n\n## 候选与协议\n\n原七个无 H3 Default restart 配置＋SkillOpt H2 High＋Trace2Skill H2 High，共九个动作。保持上一版六项合格 benchmark、相同来源家族划分和纯文本 learner，只有候选扩展并据此重拟合。NoSkill H1 Default 是额外简单固定控制，不属于原 restart 集合。主 RBF、Additive、Joint、容量匹配版均为 k=0，不读取诊断轨迹。\n\n## 主表（performance）\n\n| Benchmark / subgroup | SkillOpt High | Trace2Skill High | RBF k=0 | TRAIN-best | Additive | Joint | Joint matched | Random | Oracle |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for b in summary['benchmarks']:
        subgroups=['all','meta','non_meta'] if b=='LiveMath' else ['all']
        for sub in subgroups:
            by={r['policy']:r for r in rows if r['benchmark']==b and r['subgroup']==sub}
            policies=['always_hybrid_max_budget::Qwen',TRACE_POLICY,'router_k0','best_fixed','additive','joint','joint_df_matched','uniform_random','observed_oracle']
            text+=f'| {b} / {sub} | '+' | '.join(fmt(by[p]['performance']) for p in policies)+' |\n'
    text+='\n## 质量差、成本与选择分布\n\n以下主对比为 **Trace2Skill H2 High**；两种 High 的完整配对结果均保存在 contrasts.json。\n\n| Benchmark / subgroup | Policy | Δ performance vs Trace High [95% CI], pp | Measured tokens | Tokens with max-fill sensitivity | Cost coverage | Context errors / executions | Selected actions |\n|---|---|---|---:|---:|---:|---|---|\n'
    for r in rows:
        if r['policy'] not in labels:continue
        z=next(x for x in cc if x['benchmark']==r['benchmark'] and x['subgroup']==r['subgroup'] and x['policy']==r['policy'] and x['baseline']=='Trace2Skill H2 High' and x['metric']=='performance_pp')
        ctx='未审计/NA' if r['context_limit_executions'] is None else f"{r['context_limit_executions']}/{r['evaluated_executions']}"
        text+=f"| {r['benchmark']} / {r['subgroup']} | {labels[r['policy']]} | {z['mean']:+.2f} [{z['ci_low']:+.2f}, {z['ci_high']:+.2f}] | {fmt(r['mean_tokens'])} | {fmt(r['estimated_mean_tokens'])}{'*' if r['cost_is_estimated'] else ''} | {r['known_token_tasks']}/{r['tasks']} | {ctx} | "+'; '.join(a.replace('Qwen|','')+f':{v:g}' for a,v in r['actions'].items())+' |\n'
    text+='\n`*` 表示使用最大值补算；仅对同 benchmark/skill High 中一题受影响且原因是上下文超限的缺失重复，按 max(32768, 已记录用量小计, 同组完整重复最大总 token) 补值。先逐任务平均三次重复，再平均任务。它不是实际测量或完整运行上界，不影响质量/策略/训练。没有标星的 estimated 列等于可得观测值。其他缺失保持 NA。Oracle 成本只是所选动作执行成本，不包括获取全部候选得分。\n\n## 初步结论\n\n'
    for b in summary['benchmarks']:
        r=next(r for r in rows if r['benchmark']==b and r['subgroup']=='all' and r['policy']=='router_k0');z=next(x for x in cc if x['benchmark']==b and x['subgroup']=='all' and x['policy']=='router_k0' and x['baseline']=='Trace2Skill H2 High' and x['metric']=='performance_pp')
        text+=f"- **{b}**：主 RBF−Trace High {z['mean']:+.2f} pp，CI [{z['ci_low']:+.2f}, {z['ci_high']:+.2f}]，选择 {len(r['actions'])} 个动作。"+('当前仍为常数选择。' if len(r['actions'])==1 else '存在逐题选择变化；须与 TRAIN-best/modal 对照区分适配价值。')+'\n'
    text+='\n不按 DEV 逐 benchmark 挑最优 router 冒充预先固定方法。相同 skill 的 Default 对 High 比较更直接，但历史采集时间/实现差异仍限制预算因果解释。Oracle 的逐题最大值含有限样本乐观性，不能保证可学习。\n\n## 资格和原 14 项比较\n\n'
    for x in elig:text+=f"- {x['benchmark']}: {'eligible' if x['eligible'] else 'excluded'}; "+(', '.join(x['reasons']) or 'both High TRAIN/DEV skill and task bindings checked')+'\n'
    text+='\n| Benchmark | Strategy | Availability | Reason |\n|---|---|---|---|\n'
    for a in av:text+=f"| {a['benchmark']} | {a['policy']} | {a['status']} | {a['reason']} |\n"
    text+='\n## 配置、成本口径与复现\n\n命令：`'+CMD+'`。不覆盖已完成结果；再运行需新版本。来源 TRAIN 拟合，整个目标家族包含其 TRAIN 均排除；Hotpot 两视图同 family。来源内家族 CV 选择 RBF λ={0.1,1,10,100}，平局较大 λ；预处理仅在来源拟合；Additive/Joint λ=10；容量匹配使用来源设计。特征为 64 维文本哈希＋5 项统计/常数，无 probe；训练和 split seed=42。14 项原策略保留，加一项 Trace2Skill High 固定对照。\n\n每个动作先取三次历史执行平均质量，再评价冻结选择。配对 canonical-group bootstrap=2000，seed=42，95% percentile 区间；条件于本次拟合和历史执行，不含重训不确定性。所有 DEV 选择冻结后评分，最终 TEST 未评估。本版使用已被查看过的 DEV，不是新的独立确认集。\n\n### Qwen Runtime Configuration\n\n| 项目 | 值 |\n|---|---|\n| 模型 | Qwen/Qwen3.5-9B，历史 revision 未捕获则 unknown |\n| 新 sweep 两种 High | max_tokens=32768, max_turns=60, timeout=720, temperature=0, top_p=1, seed=42, thinking=false |\n| Default / 历史 LiveMath High | 保留原 runtime，不重写成当前默认；未捕获参数 unknown |\n| Backend / server | 历史 vLLM compatible；实际 sanitized endpoint/config 见 qwen_runtime_config.json；未捕获 serve flags unknown |\n| 新目标调用 / GPU | 0 / 0 |\n\n成本包括所选执行链已记录的首次调用与恢复，不另加独立 H0/H1。仍是历史 token 代理，不是完整美元/端到端成本。上下文超限不意味着 cost=max；原始成本和估计分列。输入、配置、审计及指标保存于 paper_router/resuslts/E08/high_candidate_v2；private/ 的逐题数据与拟合不上传。\n'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,1,figsize=(13,9));bs=summary['benchmarks']
    for p,mark in [('router_k0','o'),('additive','v'),('joint','P'),('best_fixed','D'),('always_hybrid_max_budget::Qwen','s'),(TRACE_POLICY,'^'),('observed_oracle','x')]:
        rr=[next(r for r in rows if r['benchmark']==b and r['subgroup']=='all' and r['policy']==p) for b in bs]
        for ax,key in zip(axs,('performance','estimated_mean_tokens')):
            ax.plot(bs,[r[key] if r[key] is not None else np.nan for r in rr],linestyle='none',marker=mark,markerfacecolor='none' if p in ('best_fixed','always_hybrid_max_budget::Qwen',TRACE_POLICY) else None,label=labels[p])
    axs[0].set_ylabel('Performance (%)');axs[0].legend(ncol=3,fontsize=8);axs[1].set_ylabel('Tokens incl. max-fill sensitivity (log)');axs[1].set_yscale('log')
    for ax in axs:ax.grid(alpha=.2);ax.tick_params(axis='x',rotation=20)
    fig.tight_layout();fig.savefig(R/'comparison.png');fig.savefig(R/'comparison.svg');plt.close(fig)
    svg=R/'comparison.svg';svg.write_text('\n'.join(s.rstrip() for s in svg.read_text().splitlines())+'\n');text+='\n![Quality and token comparison](comparison.svg)\n'
    (R/'analysis.md').write_text(text);note=e.ROOT/'paper_router/report/dated/20260910';(note/'paper_router_high_candidate_v2.md').write_text(text.replace('(comparison.svg)','(paper_router_high_candidate_v2.svg)'));(note/'paper_router_high_candidate_v2.svg').write_bytes(svg.read_bytes())
    print(json.dumps(summary),flush=True)

if __name__=='__main__':run()
