"""Frozen source-family TRAIN fitting with H2 High in the actual action space.

CPU-only, task text only. All final decisions freeze before DEV scoring.
"""
import json
import os
import time
from collections import Counter
from pathlib import Path
import numpy as np
import yaml
from paper_router.code import e08 as e, e08_learning as learn
from paper_router.code.e08_high_reference import collect
from paper_router.code.e03_features import INPUTS,vectorize
from paper_router.code.e03_learning import action_bases,fit_ridge,matched_regularization,choose_predictions
from paper_router.code.e04_baselines import plan_fixed,quality_or_resource
from paper_router.code.e03_statistics import paired_difference

D=e.DEST/'high_candidate_v1'
R=e.ROOT/'paper_router/report/E08/high_candidate_v1'
HIGH='Qwen|H2|skillopt|High'
CMD='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python -m paper_router.code.e08_high_candidate'


def join(data):
    return {k:sum([d[k] for d in data],[]) if k in ('texts','tasks','groups','families','benchmarks') else np.concatenate([d[k] for d in data]) for k in ('texts','tasks','groups','families','benchmarks','quality','tokens')}


def matrix(p,bank,high,split,actions):
    b=e.partition(p,bank,split);h=high[p['manifest']['benchmark']]
    assert h['complete'] and b['tasks']==h['tasks']
    lookup={(r['task_id'],r['repeat']):r for r in h['records']}
    y=[];cost=[]
    for i,t in enumerate(b['tasks']):
        yy=[];cc=[]
        for a in actions:
            if a==HIGH:
                rr=[lookup[t,r] for r in (1,2,3)];yy.append(np.mean([r['score'] for r in rr]))
                cc.append(np.mean([r['tokens'] for r in rr]) if all(r['tokens'] is not None for r in rr) else np.nan)
            else:
                j=b['actions'].index(a);yy.append(b['quality'][i,j]);cc.append(b['tokens'][i,j])
        y.append(yy);cost.append(cc)
    bench=p['manifest']['benchmark']
    return dict(texts=b['texts'],tasks=[bench+'::'+t for t in b['tasks']],groups=b['groups'],families=[e.family(bench)]*len(y),benchmarks=[bench]*len(y),quality=np.asarray(y),tokens=np.asarray(cost),base=b)


def fit_source(source,actions,factors,roster):
    x=vectorize(source['texts']);y=source['quality'];families=source['families'];w=np.ones(len(x))
    oof={str(l):np.full_like(y,np.nan) for l in learn.GRID};folds=[]
    for tr,va,fam in learn.family_folds(families):
        assert not set(np.asarray(source['groups'])[tr])&set(np.asarray(source['groups'])[va])
        fit=learn.fit_grid(x[tr],y[tr],w[tr]);pred=learn.predict_grid(fit,x[va])
        for lam in oof:oof[lam][va]=pred[lam]
        folds.append((tr,va,fam))
    tuning=[]
    for lam,preds in oof.items():
        assert np.isfinite(preds).all()
        choices=np.zeros(len(y),dtype=int)
        for tr,va,_ in folds:choices[va]=choose_predictions(preds[va],learn.preference(y[tr],actions))
        tuning.append(dict(lambda_=lam,quality=float(y[np.arange(len(y)),choices].mean())))
    best=max(tuning,key=lambda z:(z['quality'],float(z['lambda_'])))['lambda_']
    kernel=learn.fit_grid(x,y,w);pref=learn.preference(y,actions)
    specs=plan_fixed(dict(actions=actions,action_factors=factors,quality=y,tokens=source['tokens']),'qwen_main',roster)
    models={'router_k0':dict(kind='kernel',lambda_=best),'generic_task_only':dict(kind='kernel',lambda_=best)}
    add,joint=action_bases(actions,factors);spectrum=np.linalg.svd(x,compute_uv=False)**2
    matched=matched_regularization(spectrum,add.shape[1],joint.shape[1],10.)
    for name,basis,lam in [('additive',add,10.),('joint',joint,10.),('joint_df_matched',joint,matched)]:
        models[name]=dict(kind='factor',basis=basis,coefficient=fit_ridge(x,y,basis,lam),lambda_=lam)
    fullpred=learn.predict_grid(kernel,x)[best];tc=choose_predictions(fullpred,pref)
    counts=Counter(map(int,tc));modal=max(range(len(actions)),key=lambda j:(counts[j],-j))
    specs.append(dict(policy='train_modal_router_k0',model='',status='available',choice=modal,weights=None,reason='TRAIN-modal diagnostic; no DEV selection'))
    return dict(kernel=kernel,models=models,specs=specs,preference=pref,tuning=tuning,source_families=sorted(set(families)),train_mean_quality=y.mean(axis=0),source_tasks=source['tasks'],source_groups=source['groups'])


def decisions(fit,target,actions):
    x=vectorize(target['texts']);n=len(x);pred=learn.predict_grid(fit['kernel'],x);out={};availability=[]
    for spec in fit['specs']:
        name=spec['policy']+('::'+spec['model'] if spec.get('model') else '')
        item=dict(policy=name,status=spec['status'],reason=spec.get('reason',''))
        if spec['policy']=='simple_fixed' and spec['status']=='unavailable':
            a='Qwen|H1|no_skill|Default'
            if a in target['base']['actions']:
                item.update(status='available',reason='supplemental outside original restart action space');out[name]=dict(external_action=a)
        elif spec['status']=='available':
            out[name]=dict(weights=spec['weights']) if spec.get('weights') is not None else dict(choices=[spec['choice']]*n)
        availability.append(item)
    for name,model in fit['models'].items():
        pp=pred[model['lambda_']] if model['kind']=='kernel' else x@np.asarray(model['coefficient'])@np.asarray(model['basis']).T
        out[name]=dict(choices=choose_predictions(pp,fit['preference']))
        availability.append(dict(policy=name,status='available',reason='task-text only; no probes'))
    return out,availability


def run():
    if (D/'summary.json').exists():raise RuntimeError('Completed immutable result; use a new version')
    start=time.time();cfg=dict(command=CMD,seed=42,split_seed=42,bootstrap_seed=42,bootstrap_samples=2000,
        scope='Qwen original 7 no-H3 restart actions + SkillOpt H2 High; exactly 8 actions. NoSkill H1 Default is a supplemental fixed control outside original restart space.',
        fit='Pure task-text RBF kernel ridge (64 signed text hash dimensions plus standard text statistics), source inner family CV lambda .1/1/10/100; ties larger lambda; action ties source TRAIN quality then name. Not the former Shared01 probe-augmented TRAIN learner.',
        factors='Additive/Joint ridge=10; Joint capacity sensitivity matched using source design only; generic_task_only aliases new router_k0.',
        split='Leave one family out, including target TRAIN exclusion. Hotpot Context and FullWiki same family. Source TRAIN only for fitting and tuning; all decisions frozen before DEV evaluation. Final TEST not evaluated.',
        eligibility='Require complete TRAIN/DEV High, matching skill and normalized task-content hash for new sweep; frozen LiveMath S0/S1 input-skill binding accepted. Older sources without established skill/input linkage excluded; not selected by outcome.',
        objective='Performance first: delta vs H2 High. Cost reported but not optimized; no diagnostic calls.',
        cost='Observed historical per-action execution token proxy, no standalone H0/H1 added. Missing retained. Not full money/end-to-end cost. Means over 3 executions per action, then tasks.',
        oracle='Same eight actions, quality repeat-mean then per-task max; ties lexical, not cheapest; selected-action token cost excludes exhaustive evaluation.',
        defaults='No new target execution or training skill updates. Historical source runtimes retained. Source default configs snapshotted for context, no implicit runtime overrides.',
        gpu_count=0,new_target_calls=0)
    D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True)
    e.save(D/'protocol.json',cfg);print(json.dumps(cfg,ensure_ascii=False),flush=True)
    ps,bank,strata,inputaudit=e.load_inputs();ps=[p for p in ps if p['scope']=='qwen_main']
    high={};audits={}
    for split in ('train','validation'):
        high[split],audits[split]=collect(ps,split=split)
        e.save(D/f'private/high_{split}.json',high[split]);print('High audited '+split,flush=True)
    e.save(D/'high_source_audit.json',audits)
    e.save(D/'qwen_runtime_config.json',dict(scope='Historical H2 High snapshots; no new Qwen calls',source_cells=audits))
    eligibility=[];eligible=[]
    for p in ps:
        b=p['manifest']['benchmark'];reasons=[];checks=[]
        for split in high:
            if not high[split][b]['complete']:reasons.extend(high[split][b]['issues'])
            entry=next(a for a in audits[split] if a['benchmark']==b)
            for cell in entry['cells']:
                if 'resolved_runtime' in cell:
                    path=INPUTS[b][0];path=e.ROOT/path if path.startswith('outputs/') else e.ROOT/'data'/path
                    normalized=e.io.sha(json.dumps(json.loads(path.read_bytes()),sort_keys=True).encode())
                    ok=normalized==cell['resolved_runtime']['tasks_sha256'];checks.append(dict(split=split,repeat=cell['repeat'],task_content_hash_matches=ok))
                    if not ok:reasons.append('task_content_hash_mismatch')
                elif b=='LiveMath':
                    cov=e.io.read(e.io.RESULTS_DIR/'E02/refinement/budget_coverage.json')
                    if not all(cov['livemath_old_new_input_checks'].values()):reasons.append('LiveMath_frozen_linkage_failure')
                    checks.append(dict(split=split,repeat=cell['repeat'],frozen_livemath_linkage=True))
                else:reasons.append('historical_High_skill_and_task_content_linkage_not_established')
        if not reasons:eligible.append(p)
        eligibility.append(dict(benchmark=b,eligible=not reasons,reasons=sorted(set(reasons)),checks=checks,train_tasks=len(high['train'][b]['tasks']),DEV_tasks=len(high['validation'][b]['tasks'])))
    e.save(D/'eligibility.json',eligibility)
    print('Eligible: '+', '.join(p['manifest']['benchmark'] for p in eligible),flush=True)
    assert len({e.family(p['manifest']['benchmark']) for p in eligible})>=3
    default=[a for a in sorted(eligible[0]['manifest']['actions']) if '|H3|' not in a and a!='Qwen|H1|no_skill|Default']
    actions=sorted(default+[HIGH]);assert len(actions)==8
    factors={a:dict(zip(('model','harness','skill','budget'),a.split('|'))) for a in actions}
    e.save(D/'candidate_manifest.json',dict(actions=actions,factors=factors,excluded='H3 and supplemental NoSkill H1 Default',source_audit=inputaudit))
    e.save(D/'default_config_snapshots.json',e.io.read(e.DEST/'default_config_snapshots.json'))
    data={split:{p['manifest']['benchmark']:matrix(p,bank,high[split],split,actions) for p in eligible} for split in high}
    roster=e.io.read(e.CODE/'comparison_strategies_v2.json');pending=[];availability=[];bindings={}
    for fam in sorted({e.family(b) for b in data['train']}):
        source=join([v for b,v in data['train'].items() if e.family(b)!=fam])
        fit=fit_source(source,actions,factors,roster);assert fam not in fit['source_families']
        folder=D/'private'/e.io.key(fam);e.save(folder/'fit.json',fit)
        bindings[str((folder/'fit.json').relative_to(e.ROOT))]=e.io.sha((folder/'fit.json').read_bytes())
        for b,target in data['validation'].items():
            if e.family(b)!=fam:continue
            assert not set(source['groups'])&set(target['groups'])
            dd,av=decisions(fit,target,actions);availability.extend(dict(benchmark=b,**a) for a in av)
            frozen=dict(benchmark=b,family=fam,tasks=target['tasks'],groups=target['groups'],decisions=dd,source_families=fit['source_families'],source_train_tasks=len(source['tasks']),uses_DEV_outcomes=False)
            path=folder/(e.io.key(b)+'_decisions.json');e.save(path,frozen);bindings[str(path.relative_to(e.ROOT))]=e.io.sha(path.read_bytes());pending.append(frozen)
        print('FIT '+fam+' done; source tasks '+str(len(source['tasks'])),flush=True)
    e.save(D/'frozen_manifest.json',dict(bindings=bindings,all_decisions_frozen_before_scoring=True))
    e.save(D/'availability.json',availability)
    metrics=[];contrasts=[];vectors=[]
    hi=actions.index(HIGH)
    for f in pending:
        b=f['benchmark'];target=data['validation'][b];y=target['quality'];c=target['tokens'];n=len(y);vs={};costs={};counts={}
        for policy,decision in f['decisions'].items():
            if 'external_action' in decision:
                j=target['base']['actions'].index(decision['external_action']);vs[policy]=target['base']['quality'][:,j];costs[policy]=target['base']['tokens'][:,j];counts[policy]={decision['external_action']:n}
            elif 'weights' in decision:
                vs[policy]=quality_or_resource(y,weights=decision['weights']);costs[policy]=quality_or_resource(c,weights=decision['weights']);counts[policy]={a:n/len(actions) for a in actions}
            else:
                choices=np.asarray(decision['choices'],int);vs[policy]=quality_or_resource(y,choices=choices);costs[policy]=quality_or_resource(c,choices=choices);counts[policy]=dict(Counter(actions[i] for i in choices))
        choices=y.argmax(axis=1);vs['observed_oracle']=y.max(axis=1);costs['observed_oracle']=c[np.arange(n),choices];counts['observed_oracle']=dict(Counter(actions[i] for i in choices))
        subsets={'all':np.arange(n)}
        if b=='LiveMath':
            for label in ('meta','non_meta'):subsets[label]=np.asarray([i for i,t in enumerate(target['base']['tasks']) if strata[t]==label])
        for subgroup,ix in subsets.items():
            if not len(ix):continue
            groups=[target['groups'][i] for i in ix]
            for policy,q in vs.items():
                tok=costs[policy][ix];known=np.isfinite(tok)
                metrics.append(dict(benchmark=b,subgroup=subgroup,policy=policy,tasks=len(ix),performance=100*q[ix].mean(),mean_tokens=tok.mean() if known.all() else None,known_token_tasks=int(known.sum()),known_task_mean_tokens=tok[known].mean() if known.any() else None,actions=counts[policy],action_counts_scope='full benchmark',source_train_tasks=f['source_train_tasks']))
                contrasts.append(dict(benchmark=b,subgroup=subgroup,policy=policy,baseline='H2 High',metric='performance_pp',**paired_difference(100*(q[ix]-y[ix,hi]),groups)))
                if known.all() and np.isfinite(c[ix,hi]).all():contrasts.append(dict(benchmark=b,subgroup=subgroup,policy=policy,baseline='H2 High',metric='tokens',**paired_difference(tok-c[ix,hi],groups)))
            q=vs['router_k0'][ix];oracle=vs['observed_oracle'][ix]
            assert np.all(oracle>=q-1e-12) and np.all(oracle>=y[ix,hi]-1e-12)
        vectors.append(dict(benchmark=b,tasks=target['tasks'],groups=target['groups'],quality=vs,tokens=costs,candidate_quality=y,candidate_tokens=c))
    e.save(D/'performance.json',metrics);e.save(D/'contrasts.json',contrasts);e.save(D/'private/vectors.json',vectors)
    cfg['input_audit']=inputaudit;cfg['code_sha256']={str(p.relative_to(e.ROOT)):e.io.sha(p.read_bytes()) for p in [Path(__file__),e.ROOT/'paper_router/code/e08_high_reference.py']};e.save(D/'protocol.json',cfg)
    e.save(D/'summary.json',dict(status='completed',benchmarks=[p['manifest']['benchmark'] for p in eligible],excluded=[x for x in eligibility if not x['eligible']],elapsed_seconds=time.time()-start,new_target_calls=0,final_TEST_evaluated=False))
    report()


def report():
    rows=e.io.read(D/'performance.json');cc=e.io.read(D/'contrasts.json');summary=e.io.read(D/'summary.json');eligibility=e.io.read(D/'eligibility.json');av=e.io.read(D/'availability.json')
    main=('router_k0','always_hybrid_max_budget::Qwen','observed_oracle','best_fixed','uniform_random','train_modal_router_k0')
    def fmt(v):return 'NA' if v is None else f'{v:.2f}'
    s='# E08：High 纳入共同候选集合后的任务文本路由\n\n本轮为历史 DEV 跨家族开发验证，非新的真实执行／最终 TEST。主 router 是纯文本 RBF kernel ridge，不使用诊断轨迹（包括训练端）；与旧 Shared01 k=0 的训练方式不同，不能把结果变化全部归因于新增 High。\n\n'
    s+='## 资格与候选集合\n\n8 个共同动作：原 7 个无 H3 restart 配置＋SkillOpt H2 High。所有基线重新训练／选择，High、Random、Oracle 使用同一共同集合。NoSkill H1 Default 作为集合外简单固定补充行。\n\n| Benchmark | Eligible | TRAIN | DEV | Reason |\n|---|---|---:|---:|---|\n'
    for a in eligibility:s+=f"| {a['benchmark']} | {a['eligible']} | {a['train_tasks']} | {a['DEV_tasks']} | {', '.join(a['reasons']) or 'TRAIN/DEV High + skill/input linkage checked'} |\n"
    s+='\n## 主表\n\n| Benchmark / subgroup | Policy | Performance % | Δ vs High [95% CI], pp | Mean observed tokens | Known-cost tasks | High action share |\n|---|---|---:|---|---:|---:|---:|\n'
    for r in rows:
        if r['policy'] not in main:continue
        z=next(c for c in cc if c['benchmark']==r['benchmark'] and c['subgroup']==r['subgroup'] and c['policy']==r['policy'] and c['metric']=='performance_pp')
        share=r['actions'].get(HIGH,0)/sum(r['actions'].values())
        s+=f"| {r['benchmark']} / {r['subgroup']} | {r['policy']} | {fmt(r['performance'])} | {fmt(z['mean'])} [{fmt(z['ci_low'])}, {fmt(z['ci_high'])}] | {fmt(r['mean_tokens'])} | {r['known_token_tasks']}/{r['tasks']} | {share:.1%} |\n"
    s+='\nHigh action share 按完整 benchmark 统计，LiveMath 子组行不单独重算。完整策略结果见 performance.json；成本 CI 仅在同题两策略成本均完整时计算，缺失不补零。\n\n## 结果解读\n\n'
    for b in summary['benchmarks']:
        z=next(c for c in cc if c['benchmark']==b and c['subgroup']=='all' and c['policy']=='router_k0' and c['metric']=='performance_pp');o=next(c for c in cc if c['benchmark']==b and c['subgroup']=='all' and c['policy']=='observed_oracle' and c['metric']=='performance_pp')
        r=next(r for r in rows if r['benchmark']==b and r['subgroup']=='all' and r['policy']=='router_k0')
        s+=f"- **{b}**：Router−High {z['mean']:+.2f} pp，CI [{z['ci_low']:+.2f}, {z['ci_high']:+.2f}]；Oracle−High {o['mean']:+.2f} pp。Router 使用 {len(r['actions'])} 个动作。"+('当前全部任务同一动作，不能解释为逐题适配收益。' if len(r['actions'])==1 else '存在动作变化，但须结合 TRAIN-modal 对照判断适配价值。')+'\n'
    s+='\n正向点估计是开发信号，CI 跨零不支持稳定超越。Oracle 只描述当前执行结果的乐观选择空间。保留常数 router：如果它更好，应承认实际价值，而不是强求逐题切换。下一步优先选择有质量信号的条件做真实执行和完整成本核对；只有文本不足且互补空间明确时再讨论最小诊断。\n'
    s+='\n## 全部 14 项策略的 availability\n\n| Benchmark | Policy | Status | Reason |\n|---|---|---|---|\n'
    for a in av:s+=f"| {a['benchmark']} | {a['policy']} | {a['status']} | {a['reason']} |\n"
    s+='\n## 实验配置与限制\n\n命令：`'+CMD+'`。训练／split seed=42；原 E01 TRAIN/DEV 划分保留，每个目标家族完全排除于来源 TRAIN，Hotpot 两视图同 fold。来源内 leave-one-family-out 选择 λ，预处理也在内层 TRAIN 拟合。64 维哈希文本及标准统计特征；无 LLM router、无 probe；RBF λ={0.1,1,10,100}，质量平局优先较大 λ。Additive/Joint λ=10，容量匹配仅使用来源设计。来源任务等权，benchmark 宏平均另行解释。所有选择冻结后再评分。\n\n配对 canonical-group bootstrap 2000 次，seed=42，95% percentile CI；条件于当前拟合与历史三次执行，不包含重新训练不确定性。三次执行先逐动作求均值；Oracle 同质量平局按动作字典序，不按 heldout cost 选。最终 TEST 未评估。\n\n新增 High 仍与 Default 有采集批次和历史实现差异，资格审计只证实所列身份/内容/skill 绑定，不能证明严格预算因果效应。目标 benchmark 的 skill 是历史已优化 artifact，当前验证 router 跨家族迁移，不是完整 skill 系统零样本泛化。\n\n成本是已观察响应 token，不是完整美元、GPU 或端到端运行成本；k=0 不加独立 H0/H1 实验。上下文超限保留原失败分数和缺失 usage，不能填 max budget。未重新执行目标模型。\n\n### Qwen Runtime Configuration\n\n| 项目 | 当前实际口径 |\n|---|---|\n| 模型 | Qwen/Qwen3.5-9B，历史 revision 未捕获则 unknown |\n| Default | 保留冻结 E03 config，不将历史运行改写为当前默认 |\n| 新 sweep High | max_tokens=32768, max_turns=60, timeout=720；temperature=0, top_p=1, seed=42, enable_thinking=false |\n| LiveMath 历史 High | 原 S9 frozen budget/config；未捕获采样/serve 字段保持 unknown |\n| Backend / server | 历史 Qwen compatible vLLM；sanitized endpoint 与实际 config 见 qwen_runtime_config.json；未捕获 serve flags 不推断 |\n| 本轮新目标调用 / GPU | 0 / 0 |\n\n保存文件：protocol.json、candidate_manifest.json、eligibility.json、default_config_snapshots.json、high_source_audit.json、qwen_runtime_config.json、frozen_manifest.json、performance.json、contrasts.json、availability.json、summary.json。private/ 含拟合、逐题选择、调用源哈希与向量，不上传原始输出或任务内容。\n'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    bs=summary['benchmarks'];fig,axes=plt.subplots(2,1,figsize=(12,8))
    for policy,marker in [('router_k0','o'),('always_hybrid_max_budget::Qwen','s'),('best_fixed','D'),('uniform_random','^'),('observed_oracle','x')]:
        rr=[next(r for r in rows if r['benchmark']==b and r['subgroup']=='all' and r['policy']==policy) for b in bs]
        for ax,key in zip(axes,('performance','mean_tokens')):
            ax.plot(bs,[r[key] if r[key] is not None else np.nan for r in rr],linestyle='none',marker=marker,markerfacecolor='none' if policy not in ('router_k0','observed_oracle') else None,label=policy)
    axes[0].set_ylabel('Performance (%)');axes[0].legend(fontsize=8,ncol=2);axes[1].set_ylabel('Observed tokens (log)');axes[1].set_yscale('log')
    for ax in axes:ax.grid(alpha=.2);ax.tick_params(axis='x',rotation=20)
    fig.tight_layout();fig.savefig(R/'comparison.svg');fig.savefig(R/'comparison.png');plt.close(fig)
    svg=R/'comparison.svg';svg.write_text('\n'.join(x.rstrip() for x in svg.read_text().splitlines())+'\n')
    s+='\n![Quality and resource comparison](comparison.svg)\n';(R/'analysis.md').write_text(s)
    note=e.ROOT/'paper_router/report/dated/20260910';(note/'paper_router_high_candidate_v1.md').write_text(s.replace('(comparison.svg)','(paper_router_high_candidate_v1.svg)'));(note/'paper_router_high_candidate_v1.svg').write_bytes(svg.read_bytes())
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':run()
