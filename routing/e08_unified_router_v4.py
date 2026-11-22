"""Source-only static selection and cross-fitted adaptive quality mixture.

Historical DEV replay, never a final TEST evaluation. No target model calls.
"""
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from paper_router.code import e08 as e, e08_learning as learn, e08_two_high as inputs
from paper_router.code.e08_high_candidate import join
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_learning import action_bases, fit_ridge, matched_regularization, choose_predictions
from paper_router.code.e03_statistics import paired_difference

D=e.DEST/'unified_router_v4'
R=e.ROOT/'paper_router/report/E08/unified_router_v4'
EXPERTS=['Additive','Joint','Joint-Regularized','RBF']
ROUTERS=['Static','Adaptive']
QUALITY_BASELINES=['RBF k=0','Additive','Joint','Joint Capacity-Matched']
HIGHS=['SkillOpt H2 High','Trace2Skill H2 High']
POLICIES=ROUTERS+QUALITY_BASELINES+HIGHS+['Observed Oracle']
REGS=[.01,.1,1.]
CMD='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python -m paper_router.code.e08_unified_router_v4'


def gate_loss(flat,z,p,y,lam):
    w=flat.reshape(z.shape[1],4)
    weights=softmax(z@w,axis=1)
    pred=np.einsum('nk,nka->na',weights,p)
    err=pred-y
    loss=np.mean(err**2)+lam*np.mean(w**2)
    dp=2*np.einsum('na,nka->nk',err,p)/err.size
    dl=weights*(dp-(dp*weights).sum(axis=1,keepdims=True))
    grad=z.T@dl+2*lam*w/w.size
    return loss,grad.ravel()


def gate_features(x,mean,scale):
    return np.column_stack([np.ones(len(x)),(x[:,1:]-mean)/scale])


def fit_gate(x,p,y,lam):
    mean=x[:,1:].mean(axis=0);scale=x[:,1:].std(axis=0)
    scale=np.where(scale>1e-8,scale,1.)
    z=gate_features(x,mean,scale)
    opt=minimize(gate_loss,np.zeros(z.shape[1]*4),args=(z,p,y,lam),jac=True,
                 method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12,'gtol':1e-8})
    if not opt.success:raise RuntimeError(opt.message)
    return dict(mean=mean,scale=scale,weight=opt.x.reshape(z.shape[1],4),lambda_=lam,
                optimizer=dict(success=bool(opt.success),iterations=opt.nit,loss=opt.fun))


def gate_predict(g,x,p):
    weights=softmax(gate_features(x,np.asarray(g['mean']),np.asarray(g['scale']))@np.asarray(g['weight']),axis=1)
    assert np.isfinite(weights).all() and np.allclose(weights.sum(axis=1),1)
    return np.einsum('nk,nka->na',weights,p),weights


class Trainer:
    """Every cached fit has an explicit source-family membership key."""
    def __init__(self,data,actions,factors):
        self.data=data;self.actions=actions;self.factors=factors;self.cache={};self.raw_cache={};self.oof_cache={};self.audit=[]

    def source(self,families):
        return join([d for b,d in self.data.items() if e.family(b) in families])

    def raw_kernel(self,families):
        key=tuple(sorted(families))
        if not key:raise ValueError('Empty RBF training subset')
        if key not in self.raw_cache:
            source=self.source(key);x=vectorize(source['texts'])
            self.raw_cache[key]=learn.fit_grid(x,source['quality'],np.ones(len(x)))
        return self.raw_cache[key]

    def experts(self,families):
        key=tuple(sorted(families))
        if len(key)<2:raise ValueError('Tuned expert requires at least two source families')
        if key not in self.cache:
            source=self.source(key);x=vectorize(source['texts']);y=source['quality']
            add,joint=action_bases(self.actions,self.factors)
            matched=matched_regularization(np.linalg.svd(x,compute_uv=False)**2,add.shape[1],joint.shape[1],10.)
            factors=[dict(basis=b,coefficient=fit_ridge(x,y,b,lam),lambda_=lam)
                     for b,lam in [(add,10.),(joint,10.),(joint,matched)]]
            oof={str(lam):np.full_like(y,np.nan) for lam in learn.GRID};folds=[]
            for tr,va,held in learn.family_folds(source['families']):
                training=sorted(set(key)-{held})
                assert not set(np.asarray(source['groups'])[tr]) & set(np.asarray(source['groups'])[va])
                prediction=learn.predict_grid(self.raw_kernel(training),x[va])
                for lam in oof:oof[lam][va]=prediction[lam]
                folds.append((tr,va,held))
                self.audit.append(dict(kind='rbf_tuning',allowed=list(key),training=training,held=held,
                    training_rows=len(tr),validation_rows=len(va)))
            tuning=[]
            for lam,prediction in oof.items():
                assert np.isfinite(prediction).all()
                choices=np.zeros(len(y),int)
                for tr,va,held in folds:
                    choices[va]=choose_predictions(prediction[va],learn.preference(y[tr],self.actions))
                tuning.append(dict(lambda_=lam,quality=float(y[np.arange(len(y)),choices].mean())))
            # Exactly the high_candidate_v2 recipe: task-weighted achieved quality,
            # deterministic exact-quality ties favor larger lambda.
            best=max(tuning,key=lambda row:(row['quality'],float(row['lambda_'])))['lambda_']
            full=self.raw_kernel(key)
            kernel=dict(full,models={best:full['models'][best]})
            self.cache[key]=dict(factors=factors,kernel=kernel,rbf_lambda=best,rbf_tuning=tuning,
                preference=learn.preference(y,self.actions),source_families=list(key),
                source_tasks=source['tasks'],source_groups=source['groups'])
        return self.cache[key]

    @staticmethod
    def predict(fit,x):
        preds=[x@np.asarray(m['coefficient'])@np.asarray(m['basis']).T for m in fit['factors']]
        preds.append(learn.predict_grid(fit['kernel'],x)[fit['rbf_lambda']])
        return np.stack(preds,axis=1)

    def oof(self,families):
        key=tuple(sorted(families))
        if key in self.oof_cache:return self.oof_cache[key]
        s=self.source(families);x=vectorize(s['texts']);y=s['quality'];pred=np.full((len(y),4,y.shape[1]),np.nan)
        choices=np.empty((len(y),4),int);ff=np.asarray(s['families'])
        for held in sorted(families):
            training=sorted(set(families)-{held});fit=self.experts(training);ix=np.flatnonzero(ff==held)
            assert not set(fit['source_groups'])&{s['groups'][i] for i in ix}
            pred[ix]=self.predict(fit,x[ix])
            for k in range(4):choices[ix,k]=choose_predictions(pred[ix,k],fit['preference'])
            self.audit.append(dict(kind='expert_oof',training=training,held=held,rows=len(ix)))
        assert np.isfinite(pred).all()
        self.oof_cache[key]=(s,x,pred,choices)
        return self.oof_cache[key]

    def fit(self,families):
        s,x,p,choices=self.oof(families);y=s['quality']
        scores=[float(y[np.arange(len(y)),choices[:,k]].mean()) for k in range(4)]
        selected=max(range(4),key=lambda k:(scores[k],-k))
        tuning=[]
        for lam in REGS:
            total=[]
            for held in sorted(families):
                training=sorted(set(families)-{held})
                inner,ix,ip,_=self.oof(training)
                gate=fit_gate(ix,ip,inner['quality'],lam)
                fit=self.experts(training);target=self.source([held]);tx=vectorize(target['texts'])
                assert held not in fit['source_families'] and not set(inner['groups'])&set(target['groups'])
                pp,_=gate_predict(gate,tx,self.predict(fit,tx))
                cc=choose_predictions(pp,fit['preference']);total.extend(target['quality'][np.arange(len(cc)),cc])
                self.audit.append(dict(kind='gate_validation',training=training,held=held,lambda_=lam,
                    expert_oof_training_subsets=[sorted(set(training)-{f}) for f in training]))
            tuning.append(dict(lambda_=lam,quality=float(np.mean(total))))
        best=max(tuning,key=lambda t:(t['quality'],t['lambda_']))['lambda_']
        return dict(experts=self.experts(families),static_index=selected,static_structure=EXPERTS[selected],
            static_tuning=dict(zip(EXPERTS,scores)),gate=fit_gate(x,p,y,best),gate_tuning=tuning,
            source_families=sorted(families),source_tasks=s['tasks'],source_groups=s['groups'])


def infer(fit,texts):
    x=vectorize(texts);p=Trainer.predict(fit['experts'],x)
    adaptive,weights=gate_predict(fit['gate'],x,p)
    preference=fit['experts']['preference']
    return {'Static':choose_predictions(p[:,fit['static_index']],preference),
            'Adaptive':choose_predictions(adaptive,preference),
            'RBF k=0':choose_predictions(p[:,EXPERTS.index('RBF')],preference),
            'Additive':choose_predictions(p[:,EXPERTS.index('Additive')],preference),
            'Joint':choose_predictions(p[:,EXPERTS.index('Joint')],preference),
            'Joint Capacity-Matched':choose_predictions(
                p[:,EXPERTS.index('Joint-Regularized')],preference)},weights


def checks():
    rng=np.random.default_rng(42);z=rng.normal(size=(5,3));p=rng.normal(size=(5,4,2));y=rng.normal(size=(5,2));w=rng.normal(size=12)
    _,g=gate_loss(w,z,p,y,.1);numeric=[]
    for i in range(len(w)):
        d=np.zeros_like(w);d[i]=1e-5
        numeric.append((gate_loss(w+d,z,p,y,.1)[0]-gate_loss(w-d,z,p,y,.1)[0])/2e-5)
    assert np.max(np.abs(g-numeric))<1e-8
    return float(np.max(np.abs(g-numeric)))


def run():
    if (D/'summary.json').exists():raise RuntimeError('Immutable completed version')
    start=time.time();D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True)
    cfg=dict(command=CMD,seed=42,expert_order=EXPERTS,expert_ridge=10.,rbf_lambda_grid=list(learn.GRID),gate_regularization_grid=REGS,
        gate='Linear softmax on source-standardized 69 text features; MSE + lambda mean(weight squared); L-BFGS-B maxiter1000 ftol1e-12 gtol1e-8, zero initialization',
        static='Source leave-family-out achieved action quality; ties expert order',
        adaptive='Source-family OOF expert predictions train gate; nested leave-family-out selects regularization by action quality, ties larger lambda',
        split='Exclude target family TRAIN entirely; Hotpot views one family; source task-weighted tuning; frozen DEV replay; final TEST locked',
        intentional_changes='Only reporting-roster change from unified_router_v3: expose the already-fitted Additive, Joint and Joint-Regularized experts as main-table baselines. Fits, actions, sources, tuning and Static/Adaptive/RBF decisions are unchanged.',
        candidates='Same nine audited actions as high_candidate_v2, six benchmarks, no H3',
        objective='Performance first: exceed BOTH fixed High benchmark means. Cost reported, not optimized.',
        cost='Historical full selected-chain recorded tokens; no independent H0/H1 or probes; not dollars or verified end-to-end cost. Separate one-context-task maximum-fill sensitivity unchanged.',
        bootstrap=dict(samples=2000,seed=42,unit='canonical group',interval='95% percentile, conditional on fitted policies'),new_target_calls=0,gpu_count=0)
    e.save(D/'config.json',cfg);print(json.dumps(cfg),flush=True)
    gradient_error=checks()
    ps,bank,strata,_=e.load_inputs();manifest=e.io.read(inputs.D/'candidate_manifest.json');actions=manifest['actions'];factors=manifest['factors']
    eligible=e.io.read(inputs.D/'summary.json')['benchmarks'];high=e.io.read(inputs.D/'private/high.json')
    ps=[p for p in ps if p['scope']=='qwen_main' and p['manifest']['benchmark'] in eligible]
    data={split:{p['manifest']['benchmark']:inputs.matrix(p,bank,high,split,actions) for p in ps} for split in ('train','validation')}
    # Verify exact equality to already-audited DEV data before any new fit.
    previous=e.io.read(inputs.D/'private/vectors.json')
    for v in previous:
        t=data['validation'][v['benchmark']]
        assert t['tasks']==v['tasks'] and np.allclose(t['quality'],v['candidate_quality'])
        assert np.allclose(t['tokens'],np.asarray(v['candidate_tokens'],float),equal_nan=True)
    trainer=Trainer(data['train'],actions,factors);families={e.family(b) for b in eligible};pending=[];bindings={};diagnostics=[]
    for held in sorted(families):
        fit=trainer.fit(families-{held});folder=D/'private'/e.io.key(held);e.save(folder/'fit.json',fit)
        for b,t in data['validation'].items():
            if e.family(b)!=held:continue
            assert not set(fit['source_groups'])&set(t['groups'])
            before=time.perf_counter();dd,weights=infer(fit,t['texts']);elapsed=time.perf_counter()-before
            # Saved-fit replay: inference has no quality/cost arguments.
            replay,rw=infer(e.io.read(folder/'fit.json'),t['texts'])
            assert all(np.array_equal(dd[k],replay[k]) for k in dd) and np.allclose(weights,rw)
            for policy,a in inputs.BASELINES.items():dd[policy]=np.full(len(t['texts']),actions.index(a),int)
            f=dict(benchmark=b,tasks=t['tasks'],decisions=dd,weights=weights,source_families=fit['source_families'])
            path=folder/(e.io.key(b)+'_decisions.json');e.save(path,f);pending.append(f)
            diagnostics.append(dict(benchmark=b,static_structure=fit['static_structure'],rbf_lambda=fit['experts']['rbf_lambda'],rbf_source_scores=fit['experts']['rbf_tuning'],static_source_scores=fit['static_tuning'],gate_lambda=fit['gate']['lambda_'],gate_source_scores=fit['gate_tuning'],
                mean_gate_weights=weights.mean(axis=0),std_gate_weights=weights.std(axis=0),mean_gate_entropy=float(-(weights*np.log(np.maximum(weights,1e-300))).sum(axis=1).mean()),
                combined_prediction_seconds=elapsed,source_tasks=len(fit['source_tasks'])))
        print('Frozen '+held,flush=True)
    e.save(D/'private/expert_selection_audit.json',[dict(source_families=list(k),rbf_lambda=v['rbf_lambda'],rbf_tuning=v['rbf_tuning']) for k,v in trainer.cache.items()])
    for p in (D/'private').rglob('*.json'):bindings[str(p.relative_to(e.ROOT))]=e.io.sha(p.read_bytes())
    e.save(D/'frozen_manifest.json',dict(bindings=bindings,all_decisions_frozen_before_scoring=True))
    e.save(D/'private/nested_audit.json',trainer.audit)
    rows=[];contrasts=[];vectors=[];fills=[]
    for f in pending:
        b=f['benchmark'];t=data['validation'][b];y=t['quality'];cost=t['tokens'];n=len(y)
        est,ff=inputs.estimate_costs(t,high,b,actions);fills+=ff;dd=f['decisions'];dd['Observed Oracle']=y.argmax(axis=1)
        subsets={'all':np.arange(n)}
        if b=='LiveMath':
            for label in ('meta','non_meta'):subsets[label]=np.array([i for i,tid in enumerate(t['base']['tasks']) if strata[tid]==label])
        for subgroup,ix in subsets.items():
            for policy in POLICIES:
                selected=np.asarray(dd[policy])[ix];q=y[ix,selected];c=cost[ix,selected];ec=est[ix,selected]
                row=dict(benchmark=b,subgroup=subgroup,policy=policy,tasks=len(ix),performance=100*q.mean(),
                    mean_tokens=c.mean() if np.isfinite(c).all() else None,estimated_mean_tokens=ec.mean() if np.isfinite(ec).all() else None,
                    cost_is_estimated=bool(np.any(~np.isfinite(c)&np.isfinite(ec))),known_token_tasks=int(np.isfinite(c).sum()),
                    actions=dict(Counter(actions[j] for j in selected)))
                rows.append(row)
                for label,a in inputs.BASELINES.items():
                    j=actions.index(a)
                    contrasts.append(dict(benchmark=b,subgroup=subgroup,policy=policy,baseline=label,metric='performance_pp',
                        **paired_difference(100*(q-y[ix,j]),[t['groups'][i] for i in ix])))
                    for metric,cc,base in [('tokens',c,cost[ix,j]),('estimated_tokens',ec,est[ix,j])]:
                        if np.isfinite(cc).all() and np.isfinite(base).all():contrasts.append(dict(benchmark=b,subgroup=subgroup,policy=policy,baseline=label,metric=metric,**paired_difference(cc-base,[t['groups'][i] for i in ix])))
        vectors.append(dict(benchmark=b,tasks=t['tasks'],groups=t['groups'],decisions=dd,quality=y,tokens=cost,estimated_tokens=est))
    for a in trainer.audit:
        assert a['held'] not in a['training']
        for subset in a.get('expert_oof_training_subsets',[]):assert a['held'] not in subset and set(subset)<set(a['training'])
    for name,value in [('performance',rows),('contrasts',contrasts),('diagnostics',diagnostics),('max_fill',fills),('candidate_manifest',manifest)]:e.save(D/(name+'.json'),value)
    e.save(D/'private/vectors.json',vectors)
    for name in ['eligibility','default_config_snapshots','qwen_runtime_config']:e.save(D/(name+'.json'),e.io.read(inputs.D/(name+'.json')))
    e.save(D/'validation.json',dict(gradient_max_error=gradient_error,saved_fit_replay=True,DEV_arrays_match_previous=True,nested_exclusion_checks=len(trainer.audit),decisions_frozen_before_scoring=True,final_TEST_evaluated=False))
    e.save(D/'summary.json',dict(benchmarks=eligible,elapsed_seconds=time.time()-start,final_TEST_evaluated=False,new_target_calls=0,
        code_sha256=e.io.sha(Path(__file__).read_bytes()),historical_source_manifest_sha256=e.io.sha((inputs.D/'protocol.json').read_bytes())))
    report()


def report():
    rows=e.io.read(D/'performance.json');diag=e.io.read(D/'diagnostics.json');summary=e.io.read(D/'summary.json');cc=e.io.read(D/'contrasts.json')
    def fmt(v):return 'NA' if v is None else f'{v:.2f}'
    def get(b,p,sub='all'):return next(r for r in rows if r['benchmark']==b and r['policy']==p and r['subgroup']==sub)
    text='# Unified Router v4：完整 quality-model 主表\n\n主表同时呈现 Static、Adaptive、四个单一 quality model、两种 High 和同九动作 Observed Oracle。Additive、Joint、Joint Capacity-Matched 与 RBF k=0 都直接使用来源训练中已拟合的专家，不进行 DEV 后选择。v3 的拟合和动作保持不变。\n\n## 主表：performance (%)\n\n| Benchmark / subgroup | '+' | '.join(POLICIES)+' |\n|---|'+'---:|'*len(POLICIES)+'\n'
    for b in summary['benchmarks']:
        for sub in (['all','meta','non_meta'] if b=='LiveMath' else ['all']):text+=f'| {b} / {sub} | '+' | '.join(fmt(get(b,p,sub)['performance']) for p in POLICIES)+' |\n'
    text+='\n## 目标判定\n\n目标是逐 benchmark 超过两种 High 中较高的**固定策略平均质量**，不是超过逐题挑两种 High 的 Oracle。不在 DEV 上二选一 Static/Adaptive 再冒充预先固定策略。\n\n'
    for p in ROUTERS:
        delta=[get(b,p)['performance']-max(get(b,h)['performance'] for h in HIGHS) for b in summary['benchmarks']]
        text+=f'- {p}: {sum(d>1e-9 for d in delta)} 胜 / {sum(abs(d)<=1e-9 for d in delta)} 平 / {sum(d<-1e-9 for d in delta)} 负（点估计）。\n'
    text+='\n| Benchmark | Router | Δ vs SkillOpt High [95% CI], pp | Δ vs Trace High [95% CI], pp | 不同动作数 |\n|---|---|---|---|---:|\n'
    for b in summary['benchmarks']:
        for p in ROUTERS+QUALITY_BASELINES:
            values=[]
            for h in HIGHS:
                z=next(r for r in cc if r['benchmark']==b and r['subgroup']=='all' and r['policy']==p and r['baseline']==h and r['metric']=='performance_pp')
                values.append(f"{z['mean']:+.2f} [{z['ci_low']:+.2f}, {z['ci_high']:+.2f}]")
            text+=f'| {b} | {p} | '+' | '.join(values)+f" | {len(get(b,p)['actions'])} |\n"
    text+='\n## 完整所选执行链的 token 代理\n\n表内为逐任务三次运行平均后再平均任务；星号为上下文超限最大值补算敏感性估计。NA 不按零计。Oracle 仅展示所选动作的 token，不含运行全部候选获得答案的代价，不能部署。\n\n| Benchmark | '+' | '.join(POLICIES)+' |\n|---|'+'---:|'*len(POLICIES)+'\n'
    for b in summary['benchmarks']:
        text+=f'| {b} | '+' | '.join(fmt(get(b,p)['estimated_mean_tokens'])+('*' if get(b,p)['cost_is_estimated'] else '') for p in POLICIES)+' |\n'
    text+='\n原始 measured、补算 estimated、覆盖任务数及对两种 High 的成本差 CI 分别保存在 performance.json / contrasts.json。仅一个受上下文超限影响的任务时，缺失 repeat 按 max(32768、已记录小计、同组完整 repeat 最大 token) 补算，不改质量；Trace2Skill High BigCode 有两题缺失，仍 NA。超限不代表达到完整运行成本上限。全部 quality model 都是 k=0，不加独立 H0/H1 成本，无新诊断/目标调用。历史 token 包含已记录的所选链初次调用与恢复，仍不是完整美元或已核实端到端成本。\n\n## 内部结构与逐题适配诊断\n\nStatic 在 source TRAIN 内按家族折外路由质量选结构，再全 source TRAIN 重拟合并冻结。Adaptive 对四个专家预测作任务条件 softmax 加权。四个单一 quality-model 行直接使用对应专家进行逐题动作选择，不参与 DEV 后选择。门控使用专家的 source-family OOF 预测训练，嵌套 source-family CV 选门控正则。\n\n| Benchmark | Static 内部结构 | RBF λ | Adaptive 平均权重 (Add/Joint/Reg/RBF) | 权重标准差 |\n|---|---|---:|---|---|\n'
    for r in diag:text+=f"| {r['benchmark']} | {r['static_structure']} | {r['rbf_lambda']} | "+', '.join(f'{x:.3f}' for x in r['mean_gate_weights'])+' | '+', '.join(f'{x:.3f}' for x in r['std_gate_weights'])+' |\n'
    text+='\n## 配置与复现\n\n```text\n'+CMD+'\n```\n\n```json\n'+json.dumps(e.io.read(D/'config.json'),ensure_ascii=False,indent=2)+'\n```\n\n相比 high_candidate_v2：同六项、九动作、原始质量/token、三次重复；RBF 恢复旧版来源家族 CV，在 .1/1/10/100 中按折外动作质量选参数，平局选择较大 λ；每次专家拟合都只在当前允许的来源子集中重新调参，不复用外层所选 λ。相对 unified_router_v1 仅改这一项。Additive/Joint ridge10；Joint-Regularized 通过 source 设计有效自由度匹配 Additive，正则施加于全部系数，不是只正则交互；不是 High/Medium 执行预算。69维任务文本特征，无 benchmark ID、正确性、未来轨迹。软门控最小化质量 MSE，内部选择最大化动作质量；二者并不等价。当前不做成本优化或 Pareto 动作选择。\n\nHotpot 两视图同家族；整个目标家族的 TRAIN 排除。来源 TRAIN 任务等权，目标 DEV 评分前冻结所有动作。DEV 已被多轮查看，属于探索性验证；最终 TEST 未读取。配对 canonical-group bootstrap 2000次，seed42，95% percentile，条件于当前拟合与历史运行，未计重训不确定性或多重比较校正。Oracle 是带有限样本乐观性的观测参照，不是可学收益保证。\n\n### Qwen Runtime Configuration\n\n| 项目 | 有效值 / 限制 |\n|---|---|\n| 模型 | 历史 Qwen/Qwen3.5-9B，revision 未捕获则 unknown |\n| 新 sweep High 历史配置 | temperature=0, thinking=false, max_tokens=32768, max_turns=60, timeout=720, seed=42, top_p=1 |\n| Default / 历史 LiveMath High | 保留历史实际配置；详见复制的 default_config_snapshots.json 和 qwen_runtime_config.json |\n| vLLM serve flags / 旧环境 | 未捕获字段 unknown，不重写成当前默认 |\n| 本轮目标调用 / GPU | 0 / 0 |\n\n配置快照及 runtime JSON 位于结果目录和本报告目录。训练 CPU 秒数见 summary.json；diagnostics.json 的 batch 推断时间含两种 router/四专家联合计算，是诊断用计时，不能解释为任一种单独在线成本。专家/门控训练成本不计入历史执行 token。\n\n## 范围、审计与下一步\n\n仅六个已建立 High 与 Default 任务/skill 绑定的 benchmark；Amazon、Spreadsheet、UCSB 仍因历史身份匹配证据不足排除，具体见 eligibility.json。梯度有限差分、嵌套家族排除、原始 DEV 数组一致性、存盘拟合重载和动作冻结检查见 validation.json。预测接口只接收文本，不接收 DEV 分数或成本。下一步根据两种 High 的配对差判断质量目标是否达成；未达到时先诊断选错动作，不能因使用 Adaptive 就宣称改进。之后才在保留质量的前提下加入成本目标。\n'
    text=text.replace('相对 unified_router_v1 仅改这一项。',
        '相对 unified_router_v3 仅增加 Additive、Joint、Joint Capacity-Matched 主表行；所有既有拟合与动作不变。')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,1,figsize=(12,8));bs=summary['benchmarks']
    for k,p in enumerate(POLICIES):
        for ax,metric in zip(axs,['performance','estimated_mean_tokens']):
            ax.plot(np.arange(len(bs))+(k-4)*.065,[get(b,p)[metric] if get(b,p)[metric] is not None else np.nan for b in bs],linestyle='none',marker=['o','D','P','v','<','>','s','^','x'][k],markerfacecolor='none' if p in QUALITY_BASELINES+HIGHS else None,label=p)
    axs[0].set_ylabel('Performance (%)');axs[0].legend(ncol=3,fontsize=8);axs[1].set_ylabel('Tokens (max-fill sensitivity *)');axs[1].set_yscale('log')
    for ax in axs:ax.set_xticks(range(len(bs)),bs,rotation=15);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(R/'comparison.svg');fig.savefig(R/'comparison.png');plt.close(fig)
    svg=R/'comparison.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    text+='\n![Performance and token proxy](comparison.svg)\n'
    (R/'analysis.md').write_text(text)
    note=e.ROOT/'paper_router/report/dated/20260910';note.mkdir(exist_ok=True,parents=True)
    (note/'paper_router_unified_v4.md').write_text(text.replace('(comparison.svg)','(paper_router_unified_v4.svg)'))
    (note/'paper_router_unified_v4.svg').write_bytes((R/'comparison.svg').read_bytes())
    for name in ['config','qwen_runtime_config']:e.save(R/(name+'.json'),e.io.read(D/(name+'.json')))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':run()
