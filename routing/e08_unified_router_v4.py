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
    text='# Unified Router v4: full quality-model main table\n\nThe main table shows Static, Adaptive, the four single quality models, both Highs, and the Observed Oracle over the same nine actions. Additive, Joint, Joint Capacity-Matched and RBF k=0 directly use the experts already fitted on source training data, with no post-DEV selection. v3 fits and actions are unchanged.\n\n## Main table: performance (%)\n\n| Benchmark / subgroup | '+' | '.join(POLICIES)+' |\n|---|'+'---:|'*len(POLICIES)+'\n'
    for b in summary['benchmarks']:
        for sub in (['all','meta','non_meta'] if b=='LiveMath' else ['all']):text+=f'| {b} / {sub} | '+' | '.join(fmt(get(b,p,sub)['performance']) for p in POLICIES)+' |\n'
    text+='\n## Goal assessment\n\nThe goal is to exceed, on each benchmark, the higher **fixed-policy mean quality** of the two Highs, not the Oracle that picks between the two Highs per task. We do not choose between Static and Adaptive on DEV and then present the choice as a pre-fixed policy.\n\n'
    for p in ROUTERS:
        delta=[get(b,p)['performance']-max(get(b,h)['performance'] for h in HIGHS) for b in summary['benchmarks']]
        text+=f'- {p}: {sum(d>1e-9 for d in delta)} wins / {sum(abs(d)<=1e-9 for d in delta)} ties / {sum(d<-1e-9 for d in delta)} losses (point estimates).\n'
    text+='\n| Benchmark | Router | Δ vs SkillOpt High [95% CI], pp | Δ vs Trace High [95% CI], pp | Distinct actions |\n|---|---|---|---|---:|\n'
    for b in summary['benchmarks']:
        for p in ROUTERS+QUALITY_BASELINES:
            values=[]
            for h in HIGHS:
                z=next(r for r in cc if r['benchmark']==b and r['subgroup']=='all' and r['policy']==p and r['baseline']==h and r['metric']=='performance_pp')
                values.append(f"{z['mean']:+.2f} [{z['ci_low']:+.2f}, {z['ci_high']:+.2f}]")
            text+=f'| {b} | {p} | '+' | '.join(values)+f" | {len(get(b,p)['actions'])} |\n"
    text+='\n## Token proxy for the full selected execution chain\n\nValues average the three runs per task, then average over tasks; an asterisk marks a sensitivity estimate with max-fill imputation for context-limit overflows. NA is not counted as zero. Oracle shows only the tokens of the selected action, excludes the cost of running all candidates to obtain the answers, and is not deployable.\n\n| Benchmark | '+' | '.join(POLICIES)+' |\n|---|'+'---:|'*len(POLICIES)+'\n'
    for b in summary['benchmarks']:
        text+=f'| {b} | '+' | '.join(fmt(get(b,p)['estimated_mean_tokens'])+('*' if get(b,p)['cost_is_estimated'] else '') for p in POLICIES)+' |\n'
    text+='\nRaw measured values, imputed estimates, covered task counts and cost-difference CIs versus both Highs are saved in performance.json / contrasts.json. When only one task is affected by a context-limit overflow, the missing repeat is imputed as max(32768, recorded subtotal, max tokens of a complete repeat in the same group), without changing quality; Trace2Skill High BigCode has two missing tasks and stays NA. An overflow does not mean the full run reached its cost ceiling. All quality models are k=0: no separate H0/H1 cost is added and there are no new diagnostic/target calls. Historical tokens include the recorded initial calls and recoveries of the selected chain; this is still not a complete dollar cost or a verified end-to-end cost.\n\n## Internal structure and per-task adaptation diagnostics\n\nStatic selects its structure by family-wise out-of-fold routing quality within source TRAIN, then refits on all of source TRAIN and freezes. Adaptive applies task-conditioned softmax weights to the predictions of the four experts. The four single quality-model rows use the corresponding expert directly for per-task action selection, with no post-DEV selection. The gate is trained on the source-family OOF predictions of the experts, with nested source-family CV choosing the gate regularization.\n\n| Benchmark | Static internal structure | RBF λ | Adaptive mean weights (Add/Joint/Reg/RBF) | Weight std |\n|---|---|---:|---|---|\n'
    for r in diag:text+=f"| {r['benchmark']} | {r['static_structure']} | {r['rbf_lambda']} | "+', '.join(f'{x:.3f}' for x in r['mean_gate_weights'])+' | '+', '.join(f'{x:.3f}' for x in r['std_gate_weights'])+' |\n'
    text+='\n## Configuration and reproduction\n\n```text\n'+CMD+'\n```\n\n```json\n'+json.dumps(e.io.read(D/'config.json'),ensure_ascii=False,indent=2)+'\n```\n\nCompared with high_candidate_v2: same six benchmarks, nine actions, raw quality/tokens and three repeats; RBF restores the old source-family CV, choosing among .1/1/10/100 by out-of-fold action quality with ties going to the larger λ; every expert fit is retuned only within the currently allowed source subset and never reuses the λ chosen at an outer level. Relative to unified_router_v1, only this item changes. Additive/Joint use ridge 10; Joint-Regularized matches the effective degrees of freedom of Additive on the source design, with regularization applied to all coefficients, not only the interactions; this is unrelated to the High/Medium execution budgets. Features are 69-dimensional task-text features, with no benchmark ID, correctness, or future trajectory. The soft gate minimizes quality MSE while internal selection maximizes action quality; the two are not equivalent. No cost optimization or Pareto action selection is done yet.\n\nThe two Hotpot views belong to one family; the TRAIN of the whole target family is excluded. Source TRAIN tasks are equally weighted, and all actions are frozen before target DEV scoring. DEV has been viewed over many rounds, so this is exploratory validation; the final TEST was not read. Paired canonical-group bootstrap with 2000 resamples, seed 42, 95% percentile, conditional on the current fit and historical runs, without retraining uncertainty or multiple-comparison correction. Oracle is an observed reference with finite-sample optimism, not a guarantee of learnable gain.\n\n### Qwen Runtime Configuration\n\n| Item | Effective value / limitation |\n|---|---|\n| Model | Historical Qwen/Qwen3.5-9B; revision unknown where not captured |\n| New-sweep High historical config | temperature=0, thinking=false, max_tokens=32768, max_turns=60, timeout=720, seed=42, top_p=1 |\n| Default / historical LiveMath High | Historical actual config retained; see the copied default_config_snapshots.json and qwen_runtime_config.json |\n| vLLM serve flags / old environment | Uncaptured fields unknown; not rewritten to current defaults |\n| Target calls this round / GPU | 0 / 0 |\n\nConfig snapshots and the runtime JSON are in the results directory and the directory of this report. Training CPU seconds are in summary.json; the batch inference time in diagnostics.json covers the joint computation of both routers and four experts, is a diagnostic timing, and cannot be read as the standalone online cost of either one. Expert/gate training cost is not counted in historical execution tokens.\n\n## Scope, audit and next steps\n\nOnly the six benchmarks with established High-to-Default task/skill bindings are included; Amazon, Spreadsheet and UCSB remain excluded for insufficient historical identity-matching evidence (see eligibility.json). Gradient finite-difference checks, nested family exclusion, raw DEV array consistency, saved-fit reloading and action-freeze checks are in validation.json. The prediction interface receives only text, never DEV scores or costs. Next, use the paired differences against both Highs to judge whether the quality goal is met; if not, first diagnose wrong action choices, and do not claim improvement merely because Adaptive is used. Only after that is a cost objective added while preserving quality.\n'
    text=text.replace('Relative to unified_router_v1, only this item changes. ',
        'Relative to unified_router_v3, only the Additive, Joint and Joint Capacity-Matched main-table rows are added; all existing fits and actions are unchanged. ')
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
