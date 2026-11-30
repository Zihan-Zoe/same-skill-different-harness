"""E13 stable-advantage selective Skill override.

The default is Trace2Skill+H2+Default.  Per-alternative stable advantages are
formed by repeat cross-fitting.  Source-only nested family validation chooses
models and abstention thresholds by actual selected-action performance.
"""
from __future__ import annotations

from collections import Counter
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from paper_router.code import e08 as e
from paper_router.code import e08_learning as kr
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e11_skill_router_v1 import _slice, _join, SKILLS, ACTIONS, TRACE
from paper_router.code.e12_stable_gap_audit_v1 import qwen_data, cross_repeat


VERSION='selective_skill_override_v1'
D=e.io.RESULTS_DIR/'E13'/VERSION
R=e.ROOT/'paper_router/report/E13'/VERSION
DATED=e.ROOT/'paper_router/report/dated/20260911'
PARENT11=e.io.RESULTS_DIR/'E11/skill_router_v1'
PARENT12=e.io.RESULTS_DIR/'E12/stable_gap_audit_v1'
CORE=e.io.RESULTS_DIR/'E03/core_records.jsonl.gz'
ALTERNATIVES=(0,1,2)
# The sentinel is the predeclared abstain-always candidate.  Without it nested
# selection could be forced to override even when every learned policy is worse.
THRESHOLDS=(0.,.005,.01,.025,.05,.1,.2,1e9)
K_VALUES=(5,10,20,40,80)
METHODS=('Always Trace2Skill','E11 Skill-RBF','Stable-gap RBF','Selective retrieval','Uniform Random','Observed Skill Oracle','Cross-repeat stable reference')
ROUTERS=('Stable-gap RBF','Selective retrieval')
COMMAND=('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache '
         'MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python '
         '-m paper_router.code.e13_selective_skill_override_v1')


def serial(x):
    if isinstance(x,np.ndarray):return serial(x.tolist())
    if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [serial(v) for v in x]
    if isinstance(x,(np.integer,np.bool_)):return x.item()
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


def save(path,x):e.io.save(path,serial(x))


def repeat_bank():
    rows=[r for r in read_gz(CORE) if r.get('regime')=='main_Default' and r['model']=='Qwen'
          and r['harness']=='H2' and r['skill'] in SKILLS]
    lookup={}
    for row in rows:
        key=(row['benchmark'],row['split'],row['task_id'],row['action'],int(row['repeat']))
        if key in lookup:raise ValueError('duplicate repeat source')
        lookup[key]=float(row['score'])
    return lookup


def attach_repeats(base,split,lookup):
    out=dict(base);score=np.empty((len(base['tasks']),len(ACTIONS),3),float)
    for i,task in enumerate(base['original_tasks']):
        for j,action in enumerate(ACTIONS):
            for r in (1,2,3):score[i,j,r-1]=lookup[base['benchmark'],split,task,action,r]
    if not np.allclose(score.mean(2),base['quality']):raise ValueError('repeat mean differs from E11 matrix')
    delta=score[:,:TRACE,:]-score[:,TRACE:TRACE+1,:]
    stable=np.zeros((len(score),len(ALTERNATIVES)),float)
    evidence=np.zeros_like(delta)
    for r in range(3):
        other=[z for z in range(3) if z!=r];evidence[:,:,r]=delta[:,:,other].mean(2)
        stable += (evidence[:,:,r]>0)*delta[:,:,r]/3
    out.update(repeat_scores=score,stable_advantage=stable,
      positive_stable_gain=np.maximum(stable.max(1),0),
      stable_label_definition=('For each alternative and held repeat r independently: '
        'I[mean delta on other two repeats > 0] * held delta; average over r.'))
    return out


def join(data,benchmarks):
    base=_join(data,benchmarks);pieces=[data[b] for b in benchmarks]
    base['stable_advantage']=np.concatenate([p['stable_advantage'] for p in pieces])
    base['positive_stable_gain']=np.concatenate([p['positive_stable_gain'] for p in pieces])
    return base


def gain_weights(data):return .05+np.asarray(data['positive_stable_gain'],float)


def preference(stable):
    means=np.asarray(stable,float).mean(0)
    return sorted(ALTERNATIVES,key=lambda i:(-means[i],SKILLS[i]))


def choose(pred,threshold,pref):
    pred=np.asarray(pred,float);rank={v:i for i,v in enumerate(pref)}
    order=sorted(ALTERNATIVES,key=lambda i:rank[i]);best=np.asarray(order)[pred[:,order].argmax(1)]
    value=pred[np.arange(len(pred)),best]
    return np.where(value>threshold,best,TRACE),value


def fit_rbf(data,weighted=True):
    w=gain_weights(data) if weighted else np.ones(len(data['tasks']))
    return kr.fit_grid(data['features'],data['stable_advantage'],w)


def standardizer(x):
    x=np.asarray(x,float);mu=x[:,1:].mean(0);sd=x[:,1:].std(0);sd[sd<1e-12]=1
    return dict(mean=mu,scale=sd,dimensions=x.shape[1])


def transform(pp,x):
    x=np.asarray(x,float)
    if x.shape[1]!=pp['dimensions']:raise ValueError('retrieval feature mismatch')
    return (x[:,1:]-pp['mean'])/pp['scale']


def fit_retrieval(data):
    pp=standardizer(data['features'])
    return dict(preprocessor=pp,bank=transform(pp,data['features']),targets=data['stable_advantage'],
      weights=gain_weights(data),tasks=data['tasks'],families=sorted(set(data['families'])))


def predict_retrieval(model,x,k):
    query=transform(model['preprocessor'],x);bank=np.asarray(model['bank'],float)
    dist=np.sum((query[:,None,:]-bank[None,:,:])**2,axis=2)
    k=min(int(k),len(bank));idx=np.argpartition(dist,k-1,axis=1)[:,:k]
    local=np.take_along_axis(dist,idx,axis=1);scale=np.median(local,axis=1,keepdims=True);scale[scale<1e-12]=1
    weight=np.exp(-local/(2*scale))*np.asarray(model['weights'])[idx]
    weight_sum=weight.sum(1,keepdims=True);weight_sum[weight_sum<1e-12]=1
    target=np.asarray(model['targets'])[idx]
    return np.sum(target*weight[:,:,None],axis=1)/weight_sum


def benchmark_macro(data,choices):
    choices=np.asarray(choices,int);b=np.asarray(data['benchmarks']);y=data['quality'][np.arange(len(choices)),choices]
    return float(np.mean([y[b==name].mean() for name in sorted(set(b))]))


def tune_outer(train,families,held_family):
    source=sorted(set(families)-{held_family});rbf_scores={(lam,t):[] for lam in kr.GRID for t in THRESHOLDS}
    retrieval_scores={(k,t):[] for k in K_VALUES for t in THRESHOLDS};trace_scores=[];folds=[]
    for inner_held in source:
        bank_families=sorted(set(source)-{inner_held});bank=join(train,[b for b in train if train[b]['family'] in bank_families])
        val=join(train,[b for b in train if train[b]['family']==inner_held])
        if set(bank['groups'])&set(val['groups']):raise ValueError('inner family group leakage')
        rb=fit_rbf(bank,True);rp=kr.predict_grid(rb,val['features']);ret=fit_retrieval(bank);pref=preference(bank['stable_advantage'])
        for benchmark in sorted(set(val['benchmarks'])):
            ix=np.flatnonzero(np.asarray(val['benchmarks'])==benchmark);local=dict(val);local['quality']=val['quality'][ix];local['benchmarks']=[benchmark]*len(ix)
            trace_scores.append(float(val['quality'][ix,TRACE].mean()))
            for lam in kr.GRID:
                for threshold in THRESHOLDS:
                    c,_=choose(rp[str(lam)][ix],threshold,pref);rbf_scores[lam,threshold].append(benchmark_macro(local,c))
            for k in K_VALUES:
                pred=predict_retrieval(ret,val['features'][ix],k)
                for threshold in THRESHOLDS:
                    c,_=choose(pred,threshold,pref);retrieval_scores[k,threshold].append(benchmark_macro(local,c))
        folds.append(dict(held_family=inner_held,retrieval_bank_families=bank_families,
          retrieval_bank_tasks=len(bank['tasks']),validation_tasks=len(val['tasks']),
          disjoint_groups=True,retrieval_validation_family_excluded=inner_held not in ret['families']))
    rrows=[dict(lambda_=lam,threshold=t,source_oof_performance=float(np.mean(v))) for (lam,t),v in rbf_scores.items()]
    krows=[dict(k=k,threshold=t,source_oof_performance=float(np.mean(v))) for (k,t),v in retrieval_scores.items()]
    # Equal performance favors abstention, then stronger smoothing.
    rb=max(rrows,key=lambda x:(x['source_oof_performance'],x['threshold'],x['lambda_']))
    rt=max(krows,key=lambda x:(x['source_oof_performance'],x['threshold'],x['k']))
    return dict(held_family=held_family,source_families=source,rbf_tuning=rrows,retrieval_tuning=krows,
      selected_rbf=dict(lambda_=rb['lambda_'],threshold=rb['threshold'],source_oof_performance=rb['source_oof_performance']),
      selected_retrieval=dict(k=rt['k'],threshold=rt['threshold'],source_oof_performance=rt['source_oof_performance']),
      source_oof_trace_performance=float(np.mean(trace_scores)),inner_folds=folds)


def metric(benchmark,policy,values,tokens,choices,stable,stable_denominator):
    values=np.asarray(values,float);tokens=np.asarray(tokens,float);known=np.isfinite(tokens)
    row=dict(benchmark=benchmark,policy=policy,tasks=len(values),performance=100*float(values.mean()),
      mean_tokens=float(tokens.mean()) if known.all() else None,known_token_tasks=int(known.sum()),
      action_counts=None if choices is None else dict(Counter(SKILLS[int(i)] for i in choices)))
    if choices is None or policy in ('Observed Skill Oracle','Cross-repeat stable reference'):
        row.update(override_rate=None,override_precision=None,stable_override_precision=None,
          harmful_override_rate=None,stable_gain_recall=None,gain_weighted_recall=None)
        return row
    choices=np.asarray(choices,int);override=choices!=TRACE;selected=np.zeros(len(choices))
    for i,c in enumerate(choices):
        if c!=TRACE:selected[i]=stable[i,c]
    observed_gain=values # caller replaces this temporary with chosen-minus-trace below
    row.update(override_rate=float(override.mean()),stable_override_precision=(float(np.mean(selected[override]>0)) if override.any() else None),
      stable_gain_recall=(float(np.sum((stable.max(1)>0)&(selected>0))/np.sum(stable.max(1)>0)) if np.sum(stable.max(1)>0) else None),
      gain_weighted_recall=float(np.maximum(selected,0).sum()/stable_denominator) if stable_denominator>0 else None)
    return row


def build_report():
    summary=e.io.read(D/'summary.json');rows=e.io.read(D/'performance.json');contrasts=e.io.read(D/'contrasts.json');fits=e.io.read(D/'fit_manifest.json')['fits']
    benches=summary['benchmarks'];macro={r['policy']:r for r in rows if r['benchmark']=='Benchmark-equal macro'}
    def c(policy):return next(x for x in contrasts if x['benchmark']=='Benchmark-equal macro' and x['policy']==policy)
    out=['# E13: Stable-advantage Selective Skill Override','',
      'E13 makes `Trace2Skill+H2+Default` the strict default and switches to NoSkill, Direct, or SkillOpt only when the source-trained predictor gives a positive stable advantage above a source-only threshold. Harness, Budget, and model are all fixed. There are no new model calls or GPU runs, and the final TEST was not read.','',
      '## Main Results','',
      '| Method | Performance | Δ vs Trace [95% CI] | Override rate | Override precision | Stable precision | Gain-weighted recall | Headroom capture |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for policy in METHODS:
        r=macro[policy];cc=c(policy);hc=summary['headroom_capture_ratio'][policy]
        f=lambda x:'NA' if x is None else f'{100*x:.1f}%'
        out.append(f"| {policy} | {r['performance']:.2f}% | {cc['mean']:+.2f} [{cc['ci_low']:+.2f}, {cc['ci_high']:+.2f}] | {f(r.get('override_rate'))} | {f(r.get('override_precision'))} | {f(r.get('stable_override_precision'))} | {f(r.get('gain_weighted_recall'))} | {f(hc)} |")
    out += ['',f"The macro gap between the cross-repeat Skill reference and Trace is **{summary['stable_headroom_pp']:.2f} pp**. Headroom capture divides the realized Router improvement by this stable reference gap; negative values are kept.",'',
      '## Per Benchmark','',
      '| Benchmark | Trace | E11 RBF | Stable-gap RBF | Retrieval | Random | Observed Oracle | Stable reference |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for b in benches:
        by={r['policy']:r for r in rows if r['benchmark']==b}
        out.append('| '+b+' | '+' | '.join(f"{by[p]['performance']:.2f}" for p in METHODS)+' |')
    out += ['', '## Cross-fitted stable supervision','',
      'Computed independently for each alternative skill and held repeat:','',
      r'\[A_s(x)=\frac13\sum_{r=1}^3 \mathbf 1[\bar\Delta_{s,-r}(x)>0]\Delta_{s,r}(x).\]','',
      'The three results do not jointly decide the alternative first. RBF and retrieval predict the continuous `A_s` of the three alternatives; the default Trace advantage is fixed at 0. Training weights are `0.05 + max_s[A_s]_+`, giving high-gain exceptions more weight while keeping background tasks.','',
      '## Nested source-only selection','',
      '| Held-out target family | Source families | RBF λ / τ / source OOF | Retrieval k / τ / source OOF |','|---|---|---:|---:|']
    for x in fits:
        a=x['selected_rbf'];b=x['selected_retrieval'];tf=lambda z:'never' if z>=1e8 else str(z)
        out.append(f"| {x['held_family']} | {', '.join(x['source_families'])} | {a['lambda_']} / {tf(a['threshold'])} / {100*a['source_oof_performance']:.2f}% | {b['k']} / {tf(b['threshold'])} / {100*b['source_oof_performance']:.2f}% |")
    out += ['', 'The retrieval bank of each inner validation family contains only the other inner-train families. Thresholds are selected by realized source-OOF selected-action performance; ties in performance prefer the higher threshold and stronger smoothing. Neither TRAIN nor DEV of the target family is used in Router fitting or selection.','',
      '## Mechanism Diagnostics','',
      '| Method | Overrides | Positive observed | Harmful | Net override gain | Stable positives captured | Gain captured |','|---|---:|---:|---:|---:|---:|---:|']
    for policy in ROUTERS:
        x=summary['mechanism_macro'][policy]
        ff=lambda z:'NA' if z is None else f'{100*z:.2f}%'
        out.append(f"| {policy} | {ff(x['override_rate'])} | {ff(x['override_precision'])} | {ff(x['harmful_override_rate'])} | {x['net_override_gain_pp']:+.2f} pp | {ff(x['stable_gain_recall'])} | {ff(x['gain_weighted_recall'])} |")
    best=max(ROUTERS,key=lambda x:macro[x]['performance']);delta=macro[best]['performance']-macro['Always Trace2Skill']['performance']
    out += ['', '## Conclusions','']
    if delta>1e-12:
        out.append(f'Primary point-estimate success: **{best}** beats Always Trace by **{delta:+.2f} pp**. Whether this is confirmatory evidence still depends on the intervals and the frozen E17 TEST.')
    else:
        out.append(f'Primary success not met: the best new method **{best}** is **{delta:+.2f} pp** relative to Always Trace. Stable headroom exists, but the current task-text stable-advantage predictor does not capture it; Harness/Budget are not opened, and no further model search is done on the same DEV.')
    out += ['', '## Configuration and Limitations','',f'- Command: `{COMMAND}`.','- Input: 69-dim allowlisted task-text features; no benchmark ID, trajectory, gold, target outcome, or cost features.','- Outer leave-one-family-out; Hotpot Context/FullWiki belong to the same Hotpot family. Target-family TRAIN is fully excluded.','- DEV was already used for E10-E12 method development, so this result is exploratory; the final TEST stays locked.','- The stable reference reads other repeats of the same task and is not deployable. The Observed Oracle is not deployable either.','- All deployed methods use k=0 and add no probe; tokens are a proxy for the selected full historical H2/Default execution chain.','',
      '![E13 performance](performance.svg)','', '![E13 override diagnostics](override_diagnostics.svg)','']
    text='\n'.join(out).rstrip()+'\n';(R/'analysis.md').write_text(text)
    dated=DATED/'paper_router_e13_selective_skill_override_v1.md';dated.write_text(text.replace('(performance.svg)','(paper_router_e13_performance.svg)').replace('(override_diagnostics.svg)','(paper_router_e13_override_diagnostics.svg)'))
    for src,dst in [('performance.svg','paper_router_e13_performance.svg'),('override_diagnostics.svg','paper_router_e13_override_diagnostics.svg')]:
        (DATED/dst).write_bytes((R/src).read_bytes())


def figures():
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=e.io.read(D/'performance.json');summary=e.io.read(D/'summary.json');benches=summary['benchmarks']
    policies=('Always Trace2Skill','E11 Skill-RBF','Stable-gap RBF','Selective retrieval','Cross-repeat stable reference')
    fig,ax=plt.subplots(figsize=(10,4));x=np.arange(len(benches));w=.16
    for j,p in enumerate(policies):ax.bar(x+(j-2)*w,[next(r['performance'] for r in rows if r['benchmark']==b and r['policy']==p) for b in benches],w,label=p)
    ax.set_xticks(x,benches,rotation=20,ha='right');ax.set_ylabel('Performance (%)');ax.legend(frameon=False,ncol=3,fontsize=8)
    fig.savefig(R/'performance.svg',bbox_inches='tight',metadata={'Date':None});plt.close(fig)
    m=summary['mechanism_macro'];fig,ax=plt.subplots(figsize=(7,4));x=np.arange(2);w=.22
    for j,(key,label) in enumerate([('override_rate','Override'),('override_precision','Positive'),('harmful_override_rate','Harmful')]):ax.bar(x+(j-1)*w,[0 if m[p][key] is None else 100*m[p][key] for p in ROUTERS],w,label=label)
    ax.set_xticks(x,ROUTERS);ax.set_ylabel('Tasks / overrides (%)');ax.legend(frameon=False)
    fig.savefig(R/'override_diagnostics.svg',bbox_inches='tight',metadata={'Date':None});plt.close(fig)
    for p in (R/'performance.svg',R/'override_diagnostics.svg'):p.write_text('\n'.join(x.rstrip() for x in p.read_text().splitlines())+'\n')


def run():
    if (D/'summary.json').exists():raise RuntimeError('Immutable completed result exists')
    for x in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(x)!='1':raise RuntimeError(x+' must be 1')
    started=time.time();D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True);DATED.mkdir(parents=True,exist_ok=True)
    portfolios,bank,_,audit=e.load_inputs();benchmarks=e.io.read(PARENT11/'summary.json')['benchmarks']
    selected={p['manifest']['benchmark']:p for p in portfolios if p['scope']=='qwen_main' and p['manifest']['benchmark'] in benchmarks}
    lookup=repeat_bank();data={split:{b:attach_repeats(_slice(selected[b],bank,split),split,lookup) for b in benchmarks} for split in ('train','validation')}
    families=sorted({data['train'][b]['family'] for b in benchmarks});e11={v['benchmark']:v for v in e.io.read(PARENT11/'private/vectors.json')}
    qwen12,_=qwen_data();fits=[];frozen=[]
    protocol=dict(version=VERSION,date='2026-09-11',command=COMMAND,seed=42,split_seed=42,bootstrap_seed=42,bootstrap_samples=2000,
      action_space=dict(model='Qwen/Qwen3.5-9B',harness='H2',budget='Default',default='trace2skill',alternatives=[SKILLS[i] for i in ALTERNATIVES]),
      stable_label=('Per alternative independently: for each held repeat, multiply held delta vs Trace by indicator that mean delta on other two repeats is positive; average three folds.'),
      gain_weight='0.05 + positive maximum stable advantage; fixed before target DEV',
      methods={'stable_gap_rbf':'weighted multi-output RBF regression of three stable advantages','selective_retrieval':'weighted local regression over analogous source tasks'},
      fallback='Strict Trace2Skill unless maximum predicted alternative stable advantage is greater than threshold; abstain-always is an explicit threshold candidate.',
      selection='Source-only nested leave-one-family-out; maximize actual selected-action repeat-mean performance; ties favor higher abstention threshold and stronger smoothing.',
      retrieval='Every inner validation family is excluded from its retrieval bank; outer target family excluded from final bank.',
      features='69 allowlisted task-text features only',success='Performance strictly above Always Trace2Skill; also report low override/high gain capture mechanism.',
      implementation_sha256=e.io.sha(Path(__file__).read_bytes()),
      final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    save(D/'protocol.json',protocol);save(D/'candidate_manifest.json',dict(actions=ACTIONS,skills=SKILLS,fixed_model='Qwen',fixed_harness='H2',fixed_budget='Default',input_audit=audit))
    for held in families:
        tuning=tune_outer(data['train'],families,held);source=join(data['train'],[b for b in benchmarks if data['train'][b]['family'] in tuning['source_families']])
        rb=fit_rbf(source,True);ret=fit_retrieval(source);pref=preference(source['stable_advantage'])
        fit=dict(**tuning,source_tasks=len(source['tasks']),preference=pref,rbf_bundle=rb,retrieval_model=ret)
        folder=D/'private/fits'/e.io.key(held);save(folder/'fit.json',fit)
        for benchmark in benchmarks:
            target=data['validation'][benchmark]
            if target['family']!=held:continue
            rp=kr.predict_grid(rb,target['features'])[str(tuning['selected_rbf']['lambda_'])]
            kp=predict_retrieval(ret,target['features'],tuning['selected_retrieval']['k'])
            rc,rv=choose(rp,tuning['selected_rbf']['threshold'],pref);kc,kv=choose(kp,tuning['selected_retrieval']['threshold'],pref)
            entry=dict(benchmark=benchmark,family=held,tasks=target['tasks'],groups=target['groups'],source_families=tuning['source_families'],
              decisions={'Stable-gap RBF':rc,'Selective retrieval':kc},predicted_max={'Stable-gap RBF':rv,'Selective retrieval':kv},
              target_family_train_excluded=True,decisions_frozen_before_DEV_scoring=True)
            save(folder/(e.io.key(benchmark)+'_decisions.json'),entry);frozen.append(entry)
        path=folder/'fit.json';fits.append(dict(held_family=held,source_families=tuning['source_families'],source_tasks=len(source['tasks']),
          selected_rbf=tuning['selected_rbf'],selected_retrieval=tuning['selected_retrieval'],inner_folds=tuning['inner_folds'],
          path=str(path.relative_to(e.ROOT)),sha256=e.io.sha(path.read_bytes())))
    save(D/'fit_manifest.json',dict(fits=fits,all_decisions_frozen_before_DEV_scoring=True))
    metrics=[];contrasts=[];private=[];mechanism=[]
    for entry in frozen:
        b=entry['benchmark'];target=data['validation'][b];y=target['quality'];tokens=target['tokens'];trace=y[:,TRACE];stable=target['stable_advantage'];den=np.maximum(stable.max(1),0).sum()
        old=np.asarray(e11[b]['decisions']['Skill-RBF'],int);obs_choice=y.argmax(1);stable_ref,stable_choices=cross_repeat(qwen12[b],[f'Qwen|H2|{s}|Default' for s in SKILLS],2)
        choices={'Always Trace2Skill':np.full(len(y),TRACE),'E11 Skill-RBF':old,'Stable-gap RBF':np.asarray(entry['decisions']['Stable-gap RBF'],int),
          'Selective retrieval':np.asarray(entry['decisions']['Selective retrieval'],int),'Observed Skill Oracle':obs_choice}
        values={p:y[np.arange(len(y)),c] for p,c in choices.items()};costs={p:tokens[np.arange(len(y)),c] for p,c in choices.items()}
        values['Uniform Random']=y.mean(1);costs['Uniform Random']=tokens.mean(1);values['Cross-repeat stable reference']=stable_ref;costs['Cross-repeat stable reference']=np.full(len(y),np.nan)
        for p in METHODS:
            c=None if p in ('Uniform Random','Cross-repeat stable reference') else choices[p]
            row=metric(b,p,values[p],costs[p],c,stable,den)
            if c is not None and p not in ('Observed Skill Oracle',):
                override=c!=TRACE;gain=values[p]-trace;row['override_precision']=float(np.mean(gain[override]>0)) if override.any() else None
                row['harmful_override_rate']=float(np.mean(gain<0));row['net_override_gain_pp']=100*float(gain.mean())
            metrics.append(row);stat=paired_difference(100*(values[p]-trace),target['groups']);contrasts.append(dict(benchmark=b,policy=p,baseline='Always Trace2Skill',**stat))
        for p in ROUTERS:
            c=choices[p];override=c!=TRACE;gain=values[p]-trace;selected=np.asarray([stable[i,j] if j!=TRACE else 0 for i,j in enumerate(c)])
            mechanism.append(dict(benchmark=b,policy=p,tasks=len(y),override_rate=float(override.mean()),override_precision=float(np.mean(gain[override]>0)) if override.any() else None,
              harmful_override_rate=float(np.mean(gain<0)),net_override_gain_pp=100*float(gain.mean()),stable_gain_recall=(float(np.sum((stable.max(1)>0)&(selected>0))/np.sum(stable.max(1)>0)) if np.sum(stable.max(1)>0) else None),
              gain_weighted_recall=float(np.maximum(selected,0).sum()/den) if den>0 else None))
        private.append(dict(benchmark=b,tasks=target['tasks'],groups=target['groups'],quality=y,tokens=tokens,stable_advantage=stable,values=values,costs=costs,choices=choices,stable_reference_values=stable_ref,stable_reference_fold_choices=stable_choices))
    base=list(metrics);basec=list(contrasts)
    for p in METHODS:
        cells=[r for r in base if r['policy']==p];row=dict(benchmark='Benchmark-equal macro',policy=p,tasks=sum(r['tasks'] for r in cells),performance=float(np.mean([r['performance'] for r in cells])),
          mean_tokens=float(np.mean([r['mean_tokens'] for r in cells])) if all(r['mean_tokens'] is not None for r in cells) else None,known_token_tasks=sum(r['known_token_tasks'] for r in cells),
          action_counts=None if any(r['action_counts'] is None for r in cells) else dict(sum((Counter(r['action_counts']) for r in cells),Counter())))
        for key in ('override_rate','override_precision','stable_override_precision','harmful_override_rate','stable_gain_recall','gain_weighted_recall','net_override_gain_pp'):
            vals=[r.get(key) for r in cells if r.get(key) is not None];row[key]=float(np.mean(vals)) if vals else None
        metrics.append(row);ds=[next(x['mean'] for x in basec if x['benchmark']==b and x['policy']==p) for b in benchmarks];contrasts.append(dict(benchmark='Benchmark-equal macro',policy=p,baseline='Always Trace2Skill',**paired_difference(ds,benchmarks)))
    mechmacro={}
    for p in ROUTERS:
        mechmacro[p]={}
        for k in ('override_rate','override_precision','harmful_override_rate','net_override_gain_pp','stable_gain_recall','gain_weighted_recall'):
            vals=[r[k] for r in mechanism if r['policy']==p and r[k] is not None]
            mechmacro[p][k]=float(np.mean(vals)) if vals else None
    macro={r['policy']:r for r in metrics if r['benchmark']=='Benchmark-equal macro'};stable_gap=macro['Cross-repeat stable reference']['performance']-macro['Always Trace2Skill']['performance']
    capture={p:(macro[p]['performance']-macro['Always Trace2Skill']['performance'])/stable_gap for p in METHODS}
    summary=dict(status='completed_offline_DEV',benchmarks=benchmarks,families=families,actions=4,performance_macro={p:macro[p]['performance'] for p in METHODS},
      stable_headroom_pp=stable_gap,headroom_capture_ratio=capture,mechanism_macro=mechmacro,
      primary_success={p:macro[p]['performance']>macro['Always Trace2Skill']['performance']+1e-12 for p in ROUTERS},
      elapsed_seconds=time.time()-started,final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    save(D/'performance.json',metrics);save(D/'contrasts.json',contrasts);save(D/'mechanism_diagnostics.json',mechanism);save(D/'private/vectors.json',private)
    save(D/'source_manifest.json',dict(source_sha256={str(p.relative_to(e.ROOT)):e.io.sha(p.read_bytes()) for p in (CORE,PARENT11/'summary.json',PARENT11/'private/vectors.json',PARENT12/'summary.json')},protected_TEST_read=False))
    save(D/'default_config_snapshots.json',e.io.read(PARENT11/'default_config_snapshots.json'))
    save(D/'qwen_runtime_config.json',e.io.read(PARENT12/'qwen_runtime_config.json'));save(D/'summary.json',summary)
    save(D/'validation.json',dict(stable_labels_cross_fitted_per_alternative=True,retrieval_banks_nested=True,source_only_net_performance_threshold=True,
      strict_trace_fallback=True,target_family_train_excluded=True,final_TEST_evaluated=False,new_model_calls=0,gpu_count=0))
    figures();build_report();print(json.dumps(serial(summary),ensure_ascii=False))


def refresh():figures();build_report()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--refresh-report',action='store_true');args=ap.parse_args();refresh() if args.refresh_report else run()
