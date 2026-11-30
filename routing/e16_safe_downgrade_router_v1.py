"""E16 conservative text-only Safe-Downgrade Router.

Each outer target family is absent from training, preprocessing, residual
calibration, and hyperparameter selection.  Source-family OOF predictions tune
the RBF quality model, linear log-token model, safety margin, and epsilon.  The
strong Trace2Skill+H2+Default action is an explicit fallback.
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np

from paper_router.code import e08 as e
from paper_router.code import e08_learning as kr
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e08_two_high import matrix


VERSION='safe_downgrade_router_v1'
D=e.io.RESULTS_DIR/'E16'/VERSION
R=e.ROOT/'paper_router/report/E16'/VERSION
DATED=e.ROOT/'paper_router/report/dated/20260911'
E15=e.io.RESULTS_DIR/'E15/stable_cost_headroom_v1'
HIGH=e.io.RESULTS_DIR/'E08/high_candidate_v2'
REFERENCE='Qwen|H2|trace2skill|Default'
Q_LAMBDAS=tuple(float(x) for x in kr.GRID)
C_LAMBDAS=(1.,10.,100.)
ALPHAS=(.05,.1,.2)
EPSILONS=(0.,.005,.01,.02)
BOOTSTRAP=2000
COMMAND=('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache '
  'MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python '
  '-m paper_router.code.e16_safe_downgrade_router_v1')


def serial(value):
    if isinstance(value,np.ndarray):return serial(value.tolist())
    if isinstance(value,dict):return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serial(v) for v in value]
    if isinstance(value,(np.integer,np.bool_)):return value.item()
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    return value


def save(path,value):e.io.save(path,serial(value))


def join(parts):
    return dict(texts=sum((part['texts'] for part in parts),[]),tasks=sum((part['tasks'] for part in parts),[]),
      groups=sum((part['groups'] for part in parts),[]),families=sum((part['families'] for part in parts),[]),
      benchmarks=sum((part['benchmarks'] for part in parts),[]),quality=np.concatenate([part['quality'] for part in parts]),
      tokens=np.concatenate([part['tokens'] for part in parts]))


def prepare_data():
    actions=e.io.read(HIGH/'candidate_manifest.json')['actions'];high=e.io.read(HIGH/'private/high.json');eligible=e.io.read(HIGH/'eligibility.json')
    benchmarks=[row['benchmark'] for row in eligible if row['eligible']];portfolios,bank,_,audit=e.load_inputs();portfolios={p['manifest']['benchmark']:p for p in portfolios if p['scope']=='qwen_main' and p['manifest']['benchmark'] in benchmarks}
    data={}
    for split in ('train','validation'):
        data[split]={}
        for benchmark in benchmarks:
            raw=matrix(portfolios[benchmark],bank,high,split,actions)
            data[split][benchmark]=dict(texts=raw['texts'],tasks=raw['tasks'],groups=raw['groups'],families=raw['families'],benchmarks=raw['benchmarks'],quality=raw['quality'],tokens=raw['tokens'])
    return actions,data,audit


def weights(data):
    counts=Counter(data['benchmarks']);return np.asarray([1/counts[benchmark] for benchmark in data['benchmarks']],float)


def fit_cost(x,cost,w,lam):
    models=[]
    for action in range(cost.shape[1]):
        known=np.isfinite(cost[:,action]);local=x[known];target=np.log1p(cost[known,action]);weight=w[known]
        mean=np.average(local,axis=0,weights=weight);scale=np.sqrt(np.average((local-mean)**2,axis=0,weights=weight));scale[scale<1e-12]=1
        design=np.column_stack((np.ones(len(local)),(local-mean)/scale));root=np.sqrt(weight)[:,None];reg=np.eye(design.shape[1]);reg[0,0]=0
        coefficient=np.linalg.solve((design*root).T@(design*root)+lam*reg,(design*root).T@(target*root[:,0]))
        models.append(dict(mean=mean,scale=scale,coefficient=coefficient,training_rows=int(known.sum())))
    return dict(lambda_=lam,models=models)


def predict_cost(model,x):
    result=[]
    for local in model['models']:
        design=np.column_stack((np.ones(len(x)),(x-np.asarray(local['mean']))/np.asarray(local['scale'])))
        result.append(np.maximum(np.expm1(design@np.asarray(local['coefficient'])),0))
    return np.column_stack(result)


def availability(data):
    result={}
    for benchmark in sorted(set(data['benchmarks'])):
        idx=np.asarray(data['benchmarks'])==benchmark
        result[benchmark]=np.isfinite(data['tokens'][idx]).all(0)
    return result


def summarize(values,groups):
    row=paired_difference(list(map(float,values)),groups,bootstrap_samples=BOOTSTRAP,seed=42)
    return dict(mean=row['mean'],ci_low=row['ci_low'],ci_high=row['ci_high'])


def policy_stats(data,choice,reference):
    choice=np.asarray(choice,int);quality=data['quality'][np.arange(len(choice)),choice];cost=data['tokens'][np.arange(len(choice)),choice]
    refq=data['quality'][:,reference];refc=data['tokens'][:,reference];rows=[]
    for benchmark in sorted(set(data['benchmarks'])):
        idx=np.flatnonzero(np.asarray(data['benchmarks'])==benchmark);groups=[data['groups'][i] for i in idx]
        qdelta=100*(quality[idx]-refq[idx]);saving=refc[idx]-cost[idx]
        rows.append(dict(benchmark=benchmark,tasks=len(idx),performance=100*float(quality[idx].mean()),mean_tokens=float(cost[idx].mean()),
          reference_performance=100*float(refq[idx].mean()),reference_mean_tokens=float(refc[idx].mean()),quality_delta_pp=summarize(qdelta,groups),
          token_saving=summarize(saving,groups),relative_cost_saving_pct=100*float(saving.mean()/refc[idx].mean()),downgrade_rate=float(np.mean(choice[idx]!=reference)),
          harmful_downgrade_rate=float(np.mean((choice[idx]!=reference)&(quality[idx]<refq[idx]))),action_counts=dict(Counter(choice[idx]))))
    qcells=[row['quality_delta_pp']['mean'] for row in rows];ccells=[row['relative_cost_saving_pct'] for row in rows];macro=dict(benchmark='Benchmark-equal macro',tasks=len(choice),
      performance=float(np.mean([row['performance'] for row in rows])),mean_tokens=float(np.mean([row['mean_tokens'] for row in rows])),
      reference_performance=float(np.mean([row['reference_performance'] for row in rows])),reference_mean_tokens=float(np.mean([row['reference_mean_tokens'] for row in rows])),
      quality_delta_pp=summarize(qcells,[row['benchmark'] for row in rows]),token_saving=summarize([row['token_saving']['mean'] for row in rows],[row['benchmark'] for row in rows]),
      relative_cost_saving_pct=float(np.mean(ccells)),relative_cost_saving_ci=summarize(ccells,[row['benchmark'] for row in rows]),
      aggregate_macro_token_saving_pct=100*(np.mean([row['reference_mean_tokens'] for row in rows])-np.mean([row['mean_tokens'] for row in rows]))/np.mean([row['reference_mean_tokens'] for row in rows]),
      downgrade_rate=float(np.mean([row['downgrade_rate'] for row in rows])),harmful_downgrade_rate=float(np.mean([row['harmful_downgrade_rate'] for row in rows])),
      action_counts=dict(sum((Counter(row['action_counts']) for row in rows),Counter())))
    return rows+[macro],quality,cost


def choose(lcb,predicted_cost,available,benchmarks,reference,actions):
    choice=np.full(len(lcb),reference,int)
    for i,benchmark in enumerate(benchmarks):
        valid=np.asarray(available[benchmark],bool)&(lcb[i]>=0)
        # Downgrade only when predicted cheaper; fallback otherwise.
        valid&=predicted_cost[i]<predicted_cost[i,reference]-1e-12;valid[reference]=True
        ids=np.flatnonzero(valid);choice[i]=min(ids,key=lambda action:(predicted_cost[i,action],0 if action==reference else 1,actions[action]))
    return choice


def oof_predictions(source,reference):
    x=vectorize(source['texts']);delta=source['quality']-source['quality'][:,reference:reference+1];cost=np.log1p(source['tokens']);w=weights(source)
    qpred={lam:np.full_like(delta,np.nan) for lam in Q_LAMBDAS};cpred={lam:np.full_like(cost,np.nan) for lam in C_LAMBDAS};folds=[]
    families=np.asarray(source['families'])
    for held_family in sorted(set(families)):
        train=np.flatnonzero(families!=held_family);held=np.flatnonzero(families==held_family)
        qfit=kr.fit_grid(x[train],delta[train],w[train]);pred=kr.predict_grid(qfit,x[held])
        for lam in Q_LAMBDAS:qpred[lam][held]=pred[str(lam)]
        for lam in C_LAMBDAS:
            cfit=fit_cost(x[train],np.expm1(cost[train]),w[train],lam);cpred[lam][held]=np.log1p(predict_cost(cfit,x[held]))
        folds.append(dict(held_family=held_family,training_families=sorted(set(families)-{held_family}),training_tasks=len(train),held_tasks=len(held)))
    if any(not np.isfinite(value).all() for value in qpred.values()) or any(not np.isfinite(value).all() for value in cpred.values()):raise ValueError('OOF predictions incomplete')
    return qpred,cpred,folds


def calibrated_lcb(source,pred,alpha,epsilon,reference):
    actual=source['quality']-source['quality'][:,reference:reference+1];families=np.asarray(source['families']);lcb=np.empty_like(pred)
    for held_family in sorted(set(families)):
        held=families==held_family;calibrate=~held;residual=actual[calibrate]-pred[calibrate]
        margin=np.quantile(residual,alpha,axis=0);lcb[held]=pred[held]+margin+epsilon
    lcb[:,reference]=0
    return lcb


def tune(source,actions,reference):
    qpred,cpred,folds=oof_predictions(source,reference);available=availability(source);rows=[];choices={}
    for qlam in Q_LAMBDAS:
        for clam in C_LAMBDAS:
            predicted_cost=np.expm1(cpred[clam])
            for alpha in ALPHAS:
                for epsilon in EPSILONS:
                    lcb=calibrated_lcb(source,qpred[qlam],alpha,epsilon,reference);choice=choose(lcb,predicted_cost,available,source['benchmarks'],reference,actions)
                    stats,_,_=policy_stats(source,choice,reference);macro=stats[-1];key=(qlam,clam,alpha,epsilon);choices[key]=choice
                    passed=macro['quality_delta_pp']['ci_low']>-1 and macro['relative_cost_saving_ci']['ci_low']>0
                    rows.append(dict(q_lambda=qlam,cost_lambda=clam,alpha=alpha,epsilon_pp=100*epsilon,source_performance=macro['performance'],
                      source_quality_delta_pp=macro['quality_delta_pp'],source_relative_cost_saving=macro['relative_cost_saving_ci'],source_mean_tokens=macro['mean_tokens'],
                      source_downgrade_rate=macro['downgrade_rate'],passes_source_gate=passed))
    passed=[row for row in rows if row['passes_source_gate']]
    if passed:
        selected=max(passed,key=lambda row:(row['source_relative_cost_saving']['mean'],row['source_quality_delta_pp']['mean'],-row['epsilon_pp'],-row['alpha'],row['q_lambda'],row['cost_lambda']))
        fallback=False
    else:
        selected=dict(q_lambda=max(Q_LAMBDAS),cost_lambda=max(C_LAMBDAS),alpha=min(ALPHAS),epsilon_pp=0.,source_performance=100*float(source['quality'][:,reference].mean()),
          source_quality_delta_pp=dict(mean=0.,ci_low=0.,ci_high=0.),source_relative_cost_saving=dict(mean=0.,ci_low=0.,ci_high=0.),source_mean_tokens=float(source['tokens'][:,reference].mean()),source_downgrade_rate=0.,passes_source_gate=False);fallback=True
    return selected,rows,qpred,folds,fallback


def report(summary,performance,fits):
    macro={row['policy']:row for row in performance if row['benchmark']=='Benchmark-equal macro'};router=macro['Safe-Downgrade Router'];ref=macro['Trace H2 Default'];rbf=macro['Existing RBF-k0']
    out=['# E16: Safe-Downgrade Router','',
      'Under the `Trace2Skill+H2+Default` strong default, E16 downgrades only when a source-trained one-sided quality margin deems a cheaper action safe. The outer target family is excluded from fitting, preprocessing, residual calibration, and hyperparameter selection; this result is still exploratory cross-family OOF on the already-viewed DEV, and the final TEST was not read.','',
      '## Main Results','',
      '| Policy | Performance | Δ quality [95% CI] | Mean tokens | Aggregate token saving | Benchmark-relative saving [95% CI] | Downgrade rate | Harmful downgrade |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for policy in ('Trace H2 Default','Safe-Downgrade Router','Existing RBF-k0','Uniform Random'):
        row=macro[policy];q=row['quality_delta_pp'];c=row['relative_cost_saving_ci']
        harmful='NA' if row['harmful_downgrade_rate'] is None else f"{100*row['harmful_downgrade_rate']:.2f}%"
        out.append(f"| {policy} | {row['performance']:.2f}% | {q['mean']:+.2f} [{q['ci_low']:+.2f}, {q['ci_high']:+.2f}] | {row['mean_tokens']:.2f} | {row['aggregate_macro_token_saving_pct']:+.2f}% | {c['mean']:+.2f}% [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}] | {100*row['downgrade_rate']:.2f}% | {harmful} |")
    out += ['',f"**Primary result: {'PASS' if summary['primary_success'] else 'FAIL'}.** The condition is that the Router's quality-delta 95% CI lower bound is strictly above −1 pp and the benchmark-relative token-saving CI lower bound is strictly above 0. Current values are **{router['quality_delta_pp']['ci_low']:+.2f} pp** and **{router['relative_cost_saving_ci']['ci_low']:+.2f}%**.",'',
      f"Existing RBF-k0 remains at {rbf['performance']:.2f}% / {rbf['mean_tokens']:.2f} tokens; Safe-Downgrade is {router['performance']:.2f}% / {router['mean_tokens']:.2f} tokens.",'',
      '## Per Benchmark','',
      '| Benchmark | Reference P / tokens | Router P / tokens | Δ quality | Relative saving | Downgrade | Selected actions |','|---|---:|---:|---:|---:|---:|---|']
    for benchmark in summary['benchmarks']:
        reference=next(row for row in performance if row['benchmark']==benchmark and row['policy']=='Trace H2 Default');row=next(row for row in performance if row['benchmark']==benchmark and row['policy']=='Safe-Downgrade Router')
        actions='; '.join(f"{key.replace('|',' / ')}:{value}" for key,value in row['action_counts_named'].items())
        out.append(f"| {benchmark} | {reference['performance']:.2f}% / {reference['mean_tokens']:.2f} | {row['performance']:.2f}% / {row['mean_tokens']:.2f} | {row['quality_delta_pp']['mean']:+.2f} pp | {row['relative_cost_saving_pct']:+.2f}% | {100*row['downgrade_rate']:.1f}% | {actions} |")
    out += ['', '## Source-only selection','', '| Held family | Selected q λ | cost λ | α | ε | Source gate | Target downgrade |','|---|---:|---:|---:|---:|---|---:|']
    for fit in fits:
        selected=fit['selected'];out.append(f"| {fit['held_family']} | {selected['q_lambda']} | {selected['cost_lambda']} | {selected['alpha']} | {selected['epsilon_pp']} pp | {'pass' if selected['passes_source_gate'] else 'fallback'} | {100*fit['target_downgrade_rate']:.1f}% |")
    out += ['',
      'The quality model is a task-text RBF predicting each action\'s quality delta relative to the Trace reference. The cost model is a source-only ridge predicting each action\'s `log(1+full-chain tokens)`. The lower margin for each source-family OOF task is built only from residuals of the other source families; a candidate action must also have predicted cost below the reference. If no action passes, the reference is used.','',
      '## Cost and Limitations','',
      '- The nine actions follow the E15 roster. If an action has any missing historical tokens on a benchmark, that action cannot be evaluated offline for the whole benchmark and is removed from the catalog; missingness is not exploited per task.',
      '- Cost is still a historical full-execution-chain token proxy, not dollars, wall time, or tool cost. k=0 has no extra probe cost.',
      '- Uniform Random mixes equally only within the evaluable catalog of the same benchmark; its value is an expectation, not another sampled execution.',
      '- DEV was viewed by earlier experiments, so this result cannot be called a locked confirmation.','',
      f'- Command: `{COMMAND}`. No new model calls or GPU.','',
      '![Safe-Downgrade quality and cost](safe_downgrade.svg)','']
    text='\n'.join(out).rstrip()+'\n';(R/'analysis.md').write_text(text);dated=DATED/'paper_router_e16_safe_downgrade_router_v1.md';dated.write_text(text.replace('(safe_downgrade.svg)','(paper_router_e16_safe_downgrade.svg)'));(DATED/'paper_router_e16_safe_downgrade.svg').write_bytes((R/'safe_downgrade.svg').read_bytes())


def figure(performance):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[row for row in performance if row['benchmark']=='Benchmark-equal macro'];fig,ax=plt.subplots(figsize=(8,5))
    style={'Trace H2 Default':('o','none','#111111'),'Safe-Downgrade Router':('o','#d62728','#d62728'),'Existing RBF-k0':('s','none','#1f77b4'),'Uniform Random':('^','none','#777777')}
    for row in rows:
        marker,face,edge=style[row['policy']];ax.scatter(row['mean_tokens'],row['performance'],marker=marker,s=110,facecolors=face,edgecolors=edge,linewidths=2,label=row['policy'])
    ax.set_xscale('log');ax.set_xlabel('Historical full execution tokens (benchmark-equal mean, log)');ax.set_ylabel('Performance (%)');ax.grid(alpha=.2);ax.legend(frameon=False)
    fig.savefig(R/'safe_downgrade.svg',bbox_inches='tight',metadata={'Date':None});plt.close(fig);path=R/'safe_downgrade.svg';path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


def run():
    if (D/'summary.json').exists():raise RuntimeError('immutable completed result exists')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(key)!='1':raise RuntimeError(key+' must be 1')
    if not e.io.read(E15/'summary.json')['e16_enabled']:raise RuntimeError('E15 gate is closed')
    started=time.time();D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True);DATED.mkdir(parents=True,exist_ok=True)
    actions,data,audit=prepare_data();reference=actions.index(REFERENCE);families=sorted({e.family(benchmark) for benchmark in data['train']});frozen=[];fits=[]
    for held_family in families:
        source=join([local for benchmark,local in data['train'].items() if e.family(benchmark)!=held_family]);targets=[(benchmark,local) for benchmark,local in data['validation'].items() if e.family(benchmark)==held_family]
        selected,tuning,qpred,inner_folds,fallback=tune(source,actions,reference);x=vectorize(source['texts']);w=weights(source);qfit=kr.fit_grid(x,source['quality']-source['quality'][:,reference:reference+1],w)
        cfit=fit_cost(x,source['tokens'],w,selected['cost_lambda']);residual=(source['quality']-source['quality'][:,reference:reference+1])-qpred[selected['q_lambda']]
        margins=np.quantile(residual,selected['alpha'],axis=0);margins[reference]=0
        folder=D/'private/fits'/e.io.key(held_family);fit=dict(held_family=held_family,source_families=sorted(set(source['families'])),source_tasks=len(source['tasks']),selected=selected,
          inner_folds=inner_folds,quality_model=qfit,cost_model=cfit,residual_margin=margins,fallback_selected=fallback,tuning=tuning)
        save(folder/'fit.json',fit);fit_path=folder/'fit.json';target_total=0;target_downgrade=0
        for benchmark,target in targets:
            tx=vectorize(target['texts']);q=kr.predict_grid(qfit,tx)[str(selected['q_lambda'])];lcb=q+margins+selected['epsilon_pp']/100;lcb[:,reference]=0
            predicted_cost=predict_cost(cfit,tx);available=availability(target);choice=choose(lcb,predicted_cost,available,target['benchmarks'],reference,actions)
            path=folder/(e.io.key(benchmark)+'_decisions.json');save(path,dict(benchmark=benchmark,held_family=held_family,tasks=target['tasks'],groups=target['groups'],choices=choice,
              predicted_quality_delta=q,predicted_lcb=lcb,predicted_tokens=predicted_cost,available_actions=available[benchmark],uses_target_outcomes=False))
            frozen.append(dict(benchmark=benchmark,family=held_family,path=str(path.relative_to(e.ROOT)),sha256=e.io.sha(path.read_bytes()),choices=choice));target_total+=len(choice);target_downgrade+=int(np.sum(choice!=reference))
        fits.append(dict(held_family=held_family,source_families=fit['source_families'],source_tasks=fit['source_tasks'],selected=selected,inner_folds=inner_folds,
          target_downgrade_rate=target_downgrade/target_total,path=str(fit_path.relative_to(e.ROOT)),sha256=e.io.sha(fit_path.read_bytes())))
    save(D/'frozen_manifest.json',dict(all_decisions_frozen_before_DEV_scoring=True,decisions=[{k:v for k,v in row.items() if k!='choices'} for row in frozen],fits=fits))
    performance=[];private=[];choice_by_benchmark={row['benchmark']:np.asarray(row['choices'],int) for row in frozen}
    e15=e.io.read(E15/'summary.json');e15_rbf={row['benchmark']:row for row in e.io.read(E15/'private/vectors.json')['rbf']}
    for benchmark,target in data['validation'].items():
        available=availability(target)[benchmark];n=len(target['tasks']);policies={'Trace H2 Default':np.full(n,reference,int),'Safe-Downgrade Router':choice_by_benchmark[benchmark],
          'Existing RBF-k0':np.asarray(e15_rbf[benchmark]['choices'],int)}
        # Equal-weight expected random value is represented by a deterministic
        # per-task expected quality/cost row and has no action choice.
        for policy,choice in policies.items():
            rows,q,c=policy_stats(target,choice,reference);row=rows[0];row.update(policy=policy,action_counts_named={actions[int(k)]:v for k,v in row['action_counts'].items()});performance.append(row)
            private.append(dict(benchmark=benchmark,policy=policy,tasks=target['tasks'],groups=target['groups'],choices=choice,quality=q,tokens=c))
        ids=np.flatnonzero(available);quality=target['quality'][:,ids].mean(1);cost=target['tokens'][:,ids].mean(1);refq=target['quality'][:,reference];refc=target['tokens'][:,reference]
        groups=target['groups'];qdelta=100*(quality-refq);saving=refc-cost
        performance.append(dict(benchmark=benchmark,policy='Uniform Random',tasks=n,performance=100*float(quality.mean()),mean_tokens=float(cost.mean()),reference_performance=100*float(refq.mean()),reference_mean_tokens=float(refc.mean()),
          quality_delta_pp=summarize(qdelta,groups),token_saving=summarize(saving,groups),relative_cost_saving_pct=100*float(saving.mean()/refc.mean()),downgrade_rate=1-1/len(ids),harmful_downgrade_rate=float(np.nan),
          action_counts=dict(),action_counts_named={action:1/len(ids) for action in np.asarray(actions)[ids]}));private.append(dict(benchmark=benchmark,policy='Uniform Random',tasks=target['tasks'],groups=groups,choices=None,quality=quality,tokens=cost))
    for policy in ('Trace H2 Default','Safe-Downgrade Router','Existing RBF-k0','Uniform Random'):
        cells=[row for row in performance if row['policy']==policy];mean_tokens=np.mean([row['mean_tokens'] for row in cells]);ref_tokens=np.mean([row['reference_mean_tokens'] for row in cells]);relative=[row['relative_cost_saving_pct'] for row in cells]
        performance.append(dict(benchmark='Benchmark-equal macro',policy=policy,tasks=sum(row['tasks'] for row in cells),performance=float(np.mean([row['performance'] for row in cells])),mean_tokens=float(mean_tokens),
          reference_performance=float(np.mean([row['reference_performance'] for row in cells])),reference_mean_tokens=float(ref_tokens),quality_delta_pp=summarize([row['quality_delta_pp']['mean'] for row in cells],[row['benchmark'] for row in cells]),
          token_saving=summarize([row['token_saving']['mean'] for row in cells],[row['benchmark'] for row in cells]),relative_cost_saving_pct=float(np.mean(relative)),relative_cost_saving_ci=summarize(relative,[row['benchmark'] for row in cells]),
          aggregate_macro_token_saving_pct=100*(ref_tokens-mean_tokens)/ref_tokens,downgrade_rate=float(np.mean([row['downgrade_rate'] for row in cells])),
          harmful_downgrade_rate=None if policy=='Uniform Random' else float(np.mean([row['harmful_downgrade_rate'] for row in cells])),action_counts=dict(sum((Counter(row['action_counts']) for row in cells),Counter()))))
    save(D/'performance.json',performance);save(D/'private/vectors.json',private);save(D/'fit_manifest.json',fits)
    router=next(row for row in performance if row['benchmark']=='Benchmark-equal macro' and row['policy']=='Safe-Downgrade Router');success=router['quality_delta_pp']['ci_low']>-1 and router['relative_cost_saving_ci']['ci_low']>0
    code_paths=[Path(__file__),e.ROOT/'paper_router/code/e08_learning.py',e.ROOT/'paper_router/code/e08_two_high.py',e.ROOT/'paper_router/code/e03_statistics.py']
    protocol=dict(version=VERSION,date='2026-09-11',command=COMMAND,reference=REFERENCE,actions=actions,quality_model='RBF on task text and action-relative quality',
      cost_model='Per-action ridge on task text and log1p full-chain tokens; missing training targets excluded action-wise',q_lambdas=Q_LAMBDAS,cost_lambdas=C_LAMBDAS,alphas=ALPHAS,epsilon_pp=[100*x for x in EPSILONS],
      residual_calibration='For each source OOF family, lower residual quantile from other source families only; full source OOF residual for final outer-target model',
      selection='Among source OOF candidates passing the same -1pp quality-LCB and positive saving-LCB gate, maximize benchmark-relative saving; otherwise reference fallback',
      target_catalog='Exclude an action for an entire benchmark if any target historical cost is unavailable; outcome-independent coverage rule, no per-task missingness feature',
      primary='Target outer-OOF quality delta 95% benchmark-bootstrap lower bound > -1pp and relative-token-saving lower bound >0',
      seed=42,split_seed=42,bootstrap_seed=42,bootstrap_samples=BOOTSTRAP,cost_scope='historical full-chain tokens; k0 has no probe',data_scope='previously inspected DEV; final TEST locked',
      code_sha256={str(path.relative_to(e.ROOT)):e.io.sha(path.read_bytes()) for path in code_paths},DEV_outcomes_evaluated=True,final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    save(D/'protocol.json',protocol);save(D/'candidate_manifest.json',dict(actions=actions,reference=REFERENCE));save(D/'source_manifest.json',dict(source_sha256={str(path.relative_to(e.ROOT)):e.io.sha(path.read_bytes()) for path in (E15/'summary.json',HIGH/'candidate_manifest.json',HIGH/'private/high.json',HIGH/'eligibility.json')},final_TEST_read=False))
    save(D/'default_config_snapshots.json',e.io.read(HIGH/'default_config_snapshots.json'));save(D/'qwen_runtime_config.json',e.io.read(HIGH/'qwen_runtime_config.json'))
    summary=dict(status='completed_source_only_outer_family_DEV',benchmarks=sorted(data['validation']),families=families,tasks=sum(len(local['tasks']) for local in data['validation'].values()),actions=len(actions),
      primary_success=success,router=router,fit_count=len(fits),elapsed_seconds=time.time()-started,DEV_outcomes_evaluated=True,final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    save(D/'summary.json',summary);save(D/'validation.json',dict(outer_target_family_excluded=True,source_family_OOF_tuning=True,cross_family_residual_calibration=True,benchmark_level_missing_catalog=True,
      all_decisions_frozen_before_DEV_scoring=True,primary_success=success,final_TEST_evaluated=False,new_model_calls=0,gpu_count=0))
    figure(performance);report(summary,performance,fits);print(json.dumps(serial(summary),ensure_ascii=False))


if __name__=='__main__':run()
