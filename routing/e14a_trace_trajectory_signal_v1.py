"""E14A: can one Trace2Skill-H1 trajectory predict stable Skill exceptions?

Primary evidence is nested leave-one-family-out on router TRAIN tasks.  The
held family is absent from fitting, preprocessing, and hyperparameter choice.
This diagnostic does not execute an override policy and never reads TEST.
"""
from __future__ import annotations

from collections import defaultdict
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e03_features import vectorize
from paper_router.code.e05_features import (RESOURCE_FEATURES, TELEMETRY_FEATURES,
    digest, sanitize_probe, features_from_visible, feature_registry)
from paper_router.code.e05_learning import fit_preprocessor, transform_features
from paper_router.code.e11_skill_router_v1 import _slice
from paper_router.code.e13_selective_skill_override_v1 import attach_repeats, repeat_bank


VERSION='trace_trajectory_signal_v1'
D=e.io.RESULTS_DIR/'E14A'/VERSION
R=e.ROOT/'paper_router/report/E14A'/VERSION
DATED=e.ROOT/'paper_router/report/dated/20260911'
CORE=e.io.RESULTS_DIR/'E03/core_records.jsonl.gz'
PARENT13=e.io.RESULTS_DIR/'E13/selective_skill_override_v1'
PROBE_ACTION='Qwen|H1|trace2skill|Default'
LAMBDAS=(.01,.1,1.,10.,100.)
VIEWS=('text_only','trajectory_only','text_plus_structured','text_plus_shuffled')
COMMAND=('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache '
  'MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python -m paper_router.code.e14a_trace_trajectory_signal_v1')


def serial(x):
    if isinstance(x,np.ndarray):return serial(x.tolist())
    if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [serial(v) for v in x]
    if isinstance(x,(np.integer,np.bool_)):return x.item()
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


def save(path,x):e.io.save(path,serial(x))


def trace_probes(core_rows):
    selected=[r for r in core_rows if r.get('regime')=='main_Default' and r['model']=='Qwen'
      and r['harness']=='H1' and r['skill']=='trace2skill' and r['split']=='train']
    bank={};coverage=defaultdict(lambda:defaultdict(int));source_lines=[]
    for row in selected:
        key=row['benchmark'],row['split'],row['task_id'],int(row['repeat'])
        if key in bank:raise ValueError('duplicate Trace H1 probe')
        path=e.ROOT/row['source'];raw_bytes=path.read_bytes()
        if digest(raw_bytes)!=row['source_sha256']:raise ValueError('Trace probe source SHA mismatch')
        raw=json.loads(raw_bytes);sidecars={};provenance=[]
        names=(['base_solution.py'] if row['benchmark']=='Spreadsheet' else
          ['conversation.json'] if row['benchmark'] in {'Hotpot Context','Hotpot FullWiki','LiveMath','SQuAD','SimpleQA'} else [])
        for name in names:
            adjacent=path.parent/name
            if adjacent.is_file():
                content=adjacent.read_bytes();sidecars[name]=json.loads(content) if name.endswith('.json') else content.decode()
                provenance.append(dict(path=str(adjacent.relative_to(e.ROOT)),sha256=digest(content)))
            else:provenance.append(dict(path=str(adjacent.relative_to(e.ROOT)),status='unavailable'))
        visible=sanitize_probe(row['benchmark'],raw,sidecars,expected_skill='trace2skill')
        feat=features_from_visible(visible)
        bank[key]=dict(benchmark=row['benchmark'],split=row['split'],task_id=row['task_id'],repeat=row['repeat'],
          canonical_group=row['canonical_group'],source=row['source'],source_sha256=row['source_sha256'],sidecars=provenance,**feat)
        coverage[row['benchmark']][row['split']]+=1;coverage[row['benchmark']]['records']+=1
        source_lines.append((row['source'],row['source_sha256'],provenance))
    expected={(b,s,t,r) for b,s,t,_ in bank for r in (1,2,3)}
    if set(bank)!=expected:raise ValueError('Trace H1 roster is not complete across repeats')
    return bank,dict(action=PROBE_ACTION,records=len(bank),tasks=len({(b,s,t) for b,s,t,_ in bank}),
      coverage={b:dict(v) for b,v in coverage.items()},source_manifest_sha256=hashlib.sha256(json.dumps(sorted(source_lines),sort_keys=True).encode()).hexdigest())


def trajectory_vector(probe):
    registry={r['name']:r['recommended_transform'] for r in feature_registry()['features']};values=[]
    for group,keys in (('resource_features',RESOURCE_FEATURES),('telemetry_features',TELEMETRY_FEATURES)):
        for key in keys:
            value=probe[group].get(key)
            values.append(np.nan if value is None else np.log1p(value) if registry[key]=='log1p' else float(value))
    return np.asarray(values,float)


def trace_feature_registry():
    registry=feature_registry()
    registry['version']='e14a-trace-h1-visible-v1'
    registry['probe']=dict(model='Qwen',harness='H1',skill='trace2skill',
      budget='Default',regime='main_Default')
    return registry


def observation_data(base,probe_bank):
    text=vectorize(base['texts']);tx=[];tr=[];labels=[];gain=[];tasks=[];groups=[];families=[];benchmarks=[];repeats=[];sources=[]
    for i,task in enumerate(base['original_tasks']):
        for repeat in (1,2,3):
            p=probe_bank[base['benchmark'],'train',task,repeat]
            if p['canonical_group']!=base['groups'][i]:raise ValueError('probe group mismatch')
            tx.append(text[i]);tr.append(trajectory_vector(p));labels.append(base['stable_advantage'][i]);gain.append(base['positive_stable_gain'][i])
            tasks.append(base['benchmark']+'::'+task);groups.append(base['groups'][i]);families.append(base['family']);benchmarks.append(base['benchmark']);repeats.append(repeat)
            sources.append(dict(source=p['source'],sha256=p['source_sha256'],sidecars=p['sidecars']))
    return dict(text=np.asarray(tx),trajectory=np.asarray(tr),stable_advantage=np.asarray(labels),gain=np.asarray(gain),
      tasks=tasks,groups=groups,families=families,benchmarks=benchmarks,repeats=np.asarray(repeats),sources=sources)


def take(data,idx):
    idx=np.asarray(idx,int);out={}
    for k,v in data.items():out[k]=v[idx] if isinstance(v,np.ndarray) else [v[i] for i in idx]
    return out


def combine(parts):
    out={}
    for k in parts[0]:out[k]=np.concatenate([p[k] for p in parts]) if isinstance(parts[0][k],np.ndarray) else sum((p[k] for p in parts),[])
    return out


def features(data,view,shuffled=None):
    trajectory=data['trajectory'] if shuffled is None else shuffled
    if view=='text_only':return data['text']
    if view=='trajectory_only':return trajectory
    return np.column_stack((data['text'],trajectory))


def weights(data):return (.05+np.asarray(data['gain'],float))/3


def fit_ridge(x,y,w,lam):
    pp=fit_preprocessor(x,list(range(x.shape[1])),w);z=transform_features(pp,x)
    mean=np.average(z,axis=0,weights=w);scale=np.sqrt(np.average((z-mean)**2,axis=0,weights=w));scale[scale<1e-12]=1
    design=np.column_stack((np.ones(len(z)),(z-mean)/scale));root=np.sqrt(w)[:,None];reg=np.eye(design.shape[1]);reg[0,0]=0
    coef=np.linalg.solve((design*root).T@(design*root)+lam*reg,(design*root).T@(y*root))
    return dict(preprocessor=pp,mean=mean,scale=scale,coefficient=coef,lambda_=lam)


def predict(model,x):
    z=transform_features(model['preprocessor'],x);design=np.column_stack((np.ones(len(z)),(z-model['mean'])/model['scale']))
    return design@model['coefficient']


def binary_metrics(label,score,sample_weight,gain):
    label=np.asarray(label,bool);score=np.asarray(score,float);w=np.asarray(sample_weight,float);gain=np.asarray(gain,float)
    if not label.any() or label.all():return dict(auprc=None,auroc=None,prevalence=float(np.average(label,weights=w)),gain_weighted_auprc=None,gain_recall_at_10pct=None,positive_recall_at_10pct=None,selected_fraction_at_10pct=None)
    def ap(local_weight):
        total=local_weight[label].sum();value=0.;tp=fp=0.
        for s in sorted(set(score),reverse=True):
            ix=score==s;old=tp;tp+=local_weight[ix&label].sum();fp+=local_weight[ix&~label].sum()
            value+=(tp/(tp+fp))*(tp-old)/total
        return float(value)
    pos=w[label].sum();neg=w[~label].sum();wins=0.;lower_neg=0.
    for s in sorted(set(score)):
        ix=score==s;pw=w[ix&label].sum();nw=w[ix&~label].sum();wins+=pw*(lower_neg+.5*nw);lower_neg+=nw
    threshold=float(np.quantile(score,.9));selected=score>=threshold
    return dict(auprc=ap(w),auroc=float(wins/(pos*neg)),prevalence=float(pos/w.sum()),
      gain_weighted_auprc=ap(w*(.05+gain)),gain_recall_at_10pct=float(gain[selected].sum()/gain.sum()) if gain.sum()>0 else None,
      positive_recall_at_10pct=float(w[selected&label].sum()/pos),selected_fraction_at_10pct=float(w[selected].sum()/w.sum()))


def shuffled_trajectory(data,seed=42):
    out=np.empty_like(data['trajectory']);mapping=[];rng=np.random.default_rng(seed)
    b=np.asarray(data['benchmarks']);r=np.asarray(data['repeats'])
    for benchmark in sorted(set(b)):
        for repeat in (1,2,3):
            idx=np.flatnonzero((b==benchmark)&(r==repeat));order=rng.permutation(idx)
            # A random cyclic derangement keeps benchmark/repeat fixed while
            # ensuring the control never retains the task's own trajectory.
            source=np.roll(order,1) if len(order)>1 else order
            out[order]=data['trajectory'][source]
            mapping.extend(dict(target=int(i),source=int(j),benchmark=benchmark,repeat=repeat,
              different_task=bool(i!=j)) for i,j in zip(order,source))
    return out,mapping


def view_score(data,pred):
    label=data['gain']>0;score=np.asarray(pred).max(1);return binary_metrics(label,score,np.ones(len(label))/3,data['gain'])


def tune_lambda(all_data,source_families,view):
    scores={lam:[] for lam in LAMBDAS};folds=[]
    for held in source_families:
        tr=np.flatnonzero(~np.isin(all_data['families'],[held]) & np.isin(all_data['families'],source_families))
        va=np.flatnonzero(np.isin(all_data['families'],[held]));bank=take(all_data,tr);target=take(all_data,va)
        if set(bank['groups'])&set(target['groups']):raise ValueError('inner group leakage')
        for lam in LAMBDAS:
            model=fit_ridge(features(bank,view),bank['stable_advantage'],weights(bank),lam);pred=predict(model,features(target,view))
            for benchmark in sorted(set(target['benchmarks'])):
                ix=np.flatnonzero(np.asarray(target['benchmarks'])==benchmark);metric=view_score(take(target,ix),pred[ix])['gain_weighted_auprc']
                if metric is not None:scores[lam].append(metric)
        folds.append(dict(held_family=held,train_families=sorted(set(source_families)-{held}),validation_family=held,
          training_tasks=len(set(bank['tasks'])),validation_tasks=len(set(target['tasks'])),disjoint_groups=True))
    rows=[dict(lambda_=lam,source_oof_gain_weighted_auprc=float(np.mean(v))) for lam,v in scores.items()]
    best=max(rows,key=lambda x:(x['source_oof_gain_weighted_auprc'],x['lambda_']))
    return best['lambda_'],rows,folds


def macro_rows(rows):
    result=list(rows)
    for view in VIEWS:
        cells=[r for r in rows if r['view']==view]
        result.append(dict(view=view,benchmark='Benchmark-equal macro',tasks=sum(r['tasks'] for r in cells),observations=sum(r['observations'] for r in cells),
          **{k:float(np.mean([r[k] for r in cells if r[k] is not None])) if any(r[k] is not None for r in cells) else None for k in ('auprc','auroc','prevalence','gain_weighted_auprc','gain_recall_at_10pct','positive_recall_at_10pct','selected_fraction_at_10pct')}))
    return result


def report(summary,metrics,contrasts,fits):
    macro={r['view']:r for r in metrics if r['benchmark']=='Benchmark-equal macro'}
    out=['# E14A: Trace2Skill-H1 Trajectory Signal for Stable Skill Exceptions','',
      'E14A answers only whether a single `Trace2Skill+H1+Default` trajectory carries stable-exception predictive information beyond the task text. Main results come from nested leave-one-family-out on router TRAIN; no override Router is trained or evaluated, and no DEV/TEST outcome is read.','',
      '## Main Results: cross-family OOF','',
      '| Input | AUPRC | AUROC | Gain-weighted AUPRC | Gain recall @ top 10% | Selected fraction |','|---|---:|---:|---:|---:|---:|']
    labels={'text_only':'Text only','trajectory_only':'Trajectory only','text_plus_structured':'Text + structured trajectory','text_plus_shuffled':'Text + shuffled trajectory'}
    f=lambda x:'NA' if x is None else f'{100*x:.2f}%'
    for view in VIEWS:
        r=macro[view];out.append(f"| {labels[view]} | {f(r['auprc'])} | {f(r['auroc'])} | {f(r['gain_weighted_auprc'])} | {f(r['gain_recall_at_10pct'])} | {f(r['selected_fraction_at_10pct'])} |")
    out += ['', '### Primary signal contrasts','', '| Contrast | AUPRC Δ [95% CI] | Gate |','|---|---:|---|']
    for c in contrasts:out.append(f"| {labels[c['left']]} − {labels[c['right']]} | {100*c['mean']:+.2f} pp [{100*c['ci_low']:+.2f}, {100*c['ci_high']:+.2f}] | {'pass' if c['ci_low']>0 else 'fail'} |")
    out += ['', f"**E14B gate: {'PASS, selective override may start' if summary['e14b_enabled'] else 'FAIL, Router not started'}.** The gate requires the benchmark-bootstrap 95% CI lower bounds of Text+structured AUPRC vs both Text-only and shuffled to be above 0, and macro AUROC > 0.5.",'',
      '## Per Benchmark','', '| Benchmark | Positive prevalence | Text AUPRC | Trajectory AUPRC | Text+trajectory AUPRC | Shuffled AUPRC |','|---|---:|---:|---:|---:|---:|']
    for b in summary['benchmarks']:
        by={r['view']:r for r in metrics if r['benchmark']==b};out.append(f"| {b} | {f(by['text_only']['prevalence'])} | {f(by['text_only']['auprc'])} | {f(by['trajectory_only']['auprc'])} | {f(by['text_plus_structured']['auprc'])} | {f(by['text_plus_shuffled']['auprc'])} |")
    out += ['', '## Conclusions','',
      f"Stable-positive prevalence is **{f(macro['text_only']['prevalence'])}**. The Trajectory-only AUPRC point estimate is **{f(macro['trajectory_only']['auprc'])}**, slightly above text-only **{f(macro['text_only']['auprc'])}**, but its AUROC is **{f(macro['trajectory_only']['auroc'])}**, close to random ranking. Text+structured is below text-only and essentially equal to the strict-derangement shuffled control.",
      '',
      'Therefore the current 20 structured H1 fields provide no task-specific stable-exception signal that reproduces across families. This conclusion covers only this structured representation and a single H1 probe; it does not imply that raw trajectory semantics or other skill-content retrieval can never work. Per the frozen gate, E14B is stopped: k is not increased and the classifier is not swapped on the same data.','',
      '## Nested protocol','', '| Outer held family | Source families | Text λ | Trajectory λ | Combined λ |','|---|---|---:|---:|---:|']
    for x in fits:out.append(f"| {x['held_family']} | {', '.join(x['source_families'])} | {x['selected_lambda']['text_only']} | {x['selected_lambda']['trajectory_only']} | {x['selected_lambda']['text_plus_structured']} |")
    out += ['', 'Each held family is fully excluded from fitting, preprocessing, and λ selection; λ is chosen by a further leave-one-family-out within the remaining source families using gain-weighted AUPRC. The three H1 trajectories of a task are three single-observation views, each with task weight 1/3; they are not counted as three independent tasks.','',
      '## Features and Shuffled Control','',
      '- Structured trajectory: 5 resource fields and 15 online-visible telemetry fields; TRAIN-only median imputation plus a missingness mask.',
      '- Feature construction does not read H1 score, evaluation, gold, grader, H2 outcome, other repeats, or future trajectories; H2 repeat outcomes are used only to build the supervision target.',
      '- Shuffled control: keeps task text fixed and randomly permutes trajectories within the same benchmark and repeat; uses the real combined model and the same λ, changing only the held-family input pairing.',
      '- There is currently no frozen, allowed trajectory embedding, so the embedding condition is marked unavailable; no ad hoc embedding was trained.','',
      '## Configuration and Limitations','',f'- Command: `{COMMAND}`.',
      '- Model: gain-weighted multi-output ridge predicting the E13 cross-fitted stable advantage of the three alternatives over Trace; the diagnostic score is the maximum predicted advantage.',
      '- Main sample: Qwen router TRAIN canonical tasks; six benchmarks, five families; three single-trajectory Trace H1 views per task.',
      '- AUPRC/AUROC are exception-detection metrics and do not represent final Router performance. E14B is allowed only if the gate passes.',
      '- No new model calls or GPU; neither the final TEST nor E13 DEV outcomes were used for the main diagnostic.','',
      '## Audit','',
      'The independent audit replays all 2,373 Trace H1 raw sources, stable labels, outer predictions, shuffles, and metrics; final status in `independent_validation.json`.','',
      '![E14A signal metrics](signal_metrics.svg)','', '![E14A per benchmark](per_benchmark_auprc.svg)','']
    text='\n'.join(out).rstrip()+'\n';(R/'analysis.md').write_text(text)
    dated=DATED/'paper_router_e14a_trace_trajectory_signal_v1.md';dated.write_text(text.replace('(signal_metrics.svg)','(paper_router_e14a_signal_metrics.svg)').replace('(per_benchmark_auprc.svg)','(paper_router_e14a_per_benchmark_auprc.svg)'))
    for src,dst in [('signal_metrics.svg','paper_router_e14a_signal_metrics.svg'),('per_benchmark_auprc.svg','paper_router_e14a_per_benchmark_auprc.svg')]:
        (DATED/dst).write_bytes((R/src).read_bytes())


def figures(summary,metrics):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    macro={r['view']:r for r in metrics if r['benchmark']=='Benchmark-equal macro'};x=np.arange(4)
    fig,ax=plt.subplots(figsize=(8,4));w=.24
    for j,(key,label) in enumerate([('auprc','AUPRC'),('auroc','AUROC'),('gain_weighted_auprc','Gain-weighted AUPRC')]):ax.bar(x+(j-1)*w,[100*macro[v][key] for v in VIEWS],w,label=label)
    ax.set_xticks(x,['Text','Trajectory','Text+trajectory','Shuffled'],rotation=15);ax.set_ylabel('Metric (%)');ax.legend(frameon=False)
    fig.savefig(R/'signal_metrics.svg',bbox_inches='tight',metadata={'Date':None});plt.close(fig)
    benches=summary['benchmarks'];fig,ax=plt.subplots(figsize=(10,4));x=np.arange(len(benches));w=.2
    for j,v in enumerate(VIEWS):ax.bar(x+(j-1.5)*w,[100*next(r['auprc'] for r in metrics if r['benchmark']==b and r['view']==v) for b in benches],w,label=v)
    ax.set_xticks(x,benches,rotation=20,ha='right');ax.set_ylabel('AUPRC (%)');ax.legend(frameon=False,fontsize=8)
    fig.savefig(R/'per_benchmark_auprc.svg',bbox_inches='tight',metadata={'Date':None});plt.close(fig)
    for p in (R/'signal_metrics.svg',R/'per_benchmark_auprc.svg'):p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')


def run():
    if (D/'summary.json').exists():raise RuntimeError('Immutable completed result exists')
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(k)!='1':raise RuntimeError(k+' must be 1')
    started=time.time();D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True);DATED.mkdir(parents=True,exist_ok=True)
    portfolios,text_bank,_,audit=e.load_inputs();benchmarks=e.io.read(PARENT13/'summary.json')['benchmarks'];selected={p['manifest']['benchmark']:p for p in portfolios if p['scope']=='qwen_main' and p['manifest']['benchmark'] in benchmarks}
    core=[row for row in read_gz(CORE) if row['benchmark'] in benchmarks]
    probes,probe_audit=trace_probes(core);repeat=repeat_bank();by_benchmark={}
    for b in benchmarks:
        base=attach_repeats(_slice(selected[b],text_bank,'train'),'train',repeat);by_benchmark[b]=observation_data(base,probes)
    all_data=combine([by_benchmark[b] for b in benchmarks]);families=sorted(set(all_data['families']));outer_predictions={v:np.full((len(all_data['tasks']),3),np.nan) for v in VIEWS};fits=[];shuffle_maps=[]
    for held in families:
        source=sorted(set(families)-{held});tr=np.flatnonzero(~np.isin(all_data['families'],[held]));te=np.flatnonzero(np.isin(all_data['families'],[held]));bank_data=take(all_data,tr);target=take(all_data,te)
        selected_lambda={};tuning={};inner_folds=None;models={}
        for view in ('text_only','trajectory_only','text_plus_structured'):
            lam,rows,folds=tune_lambda(all_data,source,view);selected_lambda[view]=lam;tuning[view]=rows;inner_folds=folds
            model=fit_ridge(features(bank_data,view),bank_data['stable_advantage'],weights(bank_data),lam);models[view]=model;outer_predictions[view][te]=predict(model,features(target,view))
        shuffled,mapping=shuffled_trajectory(target,42);outer_predictions['text_plus_shuffled'][te]=predict(models['text_plus_structured'],features(target,'text_plus_structured',shuffled));shuffle_maps.extend(dict(held_family=held,**x) for x in mapping)
        fit=dict(held_family=held,source_families=source,source_tasks=len(set(bank_data['tasks'])),target_tasks=len(set(target['tasks'])),selected_lambda=selected_lambda,tuning=tuning,inner_folds=inner_folds,models=models)
        folder=D/'private/fits'/e.io.key(held);save(folder/'fit.json',fit);path=folder/'fit.json';fits.append(dict(held_family=held,source_families=source,source_tasks=fit['source_tasks'],target_tasks=fit['target_tasks'],selected_lambda=selected_lambda,tuning=tuning,inner_folds=inner_folds,path=str(path.relative_to(e.ROOT)),sha256=e.io.sha(path.read_bytes())))
    if any(not np.isfinite(x).all() for x in outer_predictions.values()):raise ValueError('incomplete outer OOF prediction')
    save(D/'fit_manifest.json',dict(fits=fits,all_outer_predictions_frozen_before_metric_computation=True))
    metrics=[]
    for b in benchmarks:
        ix=np.flatnonzero(np.asarray(all_data['benchmarks'])==b);local=take(all_data,ix)
        for view in VIEWS:metrics.append(dict(view=view,benchmark=b,tasks=len(set(local['tasks'])),observations=len(ix),**view_score(local,outer_predictions[view][ix])))
    metrics=macro_rows(metrics);macro={r['view']:r for r in metrics if r['benchmark']=='Benchmark-equal macro'};contrasts=[]
    for right in ('text_only','text_plus_shuffled'):
        vals=[]
        for b in benchmarks:
            left=next(r['auprc'] for r in metrics if r['benchmark']==b and r['view']=='text_plus_structured');base=next(r['auprc'] for r in metrics if r['benchmark']==b and r['view']==right);vals.append(left-base)
        contrasts.append(dict(left='text_plus_structured',right=right,metric='auprc',**paired_difference(vals,benchmarks)))
    e14b=all(c['ci_low']>0 for c in contrasts) and macro['text_plus_structured']['auroc']>.5
    code_paths=[Path(__file__),e.ROOT/'paper_router/code/e05_features.py',e.ROOT/'paper_router/code/e05_learning.py',
      e.ROOT/'paper_router/code/e03_features.py',e.ROOT/'paper_router/code/e03_statistics.py',
      e.ROOT/'paper_router/code/e11_skill_router_v1.py',e.ROOT/'paper_router/code/e13_selective_skill_override_v1.py']
    protocol=dict(version=VERSION,date='2026-09-11',command=COMMAND,seed=42,split_seed=42,bootstrap_seed=42,bootstrap_samples=2000,
      question='Does one legal Trace2Skill H1 trajectory predict cross-fitted stable Skill exceptions beyond text?',probe_action=PROBE_ACTION,k=1,
      stable_target=e.io.read(PARENT13/'protocol.json')['stable_label'],views=list(VIEWS),structured_features=dict(resource=list(RESOURCE_FEATURES),telemetry=list(TELEMETRY_FEATURES)),
      model='Gain-weighted multi-output ridge on continuous per-alternative stable advantage',gain_weight='.05 + max positive stable advantage; each of three trajectory views receives one-third task weight',
      outer='Leave one family out on TRAIN tasks; held family absent from preprocessing, fit, and lambda selection',inner='Leave one remaining source family out; select lambda by benchmark-equal gain-weighted AUPRC',
      shuffled='Within held benchmark and repeat; text fixed; label-free seed 42 permutation; same real combined model/lambda',
      e14b_gate='Combined AUPRC minus text and shuffled: both 95% benchmark-bootstrap lower bounds >0; combined macro AUROC >0.5',
      trajectory_embedding='unavailable; no frozen legal embedding',
      code_sha256={str(path.relative_to(e.ROOT)):e.io.sha(path.read_bytes()) for path in code_paths},
      final_TEST_evaluated=False,DEV_outcomes_evaluated=False,new_model_calls=0,gpu_count=0)
    save(D/'protocol.json',protocol);save(D/'feature_registry.json',trace_feature_registry());save(D/'probe_audit.json',probe_audit);save(D/'performance.json',metrics);save(D/'contrasts.json',contrasts)
    save(D/'availability.json',dict(text='complete',structured_trajectory='complete',trajectory_embedding='unavailable: no frozen decision-time embedding',E14B='enabled' if e14b else 'blocked_by_signal_gate'))
    save(D/'private/vectors.json',dict(tasks=all_data['tasks'],groups=all_data['groups'],families=all_data['families'],benchmarks=all_data['benchmarks'],repeats=all_data['repeats'],gain=all_data['gain'],stable_advantage=all_data['stable_advantage'],outer_predictions=outer_predictions,probe_sources=all_data['sources'],shuffle_mapping=shuffle_maps))
    save(D/'source_manifest.json',dict(source_sha256={str(p.relative_to(e.ROOT)):e.io.sha(p.read_bytes()) for p in (CORE,PARENT13/'protocol.json',PARENT13/'summary.json')},protected_TEST_read=False,DEV_outcomes_read=False))
    save(D/'default_config_snapshots.json',e.io.read(PARENT13/'default_config_snapshots.json'));save(D/'qwen_runtime_config.json',e.io.read(PARENT13/'qwen_runtime_config.json'))
    summary=dict(status='completed_TRAIN_outer_OOF',benchmarks=benchmarks,families=families,tasks=len(set(all_data['tasks'])),single_trajectory_observations=len(all_data['tasks']),
      macro_metrics=macro,primary_contrasts=contrasts,e14b_enabled=e14b,elapsed_seconds=time.time()-started,final_TEST_evaluated=False,DEV_outcomes_evaluated=False,new_model_calls=0,gpu_count=0)
    save(D/'summary.json',summary);save(D/'validation.json',dict(trace_h1_sources_sha_verified=True,stable_targets_cross_fitted=True,outer_family_excluded=True,inner_family_selection=True,
      shuffled_within_benchmark_repeat=True,task_weight_split_across_three_views=True,evaluator_fields_prohibited=True,final_TEST_evaluated=False,DEV_outcomes_evaluated=False,new_model_calls=0))
    figures(summary,metrics);report(summary,metrics,contrasts,fits);print(json.dumps(serial(summary),ensure_ascii=False))


def refresh():
    s=e.io.read(D/'summary.json');m=e.io.read(D/'performance.json');figures(s,m);report(s,m,e.io.read(D/'contrasts.json'),e.io.read(D/'fit_manifest.json')['fits'])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--refresh-report',action='store_true');args=ap.parse_args();refresh() if args.refresh_report else run()
