"""E17 Stage B historical locked replay after prospective execution was waived.

This experiment evaluates six policies on held-family validation records.  It
does not execute a live sequential policy and therefore cannot establish a
prospective deployment claim.  Restart accounting is H1 + full independent H2.
"""
from __future__ import annotations

from collections import defaultdict
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.cost_audit import extract_measurements
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e03_features import vectorize
from paper_router.code.e05_features import digest, sanitize_probe, features_from_visible
from paper_router.code.e17_restricted_escalation_stage_a import (
    CORE, _sidecars, mechanism_vector, fit_ridge, predict, gain_bank)


VERSION='historical_replay_v1'
BASE=e.io.RESULTS_DIR/'E17/restricted_selective_escalation_v1'
STAGE_A=BASE/'stage_a'
D=BASE/'stage_b_replay'
R=e.ROOT/'paper_router/report/E17/restricted_selective_escalation_v1/stage_b_replay'
POLICIES=('always_h1','always_h2','train_best_fixed','cost_matched_random','learned_router','observed_oracle')
LABELS={'always_h1':'Always H1','always_h2':'Always H2','train_best_fixed':'TRAIN-best fixed',
        'cost_matched_random':'Cost-matched random','learned_router':'Learned Router','observed_oracle':'Observed per-task Oracle'}
QUALITY_MARGIN=-.01
BOOTSTRAPS=2000
COMMAND=('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache '
         'MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python -m '
         'paper_router.code.e17_stage_b_historical_replay')


def serial(x):
    if isinstance(x,np.ndarray):return serial(x.tolist())
    if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [serial(v) for v in x]
    if isinstance(x,(np.integer,np.bool_)):return x.item()
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


def save(path,value):e.io.save(path,serial(value))


def protocol():
    return dict(version=VERSION,date='2026-09-20',command=COMMAND,seed=42,bootstrap_seed=42,
        bootstrap_samples=BOOTSTRAPS,status='historical counterfactual replay; prospective execution explicitly waived by user',
        action_space=['keep Trace2Skill+H1+Default','restart full Trace2Skill+H2+Default'],
        predictor='E17 predeclared text + mechanism ridge; lambda selected inside source TRAIN only',
        threshold_selection=('Nested source-family OOF; among thresholds with benchmark-equal quality delta versus Always H2 >= -1 pp, '
                             'maximize aggregate observed-token saving; ties prefer quality then less escalation.'),
        outer='Leave one benchmark family out of fitting and threshold selection; evaluate its frozen validation partition.',
        policies=list(POLICIES),restart_cost='H1 probe + complete independent H2 run; no fabricated continuation reuse',
        train_best='Choose Always H1 or Always H2 by source-TRAIN benchmark-equal quality before target validation is read.',
        random=('Constant escalation probability chosen from outcome-blind held-family H2 costs to match Learned Router expected full token cost; '
                'if token unavailable, match escalation rate.'),
        oracle='After observing H1/H2 validation outcomes choose higher score per observation; ties keep H1. Pays H1 plus H2 when escalating.',
        quality='benchmark-native score; repeats averaged inside task; benchmark-equal macro',
        token_cost='complete returned-call chain when prompt/completion usage is count-consistent; seven-benchmark common support',
        money=('No actual local-Qwen invoice exists. Report prompt/output separately, price-robust dominance, and normalized scenario '
               '$1 per million input plus $1 per million output tokens; do not call it actual spend.'),
        latency='Only UCSB attempts contain measured model/tool wall seconds; no imputation for other benchmarks or evaluator/router overhead.',
        router_cost='Deterministic local ridge has zero model tokens; CPU inference time measured separately, not added to historical model latency.',
        success=('Replay diagnostic: LCB95 quality delta Router-AlwaysH2 > -1 pp and LCB95 benchmark-equal full-token saving > 0. '
                 'Even a pass is not prospective evidence.'),
        protected_TEST_read=False,new_model_calls=0,gpu_count=0)


def prepare():
    D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True);cfg=protocol();p=D/'resolved_analysis_config.json'
    if p.exists() and e.io.read(p)!=cfg:raise RuntimeError('Frozen Stage B replay config differs')
    save(p,cfg);print(p)


def visible_feature(row):
    path=e.ROOT/row['source'];raw_bytes=path.read_bytes()
    if digest(raw_bytes)!=row['source_sha256']:raise ValueError('source SHA mismatch')
    raw=json.loads(raw_bytes);sidecars,_=_sidecars(row,path)
    visible=sanitize_probe(row['benchmark'],raw,sidecars,expected_skill='trace2skill')
    return mechanism_vector(features_from_visible(visible)),raw


def measurement(benchmark,raw):
    m=extract_measurements(benchmark,raw)
    complete=bool(m['returned_response_tokens_count_consistent'])
    prompt=m['observed_input_tokens'] if complete else None;completion=m['observed_output_tokens'] if complete else None
    return dict(prompt=prompt,completion=completion,tokens=(prompt+completion if prompt is not None and completion is not None else None),
        calls=m['observed_returned_calls'],latency=m['observed_attempt_wall_seconds'])


def build_data(rows,portfolios,text_bank,split,gains=None):
    relevant=[r for r in rows if r.get('regime')=='main_Default' and r['model']=='Qwen' and r['skill']=='trace2skill'
              and r['harness'] in {'H1','H2'} and r['split']==split]
    lookup={(r['benchmark'],r['task_id'],r['harness'],int(r['repeat'])):r for r in relevant}
    records=[];source_lines=[]
    for portfolio in sorted(portfolios,key=lambda p:p['manifest']['benchmark']):
        b=portfolio['manifest']['benchmark'];base=e.partition(portfolio,text_bank,split);text=vectorize(base['texts'])
        for i,task in enumerate(base['tasks']):
            for repeat in (1,2,3):
                h1=lookup[b,task,'H1',repeat];h2=lookup[b,task,'H2',repeat]
                mechanism,raw1=visible_feature(h1);raw2=json.loads((e.ROOT/h2['source']).read_text())
                if digest((e.ROOT/h2['source']).read_bytes())!=h2['source_sha256']:raise ValueError('H2 source SHA mismatch')
                c1=measurement(b,raw1);c2=measurement(b,raw2)
                record=dict(benchmark=b,family=e.family(b),task=b+'::'+task,task_id=task,group=base['groups'][i],repeat=repeat,
                    features=np.r_[text[i],mechanism],h1_score=float(h1['score']),h2_score=float(h2['score']),
                    target=(gains[b,task,repeat] if gains is not None else float(h2['score'])-float(h1['score'])),
                    h1=c1,h2=c2,h1_source=h1['source'],h1_sha256=h1['source_sha256'],h2_source=h2['source'],h2_sha256=h2['source_sha256'])
                records.append(record);source_lines.extend([(h1['source'],h1['source_sha256']),(h2['source'],h2['source_sha256'])])
    return records,source_lines


def arrays(records):
    keys=('benchmark','family','task','group','repeat','h1_score','h2_score','target')
    out={k:np.asarray([r[k] for r in records]) for k in keys};out['features']=np.asarray([r['features'] for r in records],float)
    for harness in ('h1','h2'):
        for metric in ('prompt','completion','tokens','calls','latency'):
            out[harness+'_'+metric]=np.asarray([np.nan if r[harness][metric] is None else r[harness][metric] for r in records],float)
    return out


def take(data,idx):
    idx=np.asarray(idx,int);return {k:v[idx] for k,v in data.items()}


def task_weights(data):
    count=defaultdict(int)
    for t in data['task']:count[str(t)]+=1
    return np.asarray([1./count[str(t)] for t in data['task']],float)


def macro(values,benchmarks):
    values=np.asarray(values,float);b=np.asarray(benchmarks);return float(np.mean([np.mean(values[b==x]) for x in sorted(set(b))]))


def threshold_selection(data,pred):
    finite=np.isfinite(data['h1_tokens'])&np.isfinite(data['h2_tokens'])
    span=max(1.,float(np.ptp(pred)));candidates=np.unique(np.r_[float(np.min(pred)-span),np.quantile(pred,np.linspace(0,1,101)),float(np.max(pred)+span)]);rows=[]
    for threshold in candidates:
        escalate=pred>threshold;quality=np.where(escalate,data['h2_score'],data['h1_score'])
        qdelta=macro(quality-data['h2_score'],data['benchmark'])
        router_tokens=data['h1_tokens'][finite]+escalate[finite]*data['h2_tokens'][finite]
        saving=float(1-router_tokens.sum()/data['h2_tokens'][finite].sum()) if finite.any() else None
        rows.append(dict(threshold=float(threshold),quality_delta=qdelta,aggregate_token_saving=saving,escalation_rate=float(np.mean(escalate))))
    viable=[x for x in rows if x['quality_delta']>=QUALITY_MARGIN and x['aggregate_token_saving'] is not None]
    if not viable:raise ValueError('Always-escalate threshold should be quality viable')
    best=max(viable,key=lambda x:(x['aggregate_token_saving'],x['quality_delta'],-x['escalation_rate']))
    return best,rows


def chain(data,decision):
    decision=np.asarray(decision,float);out={'quality':data['h1_score']+decision*(data['h2_score']-data['h1_score'])}
    for metric in ('prompt','completion','tokens','calls','latency'):
        h1=data['h1_'+metric];h2=data['h2_'+metric]
        out[metric]=np.where(decision==0,h1,h1+h2)
        out[metric][~np.isfinite(h1)|(decision>0)&~np.isfinite(h2)]=np.nan
    return out


def direct(data,harness):
    out={'quality':data[harness+'_score']}
    for metric in ('prompt','completion','tokens','calls','latency'):out[metric]=data[harness+'_'+metric].copy()
    return out


def random_policy(data,p):
    out={'quality':data['h1_score']+p*(data['h2_score']-data['h1_score'])}
    for metric in ('prompt','completion','tokens','calls','latency'):
        h1=data['h1_'+metric];h2=data['h2_'+metric];out[metric]=h1+p*h2;out[metric][~np.isfinite(h1)|~np.isfinite(h2)]=np.nan
    return out


def fit_outer(train,held,lam):
    source=sorted(set(train['family'])-{held});fam=train['family'];oof=np.full(len(fam),np.nan)
    for inner in source:
        tr=np.flatnonzero((fam!=held)&(fam!=inner));va=np.flatnonzero(fam==inner)
        model=fit_ridge(train['features'][tr],train['target'][tr],task_weights(take(train,tr)),lam)
        oof[va]=predict(model,train['features'][va])
    source_idx=np.flatnonzero(fam!=held)
    if not np.isfinite(oof[source_idx]).all():raise ValueError('incomplete nested source OOF')
    selection,grid=threshold_selection(take(train,source_idx),oof[source_idx])
    model=fit_ridge(train['features'][source_idx],train['target'][source_idx],task_weights(take(train,source_idx)),lam)
    h1=macro(train['h1_score'][source_idx],train['benchmark'][source_idx]);h2=macro(train['h2_score'][source_idx],train['benchmark'][source_idx])
    fixed='H2' if h2>=h1 else 'H1'
    return model,selection,grid,fixed,source


def policy_rows(data,policies):
    result=[]
    for name in POLICIES:
        p=policies[name];row=dict(policy=name,label=LABELS[name],quality=macro(p['quality'],data['benchmark']))
        for metric in ('tokens','prompt','completion','calls','latency'):
            values=p[metric];valid=np.isfinite(values);benches=sorted(set(data['benchmark'][valid]))
            row[metric+'_records']=int(valid.sum());row[metric+'_benchmarks']=benches
            row['mean_'+metric]=(macro(values[valid],data['benchmark'][valid]) if valid.any() else None)
        row['normalized_usd_1_per_m_each']=((row['mean_prompt']+row['mean_completion'])/1e6 if row['mean_prompt'] is not None and row['mean_completion'] is not None else None)
        result.append(row)
    ref=next(x for x in result if x['policy']=='always_h2')
    for row in result:
        row['quality_delta_vs_h2']=row['quality']-ref['quality']
        for metric in ('tokens','prompt','completion','calls','latency','normalized_usd_1_per_m_each'):
            key='mean_'+metric if metric!='normalized_usd_1_per_m_each' else metric
            row[metric+'_saving_vs_h2']=(1-row[key]/ref[key] if row.get(key) is not None and ref.get(key) not in (None,0) else None)
    return result


def task_table(data,policies):
    rows=[]
    for task in sorted(set(data['task'])):
        ix=np.flatnonzero(data['task']==task);base=dict(task=task,benchmark=str(data['benchmark'][ix[0]]),family=str(data['family'][ix[0]]))
        for name,p in policies.items():
            for metric in ('quality','tokens','prompt','completion','calls','latency'):
                vals=p[metric][ix];base[name+'_'+metric]=float(np.mean(vals)) if np.isfinite(vals).all() else None
        rows.append(base)
    return rows


def bootstrap(task_rows,seed=42,n=BOOTSTRAPS):
    rng=np.random.default_rng(seed);by=defaultdict(list)
    for r in task_rows:by[r['benchmark']].append(r)
    all_b=sorted(by);token_b=[b for b in all_b if all(r['learned_router_tokens'] is not None and r['always_h2_tokens'] is not None for r in by[b])]
    latency_b=[b for b in all_b if all(r['learned_router_latency'] is not None and r['always_h2_latency'] is not None for r in by[b])]
    qdraw=[];tdraw=[];ldraw=[]
    for _ in range(n):
        bs=rng.choice(all_b,len(all_b),replace=True);q=[]
        for b in bs:
            z=by[b];sample=rng.choice(len(z),len(z),replace=True);q.append(np.mean([z[i]['learned_router_quality']-z[i]['always_h2_quality'] for i in sample]))
        qdraw.append(np.mean(q))
        bs=rng.choice(token_b,len(token_b),replace=True);s=[]
        for b in bs:
            z=by[b];sample=rng.choice(len(z),len(z),replace=True);r=sum(z[i]['learned_router_tokens'] for i in sample);h=sum(z[i]['always_h2_tokens'] for i in sample);s.append(1-r/h)
        tdraw.append(np.mean(s))
        if latency_b:
            bs=rng.choice(latency_b,len(latency_b),replace=True);s=[]
            for b in bs:
                z=by[b];sample=rng.choice(len(z),len(z),replace=True);r=sum(z[i]['learned_router_latency'] for i in sample);h=sum(z[i]['always_h2_latency'] for i in sample);s.append(1-r/h)
            ldraw.append(np.mean(s))
    def ci(values):return dict(mean=float(np.mean(values)),ci_low=float(np.quantile(values,.025)),ci_high=float(np.quantile(values,.975)),draws=len(values))
    return dict(quality_delta=ci(qdraw),token_saving=ci(tdraw),latency_saving=ci(ldraw) if ldraw else None,
                quality_benchmarks=all_b,token_benchmarks=token_b,latency_benchmarks=latency_b)


def figures(summary,rows):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    quality=np.asarray([100*x['quality'] for x in rows]);tokens=np.asarray([x['mean_tokens'] if x['mean_tokens'] is not None else np.nan for x in rows]);
    labels=[x['label'] for x in rows];colors=['#9e9e9e','#4c78a8','#72b7b2','#f2cf5b','#e45756','#7a5195']
    fig,ax=plt.subplots(figsize=(8,5.5))
    for x,y,label,c in zip(tokens,quality,labels,colors):ax.scatter(x,y,s=85,color=c,label=label);ax.annotate(label,(x,y),xytext=(5,4),textcoords='offset points',fontsize=8)
    ax.set_xlabel('Mean complete-chain tokens (7-benchmark support)');ax.set_ylabel('Performance (%) — 9-benchmark macro');ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8,loc='best')
    ax.set_title('E17 Stage B historical replay: quality–token plane');fig.tight_layout()
    for suffix in ('svg','png'):
        path=R/f'quality_token_replay.{suffix}';fig.savefig(path,dpi=300,bbox_inches='tight',metadata={'Date':None})
        if suffix=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


def report(summary,rows,per_benchmark,selections,bootstrap_result):
    pct=lambda x:'NA' if x is None else f'{100*x:.2f}%';num=lambda x:'NA' if x is None else f'{x:,.2f}'
    out=['# E17 Stage B — Historical Six-policy Replay','',
      '> **Evidence status:** the user explicitly waived live prospective execution. This report is a locked held-family historical replay; it does not prove prospective deployment performance.','',
      '## Six-Policy Main Table','',
      '| Policy | Performance | Δ vs Always H2 | Mean tokens | Token saving | Normalized USD† | Mean latency‡ |','|---|---:|---:|---:|---:|---:|---:|']
    for x in rows:out.append(f"| {x['label']} | {pct(x['quality'])} | {100*x['quality_delta_vs_h2']:+.2f} pp | {num(x['mean_tokens'])} | {pct(x['tokens_saving_vs_h2'])} | {num(x['normalized_usd_1_per_m_each'])} | {num(x['mean_latency'])} s |")
    q=bootstrap_result['quality_delta'];t=bootstrap_result['token_saving'];passed=q['ci_low']>QUALITY_MARGIN and t['ci_low']>0
    out += ['','† `Normalized USD` uses `$1/M input + $1/M output` only to map the prompt/completion ledger to a common currency unit; it is not an actual bill for local Qwen. ‡ Historically measured latency exists only for UCSB SOP and excludes evaluator and end-to-end overhead of this offline Router.','',
      '## Pareto Decision','',
      f"- Router − Always H2 quality: **{100*q['mean']:+.2f} pp**, 95% CI **[{100*q['ci_low']:+.2f}, {100*q['ci_high']:+.2f}] pp**.",
      f"- Router full-token saving: **{pct(t['mean'])}**, 95% CI **[{pct(t['ci_low'])}, {pct(t['ci_high'])}]**.",
      f"- Frozen replay criterion: **{'PASS' if passed else 'FAIL'}**. Requires quality LCB > −1 pp and token-saving LCB > 0.",'',summary['claim'],'',
      '![Historical replay quality-token plane](quality_token_replay.svg)','',
      '## Cost Coverage and Money/Latency Boundaries','',
      f"- Token, prompt/output, and normalized money: {', '.join(bootstrap_result['token_benchmarks'])}, 7 benchmarks in total. Historical usage for Spreadsheet and UCSB SOP is incomplete and is not zero-filled.",
      f"- Latency: {', '.join(bootstrap_result['latency_benchmarks']) or 'none'}; only UCSB attempt wall time is available.",
      '- If the Router reduces both input and output tokens, it is cheaper under any non-negative input/output unit prices; otherwise the dollar ranking depends on the specific prices. The machine results store the separate differences for both token classes.',
      '- Local Qwen has no actual API invoice, GPU amortization rate, or full end-to-end wall clock, so no actual dollar or latency Pareto dominance can be claimed.','',
      '## Per Benchmark','',
      '| Benchmark | Always H1 | Always H2 | TRAIN-best | Random | Router | Oracle | Router token saving |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for b in summary['benchmarks']:
        z=per_benchmark[b];out.append(f"| {b} | {pct(z['always_h1']['quality'])} | {pct(z['always_h2']['quality'])} | {pct(z['train_best_fixed']['quality'])} | {pct(z['cost_matched_random']['quality'])} | {pct(z['learned_router']['quality'])} | {pct(z['observed_oracle']['quality'])} | {pct(z['learned_router']['token_saving_vs_h2'])} |")
    out += ['','## Outer-fold policy freeze','',
      '| Held family | Selected λ | Threshold | Escalation rate | TRAIN-best | Random p | Source token saving |','|---|---:|---:|---:|---|---:|---:|']
    for x in selections:out.append(f"| {x['held_family']} | {x['lambda_']} | {x['threshold']:.5g} | {pct(x['target_escalation_rate'])} | {x['train_best']} | {x['random_probability']:.4f} | {pct(x['source_selection']['aggregate_token_saving'])} |")
    out += ['','## Meaning of the Six Policies','',
      '- **Always H1**: runs only H1, the lowest fixed action.','- **Always H2**: runs the full H2 directly; no separate H1 probe is paid.',
      '- **TRAIN-best fixed**: source TRAIN picks one of H1/H2, used fixed for all held-family tasks.',
      '- **Cost-matched random**: pays H1 first, then restarts H2 with a fixed probability so that expected tokens match the Router.',
      '- **Learned Router**: pays H1 first, then decides keep/restart using the frozen mechanism predictor and a source-only threshold.',
      '- **Observed Oracle**: reads the actual H1/H2 scores and picks the higher per observation; ties keep H1. Not deployable.','',
      '## Reproducibility','',f'- Command: `{COMMAND}`',
      f"- Validation tasks: {summary['tasks']}; observations: {summary['observations']}; outer families: {len(summary['families'])}.",
      '- New model calls 0; GPU 0; protected TEST not read. The full per-observation replay ledger is kept only in the local ignored `private/`.','']
    (R/'analysis.md').write_text('\n'.join(out).rstrip()+'\n')


def run():
    if not (D/'resolved_analysis_config.json').exists():raise RuntimeError('Run --prepare before Stage B replay')
    if (D/'summary.json').exists():raise RuntimeError('Immutable Stage B replay result exists')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(key)!='1':raise RuntimeError(key+' must be 1')
    started=time.time();D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True)
    portfolios,text_bank,_,audit=e.load_inputs();portfolios=[p for p in portfolios if p['scope']=='qwen_main']
    core=read_gz(CORE);gains=gain_bank(core);train_records,train_sources=build_data(core,portfolios,text_bank,'train',gains)
    val_records,val_sources=build_data(core,portfolios,text_bank,'validation');train=arrays(train_records);val=arrays(val_records)
    fits=e.io.read(STAGE_A/'fit_manifest.json')['fits'];fit_by={x['held_family']:x for x in fits}
    predictions=np.full(len(val_records),np.nan);decisions=np.zeros(len(val_records),bool);fixed_actions=np.empty(len(val_records),object);random_p=np.full(len(val_records),np.nan);selections=[];router_seconds=0.
    for held in sorted(set(val['family'])):
        lam=float(fit_by[held]['selected_lambda']['text_plus_mechanism']);model,choice,grid,fixed,source=fit_outer(train,held,lam)
        ix=np.flatnonzero(val['family']==held);start=time.perf_counter();pred=predict(model,val['features'][ix]);router_seconds+=time.perf_counter()-start
        decision=pred>choice['threshold'];predictions[ix]=pred;decisions[ix]=decision;fixed_actions[ix]=fixed
        valid=np.isfinite(val['h2_tokens'][ix]);p=(float(np.sum(decision[valid]*val['h2_tokens'][ix][valid])/np.sum(val['h2_tokens'][ix][valid])) if valid.any() else float(np.mean(decision)))
        random_p[ix]=p
        selections.append(dict(held_family=held,source_families=source,lambda_=lam,threshold=choice['threshold'],source_selection=choice,
            threshold_grid=grid,train_best=fixed,target_tasks=len(set(val['task'][ix])),target_escalation_rate=float(np.mean(decision)),random_probability=p))
    if not np.isfinite(predictions).all() or not np.isfinite(random_p).all():raise ValueError('incomplete held-family decisions')
    learned=chain(val,decisions.astype(float));oracle_decision=val['h2_score']>val['h1_score'];oracle=chain(val,oracle_decision.astype(float))
    policies=dict(always_h1=direct(val,'h1'),always_h2=direct(val,'h2'),
        train_best_fixed={k:np.where(fixed_actions=='H2',direct(val,'h2')[k],direct(val,'h1')[k]) for k in ('quality','prompt','completion','tokens','calls','latency')},
        cost_matched_random=random_policy(val,random_p),learned_router=learned,observed_oracle=oracle)
    rows=policy_rows(val,policies);tasks=task_table(val,policies);boot=bootstrap(tasks);passed=boot['quality_delta']['ci_low']>QUALITY_MARGIN and boot['token_saving']['ci_low']>0
    per_benchmark={}
    for b in sorted(set(val['benchmark'])):
        ix=np.flatnonzero(val['benchmark']==b);local={}
        for name,p in policies.items():
            entry=dict(quality=float(np.mean(p['quality'][ix])));valid=np.isfinite(p['tokens'][ix])&np.isfinite(policies['always_h2']['tokens'][ix])
            entry['mean_tokens']=float(np.mean(p['tokens'][ix][valid])) if valid.any() else None
            entry['token_saving_vs_h2']=(float(1-p['tokens'][ix][valid].sum()/policies['always_h2']['tokens'][ix][valid].sum()) if valid.any() else None);local[name]=entry
        per_benchmark[b]=local
    router=next(x for x in rows if x['policy']=='learned_router');h2=next(x for x in rows if x['policy']=='always_h2')
    input_delta=(router['mean_prompt']-h2['mean_prompt']) if router['mean_prompt'] is not None else None;output_delta=(router['mean_completion']-h2['mean_completion']) if router['mean_completion'] is not None else None
    price_robust=bool(input_delta is not None and input_delta<=0 and output_delta<=0 and (input_delta<0 or output_delta<0))
    claim=(('**Historical token-Pareto criterion passes**, but only as held-family replay; prospective, actual-dollar, and end-to-end-latency dominance remain unproven.' if passed else
            '**Historical replay does not establish quality–token Pareto improvement.** The requested positive Router claim is not supported.')+
           (' Input and output tokens both decrease, so the token-price conclusion is robust to any nonnegative per-token prices.' if price_robust else
            ' Input/output changes do not provide price-robust monetary dominance; actual dollar ranking requires a deployment price schedule.'))
    code_paths=[Path(__file__),e.ROOT/'paper_router/code/e17_restricted_escalation_stage_a.py',e.ROOT/'paper_router/code/cost_audit.py']
    p=protocol();p['code_sha256']={str(x.relative_to(e.ROOT)):e.io.sha(x.read_bytes()) for x in code_paths}
    save(D/'protocol.json',p);save(D/'selection_freeze.json',selections);save(D/'policy_summary.json',rows);save(D/'per_benchmark.json',per_benchmark);save(D/'bootstrap.json',boot)
    save(D/'cost_coverage.json',dict(token_benchmarks=boot['token_benchmarks'],latency_benchmarks=boot['latency_benchmarks'],actual_local_qwen_money='unavailable',
        normalized_money_scenario=dict(input_usd_per_million=1.,output_usd_per_million=1.),router_minus_h2_mean_prompt_tokens=input_delta,
        router_minus_h2_mean_completion_tokens=output_delta,price_robust_monetary_dominance=price_robust,router_cpu_inference_seconds_total=router_seconds,
        router_cpu_inference_seconds_per_observation=router_seconds/len(val_records)))
    save(D/'private/replay_ledger.json',dict(tasks=val['task'],benchmarks=val['benchmark'],families=val['family'],repeats=val['repeat'],predictions=predictions,
        decisions=decisions,random_probability=random_p,fixed_actions=fixed_actions,policies=policies,sources=[{k:r[k] for k in ('h1_source','h1_sha256','h2_source','h2_sha256')} for r in val_records]))
    save(D/'source_manifest.json',dict(core_sha256=e.io.sha(CORE.read_bytes()),stage_a_fit_manifest_sha256=e.io.sha((STAGE_A/'fit_manifest.json').read_bytes()),
        input_audit=audit,train_source_pairs=len(train_sources)//2,validation_source_pairs=len(val_sources)//2,protected_TEST_read=False))
    summary=dict(status='completed_historical_locked_replay',benchmarks=sorted(set(val['benchmark'])),families=sorted(set(val['family'])),tasks=len(set(val['task'])),observations=len(val_records),
        stage_b_prospective=False,prospective_execution_waived=True,replay_criterion_passed=passed,claim=claim,policy_summary=rows,bootstrap=boot,
        price_robust_monetary_dominance=price_robust,elapsed_seconds=time.time()-started,new_model_calls=0,gpu_count=0,protected_TEST_read=False)
    save(D/'summary.json',summary);save(D/'validation.json',dict(source_sha_verified=True,outer_family_excluded=True,nested_source_threshold_selection=True,
        held_validation_outcomes_joined_after_decisions=True,restart_cost_adds_h1_and_h2=True,missing_cost_not_zero=True,actual_money_not_fabricated=True,
        latency_not_imputed=True,protected_TEST_read=False,new_model_calls=0))
    figures(summary,rows);report(summary,rows,per_benchmark,selections,boot);print(json.dumps(serial(summary),ensure_ascii=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');args=ap.parse_args();prepare() if args.prepare else run()
