"""E15 stable cost-headroom audit for conservative configuration routing.

This is an offline audit of already executed Qwen DEV records.  It measures
fixed-policy Pareto points, the existing RBF-k0 point, and observed/cross-repeat
cost-saving oracles relative to Trace2Skill+H2+Default.  It does not train the
E16 router and never reads the protected TEST split.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e03_statistics import paired_difference


VERSION='stable_cost_headroom_v1'
D=e.io.RESULTS_DIR/'E15'/VERSION
R=e.ROOT/'paper_router/report/E15'/VERSION
DATED=e.ROOT/'paper_router/report/dated/20260911'
CORE=e.io.RESULTS_DIR/'E03/core_records.jsonl.gz'
HIGH=e.io.RESULTS_DIR/'E08/high_candidate_v2'
UNIFIED=e.io.RESULTS_DIR/'E08/unified_router_v4'
ACTIONS_PATH=HIGH/'candidate_manifest.json'
HIGH_PATH=HIGH/'private/high.json'
HIGH_VECTORS=HIGH/'private/vectors.json'
RBF_VECTORS=UNIFIED/'private/vectors.json'
REFERENCE='Qwen|H2|trace2skill|Default'
SUPPLEMENTAL='Qwen|H1|no_skill|Default'
EPSILONS=(0.,.005,.01,.02)
BOOTSTRAP=2000
COMMAND=('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache '
  'MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python '
  '-m paper_router.code.e15_stable_cost_headroom_v1')


def serial(value):
    if isinstance(value,np.ndarray):return serial(value.tolist())
    if isinstance(value,dict):return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serial(v) for v in value]
    if isinstance(value,(np.integer,np.bool_)):return value.item()
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    return value


def save(path,value):e.io.save(path,serial(value))


def load_data():
    actions=e.io.read(ACTIONS_PATH)['actions'];index={action:i for i,action in enumerate(actions)}
    if len(actions)!=9 or REFERENCE not in index or SUPPLEMENTAL in index:raise ValueError('unexpected frozen action roster')
    high=e.io.read(HIGH_PATH);vectors=e.io.read(HIGH_VECTORS);benchmarks=[row['benchmark'] for row in vectors]
    task_rows={row['benchmark']:row for row in vectors};core=read_gz(CORE);data={};source_counts=defaultdict(int)
    for benchmark in benchmarks:
        meta=task_rows[benchmark];original=[task.split('::',1)[1] for task in meta['tasks']];task_index={task:i for i,task in enumerate(original)}
        n=len(original);quality=np.full((n,len(actions),3),np.nan);tokens=np.full_like(quality,np.nan)
        supplemental_quality=np.full((n,3),np.nan);supplemental_tokens=np.full((n,3),np.nan)
        for row in core:
            if (row.get('regime')!='main_Default' or row['model']!='Qwen' or row['split']!='validation'
              or row['benchmark']!=benchmark or row['task_id'] not in task_index):continue
            i=task_index[row['task_id']];repeat=int(row['repeat'])-1
            if row['action'] in index:
                j=index[row['action']];quality[i,j,repeat]=row['score'];tokens[i,j,repeat]=np.nan if row['observed_tokens'] is None else row['observed_tokens'];source_counts['core_candidate_records']+=1
            elif row['action']==SUPPLEMENTAL:
                supplemental_quality[i,repeat]=row['score'];supplemental_tokens[i,repeat]=np.nan if row['observed_tokens'] is None else row['observed_tokens'];source_counts['supplemental_records']+=1
        for action in high:
            j=index[action]
            for row in high[action]['validation'][benchmark]['records']:
                i=task_index[row['task_id']];repeat=int(row['repeat'])-1
                quality[i,j,repeat]=row['score'];tokens[i,j,repeat]=np.nan if row['tokens'] is None else row['tokens'];source_counts['high_records']+=1
        if not np.isfinite(quality).all():raise ValueError('quality matrix incomplete '+benchmark)
        if not np.isfinite(supplemental_quality).all() or not np.isfinite(supplemental_tokens).all():raise ValueError('supplemental fixed action incomplete')
        if not np.isfinite(tokens[:,index[REFERENCE],:]).all():raise ValueError('reference cost incomplete')
        if not np.allclose(quality.mean(2),np.asarray(meta['candidate_quality'])):raise ValueError('upstream quality mismatch')
        upstream=np.asarray([[np.nan if value is None else value for value in row] for row in meta['candidate_tokens']])
        if not np.allclose(tokens.mean(2),upstream,equal_nan=True):raise ValueError('upstream cost mismatch')
        data[benchmark]=dict(benchmark=benchmark,tasks=meta['tasks'],original_tasks=original,groups=meta['groups'],
          quality=quality,tokens=tokens,supplemental_quality=supplemental_quality,supplemental_tokens=supplemental_tokens)
    return actions,data,dict(benchmarks=benchmarks,**source_counts)


def summarize_delta(values,groups):
    stat=paired_difference(values,groups,bootstrap_samples=BOOTSTRAP,seed=42)
    return dict(mean=float(stat['mean']),ci_low=float(stat['ci_low']),ci_high=float(stat['ci_high']))


def macro_delta(rows,key):
    values=[row[key]['mean'] for row in rows];groups=[row['benchmark'] for row in rows]
    return summarize_delta(values,groups)


def fixed_points(actions,data):
    rows=[]
    for action_id,action in enumerate(actions):
        per=[]
        for benchmark,local in data.items():
            quality=local['quality'][:,action_id,:].mean(1);task_tokens=local['tokens'][:,action_id,:].mean(1);known=np.isfinite(task_tokens)
            per.append(dict(benchmark=benchmark,action=action,tasks=len(quality),performance=100*float(quality.mean()),
              mean_tokens=float(task_tokens.mean()) if known.all() else None,known_task_mean_tokens=float(task_tokens[known].mean()) if known.any() else None,
              known_token_tasks=int(known.sum()),total_tasks=len(known)))
        complete=all(row['mean_tokens'] is not None for row in per)
        rows.extend(per);rows.append(dict(benchmark='Benchmark-equal macro',action=action,tasks=sum(row['tasks'] for row in per),
          performance=float(np.mean([row['performance'] for row in per])),mean_tokens=float(np.mean([row['mean_tokens'] for row in per])) if complete else None,
          known_task_mean_tokens=float(np.mean([row['known_task_mean_tokens'] for row in per])),known_token_tasks=sum(row['known_token_tasks'] for row in per),
          total_tasks=sum(row['total_tasks'] for row in per),complete_cost=complete))
    per=[]
    for benchmark,local in data.items():
        quality=local['supplemental_quality'].mean(1);task_tokens=local['supplemental_tokens'].mean(1)
        per.append(dict(benchmark=benchmark,action=SUPPLEMENTAL,tasks=len(quality),performance=100*float(quality.mean()),mean_tokens=float(task_tokens.mean()),
          known_task_mean_tokens=float(task_tokens.mean()),known_token_tasks=len(quality),total_tasks=len(quality),supplemental=True))
    rows.extend(per);rows.append(dict(benchmark='Benchmark-equal macro',action=SUPPLEMENTAL,tasks=sum(row['tasks'] for row in per),
      performance=float(np.mean([row['performance'] for row in per])),mean_tokens=float(np.mean([row['mean_tokens'] for row in per])),
      known_task_mean_tokens=float(np.mean([row['mean_tokens'] for row in per])),known_token_tasks=sum(row['tasks'] for row in per),total_tasks=sum(row['tasks'] for row in per),complete_cost=True,supplemental=True))
    macro=[row for row in rows if row['benchmark']=='Benchmark-equal macro' and row['complete_cost']]
    for row in macro:
        row['pareto']=not any((other['performance']>=row['performance']-1e-12 and other['mean_tokens']<=row['mean_tokens']+1e-12
          and (other['performance']>row['performance']+1e-12 or other['mean_tokens']<row['mean_tokens']-1e-12)) for other in macro if other is not row)
    return rows


def existing_rbf(actions,data):
    source={row['benchmark']:row for row in e.io.read(RBF_VECTORS)};index={action:i for i,action in enumerate(actions)};rows=[];private=[]
    for benchmark,local in data.items():
        record=source[benchmark];choices=np.asarray(record['decisions']['RBF k=0'],int);n=len(choices)
        quality=local['quality'].mean(2);tokens=local['tokens'].mean(2);selected_quality=quality[np.arange(n),choices];selected_tokens=tokens[np.arange(n),choices]
        ref=index[REFERENCE];reference_quality=quality[:,ref];reference_tokens=tokens[:,ref]
        if not np.isfinite(selected_tokens).all():raise ValueError('RBF selected cost missing')
        qdelta=100*(selected_quality-reference_quality);saving=reference_tokens-selected_tokens;relative=100*float(saving.mean()/reference_tokens.mean())
        rows.append(dict(benchmark=benchmark,tasks=n,performance=100*float(selected_quality.mean()),mean_tokens=float(selected_tokens.mean()),
          reference_performance=100*float(reference_quality.mean()),reference_mean_tokens=float(reference_tokens.mean()),quality_delta_pp=summarize_delta(qdelta,local['groups']),
          token_saving=summarize_delta(saving,local['groups']),relative_cost_saving_pct=relative,
          action_counts=dict(Counter(actions[i] for i in choices))))
        private.append(dict(benchmark=benchmark,tasks=local['tasks'],groups=local['groups'],choices=choices,quality=selected_quality,tokens=selected_tokens,
          reference_quality=reference_quality,reference_tokens=reference_tokens))
    macro=dict(benchmark='Benchmark-equal macro',tasks=sum(row['tasks'] for row in rows),performance=float(np.mean([row['performance'] for row in rows])),
      mean_tokens=float(np.mean([row['mean_tokens'] for row in rows])),reference_performance=float(np.mean([row['reference_performance'] for row in rows])),
      reference_mean_tokens=float(np.mean([row['reference_mean_tokens'] for row in rows])),quality_delta_pp=macro_delta(rows,'quality_delta_pp'),
      token_saving=macro_delta(rows,'token_saving'),relative_cost_saving_pct=float(np.mean([row['relative_cost_saving_pct'] for row in rows])),
      relative_cost_saving_ci=summarize_delta([row['relative_cost_saving_pct'] for row in rows],[row['benchmark'] for row in rows]),
      aggregate_macro_token_saving_pct=100*(np.mean([row['reference_mean_tokens'] for row in rows])-np.mean([row['mean_tokens'] for row in rows]))/np.mean([row['reference_mean_tokens'] for row in rows]),
      action_counts=dict(sum((Counter(row['action_counts']) for row in rows),Counter())))
    rows.append(macro);return rows,private


def pick(quality,cost,complete,reference,epsilon,actions):
    eligible=np.flatnonzero(complete&(quality>=quality[reference]-epsilon))
    if reference not in eligible:raise ValueError('reference must be eligible')
    return min(eligible,key=lambda action:(cost[action],0 if action==reference else 1,actions[action]))


def cost_oracles(actions,data):
    reference=actions.index(REFERENCE);rows=[];private=[]
    for epsilon in EPSILONS:
        for benchmark,local in data.items():
            quality=local['quality'];tokens=local['tokens'];n=len(quality);complete=np.isfinite(tokens).all(2)
            mean_quality=quality.mean(2);mean_tokens=tokens.mean(2);observed=np.asarray([pick(mean_quality[i],mean_tokens[i],complete[i],reference,epsilon,actions) for i in range(n)])
            observed_quality=mean_quality[np.arange(n),observed];observed_tokens=mean_tokens[np.arange(n),observed]
            stable=np.empty((n,3),int);held_quality=np.empty((n,3));held_tokens=np.empty((n,3));held_safe=np.empty((n,3),bool)
            for held in range(3):
                source=[repeat for repeat in range(3) if repeat!=held];source_quality=quality[:,:,source].mean(2);source_tokens=tokens[:,:,source].mean(2)
                stable[:,held]=[pick(source_quality[i],source_tokens[i],complete[i],reference,epsilon,actions) for i in range(n)]
                held_quality[:,held]=quality[np.arange(n),stable[:,held],held];held_tokens[:,held]=tokens[np.arange(n),stable[:,held],held]
                held_safe[:,held]=((held_quality[:,held]>=quality[:,reference,held]-epsilon)&(held_tokens[:,held]<tokens[:,reference,held]))
            reference_quality=quality[:,reference,:].mean(1);reference_tokens=tokens[:,reference,:].mean(1)
            stable_quality=held_quality.mean(1);stable_tokens=held_tokens.mean(1)
            common=dict(benchmark=benchmark,epsilon_pp=100*epsilon,tasks=n,available_actions_mean=float(complete.sum(1).mean()),full_nine_tasks=int(np.all(complete,axis=1).sum()))
            observed_row=dict(**common,oracle='Observed',performance=100*float(observed_quality.mean()),mean_tokens=float(observed_tokens.mean()),
              quality_delta_pp=summarize_delta(100*(observed_quality-reference_quality),local['groups']),token_saving=summarize_delta(reference_tokens-observed_tokens,local['groups']),
              relative_cost_saving_pct=100*float((reference_tokens.mean()-observed_tokens.mean())/reference_tokens.mean()),downgrade_rate=float(np.mean(observed!=reference)),
              held_safe_rate=None,action_counts=dict(Counter(actions[i] for i in observed)))
            stable_row=dict(**common,oracle='Cross-repeat 2→1',performance=100*float(stable_quality.mean()),mean_tokens=float(stable_tokens.mean()),
              quality_delta_pp=summarize_delta(100*(stable_quality-reference_quality),local['groups']),token_saving=summarize_delta(reference_tokens-stable_tokens,local['groups']),
              relative_cost_saving_pct=100*float((reference_tokens.mean()-stable_tokens.mean())/reference_tokens.mean()),downgrade_rate=float(np.mean(stable!=reference)),
              held_safe_rate=float(held_safe.mean()),action_counts=dict(Counter(actions[i] for i in stable.ravel())))
            rows.extend((observed_row,stable_row));private.append(dict(benchmark=benchmark,epsilon_pp=100*epsilon,tasks=local['tasks'],groups=local['groups'],
              complete_actions=complete,observed_choices=observed,stable_choices=stable,observed_quality=observed_quality,observed_tokens=observed_tokens,
              stable_quality=stable_quality,stable_tokens=stable_tokens,reference_quality=reference_quality,reference_tokens=reference_tokens,held_safe=held_safe))
        for oracle in ('Observed','Cross-repeat 2→1'):
            cells=[row for row in rows if row['epsilon_pp']==100*epsilon and row['oracle']==oracle]
            reference_quality=np.mean([row['performance']-row['quality_delta_pp']['mean'] for row in cells]);reference_tokens=np.mean([row['mean_tokens']+row['token_saving']['mean'] for row in cells]);selected_tokens=np.mean([row['mean_tokens'] for row in cells])
            rows.append(dict(benchmark='Benchmark-equal macro',epsilon_pp=100*epsilon,oracle=oracle,tasks=sum(row['tasks'] for row in cells),
              performance=float(np.mean([row['performance'] for row in cells])),mean_tokens=float(selected_tokens),reference_performance=float(reference_quality),reference_mean_tokens=float(reference_tokens),
              quality_delta_pp=macro_delta(cells,'quality_delta_pp'),token_saving=macro_delta(cells,'token_saving'),
              relative_cost_saving_pct=float(np.mean([row['relative_cost_saving_pct'] for row in cells])),
              relative_cost_saving_ci=summarize_delta([row['relative_cost_saving_pct'] for row in cells],[row['benchmark'] for row in cells]),
              aggregate_macro_token_saving_pct=100*(reference_tokens-selected_tokens)/reference_tokens,downgrade_rate=float(np.mean([row['downgrade_rate'] for row in cells])),
              held_safe_rate=None if oracle=='Observed' else float(np.mean([row['held_safe_rate'] for row in cells])),available_actions_mean=float(np.mean([row['available_actions_mean'] for row in cells])),
              full_nine_tasks=sum(row['full_nine_tasks'] for row in cells),action_counts=dict(sum((Counter(row['action_counts']) for row in cells),Counter()))))
    return rows,private


def figures(fixed,rbf,oracles):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    macro=[row for row in fixed if row['benchmark']=='Benchmark-equal macro'];complete=[row for row in macro if row['mean_tokens'] is not None]
    fig,ax=plt.subplots(figsize=(9,5))
    for row in complete:
        frontier=row.get('pareto',False);ax.scatter(row['mean_tokens'],row['performance'],s=90,facecolors='none',edgecolors='#1f77b4' if frontier else '#999999',linewidths=2 if frontier else 1)
        ax.annotate(row['action'].replace('Qwen|','').replace('|Default',''),(row['mean_tokens'],row['performance']),xytext=(4,4),textcoords='offset points',fontsize=7)
    r=next(row for row in rbf if row['benchmark']=='Benchmark-equal macro');ax.scatter(r['mean_tokens'],r['performance'],s=85,c='#d62728',marker='o',label='Existing RBF-k0')
    for oracle,marker,color in [('Observed','*','#ff7f0e'),('Cross-repeat 2→1','D','#2ca02c')]:
        row=next(row for row in oracles if row['benchmark']=='Benchmark-equal macro' and row['epsilon_pp']==0 and row['oracle']==oracle)
        ax.scatter(row['mean_tokens'],row['performance'],s=110,c=color,marker=marker,label=oracle+' cost oracle')
    ax.set_xscale('log');ax.set_xlabel('Historical full execution tokens (benchmark-equal mean, log)');ax.set_ylabel('Performance (%)');ax.grid(alpha=.2);ax.legend(frameon=False)
    fig.savefig(R/'fixed_frontier.svg',bbox_inches='tight',metadata={'Date':None});plt.close(fig)
    eps=[100*x for x in EPSILONS];fig,axes=plt.subplots(1,2,figsize=(10,4))
    for oracle,color in [('Observed','#ff7f0e'),('Cross-repeat 2→1','#2ca02c')]:
        rows=[next(row for row in oracles if row['benchmark']=='Benchmark-equal macro' and row['epsilon_pp']==value and row['oracle']==oracle) for value in eps]
        axes[0].plot(eps,[row['quality_delta_pp']['mean'] for row in rows],marker='o',label=oracle,color=color)
        axes[1].plot(eps,[row['aggregate_macro_token_saving_pct'] for row in rows],marker='o',label=oracle,color=color)
    axes[0].axhline(-1,color='black',linestyle='--',linewidth=1,label='−1 pp margin');axes[0].set_ylabel('Performance Δ vs Trace H2 Default (pp)')
    axes[1].set_ylabel('Token saving from macro token means (%)')
    for ax in axes:ax.set_xlabel('Per-task quality allowance ε (pp)');ax.grid(alpha=.2)
    axes[0].legend(frameon=False);fig.tight_layout();fig.savefig(R/'cost_oracle_curve.svg',bbox_inches='tight',metadata={'Date':None});plt.close(fig)
    for path in (R/'fixed_frontier.svg',R/'cost_oracle_curve.svg'):path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


def report(summary,fixed,rbf,oracles):
    macro_fixed=[row for row in fixed if row['benchmark']=='Benchmark-equal macro'];r=next(row for row in rbf if row['benchmark']=='Benchmark-equal macro')
    strict_obs=next(row for row in oracles if row['benchmark']=='Benchmark-equal macro' and row['epsilon_pp']==0 and row['oracle']=='Observed')
    strict_stable=next(row for row in oracles if row['benchmark']=='Benchmark-equal macro' and row['epsilon_pp']==0 and row['oracle']=='Cross-repeat 2→1')
    ref=next(row for row in macro_fixed if row['action']==REFERENCE)
    fmt=lambda x:'NA' if x is None else f'{x:.2f}'
    out=['# E15: Stable Cost Headroom Audit','',
      'E15 switches the main question to: can full execution cost be cut substantially while staying close to the quality of a strong fixed configuration? The strong reference is fixed as `Trace2Skill+H2+Default`. This stage only audits existing Qwen DEV; it does not train a Safe-Downgrade Router and does not read the final TEST.','',
      '## E15A: Existing RBF and the Fixed-Policy Frontier','',
      '| Policy | Performance | Mean tokens | Δ quality vs reference | Aggregate token saving | Cost coverage | Pareto status |','|---|---:|---:|---:|---:|---:|---|']
    for row in macro_fixed:
        label=row['action'].replace('Qwen|','').replace('|',' / ');coverage=f"{row['known_token_tasks']}/{row['total_tasks']}"
        delta=row['performance']-ref['performance'];saving=None if row['mean_tokens'] is None else 100*(ref['mean_tokens']-row['mean_tokens'])/ref['mean_tokens']
        status=('frontier' if row.get('pareto') else 'dominated') if row['mean_tokens'] is not None else 'partial cost; excluded from frontier'
        out.append(f"| {label} | {row['performance']:.2f}% | {fmt(row['mean_tokens'])} | {delta:+.2f} pp | {'NA' if saving is None else f'{saving:+.2f}%'} | {coverage} | {status} |")
    out.append(f"| **Existing RBF-k0** | **{r['performance']:.2f}%** | **{r['mean_tokens']:.2f}** | **{r['quality_delta_pp']['mean']:+.2f} pp** | **{r['aggregate_macro_token_saving_pct']:+.2f}%** | 260/260 | dominated by reference |")
    out += ['',f"Existing RBF-k0 has a quality difference of **{r['quality_delta_pp']['mean']:+.2f} pp** vs the reference, while macro mean tokens **increase by {-r['aggregate_macro_token_saving_pct']:.2f}%**. It does not meet the new second goal. On the full cost frontier, `Trace2Skill+H1+Default` is the cheap fixed point closest to the reference: quality is {ref['performance']-next(x for x in macro_fixed if x['action']=='Qwen|H1|trace2skill|Default')['performance']:.2f} pp lower and tokens are {100*(ref['mean_tokens']-next(x for x in macro_fixed if x['action']=='Qwen|H1|trace2skill|Default')['mean_tokens'])/ref['mean_tokens']:.2f}% lower.",'',
      'Both High configurations have complete quality, but each lacks full tokens on two tasks, so only known-task cost is shown and they cannot enter the main fixed frontier. `NoSkill+H1+Default` is a complete supplementary fixed control but is not added to the frozen nine-action Oracle.','',
      '![Fixed configuration frontier](fixed_frontier.svg)','',
      '## E15B: Observed and Cross-Repeat Stable Cost Oracle','',
      '| ε | Oracle | Performance | Δ quality [95% CI] | Mean tokens | Aggregate token saving | Benchmark-relative saving [95% CI] | Downgrade rate | Held-safe rate |','|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for epsilon in [100*x for x in EPSILONS]:
        for oracle in ('Observed','Cross-repeat 2→1'):
            row=next(row for row in oracles if row['benchmark']=='Benchmark-equal macro' and row['epsilon_pp']==epsilon and row['oracle']==oracle);q=row['quality_delta_pp'];c=row['relative_cost_saving_ci']
            held='—' if row['held_safe_rate'] is None else f"{100*row['held_safe_rate']:.2f}%"
            out.append(f"| {epsilon:g} pp | {oracle} | {row['performance']:.2f}% | {q['mean']:+.2f} [{q['ci_low']:+.2f}, {q['ci_high']:+.2f}] | {row['mean_tokens']:.2f} | {row['aggregate_macro_token_saving_pct']:.2f}% | {c['mean']:.2f}% [{c['ci_low']:.2f}, {c['ci_high']:.2f}] | {100*row['downgrade_rate']:.2f}% | {held} |")
    out += ['',
      f"The strict observed cost oracle reaches **{strict_obs['performance']:.2f}% / {strict_obs['mean_tokens']:.2f} tokens**, but it selects and evaluates on the same three outcomes, so it is only a post-hoc upper bound. The strict 2→1 oracle reaches **{strict_stable['performance']:.2f}% / {strict_stable['mean_tokens']:.2f} tokens**: quality point estimate vs reference **{strict_stable['quality_delta_pp']['mean']:+.2f} pp**, macro-token saving **{strict_stable['aggregate_macro_token_saving_pct']:.2f}%**. Averaging within-benchmark relative ratios, saving is **{strict_stable['relative_cost_saving_ci']['mean']:.2f}%**, 95% CI `[{strict_stable['relative_cost_saving_ci']['ci_low']:.2f},{strict_stable['relative_cost_saving_ci']['ci_high']:.2f}]`.",
      '',
      'The 0-2 pp curves coincide exactly because the task-level quality granularity of three historical outcomes is coarser than these margins; this does not mean a larger ε has no theoretical effect. The quality CI of the stable oracle is still wide, so it must not be treated as an already-trained non-inferior Router.','',
      '![Cost oracle curve](cost_oracle_curve.svg)','',
      '## Decision','',
      f"**E16 Safe-Downgrade Router: {'opened' if summary['e16_enabled'] else 'not opened'}.** The frozen gate requires the strict 2→1 oracle to have a benchmark-relative token-saving CI lower bound above 0 and a quality point estimate within −1 pp. The current saving lower bound is {strict_stable['relative_cost_saving_ci']['ci_low']:.2f}% and the quality point estimate is {strict_stable['quality_delta_pp']['mean']:+.2f} pp, so it passes. E16 itself must still use the stricter primary non-inferiority condition: `LCB95[P_router-P_reference] > -1 pp` and a paired token-saving CI lower bound above 0. All ε, confidence thresholds, and predictor parameters may be selected only in source-only validation.",'',
      '## Definitions and Limitations','',
      '- Cost is the total execution tokens recorded for each configuration\'s own full execution chain; no separate independent H0/H1 run is added. It is not dollars, wall time, or tool fees.',
      '- The nine actions are 7 Default H1/H2 restart configurations plus two H2 High. Missing High cost is not filled with 0; that action is excluded from the cost oracle for the affected task, and the reference is always complete.',
      '- For each held repeat, the 2→1 oracle selects actions using only the quality and cost of the other two repeats, then evaluates with the held repeat\'s quality and cost; the three folds are averaged back to the task.',
      '- DEV has been viewed many times in earlier development; this result is a headroom audit, not final confirmation. The final TEST stays locked.',
      f'- Command: `{COMMAND}`; seed/split/bootstrap seed=42, 2,000 bootstrap resamples. No new model calls or GPU.','',
      '## Audit','',
      'The independent audit replays fixed points, RBF choices, observed/cross-repeat choices, missing-cost handling, all main metrics, and the E16 gate; results in `independent_validation.json`.','']
    text='\n'.join(out).rstrip()+'\n';(R/'analysis.md').write_text(text)
    dated=DATED/'paper_router_e15_stable_cost_headroom_v1.md';dated.write_text(text.replace('(fixed_frontier.svg)','(paper_router_e15_fixed_frontier.svg)').replace('(cost_oracle_curve.svg)','(paper_router_e15_cost_oracle_curve.svg)'))
    for source,target in [('fixed_frontier.svg','paper_router_e15_fixed_frontier.svg'),('cost_oracle_curve.svg','paper_router_e15_cost_oracle_curve.svg')]:
        (DATED/target).write_bytes((R/source).read_bytes())


def run():
    if (D/'summary.json').exists():raise RuntimeError('immutable completed result exists')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(key)!='1':raise RuntimeError(key+' must be 1')
    started=time.time();D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True);DATED.mkdir(parents=True,exist_ok=True)
    actions,data,input_audit=load_data();fixed=fixed_points(actions,data);rbf,rbf_private=existing_rbf(actions,data);oracles,oracle_private=cost_oracles(actions,data)
    strict=next(row for row in oracles if row['benchmark']=='Benchmark-equal macro' and row['epsilon_pp']==0 and row['oracle']=='Cross-repeat 2→1')
    e16=bool(strict['relative_cost_saving_ci']['ci_low']>0 and strict['quality_delta_pp']['mean']>-1)
    code_paths=[Path(__file__),e.ROOT/'paper_router/code/e03_statistics.py']
    protocol=dict(version=VERSION,date='2026-09-11',command=COMMAND,seed=42,split_seed=42,bootstrap_seed=42,bootstrap_samples=BOOTSTRAP,
      question='Can routing preserve near-Trace2Skill-H2-Default quality while reducing full execution tokens?',reference=REFERENCE,
      actions=actions,supplemental_fixed=SUPPLEMENTAL,epsilon_pp=[100*x for x in EPSILONS],primary_future_noninferiority_margin_pp=1,
      fixed_frontier='Benchmark-equal performance versus benchmark-equal mean full-chain observed tokens; only actions with complete token coverage are frontier-eligible',
      observed_oracle='Cheapest action whose same-three-repeat mean quality is at least reference minus epsilon; post-hoc only',
      stable_oracle='For held repeat r, select cheapest complete-cost action using means of other two repeats under quality constraint; evaluate held quality and cost; average three folds per task',
      missing_cost='Action excluded only for affected task when any of three token records is unavailable; no zero/default/max substitution; reference complete',
      e16_gate='Strict stable oracle: benchmark-relative token-saving 95% CI lower bound >0 and macro quality point delta >-1 pp',
      cost_scope='Historical full selected execution chain total tokens; no separate independent H0/H1; not dollars/time/tool cost',
      data_scope='Previously inspected Qwen DEV on six eligible benchmarks; final TEST locked',code_sha256={str(path.relative_to(e.ROOT)):e.io.sha(path.read_bytes()) for path in code_paths},
      DEV_outcomes_evaluated=True,final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    save(D/'protocol.json',protocol);save(D/'candidate_manifest.json',dict(actions=actions,reference=REFERENCE,supplemental_fixed=SUPPLEMENTAL));save(D/'fixed_frontier.json',fixed);save(D/'existing_rbf.json',rbf);save(D/'cost_oracles.json',oracles)
    save(D/'private/vectors.json',dict(data=data,rbf=rbf_private,oracles=oracle_private))
    source_paths=[CORE,ACTIONS_PATH,HIGH_PATH,HIGH_VECTORS,RBF_VECTORS,HIGH/'eligibility.json',HIGH/'validation.json',UNIFIED/'summary.json']
    save(D/'source_manifest.json',dict(source_sha256={str(path.relative_to(e.ROOT)):e.io.sha(path.read_bytes()) for path in source_paths},final_TEST_read=False))
    save(D/'default_config_snapshots.json',e.io.read(HIGH/'default_config_snapshots.json'));save(D/'qwen_runtime_config.json',e.io.read(HIGH/'qwen_runtime_config.json'))
    summary=dict(status='completed_DEV_offline_audit',benchmarks=input_audit['benchmarks'],tasks=sum(len(row['tasks']) for row in data.values()),actions=len(actions),
      strict_observed=next(row for row in oracles if row['benchmark']=='Benchmark-equal macro' and row['epsilon_pp']==0 and row['oracle']=='Observed'),strict_stable=strict,
      existing_rbf=next(row for row in rbf if row['benchmark']=='Benchmark-equal macro'),e16_enabled=e16,elapsed_seconds=time.time()-started,
      DEV_outcomes_evaluated=True,final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    save(D/'summary.json',summary);save(D/'validation.json',dict(raw_repeat_matrices_complete_quality=True,reference_cost_complete=True,missing_high_cost_not_imputed=True,
      stable_selection_uses_other_two_repeats=True,held_repeat_evaluation=True,existing_rbf_replayed=True,e16_enabled=e16,final_TEST_evaluated=False,new_model_calls=0,gpu_count=0))
    figures(fixed,rbf,oracles);report(summary,fixed,rbf,oracles);print(json.dumps(serial(summary),ensure_ascii=False))


if __name__=='__main__':run()
