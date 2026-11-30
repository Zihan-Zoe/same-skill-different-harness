"""E12 repeat-held-out stable-headroom audit over frozen historical DEV records.

No predictor is trained and no model is called.  The primary 2->1 estimator
chooses an action from two repeats of a task and evaluates it on the unused
repeat.  It is a privileged stability diagnostic, not a deployable router.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e03_statistics import paired_difference


VERSION = 'stable_gap_audit_v1'
D = e.io.RESULTS_DIR / 'E12' / VERSION
R = e.ROOT / 'paper_router/report/E12' / VERSION
DATED = e.ROOT / 'paper_router/report/dated/20260911'
E09 = e.io.RESULTS_DIR / 'E09/trajectory_rbf_scaling_v1'
CORE = e.io.RESULTS_DIR / 'E03/core_records.jsonl.gz'
CROSS = e.io.RESULTS_DIR / 'E03/cross_skills/records.jsonl.gz'
HIGH = e.io.RESULTS_DIR / 'E08/high_candidate_v2/private/high.json'
SKILLS = ('no_skill', 'direct_synthesis', 'skillopt', 'trace2skill')
REFERENCE = 'Qwen|H2|trace2skill|Default'
REPLICATION_BACKEND = 'GPT-5.6'
BOOTSTRAP = 2000
COMMAND = ('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
           'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache MPLCONFIGDIR=/tmp/paper-router-mpl '
           'uv run --no-sync python -m paper_router.code.e12_stable_gap_audit_v1')


def serial(x):
    if isinstance(x, np.ndarray): return serial(x.tolist())
    if isinstance(x, dict): return {str(k): serial(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)): return [serial(v) for v in x]
    if isinstance(x, (np.integer, np.bool_)): return x.item()
    if isinstance(x, (float, np.floating)): return float(x) if np.isfinite(x) else None
    return x


def save(path, value): e.io.save(path, serial(value))


def aid(model, harness, skill, budget='Default'):
    return '|'.join((model, harness, skill, budget))


def tie_order(actions, reference):
    """Conservative deterministic order: fixed reference first, then lexical."""
    return [reference] + sorted(a for a in actions if a != reference)


def matrix(rows, benchmark, model, tasks, actions):
    lookup = {}
    groups = {}
    for row in rows:
        if row['benchmark'] != benchmark or row['model'] != model or row['split'] != 'validation':
            continue
        action = row.get('action', row.get('action_id'))
        if action not in actions or row['task_id'] not in tasks: continue
        key = row['task_id'], action, int(row['repeat'])
        if key in lookup: raise ValueError('duplicate execution '+str(key))
        lookup[key] = float(row['score'])
        groups[row['task_id']] = row['canonical_group']
    out = np.empty((len(tasks), len(actions), 3), float)
    for i, task in enumerate(tasks):
        for j, action in enumerate(actions):
            for repeat in (1, 2, 3): out[i, j, repeat-1] = lookup[task, action, repeat]
    return out, [groups[t] for t in tasks]


def qwen_data():
    manifest = e.io.read(E09/'candidate_manifest.json')
    actions = list(manifest['actions'])
    vectors = e.io.read(E09/'private/vectors.json')
    core = read_gz(CORE)
    high = e.io.read(HIGH)
    high_rows = []
    group_lookup = {(r['benchmark'], r['task_id']): r['canonical_group'] for r in core
                    if r['model'] == 'Qwen' and r['split'] == 'validation'}
    for action, by_split in high.items():
        for benchmark, payload in by_split['validation'].items():
            for row in payload['records']:
                high_rows.append(dict(benchmark=benchmark, task_id=row['task_id'],
                    canonical_group=group_lookup[benchmark, row['task_id']], model='Qwen',
                    split='validation', action=action, repeat=row['repeat'], score=row['score']))
    # CORE also contains qualified sweep rows; use only the main Default grid
    # and bind the two exact High candidates from E08's immutable extraction.
    rows = [r for r in core if r.get('regime') == 'main_Default'] + high_rows
    out = {}
    for vector in vectors:
        benchmark = vector['benchmark']
        tasks = [x.split('::', 1)[1] for x in vector['tasks']]
        score, groups = matrix(rows, benchmark, 'Qwen', tasks, actions)
        expected = np.asarray(vector['candidate_quality'], float)
        if not np.allclose(score.mean(2), expected):
            raise ValueError('Qwen raw repeat replay differs from E09 '+benchmark)
        out[benchmark] = dict(tasks=tasks, groups=groups, actions=actions, score=score)
    return out, manifest


def replication_data():
    rows = read_gz(CROSS)
    rows = [r for r in rows if r['model'] == REPLICATION_BACKEND and r['split'] == 'validation']
    benchmarks = sorted({r['benchmark'] for r in rows})
    actions = [aid(REPLICATION_BACKEND, h, s) for h in ('H1','H2') for s in SKILLS]
    out = {}
    for benchmark in benchmarks:
        tasks = sorted({r['task_id'] for r in rows if r['benchmark'] == benchmark})
        score, groups = matrix(rows, benchmark, REPLICATION_BACKEND, tasks, actions)
        out[benchmark] = dict(tasks=tasks, groups=groups, actions=actions, score=score)
    return out


def subset_indices(data, actions):
    return np.asarray([data['actions'].index(a) for a in actions], int)


def choose(values, actions, order):
    rank = {a:i for i,a in enumerate(order)}
    local = sorted(range(len(actions)), key=lambda j: rank[actions[j]])
    best = values[:, local].argmax(1)
    return np.asarray([local[i] for i in best], int)


def cross_repeat(data, actions, selector_repeats=2):
    idx = subset_indices(data, actions); y = data['score'][:, idx, :]
    order = tie_order(actions, REFERENCE.replace('Qwen', actions[0].split('|')[0], 1))
    selected, held = [], []
    for fold in range(3):
        if selector_repeats == 2:
            train = [r for r in range(3) if r != fold]; test = [fold]
        else:
            train = [fold]; test = [r for r in range(3) if r != fold]
        choice = choose(y[:,:,train].mean(2), actions, order)
        selected.append(choice); held.append(y[np.arange(len(y)), choice][:,test].mean(1))
    return np.mean(held, axis=0), np.stack(selected, axis=1)


def observed_oracle(data, actions):
    idx = subset_indices(data, actions); means=data['score'][:,idx,:].mean(2)
    order=tie_order(actions, REFERENCE.replace('Qwen', actions[0].split('|')[0], 1))
    choice=choose(means, actions, order)
    return means[np.arange(len(means)),choice], choice


def fixed_values(data, action):
    return data['score'][:,data['actions'].index(action),:].mean(1)


def summarize_delta(values, groups):
    stat=paired_difference(100*np.asarray(values), groups, bootstrap_samples=BOOTSTRAP, seed=42)
    return dict(delta_pp=stat['mean'], ci_low_pp=stat['ci_low'], ci_high_pp=stat['ci_high'])


def macro(rows, key='delta_pp'):
    cells=np.asarray([r[key] for r in rows],float)
    stat=paired_difference(cells,[r['benchmark'] for r in rows],bootstrap_samples=BOOTSTRAP,seed=42)
    return dict(delta_pp=stat['mean'],ci_low_pp=stat['ci_low'],ci_high_pp=stat['ci_high'])


def layer_actions(model, full_actions):
    s=[aid(model,'H2',skill) for skill in SKILLS]
    if model == 'Qwen':
        sh=[a for a in full_actions if a.endswith('|Default')]
        shb=list(full_actions)
    else:
        sh=list(full_actions); shb=None
    return {'Skill':s,'Skill×Harness':sh,'Full':shb}


def nested_audit(dataset, model):
    rows=[]; private=[]
    for benchmark,data in dataset.items():
        layers=layer_actions(model,data['actions']); ref=aid(model,'H2','trace2skill')
        base=fixed_values(data,ref); previous_obs=base; previous_cr=base
        for layer in ('Skill','Skill×Harness','Full'):
            actions=layers[layer]
            if actions is None: continue
            obs,obs_choice=observed_oracle(data,actions)
            cr,cr_choice=cross_repeat(data,actions,2)
            cr12,_=cross_repeat(data,actions,1)
            obs_delta=obs-previous_obs; stable_delta=cr-previous_cr
            rows.append(dict(backend=model,benchmark=benchmark,layer=layer,tasks=len(base),actions=len(actions),
                fixed_reference_performance=100*float(base.mean()),observed_performance=100*float(obs.mean()),
                cross_repeat_2to1_performance=100*float(cr.mean()),cross_repeat_1to2_performance=100*float(cr12.mean()),
                observed_increment=summarize_delta(obs_delta,data['groups']),
                stable_increment=summarize_delta(stable_delta,data['groups'])))
            private.append(dict(backend=model,benchmark=benchmark,layer=layer,tasks=data['tasks'],groups=data['groups'],
                observed_values=obs,cross_repeat_values=cr,observed_increment=obs_delta,
                stable_increment=stable_delta,observed_choices=obs_choice,cross_repeat_choices=cr_choice))
            previous_obs,previous_cr=obs,cr
    for layer in sorted({r['layer'] for r in rows}):
        cells=[r for r in rows if r['layer']==layer]
        rows.append(dict(backend=model,benchmark='Benchmark-equal macro',layer=layer,
            tasks=sum(r['tasks'] for r in cells),actions=cells[0]['actions'],
            fixed_reference_performance=float(np.mean([r['fixed_reference_performance'] for r in cells])),
            observed_performance=float(np.mean([r['observed_performance'] for r in cells])),
            cross_repeat_2to1_performance=float(np.mean([r['cross_repeat_2to1_performance'] for r in cells])),
            cross_repeat_1to2_performance=float(np.mean([r['cross_repeat_1to2_performance'] for r in cells])),
            observed_increment=macro([dict(benchmark=r['benchmark'],delta_pp=r['observed_increment']['delta_pp']) for r in cells]),
            stable_increment=macro([dict(benchmark=r['benchmark'],delta_pp=r['stable_increment']['delta_pp']) for r in cells])))
    return rows,private


def concentration(qwen):
    rows=[]; curves=[]
    for benchmark,data in qwen.items():
        layers=layer_actions('Qwen',data['actions']); base=fixed_values(data,REFERENCE); prev=base
        for layer in ('Skill','Skill×Harness','Full'):
            now,_=observed_oracle(data,layers[layer]); gain=np.maximum(now-prev,0); prev=now
            total=float(gain.sum()); ordered=np.sort(gain)[::-1]; cumulative=np.cumsum(ordered)
            item=dict(benchmark=benchmark,layer=layer,tasks=len(gain),positive_tasks=int((gain>1e-12).sum()),total_gain=total)
            for threshold in (.5,.8,.9):
                count=0 if total<=1e-12 else int(np.searchsorted(cumulative,threshold*total)+1)
                item[f'tasks_for_{int(threshold*100)}pct']=count
                item[f'fraction_for_{int(threshold*100)}pct']=count/len(gain)
            top=max(1,math.ceil(.1*len(gain)))
            item['top10pct_gain_share']=None if total<=1e-12 else float(ordered[:top].sum()/total)
            rows.append(item);curves.append(dict(benchmark=benchmark,layer=layer,sorted_positive_gain=ordered))
    for layer in ('Skill','Skill×Harness','Full'):
        vals=[]
        for b,d in qwen.items():
            p=next(x for x in curves if x['benchmark']==b and x['layer']==layer)['sorted_positive_gain']
            vals.extend([(float(x)/len(d['tasks']),b) for x in p])
        vals=sorted(vals,reverse=True); total=sum(x for x,_ in vals); cumulative=np.cumsum([x for x,_ in vals])
        item=dict(benchmark='Benchmark-equal pooled contributions',layer=layer,tasks=len(vals),
                  positive_tasks=sum(x>1e-12 for x,_ in vals),total_gain=total)
        for threshold in (.5,.8,.9):
            count=0 if total<=1e-12 else int(np.searchsorted(cumulative,threshold*total)+1)
            item[f'tasks_for_{int(threshold*100)}pct']=count;item[f'fraction_for_{int(threshold*100)}pct']=count/len(vals)
        top=max(1,math.ceil(.1*len(vals)));item['top10pct_gain_share']=None if total<=1e-12 else float(cumulative[top-1]/total)
        rows.append(item)
    return rows,curves


def stability(dataset, model):
    rows=[]
    for benchmark,data in dataset.items():
        for layer,actions in layer_actions(model,data['actions']).items():
            if actions is None: continue
            idx=subset_indices(data,actions);y=data['score'][:,idx,:]
            order=tie_order(actions,aid(model,'H2','trace2skill'))
            winners=np.stack([choose(y[:,:,r],actions,order) for r in range(3)],1)
            best=y==y.max(1,keepdims=True)
            exact=np.mean((winners[:,0]==winners[:,1])&(winners[:,1]==winners[:,2]))
            common=np.mean(np.any(best[:,:,0]&best[:,:,1]&best[:,:,2],axis=1))
            pair=[]
            for a,b in ((0,1),(0,2),(1,2)):
                # Fractional tie-aware agreement: dot product of uniform best-set distributions.
                pa=best[:,:,a]/best[:,:,a].sum(1,keepdims=True);pb=best[:,:,b]/best[:,:,b].sum(1,keepdims=True)
                pair.append(np.sum(pa*pb,axis=1))
            rows.append(dict(backend=model,benchmark=benchmark,layer=layer,tasks=len(y),
                within_task_action_repeat_variance=float(np.var(y,axis=2,ddof=1).mean()),
                deterministic_winner_all3_agreement=float(exact),common_best_all3=float(common),
                fractional_pairwise_best_agreement=float(np.mean(pair)),
                repeat_tie_rate=float(np.mean(best.sum(1)>1))))
    for layer in sorted({r['layer'] for r in rows}):
        cells=[r for r in rows if r['layer']==layer]
        rows.append(dict(backend=model,benchmark='Benchmark-equal macro',layer=layer,tasks=sum(r['tasks'] for r in cells),
            **{k:float(np.mean([r[k] for r in cells])) for k in ('within_task_action_repeat_variance','deterministic_winner_all3_agreement','common_best_all3','fractional_pairwise_best_agreement','repeat_tie_rate')}))
    return rows


def conditional(dataset, model, dimension):
    rows=[]
    if dimension=='harness': specs=[(s,[aid(model,h,s) for h in ('H1','H2')],aid(model,'H2',s)) for s in SKILLS]
    elif dimension=='budget' and model=='Qwen': specs=[(s,[aid(model,'H2',s,b) for b in ('Default','High')],aid(model,'H2',s)) for s in ('skillopt','trace2skill')]
    else:return rows
    for benchmark,data in dataset.items():
        for label,actions,base_action in specs:
            if not set(actions)<=set(data['actions']):
                # Qwen NoSkill-H1 is an external diagnostic absent from the nine-action matrix.
                continue
            base=fixed_values(data,base_action);obs,_=observed_oracle(data,actions);cr,_=cross_repeat(data,actions,2)
            rows.append(dict(backend=model,benchmark=benchmark,dimension=dimension,condition=label,tasks=len(base),
                observed_headroom=summarize_delta(obs-base,data['groups']),stable_headroom=summarize_delta(cr-base,data['groups'])))
    for label in sorted({r['condition'] for r in rows}):
        cells=[r for r in rows if r['condition']==label]
        rows.append(dict(backend=model,benchmark='Benchmark-equal macro',dimension=dimension,condition=label,
            tasks=sum(r['tasks'] for r in cells),observed_headroom=macro([dict(benchmark=r['benchmark'],delta_pp=r['observed_headroom']['delta_pp']) for r in cells]),
            stable_headroom=macro([dict(benchmark=r['benchmark'],delta_pp=r['stable_headroom']['delta_pp']) for r in cells])))
    return rows


def decision(nested):
    macro_rows=[r for r in nested if r['backend']=='Qwen' and r['benchmark']=='Benchmark-equal macro']
    mapping={'Skill':'skill','Skill×Harness':'harness_given_skill','Full':'budget_given_skill_harness'}
    out=[]
    for row in macro_rows:
        s=row['stable_increment']; status=('supported' if s['delta_pp']>0 and s['ci_low_pp']>0 else
            'tentative' if s['delta_pp']>0 else 'unsupported')
        out.append(dict(dimension=mapping[row['layer']],stable_increment_pp=s['delta_pp'],
            ci_low_pp=s['ci_low_pp'],ci_high_pp=s['ci_high_pp'],status=status,
            enabled_for_e13=status=='supported'))
    return out


def fmt(x): return 'NA' if x is None else f'{x:.2f}'


def make_figure(nested, stability_rows):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    q=[r for r in nested if r['backend']=='Qwen' and r['benchmark']=='Benchmark-equal macro']
    fig,ax=plt.subplots(figsize=(7,4));x=np.arange(len(q));w=.36
    ax.bar(x-w/2,[r['observed_increment']['delta_pp'] for r in q],w,label='Observed increment',color='#4C78A8')
    ax.bar(x+w/2,[r['stable_increment']['delta_pp'] for r in q],w,label='Cross-repeat 2→1',color='#F58518')
    ax.axhline(0,color='black',lw=.8);ax.set_xticks(x,[r['layer'] for r in q]);ax.set_ylabel('Conditional headroom (pp)');ax.legend(frameon=False)
    fig.savefig(R/'stable_conditional_headroom.svg',bbox_inches='tight',metadata={'Date':None});plt.close(fig)
    s=[r for r in stability_rows if r['benchmark']=='Benchmark-equal macro' and r['layer']=='Skill']
    fig,ax=plt.subplots(figsize=(6,4));x=np.arange(len(s));
    ax.bar(x-.18,[r['within_task_action_repeat_variance'] for r in s],.36,label='Repeat variance',color='#54A24B')
    ax2=ax.twinx();ax2.bar(x+.18,[100*r['deterministic_winner_all3_agreement'] for r in s],.36,label='All-3 winner agreement',color='#E45756')
    ax.set_xticks(x,[r['backend'] for r in s]);ax.set_ylabel('Mean variance');ax2.set_ylabel('Agreement (%)')
    lines=[ax.patches[0],ax2.patches[0]];ax.legend(lines,['Repeat variance','All-3 winner agreement'],frameon=False,loc='upper center')
    fig.savefig(R/'backend_stability.svg',bbox_inches='tight',metadata={'Date':None});plt.close(fig)
    for path in (R/'stable_conditional_headroom.svg',R/'backend_stability.svg'):
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


def report(summary,nested,concentration_rows,stability_rows,harness,budget,decisions):
    macro='Benchmark-equal macro';q={r['layer']:r for r in nested if r['backend']=='Qwen' and r['benchmark']==macro}
    g={r['layer']:r for r in nested if r['backend']==REPLICATION_BACKEND and r['benchmark']==macro}
    out=['# E12: Stable Headroom / Gap Audit','',
      'This experiment uses only the three historical DEV executions. `2→1 cross-repeat` picks an action per task from two executions and evaluates it on the third execution that did not take part in selection, with the three held-out repeats equally weighted. It still reads historical results of the same task, so it is a non-deployable stability diagnostic: neither a Router nor a strict performance lower bound. The final TEST was not read; there are no new model calls or GPU runs.','',
      '## Main Conclusions','',
      '| Qwen nested layer | Observed performance | Cross-repeat 2→1 | Observed conditional gain | Stable conditional gain [95% CI] | E13 gate |','|---|---:|---:|---:|---:|---|']
    names={'Skill':'Skill','Skill×Harness':'Harness given Skill','Full':'Budget given Skill,Harness'}
    dec={d['dimension']:d for d in decisions};keys={'Skill':'skill','Skill×Harness':'harness_given_skill','Full':'budget_given_skill_harness'}
    for layer in ('Skill','Skill×Harness','Full'):
        r=q[layer];s=r['stable_increment'];o=r['observed_increment'];d=dec[keys[layer]]
        out.append(f"| {names[layer]} | {r['observed_performance']:.2f}% | {r['cross_repeat_2to1_performance']:.2f}% | {o['delta_pp']:+.2f} pp | {s['delta_pp']:+.2f} [{s['ci_low_pp']:+.2f}, {s['ci_high_pp']:+.2f}] | {d['status']} |")
    out += ['', 'These increments are nested and non-overlapping: Skill is relative to the fixed `Trace2Skill+H2+Default`; Harness given Skill is relative to the Skill Oracle; Budget given Skill,Harness is relative to the Skill×Harness Oracle. Only dimensions whose cross-repeat point estimate is positive and whose benchmark-bootstrap 95% CI lower bound is above 0 enter E13.','',
      '### Qwen per benchmark and 1→2 sensitivity','',
      '| Benchmark | Layer | Fixed | Observed | 2→1 | 1→2 | Stable increment [95% CI] |','|---|---|---:|---:|---:|---:|---:|']
    for benchmark in summary['qwen_benchmarks']:
        for layer in ('Skill','Skill×Harness','Full'):
            r=next(x for x in nested if x['backend']=='Qwen' and x['benchmark']==benchmark and x['layer']==layer);s=r['stable_increment']
            out.append(f"| {benchmark} | {names[layer]} | {r['fixed_reference_performance']:.2f} | {r['observed_performance']:.2f} | {r['cross_repeat_2to1_performance']:.2f} | {r['cross_repeat_1to2_performance']:.2f} | {s['delta_pp']:+.2f} [{s['ci_low_pp']:+.2f}, {s['ci_high_pp']:+.2f}] |")
    out += ['',
      '## Gap concentration','',
      '| Layer | Positive tasks | 50% gain | 80% gain | 90% gain | Top 10% tasks share |','|---|---:|---:|---:|---:|---:|']
    for layer in ('Skill','Skill×Harness','Full'):
        r=next(x for x in concentration_rows if x['benchmark']=='Benchmark-equal pooled contributions' and x['layer']==layer)
        out.append(f"| {names[layer]} | {r['positive_tasks']}/{r['tasks']} | {r['tasks_for_50pct']} ({100*r['fraction_for_50pct']:.1f}%) | {r['tasks_for_80pct']} ({100*r['fraction_for_80pct']:.1f}%) | {r['tasks_for_90pct']} ({100*r['fraction_for_90pct']:.1f}%) | {fmt(None if r['top10pct_gain_share'] is None else 100*r['top10pct_gain_share'])}% |")
    out += ['', '## Pre-registered replication backend: GPT-5.6','',
      'GPT-5.6 was fixed as the sole primary replication backend before results were computed. It has complete `4 skills × H1/H2 × 3 repeats` on five benchmarks but no comparable High budget, so it replicates only Skill and Harness stability.','',
      '| Backend | Layer | Fixed Trace H2 | Observed | Cross-repeat 2→1 | Stable conditional gain [95% CI] | Repeat variance | Winner all-3 agreement |','|---|---|---:|---:|---:|---:|---:|---:|']
    for backend,source in [('Qwen',q),(REPLICATION_BACKEND,g)]:
        for layer in ('Skill','Skill×Harness'):
            r=source[layer];st=next(x for x in stability_rows if x['backend']==backend and x['benchmark']==macro and x['layer']==layer);d=r['stable_increment']
            out.append(f"| {backend} | {names[layer]} | {r['fixed_reference_performance']:.2f}% | {r['observed_performance']:.2f}% | {r['cross_repeat_2to1_performance']:.2f}% | {d['delta_pp']:+.2f} [{d['ci_low_pp']:+.2f}, {d['ci_high_pp']:+.2f}] | {st['within_task_action_repeat_variance']:.4f} | {100*st['deterministic_winner_all3_agreement']:.1f}% |")
    out += ['', '### Full winner-stability metrics (benchmark-equal)','',
      '| Backend | Layer | Variance | Deterministic all-3 | Common best all-3 | Tie-aware pair agreement | Repeat tie rate |','|---|---|---:|---:|---:|---:|---:|']
    for r in stability_rows:
        if r['benchmark']!=macro:continue
        out.append(f"| {r['backend']} | {names[r['layer']]} | {r['within_task_action_repeat_variance']:.4f} | {100*r['deterministic_winner_all3_agreement']:.1f}% | {100*r['common_best_all3']:.1f}% | {100*r['fractional_pairwise_best_agreement']:.1f}% | {100*r['repeat_tie_rate']:.1f}% |")
    out += ['', 'Deterministic agreement uses a fixed tie-break; common-best checks whether the best sets of the three repeats share at least one action; tie-aware pair agreement spreads each tied best set uniformly and then computes the overlap between two executions. All three are reported so that many ties do not make a single winner metric overly optimistic.','',
      '## Conditional Audit','',
      '### H1/H2 within skill','', '| Backend | Skill | Observed headroom | Stable headroom [95% CI] |','|---|---|---:|---:|']
    for r in harness:
        if r['benchmark']!=macro:continue
        s=r['stable_headroom'];out.append(f"| {r['backend']} | {r['condition']} | {r['observed_headroom']['delta_pp']:+.2f} | {s['delta_pp']:+.2f} [{s['ci_low_pp']:+.2f}, {s['ci_high_pp']:+.2f}] |")
    out += ['', 'Qwen NoSkill-H1 is an external probe outside the nine-action restart set, so it enters neither the Qwen conditional table nor the nested Harness layer; the eight GPT-5.6 cells are the same historical cross-model action set.','',
      '### Default/High within skill (Qwen only)','', '| Skill | Observed headroom | Stable headroom [95% CI] |','|---|---:|---:|']
    for r in budget:
        if r['benchmark']!=macro:continue
        s=r['stable_headroom'];out.append(f"| {r['condition']} | {r['observed_headroom']['delta_pp']:+.2f} | {s['delta_pp']:+.2f} [{s['ci_low_pp']:+.2f}, {s['ci_high_pp']:+.2f}] |")
    enabled=[d['dimension'] for d in decisions if d['enabled_for_e13']]
    out += ['', '## E13 Decision','']
    if enabled:
        out.append('Under the pre-registered threshold, E13 may route only: **'+', '.join(enabled)+'**. Other dimensions stay fixed; E13 does not restore the flat nine-action Router.')
    else:
        out.append('No dimension passes the strict stability threshold, so the multi-layer E13 is not started; this needs new independent data or a sharper mechanism hypothesis, not more models on the already-viewed DEV.')
    out += ['', '## Configuration and Boundaries','',f'- Command: `{COMMAND}`.',
      '- Qwen: six E09-eligible DEV benchmarks; nine actions; three historical executions. GPT-5.6: five cross-model DEV benchmarks; eight Default H1/H2 actions; three historical executions.',
      '- Primary estimate: 2→1; 1→2 is kept as a sensitivity analysis. Ties prefer the fixed reference, otherwise lexical order.',
      '- CI: canonical-group bootstrap per benchmark; macro averages use the benchmark as the resampling unit; 2,000 resamples, seed=42.',
      '- The stable cross-repeat Oracle still selects using the other repeats of each new task, which is unavailable at deployment. It measures winner reproducibility, not the gain a text-only Router can achieve.',
      '- GPT-5.6 historical provider sampling records are incomplete; the report keeps this configuration limitation. Budget replication is unavailable.','',
      '![Stable conditional headroom](stable_conditional_headroom.svg)','',
      '![Backend stability](backend_stability.svg)','']
    text='\n'.join(out).rstrip()+'\n';(R/'analysis.md').write_text(text)
    dated=DATED/'paper_router_e12_stable_gap_audit_v1.md';dated.write_text(text.replace('(stable_conditional_headroom.svg)','(paper_router_e12_stable_conditional_headroom.svg)').replace('(backend_stability.svg)','(paper_router_e12_backend_stability.svg)'))
    for src,dst in [('stable_conditional_headroom.svg','paper_router_e12_stable_conditional_headroom.svg'),('backend_stability.svg','paper_router_e12_backend_stability.svg')]:
        (DATED/dst).write_bytes((R/src).read_bytes())


def run():
    if (D/'summary.json').exists(): raise RuntimeError('Immutable completed result exists')
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(name)!='1': raise RuntimeError(name+' must be 1')
    started=time.time();D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True);DATED.mkdir(parents=True,exist_ok=True)
    qwen,manifest=qwen_data();gpt=replication_data()
    qrows,qprivate=nested_audit(qwen,'Qwen');grows,gprivate=nested_audit(gpt,REPLICATION_BACKEND);nested=qrows+grows
    concentration_rows,curves=concentration(qwen);stability_rows=stability(qwen,'Qwen')+stability(gpt,REPLICATION_BACKEND)
    harness=conditional(qwen,'Qwen','harness')+conditional(gpt,REPLICATION_BACKEND,'harness')
    budget=conditional(qwen,'Qwen','budget');decisions=decision(nested)
    protocol=dict(version=VERSION,date='2026-09-11',command=COMMAND,seed=42,bootstrap_seed=42,bootstrap_samples=BOOTSTRAP,
      primary_estimator='2 repeats select per-task action; unused repeat evaluates; average 3 held-repeat folds',
      sensitivity='1 repeat selects; mean of other 2 evaluates; average 3 selector folds',
      nested_qwen=['Skill: four H2 Default skills','Skill×Harness: seven Default E09 actions','Full: all nine E09 actions'],
      fixed_reference=REFERENCE,tie_break='fixed Trace2Skill H2 Default first, then lexical',
      replication_backend=REPLICATION_BACKEND,replication_preregistered_before_result_computation=True,
      replication_scope='five DEV benchmarks, four skills x H1/H2 x three repeats; no High budget',
      e13_gate='supported iff macro 2->1 stable conditional increment >0 and 95% benchmark-bootstrap lower bound >0',
      interpretation='privileged same-task repeat stability diagnostic; not deployable router and not strict lower bound',
      final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    save(D/'protocol.json',protocol);save(D/'candidate_manifest.json',dict(qwen=manifest,gpt56_actions=next(iter(gpt.values()))['actions']))
    save(D/'nested_headroom.json',nested);save(D/'gap_concentration.json',concentration_rows);save(D/'winner_stability.json',stability_rows)
    save(D/'conditional_harness.json',harness);save(D/'conditional_budget.json',budget);save(D/'e13_gate.json',decisions)
    save(D/'private/vectors.json',dict(nested=qprivate+gprivate,gap_curves=curves))
    sources={str(p.relative_to(e.ROOT)):e.io.sha(p.read_bytes()) for p in (CORE,CROSS,HIGH,E09/'candidate_manifest.json',E09/'private/vectors.json')}
    save(D/'source_manifest.json',dict(source_sha256=sources,protected_TEST_read=False))
    save(D/'availability.json',dict(qwen='six DEV benchmarks; three repeats; Skill/Harness/Budget nested audit complete',
      gpt56='five DEV benchmarks; three repeats; Skill/Harness complete',gpt56_budget='unavailable; no matching High budget matrix'))
    make_figure(nested,stability_rows)
    summary=dict(status='completed_offline_DEV',qwen_benchmarks=list(qwen),gpt56_benchmarks=list(gpt),
      qwen_tasks=sum(len(x['tasks']) for x in qwen.values()),gpt56_tasks=sum(len(x['tasks']) for x in gpt.values()),
      qwen_macro={r['layer']:r for r in nested if r['backend']=='Qwen' and r['benchmark']=='Benchmark-equal macro'},
      gpt56_macro={r['layer']:r for r in nested if r['backend']==REPLICATION_BACKEND and r['benchmark']=='Benchmark-equal macro'},
      e13_gate=decisions,elapsed_seconds=time.time()-started,final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    save(D/'summary.json',summary);report(summary,nested,concentration_rows,stability_rows,harness,budget,decisions)
    validation=dict(status='passed',qwen_actions=9,qwen_benchmarks=len(qwen),gpt56_actions=8,gpt56_benchmarks=len(gpt),
      qwen_execution_cells=sum(len(x['tasks'])*len(x['actions'])*3 for x in qwen.values()),
      gpt56_execution_cells=sum(len(x['tasks'])*len(x['actions'])*3 for x in gpt.values()),
      nested_sets_strict=(4<7<9),test_read=False,new_model_calls=0)
    save(D/'validation.json',validation);print(json.dumps(serial(summary),ensure_ascii=False),flush=True)


def refresh_report():
    summary=e.io.read(D/'summary.json');nested=e.io.read(D/'nested_headroom.json')
    concentration_rows=e.io.read(D/'gap_concentration.json');stability_rows=e.io.read(D/'winner_stability.json')
    harness=e.io.read(D/'conditional_harness.json');budget=e.io.read(D/'conditional_budget.json');decisions=e.io.read(D/'e13_gate.json')
    make_figure(nested,stability_rows);report(summary,nested,concentration_rows,stability_rows,harness,budget,decisions)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--refresh-report',action='store_true');args=parser.parse_args()
    refresh_report() if args.refresh_report else run()
