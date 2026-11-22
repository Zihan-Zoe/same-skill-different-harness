"""Reproducible E03 development analysis on frozen historical executions."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import os
import time
from pathlib import Path

import numpy as np

from paper_router.code.paths import CODE_DIR, E03_DIR, ROOT
from paper_router.code.pipeline import read, write, sha, csv_write
from paper_router.code.e03_inputs import PROTOCOL, PROTOCOL_PATH, prepare, freeze, save_gz, action_id
from paper_router.code.e03_features import build_feature_bank
from paper_router.code.e03_learning import run_portfolio
from paper_router.code.e03_statistics import paired_interaction, paired_difference
from paper_router.code.decision_methods import crossfit_reference


def planned_contrasts(portfolios):
    """All declared contrasts, independent of their observed outcomes."""
    specs = []
    for portfolio in portfolios:
        scope, b, name = portfolio['scope'], portfolio['manifest']['benchmark'], portfolio['name']
        base = []
        def add(family, first, second, fixed, cells):
            base.append(dict(portfolio=name, benchmark=b, scope=scope, family=family,
                             first=first, second=second, fixed=fixed, cells=cells))
        if scope == 'qwen_main':
            for s in PROTOCOL['skills'][1:]:
                add('skill_harness', s+' - no_skill', 'H2 - H1', 'Qwen; Default',
                    [action_id('Qwen',h,skill) for h,skill in
                     [('H1','no_skill'),('H1',s),('H2','no_skill'),('H2',s)]])
        elif scope == 'cross_model_shared_skills':
            for m in PROTOCOL['models'][1:]:
                add('harness_model', 'H2 - H1', m+' - Qwen', 'no_skill; Default',
                    [action_id(model,h,'no_skill') for model,h in
                     [('Qwen','H1'),('Qwen','H2'),(m,'H1'),(m,'H2')]])
                for s in PROTOCOL['skills'][1:]:
                    for h in PROTOCOL['harnesses']:
                        add('skill_model', s+' - no_skill', m+' - Qwen', h+'; Default',
                            [action_id(model,h,skill) for model,skill in
                             [('Qwen','no_skill'),('Qwen',s),(m,'no_skill'),(m,s)]])
        elif scope == 'qwen_budget':
            for s in PROTOCOL['skills']:
                for low,high in [('Low','Medium'),('Medium','High')]:
                    add('harness_budget', 'H2 - H1', high+' - '+low, 'Qwen; '+s,
                        [action_id('Qwen',h,s,budget) for budget,h in
                         [(low,'H1'),(low,'H2'),(high,'H1'),(high,'H2')]])
        for spec in base:
            if not set(spec['cells']).issubset(portfolio['manifest']['actions']):
                raise ValueError('A planned action was not actually evaluated')
            for subgroup in (['all','meta','non_meta'] if b=='LiveMath' else ['all']):
                item=dict(spec, subgroup=subgroup)
                item['contrast_id']=sha(json.dumps(item,sort_keys=True).encode())[:16]
                specs.append(item)
    return specs


def action_summary(portfolios):
    rows=[]
    for p in portfolios:
        cells=defaultdict(list)
        for r in p['rows']:
            cells[r['action'],r['split']].append(r)
        for (action,split), observations in sorted(cells.items()):
            item=dict(portfolio=p['name'],scope=p['scope'],benchmark=p['manifest']['benchmark'],
                action=action,split=split,**p['manifest']['action_factors'][action],
                tasks=len({r['task_id'] for r in observations}),records=len(observations),
                quality=float(np.mean([r['score'] for r in observations])))
            for field in ['observed_tokens','observed_calls']:
                values=[r.get(field) for r in observations]
                item[field+'_missing_records']=sum(x is None for x in values)
                item[field]=None if any(x is None for x in values) else float(np.mean(values))
            rows.append(item)
    return rows


def reference_gaps(portfolio, result):
    """E02's kappa=2 repeat-crossfit reference, not a deployable oracle/regret."""
    paired=read(Path(result['paired_path']))
    actions, tasks, groups=paired['actions'],paired['validation_tasks'],paired['canonical_groups']
    lookup={(r['task_id'],r['action'],r['repeat']):r for r in portfolio['rows']}
    train=sorted({r['task_id'] for r in portfolio['rows'] if r['split']=='train'})
    def scores(ids):
        return np.array([[[lookup[t,a,r]['score'] for r in (1,2,3)] for a in actions] for t in ids])
    tq,vq=scores(train),scores(tasks)
    # Dummy zero arrays disable cost entirely; they are never recorded as costs.
    ref=crossfit_reference(vq,np.zeros_like(vq),prior_scores=tq.mean(axis=(0,2)),
        prior_costs=np.zeros(len(actions)),prior_repeats=PROTOCOL['learner']['reference_prior_repeats'])
    quality=ref['quality_per_task']
    rows=[]
    for policy,observed in paired['observed_quality_per_task'].items():
        gap=paired_difference(100*(quality-np.asarray(observed)),groups,
            bootstrap_samples=PROTOCOL['bootstrap_samples'],seed=PROTOCOL['bootstrap_seed'])
        rows.append(dict(portfolio=portfolio['name'],benchmark=portfolio['manifest']['benchmark'],
            policy=policy,reference_quality=float(quality.mean()),policy_quality=float(np.mean(observed)),
            reference_gap_pp=gap['mean'],ci_low_pp=gap['ci_low'],ci_high_pp=gap['ci_high'],
            reference_prior_repeats=2,reference_unstable_choice_fraction=ref['unstable_choice_fraction'],
            interpretation='retrospective repeat-crossfit reference gap; can be negative; not exact regret or an upper bound'))
    resource_rows=[]
    for policy,choices in paired['selected_actions'].items():
        item=dict(portfolio=portfolio['name'],benchmark=portfolio['manifest']['benchmark'],policy=policy)
        for resource in ('observed_tokens','observed_calls'):
            vals=[]
            for i,t in enumerate(tasks):
                selected=actions if choices is None else [choices[i]]
                measurements=[lookup[t,a,r].get(resource) for a in selected for r in (1,2,3)]
                vals.append(None if any(x is None for x in measurements) else float(np.mean(measurements)))
            item[resource+'_missing_tasks']=sum(v is None for v in vals)
            item[resource]=None if any(v is None for v in vals) else float(np.mean(vals))
        item['cost_scope']='selected execution returned-response subtotal; no dollar cost or end-to-end time claim'
        resource_rows.append(item)
    write(E03_DIR/'learning'/('reference_'+sha(portfolio['name'].encode())[:16]+'.json'),
        dict(portfolio=portfolio['name'],validation_tasks=tasks,canonical_groups=groups,
             reference_quality_per_task=quality.tolist(),reference_choices=ref['choice_per_repeat'].tolist(),
             cost_evaluated=False,prior_repeats=2))
    return rows,resource_rows


def run():
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(key)!='1':
            raise ValueError(f'Set {key}=1 for the frozen CPU-only E03 analysis')
    started=time.perf_counter()
    resolved=read(E03_DIR/'resolved_analysis_config.json')
    if resolved['protocol']!=PROTOCOL or resolved['protocol_sha256']!=sha(PROTOCOL_PATH.read_bytes()):
        raise ValueError('Resolved configuration differs from frozen protocol')
    print(json.dumps(resolved,ensure_ascii=False),flush=True)
    portfolios,core_audit,cross_audit=prepare()
    main_rows=[r for p in portfolios if p['scope']=='qwen_main' for r in p['rows']]
    bank,features=build_feature_bank(main_rows)
    if len(bank)!=len({(r['benchmark'],r['task_id']) for r in main_rows}) or any(not text.strip() for text in bank.values()):
        raise ValueError('Every planned development task needs legal frozen text')
    save_gz(E03_DIR/'features.jsonl.gz',features)
    # Choices are public input; IDs are used only to join frozen metadata.
    from paper_router.code.e03_features import live_math_subgroups
    subgroups=live_math_subgroups(features)
    freeze(E03_DIR/'livemath_subgroups.json',subgroups)
    grouped=defaultdict(list)
    for row in features:
        grouped[row['benchmark']].append(row)
    feature_audit=[]
    for b,rows in sorted(grouped.items()):
        source_fields=('source','source_sha256','allowed_fields','transform',
                       'historical_metadata_source','historical_metadata_sha256',
                       'historical_manifest','historical_sha_field','historical_source_sha256',
                       'historical_input_verified')
        item=dict(benchmark=b,tasks=len(rows),train_tasks=sum(r['split']=='train' for r in rows),
                  validation_tasks=sum(r['split']=='validation' for r in rows),
                  missing_tasks=sum(r['status']!='available' for r in rows),
                  **{field:rows[0].get(field) for field in source_fields})
        if b=='LiveMath':
            item['subgroups']={split:dict(Counter(subgroups[r['task_id']] for r in rows if r['split']==split))
                               for split in ('train','validation')}
        feature_audit.append(item)
    freeze(E03_DIR/'feature_audit.json',dict(benchmarks=feature_audit,features_sha256=sha((E03_DIR/'features.jsonl.gz').read_bytes()),
        test_outcomes_read=False,feature_dimension=69,task_ids_used_as_features=False))
    specs=planned_contrasts(portfolios)
    freeze(E03_DIR/'contrast_manifest.json',dict(contrasts=specs,protocol_sha256=resolved['protocol_sha256']))
    # Freeze exact analysis implementation after all inputs, before any new result.
    freeze(E03_DIR/'implementation_freeze.json',{str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in
        [CODE_DIR/f for f in ['e03.py','e03_inputs.py','e03_features.py','e03_learning.py',
                              'e03_statistics.py','e03_cross_skills.py','decision_methods.py']]})
    csv_write(E03_DIR/'action_matrix_summary.csv',action_summary(portfolios))
    val_by_name={p['name']:[r for r in p['rows'] if r['split']=='validation'] for p in portfolios}
    interactions,paired_rows=[],[]
    for spec in specs:
        rows=val_by_name[spec['portfolio']]
        if spec['subgroup']!='all':
            rows=[r for r in rows if subgroups[r['task_id']]==spec['subgroup']]
        stats,paired=paired_interaction(rows,spec['cells'],bootstrap_samples=PROTOCOL['bootstrap_samples'],seed=PROTOCOL['bootstrap_seed'])
        interactions.append(dict(spec,**stats))
        paired_rows.extend(dict(contrast_id=spec['contrast_id'],**row) for row in paired)
    csv_write(E03_DIR/'interactions.csv',interactions)
    save_gz(E03_DIR/'paired_interactions.jsonl.gz',paired_rows)
    print(f'E03: completed {len(interactions)} predeclared interaction contrasts',flush=True)
    summaries,contrasts,references,resources,coverage=[],[],[],[],[]
    settings=dict(PROTOCOL['learner'],bootstrap_samples=PROTOCOL['bootstrap_samples'],
                  bootstrap_seed=PROTOCOL['bootstrap_seed'],repeats=PROTOCOL['repeats'])
    for p in portfolios:
        result=run_portfolio(p['name'],p['rows'],bank,E03_DIR,protocol=settings)
        if result['coverage']['status']!='complete':
            raise ValueError('A frozen learning portfolio became incomplete')
        summaries.extend(result['summary_rows']); contrasts.extend(result['contrast_rows'])
        coverage.append(result['coverage'])
        gaps,costs=reference_gaps(p,result)
        references.extend(gaps);resources.extend(costs)
        print('E03: learned and evaluated '+p['name'],flush=True)
    for filename,rows in [('learning_summary',summaries),('learning_contrasts',contrasts),
                          ('reference_gaps',references),('policy_resources',resources)]:
        csv_write(E03_DIR/(filename+'.csv'),rows)
    summary=dict(status='completed_development_E03',date='2026-09-09',portfolios=len(portfolios),
        development_task_views=len(bank),unique_records=len({(r['source'],r['source_sha256']) for p in portfolios for r in p['rows']}),
        contrasts=len(interactions),contrast_families=dict(Counter(r['family'] for r in interactions)),
        full_benchmark_contrasts=sum(r['subgroup']=='all' for r in interactions),
        livemath_subgroup_contrasts=sum(r['subgroup']!='all' for r in interactions),
        learning_coverage=coverage,core_records=34824+39456,cross_records=cross_audit['records'],
        token_contrasts_unavailable=sum(r['tokens_interaction'] is None for r in interactions),
        calls_contrasts_unavailable=sum(r['calls_interaction'] is None for r in interactions),
        no_default_medium_substitution=True,test_outcomes_read=False,target_model_calls=0,gpu_count=0,
        elapsed_seconds=time.perf_counter()-started,protocol_sha256=resolved['protocol_sha256'],
        remaining_scope=['cross-model budget interactions await complete audited API sweep',
            'six Qwen benchmarks not in the frozen E02 budget snapshot; live queue coverage not audited here',
            'end-to-end deployment latency and full monetary costs not recoverable from these frozen derivatives',
            'E04 stronger baselines, E05 method and independent locked-test validation remain'],
        interpretation='Development interaction and task-text selection diagnostic; not confirmatory deployment evidence')
    write(E03_DIR/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


if __name__=='__main__':
    run()
