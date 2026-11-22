"""H3 extension of E03, preserving the frozen H1/H2 development analysis.

Only observed H3 NoSkill/SkillOpt Default cells enter the new candidate grid.
The existing task-text learner is refitted, including its TRAIN-best control.
No target API calls, GPU inference or protected router-test labels are needed.
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np

from paper_router.code.paths import CODE_DIR, ROOT, RESULTS_DIR, E03_DIR
from paper_router.code.pipeline import read, write, sha, csv_write
from paper_router.code.e03_inputs import prepare, freeze, read_gz, save_gz, action_id, validate_portfolio
from paper_router.code.e03 import planned_contrasts, action_summary
from paper_router.code.e03_features import build_feature_bank, live_math_subgroups
from paper_router.code.e03_learning import run_portfolio
from paper_router.code.e03_statistics import paired_interaction, paired_difference
from paper_router.code.e03_baselines import (
    plan_baselines, evaluate_baseline, compare_saved_policies, selected_source_manifest,
    valid_resource,
)
from paper_router.code.decision_methods import crossfit_reference

DEST = E03_DIR / 'h3_extension'
PROTOCOL_PATH = CODE_DIR / 'e03_h3_protocol.json'
H3_SKILLS = ('no_skill', 'skillopt')
NEW_CONTROLS = ('no_skill_h2', 'no_skill_h3', 'skillopt_h3')


def parent_snapshot():
    return {str(p.relative_to(RESULTS_DIR)): sha(p.read_bytes())
        for step in ('E00', 'E01', 'E02', 'E03')
        for p in sorted((RESULTS_DIR / step).rglob('*'))
        if p.is_file() and not p.is_relative_to(DEST)}


def assemble_portfolios(parent_portfolios, h3_rows):
    """Validate the measured sparse grid; never filter candidates on quality."""
    locations = {(r['benchmark'], r['task_id']): dict(split=r['split'], canonical_group=r['canonical_group'])
        for p in parent_portfolios if p['scope'] == 'qwen_main' for r in p['rows']}
    seen = set()
    for r in h3_rows:
        key = (r['benchmark'], r['task_id'])
        if key not in locations or locations[key] != dict(split=r['split'], canonical_group=r['canonical_group']):
            raise ValueError('H3 task/split/group is outside frozen development inputs')
        if r['split'] not in ('train', 'validation'):
            raise ValueError('Protected H3 outcome')
        if r['harness'] != 'H3' or r['skill'] not in H3_SKILLS or r['budget'] != 'Default':
            raise ValueError('Unexpected H3 action; no sweep or unmeasured skill substitution')
        if r['action'] != action_id(r['model'], 'H3', r['skill']):
            raise ValueError('H3 action label does not match its factors')
        identity = (r['benchmark'], r['task_id'], r['action'], r['repeat'])
        if identity in seen:
            raise ValueError('Duplicate H3 observation')
        seen.add(identity)
    portfolios, used = [], set()
    for p in parent_portfolios:
        rows = list(p['rows'])
        models = sorted({r['model'] for r in rows})
        expected_actions = set(p['manifest']['actions'])
        if p['scope'] != 'qwen_budget':
            additions = [dict(r, regime='main_Default') for r in h3_rows
                if r['benchmark'] == p['manifest']['benchmark'] and r['model'] in models]
            rows.extend(additions)
            expected_actions.update(action_id(model, 'H3', skill) for model in models for skill in H3_SKILLS)
            used.update((r['benchmark'], r['task_id'], r['action'], r['repeat']) for r in additions)
        if {r['action'] for r in rows} != expected_actions:
            raise ValueError('Missing or unexpected whole H3 candidate action')
        manifest = validate_portfolio(rows, locations)
        if len(manifest['actions']) != {'qwen_main': 10, 'cross_model_shared_skills': 40, 'qwen_budget': 24}[p['scope']]:
            raise ValueError('Expanded grid differs from declared 10/40/24 actions')
        for action, factors in manifest['action_factors'].items():
            if factors['harness'] == 'H3':
                parent_action = action_id(factors['model'], 'H2', factors['skill'])
                if factors['skill_sha256'] != p['manifest']['action_factors'][parent_action]['skill_sha256']:
                    raise ValueError('H3 and parent H2 skill bytes differ')
        digest = sha(json.dumps([(r['source'], r['source_sha256']) for r in sorted(rows,
            key=lambda r: (r['task_id'], r['action'], r['repeat']))], sort_keys=True).encode())
        portfolios.append(dict(name=p['name'], scope=p['scope'], rows=rows, manifest=dict(manifest,
            name=p['name'], scope=p['scope'], source_list_sha256=digest)))
    if used != seen:
        raise ValueError('H3 input includes undeclared model/benchmark observations')
    return portfolios


def plan_controls(portfolio, protocol):
    """Exact fixed recipes and a TRAIN-resource maximum, before evaluation."""
    plans, structure = plan_baselines(portfolio, protocol)
    actions = structure['actions']
    for policy in NEW_CONTROLS:
        recipe = protocol['policies'][policy]
        for model in sorted({f['model'] for f in actions.values()}):
            requested = dict(model=model, harness=recipe['harness'], skill=recipe['skill'],
                budget=recipe['sweep_budget' if portfolio['scope'] == 'qwen_budget' else 'main_budget'])
            matches = [a for a, f in actions.items() if all(f[k] == v for k, v in requested.items())]
            if len(matches) > 1:
                raise ValueError('Ambiguous H3 fixed control')
            action = matches[0] if matches else None
            plans.append(dict(portfolio=portfolio['name'], scope=portfolio['scope'],
                benchmark=structure['benchmark'], policy=policy, model=model, action=action,
                status='available' if action else 'unavailable',
                reason='' if action else 'exact_fixed_recipe_absent; H3 Default is not a sweep budget',
                requested=requested, action_metadata=actions[action] if action else None,
                selector_training_missing_token_records=None, selector_training_token_means=None))
    return plans, structure


def expanded_contrasts(portfolios):
    specs = planned_contrasts(portfolios)
    for p in portfolios:
        b, scope = p['manifest']['benchmark'], p['scope']
        base = []
        def add(family, first, second, fixed, cells):
            base.append(dict(portfolio=p['name'], benchmark=b, scope=scope,
                family=family, first=first, second=second, fixed=fixed, cells=cells))
        if scope == 'qwen_main':
            add('skill_harness_h3', 'skillopt - no_skill', 'H3 - H2', 'Qwen; Default',
                [action_id('Qwen', h, s) for h, s in
                 [('H2', 'no_skill'), ('H2', 'skillopt'), ('H3', 'no_skill'), ('H3', 'skillopt')]])
        elif scope == 'cross_model_shared_skills':
            for model in sorted({r['model'] for r in p['rows']} - {'Qwen'}):
                add('harness_model_h3', 'H3 - H2', model + ' - Qwen', 'no_skill; Default',
                    [action_id(m, h, 'no_skill') for m, h in
                     [('Qwen', 'H2'), ('Qwen', 'H3'), (model, 'H2'), (model, 'H3')]])
                add('skill_model_h3', 'skillopt - no_skill', model + ' - Qwen', 'H3; Default',
                    [action_id(m, 'H3', s) for m, s in
                     [('Qwen', 'no_skill'), ('Qwen', 'skillopt'), (model, 'no_skill'), (model, 'skillopt')]])
        for spec in base:
            if not set(spec['cells']).issubset(p['manifest']['actions']):
                raise ValueError('Unmeasured cell in H3 contrast')
            for subgroup in (['all', 'meta', 'non_meta'] if b == 'LiveMath' else ['all']):
                item = dict(spec, subgroup=subgroup)
                item['contrast_id'] = sha(json.dumps(item, sort_keys=True).encode())[:16]
                specs.append(item)
    return specs


def reference_and_resources(portfolio, result, protocol):
    paired = read(Path(result['paired_path']))
    actions, tasks, groups = paired['actions'], paired['validation_tasks'], paired['canonical_groups']
    lookup = {(r['task_id'], r['action'], r['repeat']): r for r in portfolio['rows']}
    train = sorted({r['task_id'] for r in portfolio['rows'] if r['split'] == 'train'})
    def scores(ids):
        return np.array([[[lookup[t, a, r]['score'] for r in protocol['repeats']] for a in actions] for t in ids])
    tq, vq = scores(train), scores(tasks)
    ref = crossfit_reference(vq, np.zeros_like(vq), prior_scores=tq.mean(axis=(0, 2)),
        prior_costs=np.zeros(len(actions)), prior_repeats=protocol['learner']['reference_prior_repeats'])
    quality = ref['quality_per_task']
    rows, resource_rows = [], []
    for policy, observed in paired['observed_quality_per_task'].items():
        gap = paired_difference(100 * (quality - np.asarray(observed)), groups,
            bootstrap_samples=protocol['bootstrap_samples'], seed=protocol['bootstrap_seed'])
        rows.append(dict(portfolio=portfolio['name'], benchmark=portfolio['manifest']['benchmark'], policy=policy,
            reference_quality=float(quality.mean()), policy_quality=float(np.mean(observed)),
            reference_gap_pp=gap['mean'], ci_low_pp=gap['ci_low'], ci_high_pp=gap['ci_high'],
            reference_prior_repeats=2, reference_unstable_choice_fraction=ref['unstable_choice_fraction'],
            interpretation='retrospective repeat-crossfit reference; may be lower than a policy; not deployable or an upper bound'))
    for policy, choices in paired['selected_actions'].items():
        item = dict(portfolio=portfolio['name'], benchmark=portfolio['manifest']['benchmark'], policy=policy)
        for resource in ('observed_tokens', 'observed_calls'):
            values = []
            for i, task in enumerate(tasks):
                selected = actions if choices is None else [choices[i]]
                measurements = [lookup[task, a, r].get(resource) for a in selected for r in protocol['repeats']]
                values.append(float(np.mean(measurements)) if all(valid_resource(v) for v in measurements) else None)
            item[resource + '_missing_tasks'] = sum(v is None for v in values)
            item[resource] = None if any(v is None for v in values) else float(np.mean(values))
        item['cost_scope'] = 'selected execution returned-response subtotal, including recorded H3 prefix and revision; no dollar or end-to-end cost claim'
        resource_rows.append(item)
    write(DEST / 'learning' / ('reference_' + sha(portfolio['name'].encode())[:16] + '.json'),
        dict(portfolio=portfolio['name'], validation_tasks=tasks, canonical_groups=groups,
            reference_quality_per_task=quality.tolist(), reference_choices=ref['choice_per_repeat'].tolist(),
            cost_evaluated=False, prior_repeats=2))
    return rows, resource_rows


def candidate_expansion(portfolio, result, protocol):
    paired = read(Path(result['paired_path']))
    original = read(E03_DIR / 'learning' / (sha(portfolio['name'].encode())[:16] + '_paired.json'))
    for key in ('validation_tasks', 'canonical_groups'):
        if paired[key] != original[key]:
            raise ValueError('Candidate expansion changed evaluation tasks/groups')
    rows = []
    for policy, values in paired['observed_quality_per_task'].items():
        previous = original['observed_quality_per_task'][policy]
        ci = paired_difference(100 * (np.asarray(values) - np.asarray(previous)), paired['canonical_groups'],
            bootstrap_samples=protocol['bootstrap_samples'], seed=protocol['bootstrap_seed'])
        rows.append(dict(portfolio=portfolio['name'], scope=portfolio['scope'], benchmark=portfolio['manifest']['benchmark'],
            policy=policy, old_actions=len(original['actions']), new_actions=len(paired['actions']),
            old_quality=float(np.mean(previous)), new_quality=float(np.mean(values)), quality_delta_pp=ci['mean'],
            quality_ci_low_pp=ci['ci_low'], quality_ci_high_pp=ci['ci_high']))
    return rows


def fixed_h3_contrasts(portfolio, structure, protocol):
    """Paired H3-minus-H2 quality for each model/skill, with no winner selection."""
    if portfolio['scope'] == 'qwen_budget':
        return []
    rows = []
    for model in sorted({f['model'] for f in structure['actions'].values()}):
        for skill in H3_SKILLS:
            actions = [action_id(model, h, skill) for h in ('H2', 'H3')]
            qualities = [np.asarray([np.mean([structure['lookup'][task, action, repeat]['score']
                for repeat in protocol['repeats']]) for task in structure['tasks']['validation']])
                for action in actions]
            ci = paired_difference(100 * (qualities[1] - qualities[0]), structure['groups']['validation'],
                bootstrap_samples=protocol['bootstrap_samples'], seed=protocol['bootstrap_seed'])
            rows.append(dict(portfolio=portfolio['name'], scope=portfolio['scope'],
                benchmark=structure['benchmark'], model=model, skill=skill,
                h2_action=actions[0], h3_action=actions[1], h2_quality=float(qualities[0].mean()),
                h3_quality=float(qualities[1].mean()), quality_delta_pp=ci['mean'],
                quality_ci_low_pp=ci['ci_low'], quality_ci_high_pp=ci['ci_high'],
                validation_tasks=len(structure['tasks']['validation']),
                validation_groups=len(set(structure['groups']['validation']))))
    return rows


def run():
    started = time.perf_counter()
    protocol = read(PROTOCOL_PATH)
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        if os.environ.get(key) != '1':
            raise ValueError('Set ' + key + '=1 for E03 CPU analysis')
    before = parent_snapshot()
    initial_snapshot = Path('/tmp/paper-router-before-h3.json')
    if initial_snapshot.exists() and before != read(initial_snapshot):
        raise ValueError('Parent results changed since H3 work began')
    freeze(DEST / 'parent_results_freeze.json', before)
    resolved = dict(protocol=protocol, protocol_sha256=sha(PROTOCOL_PATH.read_bytes()),
        output=str(DEST.relative_to(ROOT)),
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e03_h3',
        effective_runtime={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'UV_CACHE_DIR')},
        target_model_calls=0, gpu_count=0, test_outcomes_read=False)
    freeze(DEST / 'resolved_analysis_config.json', resolved)
    print(json.dumps(resolved, ensure_ascii=False), flush=True)
    parents, _, _ = prepare()
    h3_audit = read(DEST / 'inputs' / 'audit.json')
    h3_path = DEST / 'inputs' / 'records.jsonl.gz'
    if sha(h3_path.read_bytes()) != h3_audit['records_sha256']:
        raise ValueError('H3 audited record cache changed')
    h3 = read_gz(h3_path)
    portfolios = assemble_portfolios(parents, h3)
    freeze(DEST / 'action_manifest.json', dict(protocol_sha256=resolved['protocol_sha256'],
        h3_records_sha256=h3_audit['records_sha256'], portfolios=[p['manifest'] for p in portfolios],
        candidate_selection='all predeclared measured actions; no quality filtering', test_outcomes_read=False))
    main_rows = [r for p in portfolios if p['scope'] == 'qwen_main' for r in p['rows']]
    bank, features = build_feature_bank(main_rows)
    feature_sha = save_gz(DEST / 'features.jsonl.gz', features)
    original_features = read(E03_DIR / 'feature_audit.json')
    if feature_sha != original_features['features_sha256']:
        raise ValueError('H3 extension changed the frozen legal task-text feature bank')
    freeze(DEST / 'feature_audit.json', dict(original_features, identical_to_parent=True))
    subgroups = live_math_subgroups(features)
    specs = expanded_contrasts(portfolios)
    freeze(DEST / 'contrast_manifest.json', dict(contrasts=specs, protocol_sha256=resolved['protocol_sha256']))
    plans, structures = [], {}
    for p in portfolios:
        controls, structure = plan_controls(p, protocol)
        plans.extend(controls)
        structures[p['name']] = structure
    sources = selected_source_manifest(plans, {p['name']: p for p in portfolios})
    source_sha = save_gz(DEST / 'selected_sources.jsonl.gz', sources)
    freeze(DEST / 'selection_freeze.json', dict(selected_baselines=plans, selected_sources_sha256=source_sha,
        protocol_sha256=resolved['protocol_sha256'], selection_frozen_before_validation_scoring=True,
        selection_inputs='exact recipe, or TRAIN observed token means only; never validation values'))
    code_names = ['e03_h3.py', 'e03_h3_inputs.py', 'e03.py', 'e03_inputs.py', 'e03_features.py',
        'e03_learning.py', 'e03_statistics.py', 'e03_baselines.py', 'decision_methods.py', 'pipeline.py', 'paths.py']
    freeze(DEST / 'implementation_freeze.json', {str((CODE_DIR / name).relative_to(ROOT)):
        sha((CODE_DIR / name).read_bytes()) for name in code_names})
    freeze(DEST / 'parent_results_freeze.json', before)
    csv_write(DEST / 'action_matrix_summary.csv', action_summary(portfolios))
    val_by_name = {p['name']: [r for r in p['rows'] if r['split'] == 'validation'] for p in portfolios}
    interactions, interaction_paired = [], []
    for spec in specs:
        rows = val_by_name[spec['portfolio']]
        if spec['subgroup'] != 'all':
            rows = [r for r in rows if subgroups[r['task_id']] == spec['subgroup']]
        stats, paired = paired_interaction(rows, spec['cells'], bootstrap_samples=protocol['bootstrap_samples'], seed=protocol['bootstrap_seed'])
        interactions.append(dict(spec, **stats))
        interaction_paired.extend(dict(contrast_id=spec['contrast_id'], **row) for row in paired)
    csv_write(DEST / 'interactions.csv', interactions)
    save_gz(DEST / 'paired_interactions.jsonl.gz', interaction_paired)
    print(f'H3 E03: {len(interactions)} predeclared contrasts completed', flush=True)
    summaries, contrasts, references, resources, expansion, coverage = [], [], [], [], [], []
    baseline_rows, baseline_comparisons, fixed_contrasts = [], [], []
    settings = dict(protocol['learner'], bootstrap_samples=protocol['bootstrap_samples'],
        bootstrap_seed=protocol['bootstrap_seed'], repeats=protocol['repeats'])
    for p in portfolios:
        result = run_portfolio(p['name'], p['rows'], bank, DEST, protocol=settings)
        if result['coverage']['status'] != 'complete':
            raise ValueError('Expanded learning portfolio incomplete')
        summaries.extend(result['summary_rows'])
        contrasts.extend(result['contrast_rows'])
        coverage.append(result['coverage'])
        gaps, costs = reference_and_resources(p, result, protocol)
        references.extend(gaps)
        resources.extend(costs)
        expansion.extend(candidate_expansion(p, result, protocol))
        fixed_contrasts.extend(fixed_h3_contrasts(p, structures[p['name']], protocol))
        router_paired = read(Path(result['paired_path']))
        fixed_paired = []
        for plan in [plan for plan in plans if plan['portfolio'] == p['name']]:
            summary, paired = evaluate_baseline(plan, structures[p['name']], protocol)
            baseline_rows.append(summary)
            if paired is not None:
                fixed_paired.append(paired)
                baseline_comparisons.extend(compare_saved_policies(plan, structures[p['name']], paired, router_paired, protocol))
        write(DEST / 'baselines_paired' / (sha(p['name'].encode())[:16] + '.json'),
            dict(portfolio=p['name'], validation_tasks=router_paired['validation_tasks'],
                canonical_groups=router_paired['canonical_groups'], fixed_baselines=fixed_paired))
        print('H3 E03: refitted and evaluated ' + p['name'], flush=True)
    for filename, rows in [('learning_summary', summaries), ('learning_contrasts', contrasts),
            ('reference_gaps', references), ('resources', resources), ('candidate_expansion', expansion),
            ('baselines', baseline_rows), ('baseline_comparisons', baseline_comparisons),
            ('h3_fixed_contrasts', fixed_contrasts)]:
        csv_write(DEST / (filename + '.csv'), rows)
    if parent_snapshot() != before:
        raise ValueError('Original E00–E03 results changed')
    freeze(DEST / 'parent_unchanged.json', dict(parent_result_files=len(before), parent_results_unchanged=True,
        snapshots_sha256=sha(json.dumps(before, sort_keys=True).encode())))
    summary = dict(status='completed_development_E03_H3_extension', date='2026-09-09',
        portfolios=len(portfolios), development_task_views=len(bank),
        unique_records=len({(r['source'], r['source_sha256']) for p in portfolios for r in p['rows']}),
        h3_records=len(h3), portfolio_records=sum(len(p['rows']) for p in portfolios),
        records_by_scope={scope: sum(len(p['rows']) for p in portfolios if p['scope'] == scope)
            for scope in sorted({p['scope'] for p in portfolios})},
        contrasts=len(interactions), contrast_families=dict(Counter(r['family'] for r in interactions)),
        full_benchmark_contrasts=sum(r['subgroup'] == 'all' for r in interactions),
        livemath_subgroup_contrasts=sum(r['subgroup'] != 'all' for r in interactions),
        learning_coverage=coverage, planned_baselines=len(baseline_rows),
        available_baselines=sum(r['status'] == 'available' for r in baseline_rows),
        unavailable_baselines=sum(r['status'] != 'available' for r in baseline_rows),
        paired_baseline_comparisons=len(baseline_comparisons), parent_result_files=len(before),
        paired_h3_h2_fixed_contrasts=len(fixed_contrasts),
        parent_results_unchanged=True, feature_bank_identical_to_parent=True,
        token_contrasts_unavailable=sum(r['tokens_interaction'] is None for r in interactions),
        calls_contrasts_unavailable=sum(r['calls_interaction'] is None for r in interactions),
        h3_skills=list(H3_SKILLS), h3_budget='Default only; no H3 sweep available',
        no_default_medium_substitution=True, target_model_calls=0, gpu_count=0, test_outcomes_read=False,
        elapsed_seconds=time.perf_counter() - started, protocol_sha256=resolved['protocol_sha256'],
        interpretation='Exploratory task-text routing diagnostic on historical development splits, after prior E03 inspection; no deployment or locked-test claim')
    write(DEST / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == '__main__':
    run()
