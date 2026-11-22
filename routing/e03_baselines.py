"""Named fixed controls added to frozen E03 without refitting its routers.

This separate development supplement freezes fixed recipes and training-only
resource selections before evaluating validation quality. Historical Default
and sweep budgets remain separate. No task-specific maximum-spend oracle or
monetary-cost claim is constructed.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import io
import json
import math
from numbers import Real
import os
from pathlib import Path

import numpy as np

from paper_router.code.paths import ROOT, CODE_DIR, RESULTS_DIR, E03_DIR
from paper_router.code.pipeline import read, sha
from paper_router.code.e03_inputs import prepare, freeze, save_gz
from paper_router.code.e03_learning import training_quality_preference
from paper_router.code.e03_statistics import paired_difference


PROTOCOL_PATH = CODE_DIR / 'e03_baseline_protocol.json'
DEST = E03_DIR / 'baselines'
NAMED_POLICIES = ('simple_fixed', 'simple_fixed_low_budget', 'always_hybrid',
    'always_hybrid_max_budget')
MAX_POLICY = 'max_train_observed_tokens_fixed'
RESOURCES = ('observed_tokens', 'observed_calls')
FACTORS = ('model', 'harness', 'skill', 'budget', 'skill_sha256')


def valid_resource(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def portfolio_structure(portfolio, repeats=(1, 2, 3)):
    """Validate identities/coverage only; never inspect quality labels here."""
    rows = portfolio['rows']
    if not rows:
        raise ValueError('Empty fixed-baseline portfolio')
    actions, locations, lookup = {}, {}, {}
    benchmarks = {row['benchmark'] for row in rows}
    if len(benchmarks) != 1:
        raise ValueError('Each baseline portfolio must contain one benchmark')
    for row in rows:
        if row['split'] not in ('train', 'validation'):
            raise ValueError('Protected test row reached baseline supplement')
        location = (row['split'], row['canonical_group'])
        if row['task_id'] in locations and locations[row['task_id']] != location:
            raise ValueError('Task split/group differs across baseline rows')
        locations[row['task_id']] = location
        metadata = {field: row[field] for field in FACTORS}
        if row['action'] in actions and actions[row['action']] != metadata:
            raise ValueError('Candidate action meaning changed')
        actions[row['action']] = metadata
        key = (row['task_id'], row['action'], row['repeat'])
        if row['repeat'] not in repeats or key in lookup:
            raise ValueError('Unexpected or duplicate baseline repeat')
        lookup[key] = row
    required = {(task, action, repeat) for task in locations for action in actions for repeat in repeats}
    if set(lookup) != required:
        raise ValueError('Incomplete frozen baseline candidate matrix')
    tasks = {split: sorted(task for task, location in locations.items() if location[0] == split)
        for split in ('train', 'validation')}
    if any(not ids for ids in tasks.values()):
        raise ValueError('Both train and validation tasks are required')
    groups = {split: [locations[task][1] for task in ids] for split, ids in tasks.items()}
    if set(groups['train']) & set(groups['validation']):
        raise ValueError('Canonical group crosses train/validation')
    return dict(benchmark=next(iter(benchmarks)), actions=actions, tasks=tasks,
        groups=groups, lookup=lookup)


def plan_baselines(portfolio, protocol):
    """Select controls using recipes, action metadata and TRAIN resources only."""
    structure = portfolio_structure(portfolio, protocol['repeats'])
    actions = structure['actions']
    models = sorted({metadata['model'] for metadata in actions.values()})
    plans = []
    for policy in NAMED_POLICIES:
        recipe = protocol['policies'][policy]
        for model in models:
            requested = dict(model=model, harness=recipe['harness'], skill=recipe['skill'])
            requested['budget'] = recipe.get('budget', recipe.get(
                'sweep_budget' if portfolio['scope'] == 'qwen_budget' else 'main_budget'))
            allowed_scope = recipe.get('available_scope')
            reason = ''
            if allowed_scope and portfolio['scope'] != allowed_scope:
                reason = 'scope_has_no_declared_' + requested['budget'] + '_budget; Default is not an alias'
            matches = [action for action, metadata in actions.items()
                if all(metadata[key] == value for key, value in requested.items())]
            if len(matches) > 1:
                raise ValueError('Ambiguous exact fixed recipe')
            if not reason and not matches:
                reason = 'exact_fixed_recipe_absent_from_frozen_candidate_set'
            action = matches[0] if matches and not reason else None
            plans.append(dict(portfolio=portfolio['name'], scope=portfolio['scope'],
                benchmark=structure['benchmark'], policy=policy, model=model,
                action=action, status='available' if action else 'unavailable', reason=reason,
                requested=requested, action_metadata=actions[action] if action else None,
                selector_training_missing_token_records=None, selector_training_token_means=None))
    train_rows = [row for row in portfolio['rows'] if row['split'] == 'train']
    missing = sum(not valid_resource(row.get('observed_tokens')) for row in train_rows)
    means = None
    selected = None
    if not missing:
        values = defaultdict(list)
        for row in train_rows:
            values[row['action']].append(float(row['observed_tokens']))
        means = {action: math.fsum(values[action]) / len(values[action]) for action in sorted(actions)}
        order = training_quality_preference(list(means.values()), list(means), protocol['tie_atol'])
        selected = list(means)[int(order[0])]
    plans.append(dict(portfolio=portfolio['name'], scope=portfolio['scope'],
        benchmark=structure['benchmark'], policy=MAX_POLICY,
        model=actions[selected]['model'] if selected else '', action=selected,
        status='available' if selected else 'unavailable',
        reason='' if selected else 'incomplete_train_observed_tokens_for_full_candidate_set; no fallback',
        requested={'selection': 'maximum TRAIN mean observed returned target tokens across all candidates'},
        action_metadata=actions[selected] if selected else None,
        selector_training_missing_token_records=missing, selector_training_token_means=means))
    return plans, structure


def selected_source_manifest(plans, portfolio_by_name):
    rows = []
    for plan in plans:
        if plan['status'] != 'available':
            continue
        selected = [row for row in portfolio_by_name[plan['portfolio']]['rows'] if row['action'] == plan['action']]
        for row in sorted(selected, key=lambda item: (item['split'], item['task_id'], item['repeat'])):
            rows.append(dict(portfolio=plan['portfolio'], policy=plan['policy'], model=plan['model'],
                **{key: row[key] for key in ('split', 'task_id', 'canonical_group', 'action',
                    'repeat', 'source', 'source_sha256', 'skill_sha256')}))
    return rows


def aggregate_resource(structure, action, split, resource, repeats):
    values, missing_records = [], 0
    for task in structure['tasks'][split]:
        measurements = [structure['lookup'][task, action, repeat].get(resource) for repeat in repeats]
        missing_records += sum(not valid_resource(value) for value in measurements)
        values.append(math.fsum(measurements) / len(measurements)
            if all(valid_resource(value) for value in measurements) else None)
    missing_tasks = sum(value is None for value in values)
    mean = math.fsum(values) / len(values) if not missing_tasks else None
    return dict(mean=mean, missing_records=missing_records, missing_tasks=missing_tasks, per_task=values)


def evaluate_baseline(plan, structure, protocol):
    """Call only after the selected-action/source manifest has been frozen."""
    summary = {key: plan[key] for key in ('portfolio', 'scope', 'benchmark', 'policy', 'model', 'action', 'status', 'reason')}
    summary.update(train_tasks=len(structure['tasks']['train']),
        validation_tasks=len(structure['tasks']['validation']),
        train_groups=len(set(structure['groups']['train'])),
        validation_groups=len(set(structure['groups']['validation'])),
        train_quality=None, quality=None, quality_ci_low=None, quality_ci_high=None,
        selector_training_missing_token_records=plan['selector_training_missing_token_records'])
    for split in ('train', 'validation'):
        for resource in RESOURCES:
            for suffix in ('', '_missing_records', '_missing_tasks'):
                summary[split + '_' + resource + suffix] = None
    if plan['status'] != 'available':
        return summary, None
    quality, resources = {}, {}
    for split, tasks in structure['tasks'].items():
        values = []
        for task in tasks:
            outcomes = [structure['lookup'][task, plan['action'], repeat]['score'] for repeat in protocol['repeats']]
            if any(not isinstance(q, Real) or not math.isfinite(q) or not 0 <= q <= 1 for q in outcomes):
                raise ValueError('Invalid native quality in fixed baseline')
            values.append(math.fsum(outcomes) / len(outcomes))
        quality[split] = values
        for resource in RESOURCES:
            audit = aggregate_resource(structure, plan['action'], split, resource, protocol['repeats'])
            prefix = split + '_' + resource
            summary[prefix] = audit['mean']
            summary[prefix + '_missing_records'] = audit['missing_records']
            summary[prefix + '_missing_tasks'] = audit['missing_tasks']
            resources[prefix] = audit['per_task']
    ci = paired_difference(quality['validation'], structure['groups']['validation'],
        bootstrap_samples=protocol['bootstrap_samples'], seed=protocol['bootstrap_seed'])
    summary.update(train_quality=math.fsum(quality['train']) / len(quality['train']),
        quality=ci['mean'], quality_ci_low=ci['ci_low'], quality_ci_high=ci['ci_high'])
    paired = dict(policy=plan['policy'], model=plan['model'], action=plan['action'],
        quality_per_task=quality, resource_per_task=resources)
    return summary, paired


def compare_saved_policies(plan, structure, baseline_paired, parent_paired, protocol):
    """Use already saved E03 policy vectors; never refit or select a new router."""
    tasks = structure['tasks']['validation']
    groups = structure['groups']['validation']
    if parent_paired['validation_tasks'] != tasks or parent_paired['canonical_groups'] != groups:
        raise ValueError('Saved E03 prediction tasks/groups differ from baseline tasks')
    if parent_paired['actions'] != sorted(structure['actions']):
        raise ValueError('Saved E03 router candidate space differs')
    result = []
    for policy in protocol['paired_comparisons']:
        original = parent_paired['observed_quality_per_task'][policy]
        if len(original) != len(tasks) or any(not isinstance(q, Real) or not math.isfinite(q) or not 0 <= q <= 1 for q in original):
            raise ValueError('Invalid saved E03 policy quality vector')
        delta = 100 * (np.asarray(original) - np.asarray(baseline_paired['quality_per_task']['validation']))
        ci = paired_difference(delta, groups,
            bootstrap_samples=protocol['bootstrap_samples'], seed=protocol['bootstrap_seed'])
        result.append(dict(portfolio=plan['portfolio'], scope=plan['scope'], benchmark=plan['benchmark'],
            policy=policy, baseline=plan['policy'], baseline_model=plan['model'], baseline_action=plan['action'],
            validation_tasks=len(tasks), validation_groups=len(set(groups)),
            quality_delta_pp=ci['mean'], quality_ci_low_pp=ci['ci_low'], quality_ci_high_pp=ci['ci_high']))
    return result


def parent_results_snapshot(results_root=RESULTS_DIR):
    """Hash existing E00–E03 result files while excluding this new supplement."""
    root = Path(results_root)
    result = {}
    for step in ('E00', 'E01', 'E02', 'E03'):
        for path in sorted((root / step).rglob('*')):
            if not path.is_file() or (step == 'E03' and path.is_relative_to(root / 'E03' / 'baselines')):
                continue
            result[str(path.relative_to(root))] = sha(path.read_bytes())
    return result


def assert_parent_unchanged(before, results_root=RESULTS_DIR):
    after = parent_results_snapshot(results_root)
    if before != after:
        changed = sorted(key for key in set(before) | set(after) if before.get(key) != after.get(key))
        raise ValueError('Parent E00–E03 results changed: ' + ', '.join(changed[:8]))
    return dict(parent_result_files=len(before), parent_results_unchanged=True,
        snapshots_sha256=sha(json.dumps(before, sort_keys=True).encode()))


def frozen_csv(path, rows):
    if not rows:
        raise ValueError('Expected nonempty baseline CSV')
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    raw = stream.getvalue().encode()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError('Frozen baseline CSV changed: ' + str(path))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def run():
    protocol = read(PROTOCOL_PATH)
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        if os.environ.get(variable) != '1':
            raise ValueError('Set ' + variable + '=1 for the frozen CPU analysis')
    required = [E03_DIR / name for name in ('summary.json', 'action_manifest.json',
        'core_records.jsonl.gz', 'core_input_freeze.json', 'core_input_audit.json',
        'cross_skills/audit.json', 'cross_skills/records.jsonl.gz', 'implementation_freeze.json')]
    if any(not path.exists() for path in required):
        raise ValueError('Completed frozen E03 parent artifacts are required; do not regenerate them')
    before = parent_results_snapshot()
    resolved = dict(protocol=protocol, protocol_sha256=sha(PROTOCOL_PATH.read_bytes()),
        output=str(DEST.relative_to(ROOT)), mode='fixed baseline supplement; no router refit',
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e03_baselines',
        effective_runtime={variable: os.environ.get(variable) for variable in
            ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'UV_CACHE_DIR')},
        target_model_calls=0, gpu_count=0)
    freeze(DEST / 'resolved_analysis_config.json', resolved)
    print(json.dumps(resolved, ensure_ascii=False), flush=True)
    portfolios, _, _ = prepare()
    assert_parent_unchanged(before)
    by_name = {portfolio['name']: portfolio for portfolio in portfolios}
    all_plans, structures, parent_paths = [], {}, {}
    for portfolio in portfolios:
        plans, structure = plan_baselines(portfolio, protocol)
        all_plans.extend(plans)
        structures[portfolio['name']] = structure
        prefix = sha(portfolio['name'].encode())[:16]
        files = {kind: E03_DIR / 'learning' / f'{prefix}_{kind}.json' for kind in ('paired', 'model')}
        if any(not path.exists() for path in files.values()):
            raise ValueError('Saved E03 fit/predictions are required')
        parent_paths[portfolio['name']] = files
    source_rows = selected_source_manifest(all_plans, by_name)
    source_sha256 = save_gz(DEST / 'selected_sources.jsonl.gz', source_rows)
    code_files = [CODE_DIR / name for name in ('e03_baselines.py', 'e03_inputs.py',
        'e03_learning.py', 'e03_statistics.py', 'pipeline.py', 'paths.py')]
    selection = dict(protocol=protocol, protocol_sha256=sha(PROTOCOL_PATH.read_bytes()),
        code_sha256={str(path.relative_to(ROOT)): sha(path.read_bytes()) for path in code_files},
        parent_results_root=str(RESULTS_DIR.relative_to(ROOT)), parent_results_sha256=before,
        selected_baselines=all_plans, selected_sources_sha256=source_sha256,
        selected_source_records=len(source_rows),
        decision_inputs='Predeclared exact recipe, or TRAIN observed token means only; no validation quality/resources',
        selection_frozen_before_validation_scoring=True, test_outcomes_read=False,
        existing_router_refits=0, target_model_calls=0, gpu_count=0)
    freeze(DEST / 'selection_freeze.json', selection)
    summaries, comparisons = [], []
    per_portfolio = {name: dict(portfolio=name, validation_tasks=structure['tasks']['validation'],
        train_tasks=structure['tasks']['train'], canonical_groups=structure['groups']['validation'],
        train_groups=structure['groups']['train'], fixed_baselines=[]) for name, structure in structures.items()}
    # Reading saved validation policy vectors and evaluating new controls starts
    # only after every fixed selection and its source list has been frozen.
    parent_paired = {name: read(files['paired']) for name, files in parent_paths.items()}
    for plan in all_plans:
        structure = structures[plan['portfolio']]
        summary, paired = evaluate_baseline(plan, structure, protocol)
        summaries.append(summary)
        if paired is not None:
            per_portfolio[plan['portfolio']]['fixed_baselines'].append(paired)
            comparisons.extend(compare_saved_policies(plan, structure, paired,
                parent_paired[plan['portfolio']], protocol))
    for name, data in per_portfolio.items():
        freeze(DEST / 'paired' / (sha(name.encode())[:16] + '.json'), data)
    frozen_csv(DEST / 'baseline_summary.csv', summaries)
    frozen_csv(DEST / 'comparisons.csv', comparisons)
    parent_check = assert_parent_unchanged(before)
    freeze(DEST / 'parent_unchanged.json', parent_check)
    freeze(DEST / 'summary.json', dict(status='completed_fixed_baseline_supplement',
        portfolios=len(portfolios), planned_baselines=len(all_plans),
        available_baselines=sum(row['status'] == 'available' for row in summaries),
        unavailable_baselines=sum(row['status'] == 'unavailable' for row in summaries),
        paired_comparisons=len(comparisons),
        unavailable_reasons={reason: sum(row['reason'] == reason for row in summaries)
            for reason in sorted({row['reason'] for row in summaries if row['status'] == 'unavailable'})},
        selection_freeze_sha256=sha((DEST / 'selection_freeze.json').read_bytes()),
        existing_router_refits=0, test_outcomes_read=False, target_model_calls=0, gpu_count=0,
        parent_router_objective='quality_only',
        added_fixed_selection='predeclared recipe or train-token maximum',
        quality_comparisons_primary=True, actual_dollar_cost_complete=False, **parent_check))
    print(f'Baseline supplement: {len(summaries)} controls, {len(comparisons)} paired comparisons; parent unchanged', flush=True)


if __name__ == '__main__':
    run()
