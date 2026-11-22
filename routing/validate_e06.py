"""Independent source, weighting, statistics, and resource audit for E06.

Only frozen router development derivatives are read. Reconstruction does not
call E06's feature aggregator, state constructor, or evaluation functions.
"""
from collections import Counter
import argparse
import csv
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np

from paper_router.code.paths import ROOT, RESULTS_DIR
from paper_router.code.pipeline import read, sha, write
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e04_inputs import load_inputs
from paper_router.code.e05_features import RESOURCE_FEATURES, TELEMETRY_FEATURES
from paper_router.code.e04_learning import select_actions as select_text
from paper_router.code.e06_learning import select_scaling_actions


PROBE_ACTION = 'Qwen|H1|no_skill|Default'
SUBSETS = tuple(subset for k in range(4) for subset in combinations((1, 2, 3), k))
ORDERS = tuple(permutations((1, 2, 3)))
EXPECTED_ACTIONS = dict(qwen_main=9, cross_model_shared_skills=39, qwen_budget=24)


def csv_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def known(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value) and value >= 0


def complete_sum(values):
    values = list(values)
    return float(sum(values)) if all(known(v) for v in values) else np.nan


def complete_mean(values):
    values = list(values)
    return float(np.mean(values)) if values and all(known(v) for v in values) else np.nan


def assert_close(actual, expected, label):
    if expected is None or not np.isfinite(expected):
        if actual not in (None, ''):
            raise AssertionError(label + ': missing value converted to a measurement')
    elif actual in (None, '') or not np.isclose(float(actual), expected, atol=1e-10, rtol=1e-10):
        raise AssertionError(f'{label}: {actual} != {expected}')


def bootstrap(groups, count, seed):
    names = sorted(set(groups))
    index = [names.index(group) for group in groups]
    draws = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=count)
    weights = draws[:, index].astype(float)
    return weights / weights.sum(axis=1)[:, None]


def independent_features(text, observations, single_transforms):
    """Build the declared 135 columns solely from E05 allowlisted scalars."""
    features = vectorize([text])[0].tolist() + [len(observations) / 3]
    for group, keys in (('resource_features', RESOURCE_FEATURES), ('telemetry_features', TELEMETRY_FEATURES)):
        for field in keys:
            raw = [record[group][field] for record in observations]
            assert all(value is None or known(value) for value in raw)
            values = [np.log1p(v) if single_transforms[field] == 'log1p' else v for v in raw if v is not None]
            features.extend([np.mean(values) if values else np.nan,
                np.std(values, ddof=0) if values else np.nan,
                len(values) / len(observations) if observations else 0.0])
    for field in RESOURCE_FEATURES:
        total = complete_sum(record['resource_features'][field] for record in observations)
        features.append(np.log1p(total) if np.isfinite(total) else np.nan)
    assert len(features) == 135
    return np.asarray(features)


def reconstruct(portfolio, text_bank, probe_bank, probe_rows, split, transforms):
    benchmark = portfolio['manifest']['benchmark']
    actions = sorted(a for a in portfolio['manifest']['actions'] if a != PROBE_ACTION)
    assert len(actions) == EXPECTED_ACTIONS[portfolio['scope']]
    if portfolio['scope'] == 'qwen_budget':
        assert all(a.split('|')[-1] in {'Low', 'Medium', 'High'} for a in actions)
    else:
        assert PROBE_ACTION in portfolio['manifest']['actions']
    selected = [r for r in portfolio['rows'] if r['split'] == split and r['action'] in actions]
    tasks = sorted({r['task_id'] for r in selected})
    locations = {r['task_id']: r['canonical_group'] for r in selected}
    lookup = {(r['task_id'], r['action'], r['repeat']): r for r in selected}
    assert len(lookup) == len(selected) == len(tasks) * len(actions) * 3
    xs, ys, ts, cs, pts, pcs, row_tasks, groups, subsets, sources = [], [], [], [], [], [], [], [], [], []
    for task in tasks:
        task_probes = {r: probe_bank[benchmark, task, r] for r in (1, 2, 3)}
        source_probes = {r: probe_rows[benchmark, task, r] for r in (1, 2, 3)}
        for repeat in (1, 2, 3):
            source, visible = source_probes[repeat], task_probes[repeat]
            assert source['action'] == PROBE_ACTION
            assert source['split'] == visible['split'] == split
            assert source['canonical_group'] == visible['canonical_group'] == locations[task]
            assert source['source'] == visible['source'] and source['source_sha256'] == visible['source_sha256']
        probe_paths = {r['source'] for r in source_probes.values()}
        quality, tokens, calls = [], [], []
        for action in actions:
            rows = [lookup[task, action, repeat] for repeat in (1, 2, 3)]
            assert all(r['source'] not in probe_paths and r['action'] != PROBE_ACTION for r in rows)
            quality.append(np.mean([r['score'] for r in rows]))
            tokens.append(complete_mean(r.get('observed_tokens') for r in rows))
            calls.append(complete_mean(r.get('observed_calls') for r in rows))
        for subset in SUBSETS:
            observations = [task_probes[r] for r in subset]
            xs.append(independent_features(text_bank[benchmark, task], observations, transforms))
            ys.append(quality); ts.append(tokens); cs.append(calls)
            pts.append(complete_sum(source_probes[r].get('observed_tokens') for r in subset))
            pcs.append(complete_sum(source_probes[r].get('observed_calls') for r in subset))
            row_tasks.append(task); groups.append(locations[task]); subsets.append(subset)
            sources.append([source_probes[r]['source'] for r in subset])
    return dict(actions=actions, tasks=tasks, task_ids=row_tasks, groups=groups,
        subsets=subsets, k=np.asarray([len(s) for s in subsets]), features=np.asarray(xs),
        quality=np.asarray(ys), tokens=np.asarray(ts), calls=np.asarray(cs),
        probe_tokens=np.asarray(pts), probe_calls=np.asarray(pcs), sources=sources)


def prefix_indices(state, k):
    lookup = {(task, subset): i for i, (task, subset) in enumerate(zip(state['task_ids'], state['subsets']))}
    return np.asarray([lookup[task, tuple(sorted(order[:k]))] for task in state['tasks'] for order in ORDERS])


def apply_policy(matrix, spec):
    if spec.get('choices') is not None:
        return np.asarray([row[i] for row, i in zip(matrix, spec['choices'])])
    weights = np.asarray(spec['weights'])
    indices = np.flatnonzero(weights > 0)
    return matrix[:, indices] @ weights[indices]


def mean_within_task(values, state, indices):
    row_tasks = np.asarray(state['task_ids'])[indices]
    return np.asarray([np.asarray(values)[row_tasks == task].mean() for task in state['tasks']])


def policy_vectors(spec, state):
    if spec['kind'] == 'direct':
        indices = np.arange(0, len(state['task_ids']), 8)
        result = {field: apply_policy(state[field][indices], spec) for field in ('quality', 'tokens', 'calls')}
        return dict(quality=result['quality'], restart_tokens=result['tokens'], restart_calls=result['calls'],
            probe_tokens=np.zeros(len(indices)), probe_calls=np.zeros(len(indices)),
            total_tokens=result['tokens'], total_calls=result['calls'],
            choices=None if spec.get('choices') is None else np.asarray(spec['choices']))
    indices = prefix_indices(state, int(spec['k']))
    result = {field: mean_within_task(apply_policy(state[field][indices], spec), state, indices)
              for field in ('quality', 'tokens', 'calls')}
    pt = mean_within_task(state['probe_tokens'][indices], state, indices)
    pc = mean_within_task(state['probe_calls'][indices], state, indices)
    return dict(quality=result['quality'], restart_tokens=result['tokens'], restart_calls=result['calls'],
        probe_tokens=pt, probe_calls=pc, total_tokens=result['tokens'] + pt,
        total_calls=result['calls'] + pc, choices=np.asarray(spec['choices']).reshape(len(state['tasks']), 6))


def _key(row):
    return row['policy'], row.get('model', ''), str(row.get('k', ''))


def verify_fit_features(scaling, state):
    """Check actual persisted kernel inputs and weights against source features."""
    assert scaling['actions'] == state['actions']
    np.testing.assert_allclose(scaling['shared_k_training_weights'], [.25] * 4)
    for name, model, rows in [('shared', scaling['shared'], np.arange(len(state['task_ids'])))] + [
            (str(k), scaling['per_k'][str(k)], np.flatnonzero(state['k'] == k)) for k in range(4)]:
        entry = model['policies']['evidence']
        preprocessing, kernel = entry['preprocessor'], entry['model']
        x = state['features'][rows][:, preprocessing['columns']]
        missing = np.isnan(x)
        filled = np.where(missing, preprocessing['fill_values'], x)
        transformed = np.column_stack((filled, missing.astype(float)))
        z = (transformed - kernel['center']) / kernel['scale']
        np.testing.assert_allclose(z, kernel['train_features'], atol=1e-11)
        weights = np.asarray(kernel['sample_weights'])
        task_ids = np.asarray(state['task_ids'])[rows]
        ks = state['k'][rows]
        for task in state['tasks']:
            mask = task_ids == task
            assert np.isclose(weights[mask].sum(), 1)
            if name == 'shared':
                for k in range(4):
                    assert np.isclose(weights[mask & (ks == k)].sum(), .25)
        assignments = np.asarray(model['fold_assignment'])
        group_ids = np.asarray(state['groups'])[rows]
        assert len(assignments) == len(rows)
        for group in set(group_ids):
            assert len(set(assignments[group_ids == group])) == 1
        assert not model['external_validation_used'] and not model['test_outcomes_read']


def validate_tables(tables, portfolio, train, val, specs, paired, settings, strata, counters):
    """Recompute every quality, uncertainty, and cost statistic independently."""
    name = portfolio['name']
    local = {key: [r for r in rows if r['portfolio'] == name] for key, rows in tables.items()}
    policies = {_key(spec): spec for spec in specs}
    available = {key: spec for key, spec in policies.items() if spec['status'] in ('available', 'degenerate')}
    vectors = {key: policy_vectors(spec, val) for key, spec in available.items()}
    assert paired['tasks'] == val['tasks'] and paired['groups'] == val['groups'][::8]
    base_q, base_t = val['quality'][::8], val['tokens'][::8]
    oracle = base_q.max(axis=1)
    np.testing.assert_allclose(oracle, paired['oracle_quality'])
    for key, vector in vectors.items():
        saved = paired['vectors']['|'.join(key)]
        for field, value in vector.items():
            if value is None:
                assert saved[field] is None
            else:
                np.testing.assert_allclose(value, np.asarray(saved[field], dtype=float), equal_nan=True, atol=1e-12)
        counters['paired_vectors_reconstructed'] += 1
    subgroups = {'all': np.arange(len(val['tasks']))}
    if portfolio['manifest']['benchmark'] == 'LiveMath':
        subgroups.update({label: np.asarray([i for i, task in enumerate(val['tasks']) if strata[task] == label])
                         for label in ('meta', 'non_meta')})
    weights = {label: bootstrap([val['groups'][::8][i] for i in indices],
        settings['bootstrap_samples'], settings['bootstrap_seed']) for label, indices in subgroups.items()}
    def check_ci(row, values, mean, low, high):
        indices = subgroups[row.get('subgroup', 'all')]
        values = np.asarray(values)[indices]
        if not np.isfinite(values).all():
            expected = (None, None, None)
        else:
            bounds = np.quantile(weights[row.get('subgroup', 'all')] @ values, [.025, .975])
            expected = (values.mean(), *bounds)
        for field, value in zip((mean, low, high), expected):
            assert_close(row[field], value, field)
    complete = all(np.isfinite(state[field]).all() for state in (train, val) for field in ('tokens', 'probe_tokens'))
    train_complete = np.isfinite(train['tokens']).all() and np.isfinite(train['probe_tokens']).all()
    scale = train['tokens'][::8].mean() if train_complete else None
    for row in local['evidence_scaling']:
        key = _key(row)
        if key not in vectors:
            assert_close(row['quality'], None, 'unavailable quality'); continue
        vector = vectors[key]
        indices = subgroups[row['subgroup']]
        check_ci(row, vector['quality'], 'quality', 'quality_ci_low', 'quality_ci_high')
        check_ci(row, oracle - vector['quality'], 'quality_regret', 'quality_regret_ci_low', 'quality_regret_ci_high')
        for field in ('tokens', 'calls'):
            for column, values in ((f'probe_{field}', vector[f'probe_{field}']),
                (f'restart_{field}', vector[f'restart_{field}']),
                (f'actual_total_{field}', vector[f'total_{field}'])):
                assert_close(row[column], values[indices].mean(), column)
            assert_close(row[f'observed_{field}_missing_tasks'], (~np.isfinite(vector[f'total_{field}'][indices])).sum(), 'cost missing tasks')
        assert row['resource_frontier_eligible'] == str(bool(complete))
        assert_close(row['validation_tasks'], len(indices), 'task N')
        assert_close(row['validation_groups'], len(set(val['groups'][::8][i] for i in indices)), 'group N')
        counters['quality_resource_summary_rows'] += 1
    for row in local['comparisons']:
        left = vectors[_key(row)]['quality']
        right = vectors[row['baseline'], row['baseline_model'], row['baseline_k']]['quality']
        check_ci(row, (left-right) * 100, 'quality_delta_pp', 'quality_ci_low_pp', 'quality_ci_high_pp')
        counters['paired_contrast_ci_rows'] += 1
    for table_name in ('evidence_marginals', 'stability'):
        for row in local[table_name]:
            left = vectors[row['policy'], '', row['k_from']]
            right = vectors[row['policy'], '', row['k_to']]
            check_ci(row, (right['quality']-left['quality']) * 100, 'quality_delta_pp', 'quality_ci_low_pp', 'quality_ci_high_pp')
            indices = subgroups[row['subgroup']]
            if table_name == 'evidence_marginals':
                check_ci(row, (right['quality']-left['quality']) * 100, 'regret_reduction_pp', 'regret_reduction_ci_low_pp', 'regret_reduction_ci_high_pp')
                for field, stem in (('total_tokens', 'token'), ('total_calls', 'call')):
                    change = right[field] - left[field]
                    check_ci(row, change, stem+'_delta', stem+'_delta_ci_low', stem+'_delta_ci_high')
                    assert_close(row[stem+'_missing_tasks'], (~np.isfinite(change[indices])).sum(), 'marginal cost NA')
            else:
                equal = left['choices'] == right['choices']
                check_ci(row, equal.mean(axis=1), 'stability', 'stability_ci_low', 'stability_ci_high')
                changed = ~equal[indices]
                assert_close(row['changed_prefixes'], changed.sum(), 'changed prefixes')
                assert_close(row['changed_prefix_fraction'], changed.mean(), 'changed fraction')
                task_indices = np.arange(len(val['tasks']))[:, None]
                gain = base_q[task_indices, right['choices']] - base_q[task_indices, left['choices']]
                conditional = gain[indices][changed].mean() * 100 if changed.any() else None
                assert_close(row['quality_delta_on_changed_prefixes_pp'], conditional, 'changed conditional quality')
            counters[table_name+'_rows'] += 1
    for row in local['cost_controls']:
        if row['status'] not in ('available', 'degenerate'):
            assert_close(row['quality'], None, 'unavailable budget control'); continue
        vector = vectors[row['policy'], row['model'], '']
        k = int(row['k']); indices = prefix_indices(val, k)
        probe = mean_within_task(val['probe_tokens'][indices], val, indices)
        assert_close(row['quality'], vector['quality'].mean(), 'discarded-probe quality unchanged')
        assert_close(row['actual_direct_tokens'], vector['restart_tokens'].mean(), 'direct token cost')
        assert_close(row['added_probe_tokens'], probe.mean(), 'actual probe sum')
        total = vector['restart_tokens'] + probe
        assert_close(row['forced_k_protocol_tokens'], total.mean(), 'forced protocol cost')
        assert_close(row['token_missing_tasks'], (~np.isfinite(total)).sum(), 'forced cost NA')
        counters['cost_control_rows'] += 1
    for row in local['utility_scaling']:
        key = _key(row); vector = vectors.get(key)
        assert_close(row['token_scale'], scale, 'TRAIN-only token scale')
        if vector is None or not complete:
            assert row['status'] == 'unavailable'
            assert_close(row['utility'], None, 'utility unavailable'); continue
        penalty = float(row['utility_lambda'])
        action_utility = base_q - penalty * base_t / scale
        best = action_utility.max(axis=1)
        total = vector['quality'] - penalty * vector['total_tokens'] / scale
        postprobe = vector['quality'] - penalty * vector['restart_tokens'] / scale
        check_ci(row, total, 'utility', 'utility_ci_low', 'utility_ci_high')
        check_ci(row, best-postprobe, 'postprobe_selection_regret', 'postprobe_regret_ci_low', 'postprobe_regret_ci_high')
        check_ci(row, best-total, 'total_direct_oracle_regret', 'total_regret_ci_low', 'total_regret_ci_high')
        indices = subgroups[row['subgroup']]
        assert_close(row['observed_total_tokens'], vector['total_tokens'][indices].mean(), 'utility tokens')
        counters['utility_summary_rows'] += 1
    for row in local.get('utility_marginals', []):
        if not complete:
            assert_close(row['utility_delta'], None, 'utility marginal unavailable'); continue
        left = vectors[row['policy'], '', row['k_from']]
        right = vectors[row['policy'], '', row['k_to']]
        penalty = float(row['utility_lambda'])
        delta = right['quality'] - left['quality'] - penalty * (right['total_tokens'] - left['total_tokens']) / scale
        check_ci(row, delta, 'utility_delta', 'utility_ci_low', 'utility_ci_high')
        counters['utility_marginal_rows'] += 1
    for row in local['action_distribution']:
        spec = available[_key(row)]
        if spec.get('choices') is None:
            fraction = spec['weights'][val['actions'].index(row['action'])]
            count = fraction * len(val['tasks'])
        else:
            count = sum(val['actions'][choice] == row['action'] for choice in spec['choices'])
            fraction = count / len(spec['choices'])
        assert_close(row['selected_prefixes'], count, 'action count')
        assert_close(row['fraction'], fraction, 'action fraction')
        counters['action_distribution_rows'] += 1


def verify_fixed_definitions(bundle, state, scope, tolerance):
    quality, tokens = state['quality'][::8], state['tokens'][::8]
    for spec in bundle['fixed']:
        if 'requested' in spec:
            requested = spec['requested']
            action = '|'.join(requested[key] for key in ('model', 'harness', 'skill', 'budget'))
            if action in state['actions']:
                assert spec['choice'] == state['actions'].index(action)
            else:
                assert spec['choice'] is None and spec['status'] == 'unavailable' and spec['reason']
            continue
        policy = spec['policy']
        if policy == 'uniform_random':
            np.testing.assert_allclose(spec['weights'], np.full(len(state['actions']), 1 / len(state['actions'])))
            continue
        if policy == 'max_train_observed_tokens_fixed' and not np.isfinite(tokens).all():
            assert spec['status'] == 'unavailable' and spec['choice'] is None
            continue
        eligible = [i for i, action in enumerate(state['actions']) if policy != 'best_fixed_h1_h2'
                    or action.split('|')[1] in {'H1', 'H2'}]
        values = (tokens if policy == 'max_train_observed_tokens_fixed' else quality).mean(axis=0)
        maximum = max(values[i] for i in eligible)
        expected = min(i for i in eligible if maximum - values[i] <= tolerance)
        assert spec['choice'] == expected and spec['status'] == 'available'


def validate(destination):
    destination = Path(destination)
    summary = read(destination / 'summary.json')
    assert summary['portfolios'] == 17 and summary['target_calls'] == summary['gpu_count'] == 0
    settings = read(destination / 'resolved_analysis_config.json')['protocol']['settings']
    for path, expected in read(destination / 'implementation_freeze.json').items():
        assert sha((ROOT / path).read_bytes()) == expected, 'E06 production code changed after freeze'
    for path, expected in read(destination / 'parent_results_freeze.json').items():
        assert sha((ROOT / path).read_bytes()) == expected, 'E00-E05 artifact changed'
    portfolios, text_bank, strata, _ = load_inputs()
    probe_bank = {(r['benchmark'], r['task_id'], r['repeat']): r for r in read(RESULTS_DIR / 'E05/probes.json')}
    core = read_gz(RESULTS_DIR / 'E03/core_records.jsonl.gz')
    probe_rows = {(r['benchmark'], r['task_id'], r['repeat']): r for r in core if r['action'] == PROBE_ACTION}
    assert set(probe_bank) == set(probe_rows) and len(probe_bank) == 4353
    feature_registry = read(destination / 'feature_registry.json')
    transforms = {r['name']: r['recommended_transform'] for r in feature_registry['features']}
    models = {r['portfolio']: r for r in read(destination / 'fit_manifest.json')['models']}
    selections = {r['portfolio']: r for r in read(destination / 'selection_manifest.json')['selections']}
    paired_manifest = {r['portfolio']: r for r in read(destination / 'paired_manifest.json')['paired']}
    action_manifest = {r['name']: r for r in read(destination / 'action_manifest.json')['portfolios']}
    table_names = ('evidence_scaling', 'comparisons', 'evidence_marginals', 'stability',
        'cost_controls', 'utility_scaling', 'utility_marginals', 'action_distribution', 'availability')
    tables = {name: csv_rows(destination / (name + '.csv')) for name in table_names}
    roster = read(ROOT / 'paper_router/code/comparison_strategies_v2.json')['strategies']
    counters, coverage = Counter(), []
    for portfolio in portfolios:
        name = portfolio['name']
        for entry, field in ((models[name], 'model_path'), (selections[name], 'path'), (paired_manifest[name], 'path')):
            assert sha((ROOT / entry[field]).read_bytes()) == entry['sha256'], 'Frozen artifact SHA mismatch'
        bundle = read(ROOT / models[name]['model_path'])
        selection = read(ROOT / selections[name]['path'])
        paired = read(ROOT / paired_manifest[name]['path'])
        train = reconstruct(portfolio, text_bank, probe_bank, probe_rows, 'train', transforms)
        val = reconstruct(portfolio, text_bank, probe_bank, probe_rows, 'validation', transforms)
        assert not set(train['groups']) & set(val['groups'])
        assert train['actions'] == val['actions'] == bundle['actions'] == action_manifest[name]['actions']
        assert len(train['actions']) == EXPECTED_ACTIONS[portfolio['scope']]
        expected_excluded = [] if portfolio['scope'] == 'qwen_budget' else [PROBE_ACTION]
        assert action_manifest[name]['excluded_probe_actions'] == expected_excluded
        assert selection['tasks'] == val['tasks'] and selection['groups'] == val['groups'][::8]
        assert [tuple(order) for order in selection['nested_permutations']] == list(ORDERS)
        assert not selection['labels_used_for_selection'] and selection['all_fits_frozen_before_selection']
        assert selection['model_sha256'] == models[name]['sha256']
        assert models[name]['train_states'] == 8 * len(train['tasks'])
        assert bundle['feature_schema']['dimensions'] == 135
        assert bundle['feature_schema']['resource_keys'] == list(RESOURCE_FEATURES)
        assert bundle['feature_schema']['telemetry_keys'] == list(TELEMETRY_FEATURES)
        for column in bundle['feature_schema']['feature_names']:
            assert not any(name in column.lower() for name in ('outcome', 'score', 'correct', 'gold', 'grader'))
        verify_fit_features(bundle['scaling'], train)
        verify_fixed_definitions(bundle, train, portfolio['scope'], settings['tie_atol'])
        counters['source_unique_subset_states_reconstructed'] += len(train['task_ids']) + len(val['task_ids'])
        counters['source_restart_task_action_means'] += (len(train['tasks']) + len(val['tasks'])) * len(val['actions'])
        counters['shared_and_per_k_fit_feature_lineage'] += 5
        for spec in selection['policies']:
            if spec['status'] not in ('available', 'degenerate'):
                continue
            if spec['kind'] == 'direct':
                assert len(spec['choices']) == len(val['tasks']) if spec.get('choices') is not None else True
                if spec['policy'] in bundle['controls']['policies']:
                    predicted = select_text(bundle['controls'], [text_bank[portfolio['manifest']['benchmark'], task] for task in val['tasks']], spec['policy'])
                    assert predicted.tolist() == spec['choices']
                    counters['direct_model_policy_replays'] += 1
                continue
            k = int(spec['k']); indices = prefix_indices(val, k)
            features = val['features'][indices].copy()
            assert len(features) == 6 * len(val['tasks']) and len(spec['choices']) == len(features)
            if spec['policy'] == 'evidence_shuffled':
                mapping = selection['shuffled_task_mapping'][str(k)]
                assert {r['target_task'] for r in mapping} == set(val['tasks'])
                assert {r['source_task'] for r in mapping} == set(val['tasks'])
                original = features.copy()
                for pair in mapping:
                    target = val['tasks'].index(pair['target_task'])
                    source = val['tasks'].index(pair['source_task'])
                    features[target*6:target*6+6, 69:] = original[source*6:source*6+6, 69:]
            method = 'per_k' if spec['policy'] == 'evidence_separate' else 'shared'
            predicted = select_scaling_actions(bundle['scaling'], features, k=k, policy=method)
            assert predicted.tolist() == spec['choices'], spec['policy']
            counters['evidence_policy_replays'] += 1
            counters['nested_prefix_decisions_replayed'] += len(features)
        validate_tables(tables, portfolio, train, val, selection['policies'], paired, settings, strata, counters)
        availability = [r for r in tables['availability'] if r['portfolio'] == name]
        assert len(availability) == 14 and {r['policy'] for r in availability} == {r['id'] for r in roster}
        for row in availability:
            instances = [r for r in selection['policies'] if r['policy'] == row['policy']]
            valid = sum(r['status'] in ('available', 'degenerate') for r in instances)
            assert_close(row['instances'], len(instances), 'required instances')
            assert_close(row['available_instances'], valid, 'required available instances')
        counters['required_availability_rows'] += 14
        coverage.append(dict(portfolio=name, actions=len(val['actions']), train_tasks=len(train['tasks']),
            validation_tasks=len(val['tasks']), train_states=len(train['task_ids']), validation_states=len(val['task_ids'])))
        print('Independent E06 audit passed: ' + name, flush=True)
    artifacts = {str(path.relative_to(ROOT)): sha(path.read_bytes()) for path in sorted(destination.rglob('*'))
                 if path.is_file() and path.name not in {'validation.json', 'validation_manifest.json'}}
    manifest = dict(schema_version=1, artifact_sha256=artifacts,
        validator_sha256=sha(Path(__file__).read_bytes()),
        source_cache_sha256=sha((RESULTS_DIR / 'E03/core_records.jsonl.gz').read_bytes()),
        frozen_probes_sha256=sha((RESULTS_DIR / 'E05/probes.json').read_bytes()))
    write(destination / 'validation_manifest.json', manifest)
    return dict(status='passed', portfolios=17, **dict(counters), coverage=coverage,
        source_features_and_labels_reconstructed_independently=True,
        exact_probe_configuration_excluded=True, shared_each_task_k_equal_weight=True,
        all_six_nested_orders_keep_original_task_sample_size=True,
        saved_fit_features_have_only_allowlisted_lineage=True,
        train_validation_groups_disjoint=True, missing_costs_never_filled_with_zero=True,
        only_k0_probe_cost_is_structural_zero=True,
        paired_group_bootstrap_recomputed_independently=True,
        historical_E00_E05_unchanged=True, protected_test_outcomes_parsed=False,
        target_calls=0, gpu_count=0,
        validation_manifest_sha256=sha((destination / 'validation_manifest.json').read_bytes()),
        limitations=['Historical repeats and six permutations are not independent tasks or new executions',
            'Noisy action-maximum references and token utilities remain offline diagnostics; deployment untested'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_DIR / 'E06')
    args = parser.parse_args()
    result = validate(args.results)
    write(args.results / 'validation.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
