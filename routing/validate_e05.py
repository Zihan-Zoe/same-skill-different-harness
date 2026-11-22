"""Independent replay and arithmetic audit of the frozen E05 development run.

Build restart matrices directly from E03 rows, independently of e05_inputs and
the evaluator. Reuse only frozen prediction interfaces for model replay; do
not refit, choose hyperparameters, or open router locked-test outcomes.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from paper_router.code.paths import ROOT, RESULTS_DIR
from paper_router.code.pipeline import read, sha, write
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e04_inputs import load_inputs
from paper_router.code.e04_learning import select_actions as select_text
from paper_router.code.e05_learning import select_actions as select_probe
from paper_router.code.single_probe_router import route


PRIMARY = dict(probe_task_only='task_only', probe_resource='text_resource',
               single_probe_router='text_resource_telemetry', probe_error_rule='simple_error_rule')
GATE = dict(gate_task_only='task_only', gate_resource='text_resource',
            gate_telemetry='text_resource_telemetry', gate_error_rule='simple_error_rule')


def table(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def close(actual, expected, label):
    if expected is None or not np.isfinite(expected):
        if actual not in ('', None):
            raise AssertionError(label + ': expected unavailable')
    elif actual in ('', None) or not np.isclose(float(actual), expected, atol=1e-10, rtol=1e-10):
        raise AssertionError(f'{label}: {actual} != {expected}')


def finite_average(values):
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and np.isfinite(v) and v >= 0 for v in values):
        return np.nan
    return np.mean(values)


def select_values(matrix, spec):
    if spec.get('choices') is not None:
        return np.asarray([row[choice] for row, choice in zip(matrix, spec['choices'])])
    weights = np.asarray(spec['weights'])
    support = np.flatnonzero(weights > 0)
    return np.asarray([row[support] @ weights[support] for row in matrix])


def within_task(values, row_tasks, tasks):
    return np.asarray([values[np.asarray(row_tasks) == task].mean() for task in tasks])


def bootstrap(groups, samples, seed):
    """Independent implementation of the declared canonical-group bootstrap."""
    unique = sorted(set(groups))
    group_index = np.asarray([unique.index(g) for g in groups])
    draws = np.random.default_rng(seed).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=samples)
    counts = draws[:, group_index].astype(float)
    return counts / counts.sum(axis=1)[:, None]


def validate(destination):
    destination = Path(destination)
    summary = read(destination / 'summary.json')
    settings = read(destination / 'resolved_analysis_config.json')['protocol']['settings']
    if summary['portfolios'] != 17 or summary['target_calls'] != 0 or summary['gpu_count'] != 0:
        raise AssertionError('Unexpected E05 run scope')
    for filename, expected in read(destination / 'implementation_freeze.json').items():
        if sha((ROOT / filename).read_bytes()) != expected:
            raise AssertionError('Production implementation changed after freeze: ' + filename)
    for filename, expected in read(destination / 'parent_results_freeze.json').items():
        if sha((ROOT / filename).read_bytes()) != expected:
            raise AssertionError('Historical result changed: ' + filename)
    portfolios, text_bank, strata, _ = load_inputs()
    bank = {(r['benchmark'], r['task_id'], r['repeat']): r for r in read(destination / 'probes.json')}
    core = read_gz(RESULTS_DIR / 'E03/core_records.jsonl.gz')
    probe_rows = {(r['benchmark'], r['task_id'], r['repeat']): r for r in core
        if r['model'] == 'Qwen' and r['harness'] == 'H1' and r['skill'] == 'no_skill' and r['budget'] == 'Default'}
    assert set(bank) == set(probe_rows)
    transforms = {r['name']: r['recommended_transform'] for r in read(destination / 'feature_registry.json')['features']}
    models = {r['portfolio']: r for r in read(destination / 'fit_manifest.json')['models']}
    selections = {r['portfolio']: r for r in read(destination / 'selection_manifest.json')['selections']}
    paired_manifest = {r['portfolio']: r for r in read(destination / 'paired_manifest.json')['files']}
    tables = {name: table(destination / (name + '.csv')) for name in (
        'policy_summary', 'comparisons', 'gate_summary', 'gate_comparisons',
        'action_distribution', 'gate_action_distribution', 'repeat_sensitivity', 'availability')}
    e04_rows = {(r['portfolio'], r['subgroup'], r['policy'], r['model']): r
                for r in table(RESULTS_DIR / 'E04/policy_summary.csv')}
    counters = Counter()
    roster = read(ROOT / 'paper_router/code/comparison_strategies_v2.json')['strategies']
    for portfolio in portfolios:
        name, benchmark = portfolio['name'], portfolio['manifest']['benchmark']
        for entry, field in ((models[name], 'model_path'), (selections[name], 'path'), (paired_manifest[name], 'path')):
            if sha((ROOT / entry[field]).read_bytes()) != entry['sha256']:
                raise AssertionError('Frozen artifact SHA mismatch')
        bundle = read(ROOT / models[name]['model_path'])
        selection = read(ROOT / selections[name]['path'])
        paired = read(ROOT / paired_manifest[name]['path'])
        row_tasks, repeats, groups = selection['tasks'], selection['probe_repeats'], selection['groups']
        assert set(repeats) == {1, 2, 3} and len(row_tasks) == 3 * len(set(row_tasks))
        assert all(r['split'] == 'validation' for r in (bank[benchmark, t, r] for t, r in zip(row_tasks, repeats)))
        unique_tasks = paired['tasks']
        assert unique_tasks == sorted(set(row_tasks))
        group_by_task = dict(zip(row_tasks, groups))
        assert paired['groups'] == [group_by_task[t] for t in unique_tasks]
        source_rows = {(r['task_id'], r['action'], r['repeat']): r for r in portfolio['rows']}
        actions = bundle['actions']
        quality, tokens, calls, probe_q, probe_t, probe_c, x, flags = [], [], [], [], [], [], [], []
        for task, repeat in zip(row_tasks, repeats):
            feature = bank[benchmark, task, repeat]
            source = probe_rows[benchmark, task, repeat]
            held = [r for r in (1, 2, 3) if r != repeat]
            ys, ts, cs = [], [], []
            for action in actions:
                outcomes = [source_rows[task, action, r] for r in held]
                assert all(r['source'] != source['source'] and r['repeat'] != repeat for r in outcomes)
                ys.append(np.mean([r['score'] for r in outcomes]))
                ts.append(finite_average([r.get('observed_tokens') for r in outcomes]))
                cs.append(finite_average([r.get('observed_calls') for r in outcomes]))
                counters['different_repeat_restart_cells'] += 1
            quality.append(ys); tokens.append(ts); calls.append(cs)
            probe_q.append(source['score']); probe_t.append(finite_average([source.get('observed_tokens')]))
            probe_c.append(finite_average([source.get('observed_calls')]))
            raw_x = vectorize([text_bank[benchmark, task]])[0].tolist()
            for group, names in (('resource_features', bundle['resource_keys']), ('telemetry_features', bundle['telemetry_keys'])):
                for field in names:
                    value = feature[group][field]
                    raw_x.append(np.nan if value is None else np.log1p(value) if transforms[field] == 'log1p' else value)
            x.append(raw_x); flags.append(feature['rule_flag'])
        quality, tokens, calls, probe_q, probe_t, probe_c, x = map(np.asarray, (quality, tokens, calls, probe_q, probe_t, probe_c, x))
        gate_index = actions.index(bundle['gate_restart_action'])
        gate_arrays = (np.column_stack((probe_q, quality[:, gate_index])),
                       np.column_stack((np.zeros(len(x)), tokens[:, gate_index])),
                       np.column_stack((np.zeros(len(x)), calls[:, gate_index])))
        primary_specs, gate_specs = selection['policies'], selection['gate_policies']
        for spec in primary_specs + gate_specs:
            if spec['status'] not in ('available', 'degenerate'):
                continue
            policy = spec['policy']
            if policy in PRIMARY or policy in GATE:
                model = bundle['probe'] if policy in PRIMARY else bundle['gate']
                method = (PRIMARY if policy in PRIMARY else GATE)[policy]
                actual = select_probe(model, x, method, rule_flags=flags)
                assert actual.tolist() == spec['choices'], policy
                counters['learned_policy_replays'] += 1
                counters['learned_state_decisions_replayed'] += len(x)
            elif policy in bundle['controls']['policies']:
                actual = select_text(bundle['controls'], [text_bank[benchmark, t] for t in row_tasks], policy)
                assert actual.tolist() == spec['choices'], policy
                counters['control_policy_replays'] += 1
            elif policy == 'probe_shuffled':
                shuffled = x.copy()
                for target, source in selection['shuffled_state_mapping']:
                    assert repeats[target] == repeats[source]
                    shuffled[target, 69:] = x[source, 69:]
                assert select_probe(bundle['probe'], shuffled, 'text_resource_telemetry').tolist() == spec['choices']
                counters['shuffled_policy_replays'] += 1
        for mode, specs, arrays, summary_name, contrast_name, vector_name, dist_name in (
            ('restart', primary_specs, (quality, tokens, calls), 'policy_summary', 'comparisons',
                'quality_per_task', 'action_distribution'),
            ('gate', gate_specs, gate_arrays, 'gate_summary', 'gate_comparisons',
                'gate_quality_per_task', 'gate_action_distribution')):
            q_matrix, t_matrix, c_matrix = arrays
            policies = {(r['policy'], r.get('model', '')): r for r in specs}
            vectors = {}
            for policy_key, spec in policies.items():
                if spec['status'] not in ('available', 'degenerate'):
                    continue
                q = probe_q if spec.get('probe_only') else select_values(q_matrix, spec)
                values = within_task(q, row_tasks, unique_tasks)
                assert np.allclose(values, paired[vector_name]['|'.join(policy_key)], atol=1e-12)
                vectors[policy_key] = q
                counters['paired_quality_vectors'] += 1
            subsets = [('all', unique_tasks)]
            if benchmark == 'LiveMath':
                subsets += [(label, [t for t in unique_tasks if strata[t] == label]) for label in ('meta', 'non_meta')]
            for subgroup, tasks in subsets:
                weight = bootstrap([group_by_task[t] for t in tasks], settings['bootstrap_samples'], settings['bootstrap_seed'])
                for row in tables[summary_name]:
                    if row['portfolio'] != name or row['subgroup'] != subgroup:
                        continue
                    policy_key = row['policy'], row['model']
                    spec = policies[policy_key]
                    if spec['status'] not in ('available', 'degenerate'):
                        close(row['quality'], None, 'unavailable quality'); continue
                    values = within_task(vectors[policy_key], row_tasks, tasks)
                    low, high = np.quantile(weight @ values, [.025, .975])
                    for field, expected in (('quality', values.mean()), ('quality_ci_low', low), ('quality_ci_high', high)):
                        close(row[field], expected, field)
                    for field, matrix, probe in (('tokens', t_matrix, probe_t), ('calls', c_matrix, probe_c)):
                        execution = np.zeros(len(x)) if spec.get('probe_only') else select_values(matrix, spec)
                        paid_probe = probe if spec.get('uses_probe') else np.zeros(len(x))
                        total = within_task(execution + paid_probe, row_tasks, tasks)
                        close(row['observed_' + field], total.mean(), 'observed_' + field)
                        if field == 'tokens':
                            close(row['probe_tokens'], within_task(paid_probe, row_tasks, tasks).mean(), 'probe tokens')
                            close(row['execution_tokens'], within_task(execution, row_tasks, tasks).mean(), 'execution tokens')
                            close(row['probe_protocol_total_tokens'], within_task(execution + probe, row_tasks, tasks).mean(), 'hypothetical protocol total')
                            close(row['observed_tokens_missing_tasks'], np.count_nonzero(~np.isfinite(total)), 'missing cost tasks')
                    eligible = np.isfinite(t_matrix).all() and np.isfinite(probe_t).all()
                    assert row['resource_frontier_eligible'] == str(bool(eligible))
                    if mode == 'restart' and not spec.get('uses_probe'):
                        old = e04_rows.get((name, subgroup, *policy_key))
                        if old and old['quality']:
                            close(row['quality'], float(old['quality']), 'E04 direct control quality')
                            counters['E04_quality_rows_identical'] += 1
                    counters['quality_cost_summary_rows'] += 1
                for row in tables[contrast_name]:
                    if row['portfolio'] != name or row['subgroup'] != subgroup:
                        continue
                    delta = within_task(vectors[row['policy'], ''] - vectors[row['baseline'], row['baseline_model']], row_tasks, tasks)
                    low, high = np.quantile(weight @ delta, [.025, .975])
                    for field, value in (('quality_delta_pp', delta.mean() * 100), ('quality_ci_low_pp', low * 100), ('quality_ci_high_pp', high * 100)):
                        close(row[field], value, 'paired contrast ' + field)
                    counters['paired_ci_rows'] += 1
            for row in tables[dist_name]:
                if row['portfolio'] != name:
                    continue
                spec = policies[row['policy'], row['model']]
                action_order = actions if mode == 'restart' else ['keep_current', 'restart_fixed_hybrid']
                if spec.get('probe_only'):
                    expected = len(x)
                elif spec.get('choices') is not None:
                    expected = sum(action_order[i] == row['action'] for i in spec['choices'])
                else:
                    expected = spec['weights'][action_order.index(row['action'])] * len(x)
                close(row['selected_states'], expected, 'action count')
                close(row['fraction'], expected / len(x), 'action fraction')
                counters['action_distribution_rows'] += 1
            # CLI entry point and vectorized selection must agree on the same
            # real, sanitized single-H1 record; no correctness parameter exists.
            response = route(bundle, text_bank[benchmark, row_tasks[0]],
                bank[benchmark, row_tasks[0], repeats[0]]['visible'], mode=mode)
            target_policy = 'single_probe_router' if mode == 'restart' else 'gate_telemetry'
            chosen = policies[target_policy, '']['choices'][0]
            expected = (actions[chosen] if mode == 'restart' else
                        None if chosen == 0 else bundle['gate_restart_action'])
            assert (response['selected_action']['action'] if response['selected_action'] else None) == expected
            counters['single_record_interface_replays'] += 1
        availability = [r for r in tables['availability'] if r['portfolio'] == name]
        assert {r['policy'] for r in availability} == {r['id'] for r in roster}
        counters['required_availability_rows'] += len(availability)
    return dict(status='passed', portfolios=len(portfolios), **dict(counters),
        feature_and_model_replay=True, restart_labels_exclude_probe_repeat=True,
        paired_ci_recomputed_independently=True, costs_recomputed_independently=True,
        gate_keep_has_zero_additional_execution_cost=True, historical_E00_E04_unchanged=True,
        protected_test_outcomes_parsed=False, refits_performed=0, target_calls=0, gpu_count=0,
        code_sha256=sha(Path(__file__).read_bytes()),
        limitations=['Intervals condition on fixed fitted models and the historical development sample',
                    'This audit verifies offline arithmetic and selector replay, not actual online execution'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS_DIR / 'E05')
    args = parser.parse_args()
    result = validate(args.results)
    write(args.results / 'validation.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
