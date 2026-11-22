"""Replay frozen E05 selectors, E04 controls, group CIs and synthetic checks.

Independent raw restart-label and cost reconstruction belongs to the companion
E05 source validator. This audit verifies the saved learning/selection/statistic
contract without refitting or changing historical models and outcomes.
"""
from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import unittest

import numpy as np

from paper_router.code.paths import ROOT, RESULTS_DIR
from paper_router.code.pipeline import read, write, sha
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e04_inputs import load_inputs
from paper_router.code.e04_learning import predict_quality as predict_text, select_actions as select_text
from paper_router.code.e05_inputs import build_states, gate_states, shuffled_features
from paper_router.code.e05_learning import predict_quality, select_actions


PRIMARY = dict(probe_task_only='task_only', probe_resource='text_resource',
    single_probe_router='text_resource_telemetry', probe_error_rule='simple_error_rule')
GATE = dict(gate_task_only='task_only', gate_resource='text_resource',
    gate_telemetry='text_resource_telemetry', gate_error_rule='simple_error_rule')
TEST_MODULES = ['paper_router.code.test_e05_features', 'paper_router.code.test_e05_learning',
    'paper_router.code.test_e05_pipeline']


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def _equal(left, right, tolerance=1e-10):
    if left in ('', None) or right in ('', None):
        assert left in ('', None) and right in ('', None), (left, right)
        return 0.0
    delta = abs(float(left)-float(right))
    assert delta <= tolerance, (left, right, delta)
    return delta


def _bootstrap(groups, samples, seed):
    """Resample canonical groups, retaining all member tasks with multiplicity."""
    names = sorted(set(groups))
    counts = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1/len(names)), size=samples)
    task_counts = counts[:, [names.index(group) for group in groups]]
    return task_counts/task_counts.sum(axis=1, keepdims=True)


def _validate_statistics(destination, settings, strata):
    summaries = [(csv_rows(destination/'policy_summary.csv'), 'quality_per_task'),
        (csv_rows(destination/'gate_summary.csv'), 'gate_quality_per_task')]
    contrasts = [(csv_rows(destination/'comparisons.csv'), 'quality_per_task'),
        (csv_rows(destination/'gate_comparisons.csv'), 'gate_quality_per_task')]
    paired = {}
    for record in read(destination/'paired_manifest.json')['files']:
        path = ROOT/record['path']
        assert sha(path.read_bytes()) == record['sha256']
        paired[record['portfolio']] = read(path)
    cache = {}
    def subgroup(portfolio, name):
        key = portfolio, name
        if key not in cache:
            data = paired[portfolio]
            selected = [i for i, task in enumerate(data['tasks']) if name == 'all' or strata[task] == name]
            groups = [data['groups'][i] for i in selected]
            cache[key] = selected, _bootstrap(groups, settings['bootstrap_samples'], settings['bootstrap_seed'])
        return cache[key]
    summary_count = contrast_count = 0
    max_error = 0.0
    for rows, field in summaries:
        for row in rows:
            if row['quality'] == '':
                continue
            selected, weights = subgroup(row['portfolio'], row['subgroup'])
            vector = np.asarray(paired[row['portfolio']][field][row['policy']+'|'+row['model']])[selected]
            lower, upper = np.quantile(weights@vector, [.025, .975])
            max_error = max(max_error, _equal(vector.mean(), row['quality']),
                _equal(lower, row['quality_ci_low']), _equal(upper, row['quality_ci_high']))
            summary_count += 1
    for rows, field in contrasts:
        for row in rows:
            selected, weights = subgroup(row['portfolio'], row['subgroup'])
            data = paired[row['portfolio']][field]
            left = np.asarray(data[row['policy']+'|'])[selected]
            right = np.asarray(data[row['baseline']+'|'+row['baseline_model']])[selected]
            vector = (left-right)*100
            lower, upper = np.quantile(weights@vector, [.025, .975])
            max_error = max(max_error, _equal(vector.mean(), row['quality_delta_pp']),
                _equal(lower, row['quality_ci_low_pp']), _equal(upper, row['quality_ci_high_pp']))
            contrast_count += 1
    return dict(summary_rows_checked=summary_count, paired_contrast_rows_checked=contrast_count,
        independent_group_bootstrap_max_abs_error=max_error,
        interval='Task means with canonical-group multinomial percentile bootstrap; historical fits fixed')


def run(destination=RESULTS_DIR/'E05'):
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        if os.environ.get(name) != '1':
            raise ValueError('Set '+name+'=1 for this CPU audit')
    destination = Path(destination)
    implementation = read(destination/'implementation_freeze.json')
    for name, digest in implementation.items():
        assert sha((ROOT/name).read_bytes()) == digest, 'Frozen implementation changed: '+name
    settings = read(destination/'resolved_analysis_config.json')['protocol']['settings']
    portfolios, texts, strata, _ = load_inputs()
    core = read_gz(RESULTS_DIR/'E03/core_records.jsonl.gz')
    probe_rows = {(r['benchmark'], r['task_id'], r['repeat']): r for r in core
        if r['model']=='Qwen' and r['harness']=='H1' and r['skill']=='no_skill' and r['budget']=='Default'}
    probe_bank = {(r['benchmark'], r['task_id'], r['repeat']): r for r in read(destination/'probes.json')}
    fits = {row['portfolio']: row for row in read(destination/'fit_manifest.json')['models']}
    selections = {row['portfolio']: row for row in read(destination/'selection_manifest.json')['selections']}
    old_fits = {row['portfolio']: row for row in read(RESULTS_DIR/'E04/fit_manifest.json')['models']}
    rows = []; replayed = controls_checked = fold_models = 0
    for portfolio in portfolios:
        name = portfolio['name']; path = ROOT/fits[name]['model_path']
        assert sha(path.read_bytes()) == fits[name]['sha256']
        bundle = read(path)
        selected_path = ROOT/selections[name]['path']
        assert sha(selected_path.read_bytes()) == selections[name]['sha256']
        selected = read(selected_path)
        train = build_states(portfolio, texts, probe_bank, probe_rows, 'train', bundle['resource_keys'], bundle['telemetry_keys'])
        val = build_states(portfolio, texts, probe_bank, probe_rows, 'validation', bundle['resource_keys'], bundle['telemetry_keys'])
        assert selected['tasks'] == val['task_ids'] and selected['probe_repeats'] == val['repeats']
        assert not set(train['groups']) & set(val['groups'])
        primary = {r['policy']: r for r in selected['policies'] if not r.get('model')}
        for mode, states, methods, specs in (
            ('probe', val, PRIMARY, primary),
            ('gate', gate_states(val, portfolio), GATE, {r['policy']: r for r in selected['gate_policies']}),
        ):
            fitted = bundle[mode]
            assignments = fitted['fold_assignment']
            for group in set(train['groups']):
                assert len({assignments[i] for i, value in enumerate(train['groups']) if value==group}) == 1
            for task in train['unique_tasks']:
                assert np.isclose(sum(fitted['sample_weights'][i] for i, value in enumerate(train['task_ids']) if value==task), 1)
            fold_models += 1
            for exported, internal in methods.items():
                if fitted['policies'][internal]['status'] == 'unavailable':
                    assert specs[exported]['status'] == 'unavailable'
                    continue
                replay = select_actions(fitted, states['features'], internal, rule_flags=states['rule_flags'])
                np.testing.assert_array_equal(replay, specs[exported]['choices'])
                replayed += 1
        shuffled, mapping = shuffled_features(val, settings['seed'])
        np.testing.assert_array_equal(select_actions(bundle['probe'], shuffled, 'text_resource_telemetry'), primary['probe_shuffled']['choices'])
        assert [list(item) for item in mapping] == selected['shuffled_state_mapping']
        old = read(ROOT/old_fits[name]['model_path'])
        max_error = 0.0
        for policy, fitted in bundle['controls']['policies'].items():
            if fitted['status'] == 'unavailable':
                assert old['policies'][policy]['status'] == 'unavailable'
                continue
            current = select_text(bundle['controls'], val['texts'], policy)
            historical = select_text(old, val['texts'], policy)
            np.testing.assert_array_equal(current, primary[policy]['choices'])
            np.testing.assert_array_equal(current, historical)
            finite_old = predict_text(old, val['texts'], policy)
            finite_new = predict_text(bundle['controls'], val['texts'], policy)
            assert np.array_equal(np.isfinite(finite_old), np.isfinite(finite_new))
            finite = np.isfinite(finite_old)
            max_error = max(max_error, float(np.max(np.abs(finite_new[finite]-finite_old[finite]))))
            controls_checked += 1
        matched = predict_quality(bundle['probe'], val['features'], 'task_only')
        original = predict_text(old, val['texts'], 'generic_task_only')
        matched_error = float(np.max(np.abs(matched-original)))
        assert matched_error < 1e-9, (name, matched_error)
        np.testing.assert_array_equal(primary['probe_task_only']['choices'], primary['generic_task_only']['choices'])
        assert bundle['probe']['policies']['task_only']['regularization'] == old['selected_regularization']
        rows.append(dict(portfolio=name, validation_tasks=len(val['unique_tasks']), validation_states=len(val['task_ids']),
            primary_and_gate_replay=True, canonical_groups_disjoint=True, each_training_task_weight=1,
            matched_task_only_action_agreement=1., matched_task_only_max_score_error=matched_error,
            historical_E04_control_max_score_error=max_error))
    old_rows = {(r['portfolio'], r['subgroup'], r['policy'], r['model']): r
        for r in csv_rows(RESULTS_DIR/'E04/policy_summary.csv')}
    direct_rows = 0; direct_max_error = 0.0
    for row in csv_rows(destination/'policy_summary.csv'):
        if row['uses_probe'] != 'False':
            continue
        key = row['portfolio'], row['subgroup'], row['policy'], row['model']
        historical = old_rows[key]
        for field in ('quality', 'quality_ci_low', 'quality_ci_high', 'observed_tokens', 'observed_calls'):
            direct_max_error = max(direct_max_error, _equal(row[field], historical[field]))
        direct_rows += 1
    statistics = _validate_statistics(destination, settings, strata)
    suite = unittest.defaultTestLoader.loadTestsFromNames(TEST_MODULES)
    log = io.StringIO()
    tests = unittest.TextTestRunner(stream=log, verbosity=1).run(suite)
    if not tests.wasSuccessful():
        print(log.getvalue())
        raise AssertionError('Synthetic E05 tests failed')
    report = dict(status='passed', portfolios=len(portfolios), models_with_group_weight_audit=fold_models,
        replayed_primary_and_gate_policies=replayed, historical_E04_control_policies_checked=controls_checked,
        direct_control_rows_matched_to_E04=direct_rows, direct_control_max_abs_error=direct_max_error,
        shuffled_controls_replayed=len(portfolios), implementation_hashes_verified=len(implementation),
        tests=dict(run=tests.testsRun, failures=len(tests.failures), errors=len(tests.errors),
            modules=TEST_MODULES), statistics=statistics, portfolios_audit=rows,
        source_sha256={str(Path(__file__).resolve().relative_to(ROOT)): sha(Path(__file__).read_bytes()),
            **{str((ROOT/(name.replace('.', '/')+'.py')).relative_to(ROOT)):
                sha((ROOT/(name.replace('.', '/')+'.py')).read_bytes()) for name in TEST_MODULES}},
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.validate_e05_learning',
        target_calls=0, gpu_count=0, refitted_historical_models=False,
        scope='Saved-model replay, E04 agreement, canonical group/probe weights and independent paired bootstrap; raw label/cost reconstruction audited separately')
    write(destination/'learning_validation.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('portfolios_audit', 'source_sha256')}, indent=2))
    return report


if __name__ == '__main__':
    run()
