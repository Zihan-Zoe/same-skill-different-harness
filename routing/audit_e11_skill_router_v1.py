"""Independent reconstruction audit for E11 skill_router_v1."""
from __future__ import annotations

from collections import Counter
import json

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e11_skill_router_v1 import (
    ACTIONS, D, POLICIES, ROUTERS, SKILLS, TRACE, _gradient_check,
    _oracle_distribution, _preference, _slice,
)


def close(left, right, atol=1e-9):
    if left is None or right is None:
        return left is None and right is None
    return bool(np.isclose(float(left), float(right), atol=atol, rtol=0))


def run():
    assertions = 0
    summary = e.io.read(D / 'summary.json')
    metrics = e.io.read(D / 'performance.json')
    contrasts = e.io.read(D / 'contrasts.json')
    distributions = e.io.read(D / 'oracle_skill_distribution.json')
    vectors = e.io.read(D / 'private/vectors.json')
    fit_manifest = e.io.read(D / 'fit_manifest.json')['fits']
    portfolios, bank, _, _ = e.load_inputs()
    selected = {p['manifest']['benchmark']: p for p in portfolios
                if p['scope'] == 'qwen_main' and p['manifest']['benchmark'] in summary['benchmarks']}
    base_metrics = [r for r in metrics if r['benchmark'] != 'Benchmark-equal macro']
    base_contrasts = [r for r in contrasts if r['benchmark'] != 'Benchmark-equal macro']

    if summary['final_TEST_evaluated'] or summary['new_target_calls'] != 0 or summary['gpu_count'] != 0:
        raise AssertionError('E11 execution scope changed')
    assertions += 3
    if not close(_gradient_check(), e.io.read(D / 'validation.json')['pairwise_gradient_max_error'], 1e-8):
        raise AssertionError('Gradient validation changed')
    assertions += 1

    for fit_row in fit_manifest:
        path = e.ROOT / fit_row['path']
        if e.io.sha(path.read_bytes()) != fit_row['sha256']:
            raise AssertionError('Saved fit SHA mismatch')
        fit = e.io.read(path)
        if fit_row['held_family'] in fit['source_families']:
            raise AssertionError('Outer target family leaked into Router fit')
        assertions += 2
        for fold in fit['inner_folds']:
            if (fit_row['held_family'] in fold['train_families'] or
                    fold['held_family'] in fold['train_families']):
                raise AssertionError('Nested family leakage')
            assertions += 2

    for stored in vectors:
        benchmark = stored['benchmark']
        source = _slice(selected[benchmark], bank, 'validation')
        y = np.asarray(stored['quality'], float)
        token = np.asarray(stored['tokens'], float)
        if source['tasks'] != stored['tasks'] or source['groups'] != stored['groups']:
            raise AssertionError('Task/group binding changed')
        if not np.allclose(y, source['quality']) or not np.allclose(token, source['tokens'], equal_nan=True):
            raise AssertionError('Four-skill source matrix changed')
        assertions += 4
        if stored['family'] in stored['source_families']:
            raise AssertionError('Vector target family leaked into source')
        assertions += 1
        decisions = {k: np.asarray(v, int) for k, v in stored['decisions'].items()}
        if not np.all(decisions['Always Trace2Skill'] == TRACE):
            raise AssertionError('Trace fixed baseline changed')
        target_train = _slice(selected[benchmark], bank, 'train')
        expected_lookup = _preference(target_train['quality'])[0]
        if not np.all(decisions['Benchmark-ID TRAIN lookup'] == expected_lookup):
            raise AssertionError('Benchmark-ID TRAIN lookup changed')
        assertions += 2
        best = y.max(axis=1)
        best_set = np.abs(y - best[:, None]) <= 1e-12
        values = {k: np.asarray(v, float) for k, v in stored['values'].items()}
        costs = {k: np.asarray(v, float) for k, v in stored['costs'].items()}
        for policy in POLICIES:
            if policy == 'Uniform Random':
                expected_quality = y.mean(axis=1)
                expected_cost = token.mean(axis=1)
                choices = None
            elif policy == 'Skill Oracle':
                expected_quality = best
                choices = decisions[policy]
                expected_cost = token[np.arange(len(y)), choices]
                if not np.all(best_set[np.arange(len(y)), choices]):
                    raise AssertionError('Oracle tie choice is outside best set')
                assertions += 1
            else:
                choices = decisions[policy]
                expected_quality = y[np.arange(len(y)), choices]
                expected_cost = token[np.arange(len(y)), choices]
            if not np.allclose(values[policy], expected_quality):
                raise AssertionError('Stored selected quality mismatch')
            if not np.allclose(costs[policy], expected_cost, equal_nan=True):
                raise AssertionError('Stored selected cost mismatch')
            row = next(r for r in base_metrics if r['benchmark'] == benchmark and r['policy'] == policy)
            if not close(row['performance'], 100 * expected_quality.mean()):
                raise AssertionError('Performance row mismatch')
            known = np.isfinite(expected_cost)
            expected_mean = float(expected_cost.mean()) if known.all() else None
            if not close(row['mean_tokens'], expected_mean) or row['known_token_tasks'] != int(known.sum()):
                raise AssertionError('Token row mismatch')
            if choices is not None:
                expected_counts = dict(Counter(SKILLS[int(i)] for i in choices))
                if row['action_counts'] != expected_counts:
                    raise AssertionError('Action count mismatch')
            baseline = values['Always Trace2Skill']
            expected = paired_difference(100 * (expected_quality - baseline), source['groups'])
            contrast = next(r for r in base_contrasts
                            if r['benchmark'] == benchmark and r['policy'] == policy)
            if any(not close(contrast[key], expected[key]) for key in ('mean', 'ci_low', 'ci_high')):
                raise AssertionError('Paired contrast mismatch')
            assertions += 8
        expected_distribution = _oracle_distribution(benchmark, y)
        observed_distribution = next(r for r in distributions if r['benchmark'] == benchmark)
        if not close(sum(observed_distribution['fractional_share'].values()), 1.0):
            raise AssertionError('Tie-aware Oracle shares do not close')
        for key in ('tie_rate',):
            if not close(observed_distribution[key], expected_distribution[key]):
                raise AssertionError('Oracle distribution mismatch')
        for key in ('fractional_share', 'unique_best_share', 'best_set_inclusion'):
            for skill in SKILLS:
                if not close(observed_distribution[key][skill], expected_distribution[key][skill]):
                    raise AssertionError('Oracle skill distribution mismatch')
                assertions += 1
        assertions += 2

    # Reconstruct benchmark-equal rows and gap accounting.
    macro = {r['policy']: r for r in metrics if r['benchmark'] == 'Benchmark-equal macro'}
    for policy in POLICIES:
        expected = np.mean([r['performance'] for r in base_metrics if r['policy'] == policy])
        if not close(macro[policy]['performance'], expected):
            raise AssertionError('Macro performance mismatch')
        assertions += 1
    gap = macro['Skill Oracle']['performance'] - macro['Always Trace2Skill']['performance']
    if not close(gap, summary['trace_to_oracle_gap_pp']):
        raise AssertionError('Oracle gap mismatch')
    assertions += 1

    result = dict(
        status='passed',
        independent_source_replay=True,
        assertions=assertions,
        benchmarks=len(summary['benchmarks']),
        families=len(summary['families']),
        actions=len(ACTIONS),
        target_DEV_tasks=sum(len(v['tasks']) for v in vectors),
        outer_target_family_train_excluded=True,
        benchmark_id_control_target_supervised=True,
        final_TEST_evaluated=False,
        new_model_calls=0,
    )
    e.io.save(D / 'independent_validation.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    run()
