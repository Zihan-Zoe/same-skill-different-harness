"""Independent replay audit for E16 fitting, frozen choices, and metrics."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e16_safe_downgrade_router_v1 import (
    D, REFERENCE, availability, choose, fit_cost, join, policy_stats,
    predict_cost, prepare_data, tune, weights,
)
from paper_router.code import e08_learning as kr
from paper_router.code.e03_features import vectorize


def close(left, right):
    return ((left is None and right is None) or
            (left is not None and right is not None and
             np.isclose(float(left), float(right), rtol=0, atol=1e-9)))


def compare_stat(saved, replayed):
    for key in ('mean', 'ci_low', 'ci_high'):
        if not close(saved[key], replayed[key]):
            raise AssertionError(f'stat mismatch: {key}')


def run():
    assertions = 0
    protocol = e.io.read(D/'protocol.json')
    summary = e.io.read(D/'summary.json')
    saved_performance = e.io.read(D/'performance.json')
    frozen = e.io.read(D/'frozen_manifest.json')
    saved_fits = e.io.read(D/'fit_manifest.json')

    for name, digest in e.io.read(D/'source_manifest.json')['source_sha256'].items():
        if e.io.sha((e.ROOT/name).read_bytes()) != digest:
            raise AssertionError('source hash drift')
        assertions += 1
    for name, digest in protocol['code_sha256'].items():
        if e.io.sha((e.ROOT/name).read_bytes()) != digest:
            raise AssertionError('code hash drift')
        assertions += 1

    actions, data, _ = prepare_data()
    reference = actions.index(REFERENCE)
    families = sorted({e.family(benchmark) for benchmark in data['train']})
    if actions != protocol['actions'] or len(actions) != 9 or families != summary['families']:
        raise AssertionError('candidate or family roster drift')
    assertions += 3

    decision_rows = {row['benchmark']: row for row in frozen['decisions']}
    fit_rows = {row['held_family']: row for row in saved_fits}
    replay_choices = {}
    for held_family in families:
        source = join([local for benchmark, local in data['train'].items()
                       if e.family(benchmark) != held_family])
        selected, tuning, qpred, inner_folds, fallback = tune(source, actions, reference)
        saved = fit_rows[held_family]
        if selected != saved['selected'] or inner_folds != saved['inner_folds']:
            raise AssertionError('source-only model selection drift')
        if bool(fallback) != bool(saved['selected']['passes_source_gate'] is False):
            raise AssertionError('fallback status drift')
        if any(row['passes_source_gate'] for row in tuning):
            raise AssertionError('unexpected passing source candidate')
        assertions += 3 + len(tuning)

        x = vectorize(source['texts'])
        qfit = kr.fit_grid(x, source['quality']-source['quality'][:, reference:reference+1], weights(source))
        cfit = fit_cost(x, source['tokens'], weights(source), selected['cost_lambda'])
        residual = ((source['quality']-source['quality'][:, reference:reference+1])-
                    qpred[selected['q_lambda']])
        margins = np.quantile(residual, selected['alpha'], axis=0)
        margins[reference] = 0
        for benchmark, target in data['validation'].items():
            if e.family(benchmark) != held_family:
                continue
            tx = vectorize(target['texts'])
            predicted_q = kr.predict_grid(qfit, tx)[str(selected['q_lambda'])]
            lcb = predicted_q+margins+selected['epsilon_pp']/100
            lcb[:, reference] = 0
            predicted_cost = predict_cost(cfit, tx)
            choices = choose(lcb, predicted_cost, availability(target),
                             target['benchmarks'], reference, actions)
            decision = e.io.read(e.ROOT/decision_rows[benchmark]['path'])
            if e.io.sha((e.ROOT/decision_rows[benchmark]['path']).read_bytes()) != decision_rows[benchmark]['sha256']:
                raise AssertionError('frozen decision hash drift')
            if not np.array_equal(choices, np.asarray(decision['choices'], int)):
                raise AssertionError('frozen choice replay mismatch')
            if not np.allclose(predicted_q, decision['predicted_quality_delta']):
                raise AssertionError('quality prediction drift')
            if not np.allclose(lcb, decision['predicted_lcb']):
                raise AssertionError('LCB drift')
            if not np.allclose(predicted_cost, decision['predicted_tokens']):
                raise AssertionError('cost prediction drift')
            if decision['uses_target_outcomes']:
                raise AssertionError('target outcome flag')
            replay_choices[benchmark] = choices
            assertions += 6 + len(choices)

    # Independently score the frozen decisions against the historical DEV matrix.
    for benchmark, target in data['validation'].items():
        rows, _, _ = policy_stats(target, replay_choices[benchmark], reference)
        replayed = rows[0]
        saved = next(row for row in saved_performance
                     if row['benchmark'] == benchmark and row['policy'] == 'Safe-Downgrade Router')
        for key in ('performance', 'mean_tokens', 'reference_performance',
                    'reference_mean_tokens', 'relative_cost_saving_pct',
                    'downgrade_rate', 'harmful_downgrade_rate'):
            if not close(saved[key], replayed[key]):
                raise AssertionError(f'policy metric mismatch: {benchmark}/{key}')
        compare_stat(saved['quality_delta_pp'], replayed['quality_delta_pp'])
        compare_stat(saved['token_saving'], replayed['token_saving'])
        saved_counts = {int(key): int(value) for key, value in saved['action_counts'].items()}
        replayed_counts = {int(key): int(value) for key, value in replayed['action_counts'].items()}
        if saved_counts != replayed_counts:
            raise AssertionError('action count mismatch')
        assertions += 11

    macro = next(row for row in saved_performance
                 if row['benchmark'] == 'Benchmark-equal macro' and
                 row['policy'] == 'Safe-Downgrade Router')
    if macro != summary['router']:
        raise AssertionError('summary/macro mismatch')
    success = (macro['quality_delta_pp']['ci_low'] > -1 and
               macro['relative_cost_saving_ci']['ci_low'] > 0)
    if success or success != summary['primary_success']:
        raise AssertionError('primary gate mismatch')
    if any(np.any(choice != reference) for choice in replay_choices.values()):
        raise AssertionError('unexpected deployed downgrade')
    if not frozen['all_decisions_frozen_before_DEV_scoring']:
        raise AssertionError('freeze marker missing')
    if protocol['final_TEST_evaluated'] or protocol['new_model_calls'] or protocol['gpu_count']:
        raise AssertionError('scope marker mismatch')
    assertions += 8

    result = dict(
        status='passed', assertions=assertions, benchmarks=len(data['validation']),
        families=len(families), tasks=sum(len(x['tasks']) for x in data['validation'].values()),
        actions=len(actions), source_only_tuning_replayed=True,
        residual_calibration_replayed=True, cost_prediction_replayed=True,
        frozen_decisions_replayed=True, all_source_candidates_failed_gate=True,
        fallback_tasks=sum(len(x) for x in replay_choices.values()),
        primary_success=False, final_TEST_evaluated=False,
        new_model_calls=0, gpu_count=0,
    )
    e.io.save(D/'independent_validation.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    run()
