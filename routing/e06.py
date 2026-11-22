"""E06 offline evidence scaling on frozen development executions.

The primary policy observes zero to three saved Qwen/NoSkill/H1/Default
records and selects a *different* restart configuration.  All fits and fixed
controls are frozen from TRAIN before validation scoring.  This module never
calls a target model, reads the live budget queue, or opens locked router-test
outcomes.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import json
import os
from pathlib import Path
import time

import numpy as np

from paper_router.code.paths import ROOT, CODE_DIR, RESULTS_DIR
from paper_router.code.pipeline import read, write, sha
from paper_router.code.e03_inputs import freeze, read_gz
from paper_router.code.e03_learning import group_bootstrap_weights, interval
from paper_router.code.e04 import LEARNED, csv_save
from paper_router.code.e04_baselines import plan_fixed, quality_or_resource
from paper_router.code.e04_inputs import load_inputs, candidate_catalog
from paper_router.code.e04_learning import fit_bundle as fit_text, select_actions as select_text
from paper_router.code.e05_features import extract_probes
from paper_router.code.e06_inputs import (
    PROBE_ACTION, build_evidence_states, prefix_views,
)
from paper_router.code.e06_learning import fit_scaling_bundle, select_scaling_actions


DEST = RESULTS_DIR / 'E06'
DIRECT_LEARNED = LEARNED
EVIDENCE_POLICIES = ('evidence_shared', 'evidence_separate', 'evidence_shuffled')


def key(name):
    return sha(name.encode())[:16]


def historical_snapshot():
    """Hash protected completed parents without touching their contents."""
    return {str(path.relative_to(ROOT)): sha(path.read_bytes())
            for step in ('E00', 'E01', 'E02', 'E03', 'E04', 'E05')
            for path in sorted((RESULTS_DIR / step).rglob('*')) if path.is_file()}


def json_finite(value):
    """Replace non-finite scalar diagnostics by JSON null in private artifacts."""
    if isinstance(value, dict):
        return {key: json_finite(child) for key, child in value.items()}
    if isinstance(value, list):
        return [json_finite(child) for child in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def isolated_portfolio(portfolio):
    """Remove only the exact probe action, never a sweep Medium action."""
    result = copy.deepcopy(portfolio)
    original = list(result['manifest']['actions'])
    excluded = [PROBE_ACTION] if PROBE_ACTION in original else []
    if result['scope'] == 'qwen_budget' and excluded:
        raise ValueError('A budget portfolio unexpectedly contains the Default probe action')
    keep = [action for action in original if action not in excluded]
    result['rows'] = [row for row in result['rows'] if row['action'] in keep]
    manifest = result['manifest']
    manifest['parent_actions'] = original
    manifest['excluded_probe_actions'] = excluded
    manifest['parent_source_list_sha256'] = manifest.pop('source_list_sha256', None)
    manifest['actions'] = keep
    manifest['action_factors'] = {action: manifest['action_factors'][action] for action in keep}
    manifest['records'] = len(result['rows'])
    manifest['source_list_sha256'] = sha(json.dumps(sorted(
        (row['source'], row['source_sha256']) for row in result['rows']),
        separators=(',', ':'), ensure_ascii=False).encode())
    if result['scope'] in ('qwen_main', 'cross_model_shared_skills') and excluded != [PROBE_ACTION]:
        raise ValueError('The exact Default probe action must be removed from main/cross portfolios')
    if any(action.endswith('|Medium') and action == PROBE_ACTION for action in keep):
        raise AssertionError('Default/Medium aliasing is forbidden')
    return result


def restriction_masks(actions, factors, scope):
    """E06 restrictions around a conceptual anchor that may itself be absent."""
    anchor = dict(model='Qwen', skill='no_skill', harness='H1',
                  budget='Medium' if scope == 'qwen_budget' else 'Default')
    masks = {}
    for policy, varied in (('model_only', 'model'), ('harness_only', 'harness'),
                           ('budget_only', 'budget')):
        masks[policy] = [i for i, action in enumerate(actions)
                         if all(factors[action][name] == value
                                for name, value in anchor.items() if name != varied)]
    masks['no_hybrid'] = [i for i, action in enumerate(actions)
                          if sum(factors[action][name] != value
                                 for name, value in anchor.items()) <= 1]
    return masks, anchor


def _mean_ci(values, groups, settings):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return None, None, None
    weights = group_bootstrap_weights(groups, settings['bootstrap_samples'],
                                      settings['bootstrap_seed'])
    low, high = interval(values, weights)
    return float(values.mean()), float(low), float(high)


def _task_average(values, state):
    """Average six nested-prefix rotations inside each original task."""
    values = np.asarray(values, dtype=float)
    tasks = list(state['unique_tasks'])
    if values.shape[0] != len(tasks) * 6:
        raise ValueError('Expected six prefix rotations per task')
    return values.reshape(len(tasks), 6, *values.shape[1:]).mean(axis=1)


def _selected(matrix, spec):
    return quality_or_resource(np.asarray(matrix), spec.get('choices'), spec.get('weights'))


def _direct_specs(bundle, train, val):
    specs = []
    for definition in bundle['fixed']:
        spec = dict(definition, kind='direct', uses_evidence=False)
        if definition.get('choice') is not None:
            spec['choices'] = [definition['choice']] * len(val['base']['tasks'])
            spec['train_choices'] = [definition['choice']] * len(train['base']['tasks'])
        specs.append(spec)
    for policy in DIRECT_LEARNED:
        entry = bundle['controls']['policies'][policy]
        spec = dict(policy=policy, model='', status=entry['status'],
                    reason=entry.get('reason', ''), choices=None, weights=None,
                    kind='direct', uses_evidence=False)
        if entry['status'] in ('available', 'degenerate'):
            spec['choices'] = select_text(bundle['controls'], val['base']['texts'], policy).tolist()
            spec['train_choices'] = select_text(bundle['controls'], train['base']['texts'], policy).tolist()
        specs.append(spec)
    return specs


def shuffled_prefix_features(view, seed):
    """Keep task text, replace the full same-k evidence state by another task's."""
    x = np.asarray(view['features']).copy()
    tasks = list(view['unique_tasks'])
    if len(x) != len(tasks) * 6:
        raise ValueError('Expected task-major six-prefix view')
    rng = np.random.default_rng(seed + int(view['prefix_k']) * 1009)
    if len(tasks) < 2:
        raise ValueError('Cross-task shuffle requires at least two heldout tasks')
    order = rng.permutation(len(tasks))
    permutation = np.empty(len(tasks), dtype=int)
    # One random cycle is a derangement: every task receives another task's
    # complete evidence state while the task-text prefix stays unchanged.
    for index, target in enumerate(order):
        permutation[target] = order[(index + 1) % len(order)]
    mapping = []
    source = x.copy()
    for target_index, source_index in enumerate(permutation):
        target_rows = np.arange(target_index * 6, target_index * 6 + 6)
        source_rows = np.arange(source_index * 6, source_index * 6 + 6)
        x[target_rows, 69:] = source[source_rows, 69:]
        mapping.append(dict(target_task=tasks[target_index], source_task=tasks[source_index]))
    return x, mapping


def _evidence_specs(bundle, train, val, settings):
    train_views, val_views = prefix_views(train), prefix_views(val)
    specs, shuffle = [], {}
    for k in range(4):
        for policy, learner in (('evidence_shared', 'shared'),
                                ('evidence_separate', 'per_k')):
            choices = select_scaling_actions(bundle['scaling'], val_views[k]['features'],
                                             val_views[k]['k'], learner)
            train_choices = select_scaling_actions(bundle['scaling'], train_views[k]['features'],
                                                   train_views[k]['k'], learner)
            specs.append(dict(policy=policy, model='', k=k, status='available', reason='',
                choices=choices.tolist(), train_choices=train_choices.tolist(), weights=None,
                kind='evidence', uses_evidence=k > 0, cost_mode='probe_then_restart'))
        shuffled, mapping = shuffled_prefix_features(val_views[k], settings['seed'])
        shuffle[str(k)] = mapping
        choices = select_scaling_actions(bundle['scaling'], shuffled, val_views[k]['k'], 'shared')
        specs.append(dict(policy='evidence_shuffled', model='', k=k, status='available',
            reason='Outcome-blind same-k evidence permutation; diagnostic only',
            choices=choices.tolist(), train_choices=None, weights=None, kind='evidence',
            uses_evidence=k > 0, cost_mode='probe_then_restart', diagnostic_only=True))
    return specs, train_views, val_views, shuffle


def _task_vectors(spec, state, views, train=False):
    """Return task-level quality/resources/actions for one frozen spec."""
    if spec['kind'] == 'direct':
        base = state['base']
        local = dict(spec, choices=spec.get('train_choices') if train else spec.get('choices'))
        q = _selected(base['quality'], local)
        tokens = _selected(base['tokens'], local)
        calls = _selected(base['calls'], local)
        choices = None if local.get('choices') is None else np.asarray(local['choices'])
        return dict(quality=q, restart_tokens=tokens, restart_calls=calls,
                    probe_tokens=np.zeros(len(q)), probe_calls=np.zeros(len(q)),
                    total_tokens=tokens, total_calls=calls, choices=choices)
    k = int(spec['k']); view = views[k]
    if train and spec.get('train_choices') is None:
        return None
    local = dict(spec, choices=spec.get('train_choices') if train else spec.get('choices'))
    q = _task_average(_selected(view['quality'], local), view)
    rt = _task_average(_selected(view['tokens'], local), view)
    rc = _task_average(_selected(view['calls'], local), view)
    pt = _task_average(view['probe_tokens'], view)
    pc = _task_average(view['probe_calls'], view)
    choices = np.asarray(local['choices']).reshape(len(view['unique_tasks']), 6)
    return dict(quality=q, restart_tokens=rt, restart_calls=rc,
                probe_tokens=pt, probe_calls=pc, total_tokens=rt + pt,
                total_calls=rc + pc, choices=choices)


def _subgroups(portfolio, state, strata):
    result = [('all', np.arange(len(state['unique_tasks']), dtype=int))]
    if portfolio['manifest']['benchmark'] == 'LiveMath':
        for name in ('meta', 'non_meta'):
            result.append((name, np.asarray([i for i, task in enumerate(state['unique_tasks'])
                                             if strata[task] == name], dtype=int)))
    return [(name, indices) for name, indices in result if len(indices)]


def summarize_specs(portfolio, train, val, specs, train_views, val_views, strata, settings):
    """Aggregate quality and observed resource proxies after selection freeze."""
    base_meta = dict(portfolio=portfolio['name'], scope=portfolio['scope'],
                     benchmark=portfolio['manifest']['benchmark'])
    rows, paired, vectors = [], {}, {}
    oracle = val['base']['quality'].max(axis=1)
    for spec in specs:
        available = spec['status'] in ('available', 'degenerate')
        k = spec.get('k', '')
        train_vector = (_task_vectors(spec, train, train_views, True) if available else None)
        val_vector = (_task_vectors(spec, val, val_views, False) if available else None)
        for subgroup, indices in _subgroups(portfolio, val, strata):
            groups = [val['base']['groups'][i] for i in indices]
            row = dict(base_meta, subgroup=subgroup, policy=spec['policy'],
                model=spec.get('model', ''), k=k, status=spec['status'], reason=spec.get('reason', ''),
                train_tasks=len(train['unique_tasks']), validation_tasks=len(indices),
                validation_groups=len(set(groups)), actions=len(val['actions']),
                uses_evidence=spec.get('uses_evidence', False), diagnostic_only=spec.get('diagnostic_only', False),
                cost_mode=spec.get('cost_mode', 'direct_execution'), quality=None,
                quality_ci_low=None, quality_ci_high=None, train_quality=None,
                quality_regret=None, quality_regret_ci_low=None, quality_regret_ci_high=None,
                unique_validation_actions=None, constant_action='', probe_tokens=None,
                restart_tokens=None, actual_total_tokens=None, forced_k_protocol_tokens=None,
                observed_tokens_missing_tasks=None, probe_calls=None, restart_calls=None,
                actual_total_calls=None, observed_calls_missing_tasks=None,
                resource_frontier_eligible=False)
            if available:
                q = val_vector['quality'][indices]
                mean, low, high = _mean_ci(q, groups, settings)
                regret = oracle[indices] - q
                rmean, rlow, rhigh = _mean_ci(regret, groups, settings)
                row.update(quality=mean, quality_ci_low=low, quality_ci_high=high,
                           quality_regret=rmean, quality_regret_ci_low=rlow,
                           quality_regret_ci_high=rhigh)
                if train_vector is not None:
                    row['train_quality'] = float(np.mean(train_vector['quality']))
                choice = val_vector['choices']
                if choice is None:
                    row['unique_validation_actions'] = int(sum(weight > 0 for weight in spec['weights']))
                else:
                    selected = choice[indices].reshape(-1)
                    names = [val['actions'][int(index)] for index in selected]
                    row['unique_validation_actions'] = len(set(names))
                    if len(set(names)) == 1:
                        row['constant_action'] = names[0]
                for field, output_names in (
                    ('tokens', ('probe_tokens', 'restart_tokens', 'actual_total_tokens',
                                'observed_tokens_missing_tasks')),
                    ('calls', ('probe_calls', 'restart_calls', 'actual_total_calls',
                               'observed_calls_missing_tasks'))):
                    probe = val_vector['probe_' + field][indices]
                    restart = val_vector['restart_' + field][indices]
                    total = val_vector['total_' + field][indices]
                    missing = int((~np.isfinite(total)).sum())
                    row[output_names[0]] = float(probe.mean()) if np.isfinite(probe).all() else None
                    row[output_names[1]] = float(restart.mean()) if np.isfinite(restart).all() else None
                    row[output_names[2]] = float(total.mean()) if not missing else None
                    row[output_names[3]] = missing
                if spec['kind'] == 'direct':
                    # k=0 is the actual direct policy. Matched forced-k costs live in cost_controls.csv.
                    row['forced_k_protocol_tokens'] = row['actual_total_tokens']
                row['resource_frontier_eligible'] = bool(
                    np.isfinite(train['base']['tokens']).all()
                    and np.isfinite(val['base']['tokens']).all()
                    and np.isfinite(train['probe_tokens']).all()
                    and np.isfinite(val['probe_tokens']).all())
                if subgroup == 'all':
                    label = spec['policy'] + '|' + str(spec.get('model', '')) + '|' + str(k)
                    vectors[label] = dict(quality=val_vector['quality'].tolist(),
                        restart_tokens=val_vector['restart_tokens'].tolist(),
                        probe_tokens=val_vector['probe_tokens'].tolist(),
                        total_tokens=val_vector['total_tokens'].tolist(),
                        restart_calls=val_vector['restart_calls'].tolist(),
                        probe_calls=val_vector['probe_calls'].tolist(),
                        total_calls=val_vector['total_calls'].tolist(),
                        choices=None if val_vector['choices'] is None else val_vector['choices'].tolist())
            rows.append(row)
    paired = dict(portfolio=portfolio['name'], tasks=val['unique_tasks'],
                  groups=val['base']['groups'], oracle_quality=oracle.tolist(), vectors=vectors)
    return rows, paired


def _vector_map(specs, state, views, train=False):
    return {(spec['policy'], spec.get('model', ''), spec.get('k', '')):
            (_task_vectors(spec, state, views, train)
             if spec['status'] in ('available', 'degenerate') else None)
            for spec in specs}


def paired_comparisons(portfolio, val, specs, views, strata, settings):
    vectors = _vector_map(specs, val, views)
    result = []
    best_key = ('best_fixed', '', '')
    if vectors.get(best_key) is None:
        raise ValueError('Every portfolio requires an available TRAIN-best fixed baseline')
    comparisons = []
    for spec in specs:
        key_value = (spec['policy'], spec.get('model', ''), spec.get('k', ''))
        if vectors[key_value] is not None and key_value != best_key:
            comparisons.append((key_value, best_key, 'required_strong_fixed'))
    for k in range(4):
        shared = ('evidence_shared', '', k)
        for target, label in ((('evidence_separate', '', k), 'shared_same_k'),
                              (('evidence_shuffled', '', k), 'shared_same_k')):
            comparisons.append((target, shared, label))
        comparisons.append((shared, ('generic_task_only', '', ''), 'direct_task_only'))
        if k:
            comparisons.append((shared, ('evidence_shared', '', 0), 'shared_k0'))
    seen = set()
    for target, baseline, comparison_role in comparisons:
        if (target, baseline, comparison_role) in seen:
            continue
        seen.add((target, baseline, comparison_role))
        left, right = vectors.get(target), vectors.get(baseline)
        if left is None or right is None:
            continue
        for subgroup, indices in _subgroups(portfolio, val, strata):
            groups = [val['base']['groups'][i] for i in indices]
            delta = left['quality'][indices] - right['quality'][indices]
            mean, low, high = _mean_ci(delta, groups, settings)
            result.append(dict(portfolio=portfolio['name'], scope=portfolio['scope'],
                benchmark=portfolio['manifest']['benchmark'], subgroup=subgroup,
                policy=target[0], model=target[1], k=target[2], baseline=baseline[0],
                baseline_model=baseline[1], baseline_k=baseline[2], comparison_role=comparison_role,
                quality_delta_pp=100 * mean, quality_ci_low_pp=100 * low,
                quality_ci_high_pp=100 * high, validation_tasks=len(indices),
                validation_groups=len(set(groups))))
    return result


def evidence_diagnostics(portfolio, val, specs, views, strata, settings):
    vectors = _vector_map(specs, val, views)
    marginals, stability, distributions = [], [], []
    meta = dict(portfolio=portfolio['name'], scope=portfolio['scope'],
                benchmark=portfolio['manifest']['benchmark'])
    for spec in specs:
        current = vectors.get((spec['policy'], spec.get('model', ''), spec.get('k', '')))
        if current is None or current['choices'] is None:
            continue
        selected = np.asarray(current['choices']).reshape(-1)
        counts = Counter(val['actions'][int(choice)] for choice in selected)
        for action, count in sorted(counts.items()):
            distributions.append(dict(meta, policy=spec['policy'], model=spec.get('model', ''),
                k=spec.get('k', ''), action=action, selected_prefixes=count,
                fraction=count / len(selected), analytic_mixture=False))
    # Analytic mixtures have no frozen sampled choices; retain their expected action weights.
    for spec in specs:
        if spec['status'] in ('available', 'degenerate') and spec.get('weights') is not None:
            for action, weight in zip(val['actions'], spec['weights']):
                if weight > 0:
                    distributions.append(dict(meta, policy=spec['policy'], model=spec.get('model', ''),
                        k=spec.get('k', ''), action=action,
                        selected_prefixes=weight * len(val['unique_tasks']), fraction=weight,
                        analytic_mixture=True))
    for policy in ('evidence_shared', 'evidence_separate'):
        for k in range(3):
            before = vectors[policy, '', k]; after = vectors[policy, '', k + 1]
            if before is None or after is None:
                continue
            equal = (np.asarray(before['choices']) == np.asarray(after['choices'])).astype(float)
            task_stability = equal.mean(axis=1)
            before_prefix = np.asarray(before['choices'])
            after_prefix = np.asarray(after['choices'])
            qmatrix = val['base']['quality']
            row_index = np.arange(len(val['unique_tasks']))[:, None]
            q_before = qmatrix[row_index, before_prefix]
            q_after = qmatrix[row_index, after_prefix]
            changed = before_prefix != after_prefix
            for subgroup, indices in _subgroups(portfolio, val, strata):
                groups = [val['base']['groups'][i] for i in indices]
                sm, sl, sh = _mean_ci(task_stability[indices], groups, settings)
                gain = after['quality'][indices] - before['quality'][indices]
                gm, gl, gh = _mean_ci(gain, groups, settings)
                changed_local = changed[indices]
                conditional = (float((q_after[indices] - q_before[indices])[changed_local].mean())
                               if changed_local.any() else None)
                stability.append(dict(meta, subgroup=subgroup, policy=policy, k_from=k, k_to=k + 1,
                    stability=sm, stability_ci_low=sl, stability_ci_high=sh,
                    changed_prefix_fraction=1 - sm, changed_prefixes=int(changed_local.sum()),
                    quality_delta_pp=100 * gm, quality_ci_low_pp=100 * gl,
                    quality_ci_high_pp=100 * gh,
                    quality_delta_on_changed_prefixes_pp=None if conditional is None else 100 * conditional,
                    validation_tasks=len(indices), validation_groups=len(set(groups))))
                marginal = dict(meta, subgroup=subgroup, policy=policy, k_from=k, k_to=k + 1,
                    quality_delta_pp=100 * gm, quality_ci_low_pp=100 * gl,
                    quality_ci_high_pp=100 * gh, regret_reduction_pp=100 * gm,
                    regret_reduction_ci_low_pp=100 * gl, regret_reduction_ci_high_pp=100 * gh,
                    token_delta=None, token_delta_ci_low=None, token_delta_ci_high=None,
                    token_missing_tasks=0, call_delta=None, call_delta_ci_low=None,
                    call_delta_ci_high=None, call_missing_tasks=0,
                    validation_tasks=len(indices), validation_groups=len(set(groups)))
                for field, stem in (('total_tokens', 'token'), ('total_calls', 'call')):
                    delta = after[field][indices] - before[field][indices]
                    missing = int((~np.isfinite(delta)).sum())
                    marginal[stem + '_missing_tasks'] = missing
                    if not missing:
                        dm, dl, dh = _mean_ci(delta, groups, settings)
                        marginal[stem + '_delta'] = dm
                        marginal[stem + '_delta_ci_low'] = dl
                        marginal[stem + '_delta_ci_high'] = dh
                marginals.append(marginal)
    return marginals, stability, distributions


def cost_controls(portfolio, val, specs, views):
    vectors = _vector_map(specs, val, views)
    rows = []
    meta = dict(portfolio=portfolio['name'], scope=portfolio['scope'],
                benchmark=portfolio['manifest']['benchmark'])
    probe = {k: _task_average(views[k]['probe_tokens'], views[k]) for k in range(4)}
    for spec in specs:
        if spec['kind'] != 'direct':
            continue
        vector = vectors[spec['policy'], spec.get('model', ''), '']
        for k in range(4):
            row = dict(meta, policy=spec['policy'], model=spec.get('model', ''), k=k,
                status=spec['status'], reason=spec.get('reason', ''),
                control='direct_and_forced_discarded_probe', quality=None,
                actual_direct_tokens=None, forced_k_protocol_tokens=None,
                added_probe_tokens=None, token_missing_tasks=None)
            if vector is not None:
                direct = vector['restart_tokens']; total = direct + probe[k]
                row.update(quality=float(vector['quality'].mean()),
                    actual_direct_tokens=float(direct.mean()) if np.isfinite(direct).all() else None,
                    forced_k_protocol_tokens=float(total.mean()) if np.isfinite(total).all() else None,
                    added_probe_tokens=float(probe[k].mean()) if np.isfinite(probe[k]).all() else None,
                    token_missing_tasks=int((~np.isfinite(total)).sum()))
            rows.append(row)
    reason = ('Unavailable in frozen logs: no common benchmark-valid label-free answer selector '
              'or predeclared equal-total-budget fresh execution; hidden best-of-k is forbidden')
    for control in ('label_free_vote_or_answer_selector', 'equal_budget_final_retry'):
        rows.append(dict(meta, policy='', model='', k='', status='unavailable', reason=reason,
            control=control, quality=None, actual_direct_tokens=None,
            forced_k_protocol_tokens=None, added_probe_tokens=None, token_missing_tasks=None))
    return rows


def utility_analysis(portfolio, train, val, specs, train_views, val_views, strata, settings):
    """Post-hoc token-proxy utility of quality-trained policies, never a tuned router."""
    train_complete = bool(np.isfinite(train['base']['tokens']).all()
                          and np.isfinite(train['probe_tokens']).all())
    val_complete = bool(np.isfinite(val['base']['tokens']).all()
                        and np.isfinite(val['probe_tokens']).all())
    complete = train_complete and val_complete
    scale = float(train['base']['tokens'].mean()) if train_complete else None
    if scale is not None and scale <= 0:
        scale = 1.0
    vectors = _vector_map(specs, val, val_views)
    rows, marginal_rows = [], []
    meta = dict(portfolio=portfolio['name'], scope=portfolio['scope'],
                benchmark=portfolio['manifest']['benchmark'])
    selected_specs = [spec for spec in specs if not spec.get('diagnostic_only')]
    for spec in selected_specs:
        vector = vectors.get((spec['policy'], spec.get('model', ''), spec.get('k', '')))
        for penalty in settings['utility_lambdas']:
            for subgroup, indices in _subgroups(portfolio, val, strata):
                groups = [val['base']['groups'][i] for i in indices]
                row = dict(meta, subgroup=subgroup, policy=spec['policy'], model=spec.get('model', ''),
                    k=spec.get('k', ''), utility_lambda=penalty, token_scale=scale,
                    status='available' if vector is not None and complete else 'unavailable',
                    reason='' if vector is not None and complete else
                        ('policy unavailable' if vector is None else 'incomplete candidate/probe token matrix; no filtering'),
                    utility=None, utility_ci_low=None, utility_ci_high=None,
                    postprobe_selection_regret=None, postprobe_regret_ci_low=None,
                    postprobe_regret_ci_high=None, total_direct_oracle_regret=None,
                    total_regret_ci_low=None, total_regret_ci_high=None,
                    observed_total_tokens=None, validation_tasks=len(indices),
                    validation_groups=len(set(groups)))
                if vector is not None and complete:
                    action_utility = (val['base']['quality']
                                      - penalty * val['base']['tokens'] / scale)
                    direct_oracle = action_utility.max(axis=1)
                    postprobe = vector['quality'] - penalty * vector['restart_tokens'] / scale
                    total = vector['quality'] - penalty * vector['total_tokens'] / scale
                    u, ul, uh = _mean_ci(total[indices], groups, settings)
                    pr, prl, prh = _mean_ci((direct_oracle - postprobe)[indices], groups, settings)
                    tr, trl, trh = _mean_ci((direct_oracle - total)[indices], groups, settings)
                    row.update(utility=u, utility_ci_low=ul, utility_ci_high=uh,
                        postprobe_selection_regret=pr, postprobe_regret_ci_low=prl,
                        postprobe_regret_ci_high=prh, total_direct_oracle_regret=tr,
                        total_regret_ci_low=trl, total_regret_ci_high=trh,
                        observed_total_tokens=float(vector['total_tokens'][indices].mean()))
                rows.append(row)
    for policy in ('evidence_shared', 'evidence_separate'):
        for k in range(3):
            before = vectors[policy, '', k]; after = vectors[policy, '', k + 1]
            for penalty in settings['utility_lambdas']:
                for subgroup, indices in _subgroups(portfolio, val, strata):
                    groups = [val['base']['groups'][i] for i in indices]
                    row = dict(meta, subgroup=subgroup, policy=policy, k_from=k, k_to=k + 1,
                        utility_lambda=penalty, token_scale=scale, status='available' if complete else 'unavailable',
                        reason='' if complete else 'incomplete candidate/probe token matrix; no filtering',
                        utility_delta=None, utility_ci_low=None, utility_ci_high=None,
                        validation_tasks=len(indices), validation_groups=len(set(groups)))
                    if complete:
                        left = before['quality'] - penalty * before['total_tokens'] / scale
                        right = after['quality'] - penalty * after['total_tokens'] / scale
                        mean, low, high = _mean_ci((right-left)[indices], groups, settings)
                        row.update(utility_delta=mean, utility_ci_low=low, utility_ci_high=high)
                    marginal_rows.append(row)
    return rows, marginal_rows, complete, scale


def availability_rows(portfolio, specs, roster):
    rows = []
    for definition in roster['strategies']:
        instances = [spec for spec in specs if spec['policy'] == definition['id']]
        if not instances:
            raise ValueError('Required strategy omitted: ' + definition['id'])
        available = sum(spec['status'] in ('available', 'degenerate') for spec in instances)
        rows.append(dict(portfolio=portfolio['name'], scope=portfolio['scope'],
            benchmark=portfolio['manifest']['benchmark'], policy=definition['id'],
            status='available' if available else 'unavailable', instances=len(instances),
            available_instances=available, unavailable_instances=len(instances) - available,
            reason='; '.join(sorted({spec.get('reason', '') for spec in instances
                                     if spec.get('reason')}))))
    return rows


def macro_rows(summary_rows):
    grouped = defaultdict(list)
    for row in summary_rows:
        if row['subgroup'] == 'all':
            grouped[row['scope'], row['policy'], row['model'], str(row['k'])].append(row)
    result = []
    for (scope, policy, model, k), rows in sorted(grouped.items()):
        valid = [row for row in rows if row['quality'] is not None]
        family = defaultdict(list)
        for row in valid:
            family['Hotpot' if row['benchmark'].startswith('Hotpot') else row['benchmark']].append(row['quality'])
        complete = len(valid) == len(rows)
        result.append(dict(scope=scope, policy=policy, model=model, k=k,
            benchmarks_available=len(valid), benchmarks_total=len(rows), complete_scope=complete,
            macro_quality=float(np.mean([row['quality'] for row in valid])) if complete else None,
            family_macro_quality=float(np.mean([np.mean(values) for values in family.values()]))
            if complete else None))
    return result


def decision_rows(portfolios, comparisons, marginals, stability, utility):
    result = []
    for portfolio in portfolios:
        name = portfolio['name']
        cumulative = next(row for row in comparisons
            if row['portfolio'] == name and row['subgroup'] == 'all'
            and row['policy'] == 'evidence_shared' and row['k'] == 3
            and row['baseline'] == 'evidence_shared' and row['baseline_k'] == 0)
        local_marginals = [row for row in marginals if row['portfolio'] == name
                           and row['subgroup'] == 'all' and row['policy'] == 'evidence_shared']
        local_stability = [row for row in stability if row['portfolio'] == name
                           and row['subgroup'] == 'all' and row['policy'] == 'evidence_shared']
        complete_utilities = [row for row in utility if row['portfolio'] == name
            and row['subgroup'] == 'all' and row['policy'] == 'evidence_shared'
            and row['status'] == 'available' and row['utility_lambda'] > 0]
        positive_steps = sum(row['quality_ci_low_pp'] > 0 for row in local_marginals)
        negative_steps = sum(row['quality_ci_high_pp'] < 0 for row in local_marginals)
        if cumulative['quality_ci_low_pp'] > 0:
            decision = 'positive_cumulative_quality_signal'
        elif cumulative['quality_ci_high_pp'] < 0:
            decision = 'negative_cumulative_quality_signal'
        elif positive_steps:
            decision = 'local_positive_but_cumulative_uncertain'
        elif negative_steps:
            decision = 'local_negative_but_cumulative_uncertain'
        else:
            decision = 'no_stable_evidence_scaling_gain'
        result.append(dict(portfolio=name, scope=portfolio['scope'],
            benchmark=portfolio['manifest']['benchmark'],
            k3_vs_k0_quality_delta_pp=cumulative['quality_delta_pp'],
            k3_vs_k0_ci_low_pp=cumulative['quality_ci_low_pp'],
            k3_vs_k0_ci_high_pp=cumulative['quality_ci_high_pp'],
            positive_marginal_ci_steps=positive_steps, negative_marginal_ci_steps=negative_steps,
            stability_k2_to_k3=next(row['stability'] for row in local_stability if row['k_from'] == 2),
            complete_token_utility=bool(complete_utilities), decision=decision,
            next_step=('E09 adaptive evidence is justified only as a development pilot if gains concentrate by task; '
                       'E07 is required for real execution/cost confirmation.')))
    return result


def run():
    started = time.perf_counter()
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        if os.environ.get(name) != '1':
            raise ValueError('Set ' + name + '=1')
    if (DEST / 'summary.json').exists():
        raise ValueError('Existing E06 cannot be overwritten; declare a new version')
    protocol = read(CODE_DIR / 'e06_protocol.json')
    settings = dict(protocol['settings'], utility_lambdas=protocol['resources']['utility_lambdas'])
    roster = read(CODE_DIR / 'comparison_strategies_v2.json')
    before = historical_snapshot()
    resolved = dict(protocol=protocol,
        protocol_sha256=sha((CODE_DIR / 'e06_protocol.json').read_bytes()),
        roster_sha256=sha((CODE_DIR / 'comparison_strategies_v2.json').read_bytes()),
        command=('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
                 'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache '
                 'uv run --no-sync python -m paper_router.code.e06'),
        effective_runtime={name: os.environ.get(name) for name in
                           ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'UV_CACHE_DIR')},
        target_calls=0, gpu_count=0)
    freeze(DEST / 'resolved_analysis_config.json', resolved)
    freeze(DEST / 'parent_results_freeze.json', before)
    print(json.dumps(resolved, ensure_ascii=False), flush=True)

    raw_portfolios, text_bank, strata, input_audit = load_inputs()
    portfolios = [isolated_portfolio(portfolio) for portfolio in raw_portfolios]
    if len(portfolios) != protocol['expected_portfolios']:
        raise ValueError('Unexpected portfolio count')
    expected = protocol['expected_actions_after_isolation']
    for portfolio in portfolios:
        if len(portfolio['manifest']['actions']) != expected[portfolio['scope']]:
            raise ValueError('Unexpected isolated action count: ' + portfolio['name'])

    core = read_gz(RESULTS_DIR / 'E03/core_records.jsonl.gz')
    probe_rows = {(row['benchmark'], row['task_id'], row['repeat']): row for row in core
                  if row['action'] == PROBE_ACTION and row['regime'] == 'main_Default'}
    if len(probe_rows) != protocol['expected_probe_records']:
        raise ValueError('Unexpected probe record count')
    probe_bank, probe_audit, registry = extract_probes(core)
    if set(probe_bank) != set(probe_rows):
        raise ValueError('Probe feature/result source mismatch')
    sample = next(iter(probe_bank.values()))
    resource_keys = list(sample['resource_features'])
    telemetry_keys = list(sample['telemetry_features'])
    freeze(DEST / 'probe_audit.json', probe_audit)
    freeze(DEST / 'feature_registry.json', registry)
    freeze(DEST / 'input_audit.json', dict(input_audit,
        probe_records=len(probe_bank), probe_config=protocol['probe'],
        exact_probe_action_removed_from_scopes=['qwen_main', 'cross_model_shared_skills'],
        qwen_budget_action_unchanged=True, default_medium_substitution=False,
        restart_target_repeats=[1, 2, 3], protected_test_outcomes_parsed=False,
        live_sweep_records_read=False))
    freeze(DEST / 'action_manifest.json', dict(portfolios=[dict(
        name=portfolio['name'], scope=portfolio['scope'],
        benchmark=portfolio['manifest']['benchmark'],
        actions=portfolio['manifest']['actions'],
        excluded_probe_actions=portfolio['manifest']['excluded_probe_actions'],
        action_factors=portfolio['manifest']['action_factors']) for portfolio in portfolios]))
    implementation = ('e06.py', 'e06_inputs.py', 'e06_learning.py', 'e06_protocol.json',
                      'e05_features.py', 'e05_learning.py', 'e04_inputs.py',
                      'e04_baselines.py', 'e04_learning.py', 'e03_learning.py')
    freeze(DEST / 'implementation_freeze.json', {
        str((CODE_DIR / name).relative_to(ROOT)): sha((CODE_DIR / name).read_bytes())
        for name in implementation})

    fitted, fit_rows, tuning_rows = {}, [], []
    for portfolio in portfolios:
        tick = time.perf_counter()
        train = build_evidence_states(portfolio, text_bank, probe_bank, probe_rows, 'train',
                                      resource_keys, telemetry_keys)
        masks, anchor = restriction_masks(train['actions'], portfolio['manifest']['action_factors'],
                                           portfolio['scope'])
        controls, text_tuning = fit_text(train['base'], settings, masks)
        fixed = plan_fixed(train['base'], portfolio['scope'], roster, settings['tie_atol'])
        scaling, scaling_tuning = fit_scaling_bundle(train, settings)
        bundle = dict(schema_version=1, portfolio=portfolio['name'], scope=portfolio['scope'],
            benchmark=portfolio['manifest']['benchmark'], actions=train['actions'],
            feature_schema=train['feature_schema'], probe_config=protocol['probe'],
            action_catalog=candidate_catalog(portfolio), scaling=scaling,
            controls=controls, fixed=fixed, restriction_anchor=anchor,
            restriction_anchor_action_available=any(all(
                portfolio['manifest']['action_factors'][action][name] == value
                for name, value in anchor.items()) for action in train['actions']),
            protocol_sha256=resolved['protocol_sha256'], external_validation_used=False,
            test_outcomes_read=False)
        model_path = DEST / 'models' / (key(portfolio['name']) + '.json')
        freeze(model_path, bundle)
        fit_rows.append(dict(portfolio=portfolio['name'], model_path=str(model_path.relative_to(ROOT)),
            sha256=sha(model_path.read_bytes()), train_tasks=len(train['unique_tasks']),
            train_groups=len(set(train['groups'])), train_states=len(train['task_ids']),
            feature_dimensions=train['features'].shape[1], actions=len(train['actions']),
            fit_seconds=time.perf_counter() - tick))
        tuning_rows.extend(dict(portfolio=portfolio['name'], fit='text_control', **row)
                           for row in text_tuning)
        tuning_rows.extend(dict(portfolio=portfolio['name'], **row) for row in scaling_tuning)
        fitted[portfolio['name']] = dict(portfolio=portfolio, train=train, model_path=model_path)
        print('Fitted E06 TRAIN: ' + portfolio['name'], flush=True)
    freeze(DEST / 'fit_manifest.json', dict(models=fit_rows,
        all_fits_frozen_before_validation_scoring=True))
    csv_save(DEST / 'training_tuning.csv', tuning_rows)

    pending, selection_rows, runtime_rows = [], [], []
    for portfolio in portfolios:
        tick = time.perf_counter()
        item = fitted[portfolio['name']]
        train, bundle = item['train'], read(item['model_path'])
        val = build_evidence_states(portfolio, text_bank, probe_bank, probe_rows, 'validation',
                                    resource_keys, telemetry_keys)
        if set(train['groups']) & set(val['groups']):
            raise ValueError('TRAIN/validation canonical-group overlap')
        direct = _direct_specs(bundle, train, val)
        evidence, train_views, val_views, shuffle = _evidence_specs(bundle, train, val, settings)
        specs = direct + evidence
        selection = dict(portfolio=portfolio['name'], tasks=val['unique_tasks'],
            groups=val['base']['groups'], actions=val['actions'], policies=specs,
            nested_permutations=val_views[0]['permutations'][:6],
            shuffled_task_mapping=shuffle, model_sha256=sha(item['model_path'].read_bytes()),
            labels_used_for_selection=False, all_fits_frozen_before_selection=True)
        selection_path = DEST / 'selections' / (key(portfolio['name']) + '.json')
        freeze(selection_path, selection)
        selection_rows.append(dict(portfolio=portfolio['name'],
            path=str(selection_path.relative_to(ROOT)), sha256=sha(selection_path.read_bytes())))
        runtime_rows.append(dict(portfolio=portfolio['name'],
            local_all_policy_prediction_seconds=time.perf_counter() - tick,
            target_calls=0, gpu_count=0, online_latency=False))
        pending.append((portfolio, train, val, specs, train_views, val_views))
    freeze(DEST / 'selection_manifest.json', dict(selections=selection_rows,
        frozen_before_validation_scoring=True))

    summaries, comparisons, marginals, stability = [], [], [], []
    distributions, costs, utilities, utility_marginals, availability = [], [], [], [], []
    paired_rows = []
    complete_resource_portfolios = 0
    for portfolio, train, val, specs, train_views, val_views in pending:
        rows, paired = summarize_specs(portfolio, train, val, specs, train_views, val_views,
                                       strata, settings)
        local_comparisons = paired_comparisons(portfolio, val, specs, val_views, strata, settings)
        local_marginals, local_stability, local_distributions = evidence_diagnostics(
            portfolio, val, specs, val_views, strata, settings)
        local_utility, local_utility_marginals, complete, _ = utility_analysis(
            portfolio, train, val, specs, train_views, val_views, strata, settings)
        complete_resource_portfolios += int(complete)
        summaries += rows; comparisons += local_comparisons; marginals += local_marginals
        stability += local_stability; distributions += local_distributions
        costs += cost_controls(portfolio, val, specs, val_views)
        utilities += local_utility; utility_marginals += local_utility_marginals
        availability += availability_rows(portfolio, specs, roster)
        paired_path = DEST / 'paired' / (key(portfolio['name']) + '.json')
        write(paired_path, json_finite(paired))
        paired_rows.append(dict(portfolio=portfolio['name'], path=str(paired_path.relative_to(ROOT)),
                                sha256=sha(paired_path.read_bytes())))
    if len(availability) != len(portfolios) * roster['required_strategy_count']:
        raise ValueError('Incomplete required strategy availability table')
    freeze(DEST / 'paired_manifest.json', dict(paired=paired_rows))
    csv_save(DEST / 'evidence_scaling.csv', summaries)
    csv_save(DEST / 'comparisons.csv', comparisons)
    csv_save(DEST / 'evidence_marginals.csv', marginals)
    csv_save(DEST / 'stability.csv', stability)
    csv_save(DEST / 'action_distribution.csv', distributions)
    csv_save(DEST / 'cost_controls.csv', costs)
    csv_save(DEST / 'utility_scaling.csv', utilities)
    csv_save(DEST / 'utility_marginals.csv', utility_marginals)
    csv_save(DEST / 'availability.csv', availability)
    csv_save(DEST / 'macro_summary.csv', macro_rows(summaries))
    csv_save(DEST / 'local_runtime.csv', runtime_rows)
    decisions = decision_rows(portfolios, comparisons, marginals, stability, utilities)
    csv_save(DEST / 'decisions.csv', decisions)
    after = historical_snapshot()
    if before != after:
        raise ValueError('A completed E00-E05 parent artifact changed during E06')
    freeze(DEST / 'parent_unchanged.json', dict(parent_files=len(before), unchanged=True,
        before_manifest_sha256=sha(json.dumps(before, sort_keys=True).encode()),
        after_manifest_sha256=sha(json.dumps(after, sort_keys=True).encode())))
    shared_cumulative = [row for row in comparisons if row['subgroup'] == 'all'
        and row['policy'] == 'evidence_shared' and row['k'] == 3
        and row['baseline'] == 'evidence_shared' and row['baseline_k'] == 0]
    summary = dict(status='completed_E06_historical_evidence_scaling_development',
        date=protocol['date'], portfolios=len(portfolios), probe_records=len(probe_rows),
        evidence_k_values=settings['k_values'], feature_dimensions=protocol['features']['dimensions'],
        required_strategy_families=roster['required_strategy_count'],
        required_availability_rows=len(availability), policy_rows=len(summaries),
        paired_comparisons=len(comparisons), marginal_rows=len(marginals),
        stability_rows=len(stability), complete_token_portfolios=complete_resource_portfolios,
        k3_vs_k0_positive_ci=sum(row['quality_ci_low_pp'] > 0 for row in shared_cumulative),
        k3_vs_k0_negative_ci=sum(row['quality_ci_high_pp'] < 0 for row in shared_cumulative),
        k3_vs_k0_inconclusive=sum(row['quality_ci_low_pp'] <= 0 <= row['quality_ci_high_pp']
                                  for row in shared_cumulative),
        decisions=dict(Counter(row['decision'] for row in decisions)),
        elapsed_seconds=time.perf_counter() - started, target_calls=0, gpu_count=0,
        protected_test_outcomes_parsed=False, live_sweep_records_read=False,
        parent_results_unchanged=True,
        remaining=['Real online probe/restart execution and complete monetary cost require E07',
                   'Valid same-budget answer voting/retry was unavailable in frozen logs',
                   'Adaptive stopping is untested and belongs to E09',
                   'Locked router-test confirmation remains E13'])
    freeze(DEST / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == '__main__':
    run()
