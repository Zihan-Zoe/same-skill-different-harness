"""E05 single-probe predictors fitted solely on grouped TRAIN observations.

The caller supplies legal, decision-time numerical features and independently
executed restart labels. This module never reads trajectories or evaluates an
answer. Each original task has weight one, split equally over its probe rows.
Kernel regression scores are not calibrated correctness probabilities.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from paper_router.code.e03_learning import choose_predictions, training_quality_preference
from paper_router.code.e04_learning import group_folds


DEFAULTS = dict(seed=42, cv_folds=5, kernel_lambdas=[0.1, 1.0, 10.0, 100.0],
    tie_atol=1e-12, rule_min_leaf_tasks=5)


def task_weights(task_ids):
    """Return 1 / number of this task's probe rows, without renormalizing."""
    task_ids = [str(task) for task in task_ids]
    counts = Counter(task_ids)
    return np.asarray([1.0 / counts[task] for task in task_ids], dtype=float)


def _weighted_mean(values, weights):
    return np.average(np.asarray(values, dtype=float), weights=weights, axis=0)


def task_mean(values, task_ids):
    """Average probes within task, then tasks equally (also accepts matrices)."""
    return _weighted_mean(values, task_weights(task_ids))


def _weighted_median(values, weights):
    order = np.argsort(values, kind='stable')
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    cumulative = np.cumsum(weights)
    halfway = cumulative[-1] / 2.0
    index = int(np.searchsorted(cumulative, halfway, side='left'))
    if index + 1 < len(values) and np.isclose(cumulative[index], halfway, rtol=1e-12, atol=1e-14):
        return float((values[index] + values[index + 1]) / 2.0)
    # Repeated fractional weights can put a mathematically exact midpoint a
    # little above the preceding cumulative value.
    if index > 0 and np.isclose(cumulative[index - 1], halfway, rtol=1e-12, atol=1e-14):
        return float((values[index - 1] + values[index]) / 2.0)
    return float(values[index])


def _feature_matrix(features, dimensions=None, allow_empty=False):
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or not x.shape[1] or (not len(x) and not allow_empty):
        raise ValueError('Expected a nonempty N by D feature matrix')
    if dimensions is not None and x.shape[1] != dimensions:
        raise ValueError('Feature dimension differs from the frozen schema')
    if np.isinf(x).any():
        raise ValueError('Infinite features are not allowed; unavailable values must be NaN')
    return x


def fit_preprocessor(features, columns, weights):
    """TRAIN-only weighted medians and explicit availability masks."""
    x = _feature_matrix(features)
    columns = list(columns)
    if (not columns or len(set(columns)) != len(columns)
            or any(not isinstance(c, (int, np.integer)) or c < 0 or c >= x.shape[1] for c in columns)):
        raise ValueError('Feature columns must be nonempty unique valid indices')
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(x),) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('Feature fitting requires positive finite row weights')
    medians, entirely_missing = [], []
    for column in columns:
        observed = ~np.isnan(x[:, column])
        medians.append(_weighted_median(x[observed, column], weights[observed]) if observed.any() else 0.0)
        entirely_missing.append(bool(not observed.any()))
    return dict(input_dimensions=int(x.shape[1]), columns=[int(c) for c in columns],
        fill_values=medians, entirely_missing=entirely_missing,
        append_missing_mask=True, fit_scope='inner TRAIN for CV, full TRAIN for final model')


def transform_features(preprocessor, features):
    x = _feature_matrix(features, preprocessor['input_dimensions'], allow_empty=True)
    x = x[:, preprocessor['columns']]
    missing = np.isnan(x)
    return np.column_stack([np.where(missing, np.asarray(preprocessor['fill_values']), x),
        missing.astype(float)])


def _distances(left, right):
    return np.maximum(np.sum(left * left, axis=1)[:, None]
        + np.sum(right * right, axis=1)[None, :] - 2 * left @ right.T, 0.0)


def _kernel_design(features, weights):
    x = _feature_matrix(features)
    if not np.isfinite(x).all():
        raise ValueError('Kernel features must already be imputed')
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(x),) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('Kernel row weights must be positive and finite')
    center = _weighted_mean(x, weights)
    scale = np.sqrt(_weighted_mean((x - center) ** 2, weights))
    scale[scale <= 1e-12] = 1.0
    z = (x - center) / scale
    distances = _distances(z, z)
    left, right = np.triu_indices(len(z), k=1)
    positive = distances[left, right] > 1e-12
    bandwidth_squared = (_weighted_median(distances[left[positive], right[positive]],
        weights[left[positive]] * weights[right[positive]]) if positive.any() else 1.0)
    kernel = np.exp(-distances / (2.0 * bandwidth_squared))
    root_weight = np.sqrt(weights)
    eigenvalues, eigenvectors = np.linalg.eigh(root_weight[:, None] * kernel * root_weight[None, :])
    design = dict(center=center.tolist(), scale=scale.tolist(), train_features=z.tolist(),
        bandwidth_squared=float(bandwidth_squared), feature_dimensions=int(x.shape[1]),
        training_rows=len(x), effective_training_tasks=float(weights.sum()),
        sample_weights=weights.tolist())
    return design, np.maximum(eigenvalues, 0.0), eigenvectors


def _kernel_from_design(design, eigenvalues, eigenvectors, quality, regularization):
    y = np.asarray(quality, dtype=float)
    if y.ndim != 2 or y.shape[0] != design['training_rows'] or not y.shape[1] or not np.isfinite(y).all():
        raise ValueError('Kernel targets must be a complete finite N by A matrix')
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError('Kernel regularization must be positive and finite')
    weights = np.asarray(design['sample_weights'])
    root_weight = np.sqrt(weights)
    offset = _weighted_mean(y, weights)
    alpha = root_weight[:, None] * (eigenvectors @ ((eigenvectors.T
        @ (root_weight[:, None] * (y - offset))) / (eigenvalues[:, None] + regularization)))
    return dict(design, alpha=alpha.tolist(), offset=offset.tolist(),
        regularization=float(regularization),
        loss='sum_task mean_probe ||Y - f(X)||^2 + lambda * ||f||_RKHS^2; offset fixed to TRAIN task mean')


def fit_kernel(features, quality, regularization, weights):
    """Task-weighted kernel ridge; one probe/task equals E04's kernel ridge."""
    return _kernel_from_design(*_kernel_design(features, weights), quality, regularization)


def predict_kernel(model, features):
    x = _feature_matrix(features, model['feature_dimensions'], allow_empty=True)
    if not np.isfinite(x).all():
        raise ValueError('Kernel features must already be imputed')
    z = (x - np.asarray(model['center'])) / np.asarray(model['scale'])
    kernel = np.exp(-_distances(z, np.asarray(model['train_features']))
        / (2.0 * model['bandwidth_squared']))
    return np.asarray(model['offset']) + kernel @ np.asarray(model['alpha'])


def _preference(quality, actions, task_ids, tolerance):
    return training_quality_preference(task_mean(quality, task_ids), actions, tolerance)


def _rule_flags(flags, n):
    if flags is None:
        raise ValueError('simple_error_rule needs explicit legal error/format flags')
    flags = np.asarray(flags)
    if flags.shape != (n,) or not np.isin(flags, [False, True]).all():
        raise ValueError('Rule flags must be one finite boolean per observation')
    return flags.astype(bool)


def _fit_rule(flags, quality, tasks, actions, use_branch, min_leaf_tasks, tolerance):
    mean = task_mean(quality, tasks)
    preference = _preference(quality, actions, tasks, tolerance)
    constant = dict(use_branch=False, clear_mean=mean.tolist(), flagged_mean=mean.tolist(),
        clear_action=int(preference[0]), flagged_action=int(preference[0]),
        requested_branch=bool(use_branch), degenerate=True)
    if not use_branch:
        return constant
    if min(len(set(np.asarray(tasks)[flags])), len(set(np.asarray(tasks)[~flags]))) < min_leaf_tasks:
        return constant
    weights = task_weights(tasks)
    clear_mean = _weighted_mean(quality[~flags], weights[~flags])
    flagged_mean = _weighted_mean(quality[flags], weights[flags])
    return dict(use_branch=True, requested_branch=True, clear_mean=clear_mean.tolist(),
        flagged_mean=flagged_mean.tolist(),
        clear_action=int(training_quality_preference(clear_mean, actions, tolerance)[0]),
        flagged_action=int(training_quality_preference(flagged_mean, actions, tolerance)[0]),
        degenerate=False)


def _rule_predictions(model, flags):
    return np.where(flags[:, None], np.asarray(model['flagged_mean']), np.asarray(model['clear_mean']))


def _validate_train(train):
    x = _feature_matrix(train['features'])
    actions = list(train['actions'])
    if not actions or actions != sorted(set(actions)):
        raise ValueError('Actions must be nonempty sorted unique identifiers')
    quality = np.asarray(train['quality'], dtype=float)
    if quality.shape != (len(x), len(actions)) or not np.isfinite(quality).all() or np.any((quality < 0) | (quality > 1)):
        raise ValueError('Complete native [0,1] quality matrix required')
    tasks, groups = [str(t) for t in train['task_ids']], [str(g) for g in train['groups']]
    if len(tasks) != len(x) or len(groups) != len(x):
        raise ValueError('Each row requires its task ID and canonical group')
    task_groups = {}
    for task, group in zip(tasks, groups):
        if task in task_groups and task_groups[task] != group:
            raise ValueError('Probe siblings of one task must share a canonical group')
        task_groups[task] = group
    names = list(train['feature_names'])
    if len(names) != x.shape[1] or len(set(names)) != len(names):
        raise ValueError('Feature names must exactly and uniquely describe matrix columns')
    return x, quality, actions, tasks, groups, names


def fit_bundle(train, settings=None, feature_sets=None):
    """Fit matched feature ablations and a TRAIN-chosen visible-error rule.

    No held-out labels are an input. Hyperparameters use grouped inner TRAIN
    CV and are frozen before external evaluation. Returned OOF predictions are
    development diagnostics selected by the same CV, not unbiased estimates.
    NaN means a legal unavailable observation; its mask is a feature and is
    never constructed from whether the target answer is correct.
    """
    settings = dict(DEFAULTS, **{k: v for k, v in (settings or {}).items() if k in DEFAULTS})
    tolerance = float(settings['tie_atol'])
    lambdas = sorted(set(float(value) for value in settings['kernel_lambdas']))
    if tolerance < 0 or not lambdas or any(not np.isfinite(v) or v <= 0 for v in lambdas):
        raise ValueError('Invalid tie tolerance or positive lambda grid')
    if settings['rule_min_leaf_tasks'] < 1:
        raise ValueError('Rule leaf task count must be positive')
    x, y, actions, tasks, groups, names = _validate_train(train)
    feature_sets = feature_sets or {'task_only': list(range(x.shape[1]))}
    if 'simple_error_rule' in feature_sets:
        raise ValueError('simple_error_rule is a reserved policy ID')
    weights = task_weights(tasks)
    folds = group_folds(groups, settings['cv_folds'], settings['seed'])
    preference = _preference(y, actions, tasks, tolerance)
    assignment = np.full(len(x), -1, dtype=int)
    audits = []
    for fold, (inner, held) in enumerate(folds):
        assignment[held] = fold
        audits.append(dict(fold=fold, training_rows=len(inner), heldout_rows=len(held),
            training_tasks=len({tasks[i] for i in inner}), heldout_tasks=len({tasks[i] for i in held}),
            training_groups=len({groups[i] for i in inner}), heldout_groups=len({groups[i] for i in held})))
    bundle = dict(schema_version=1, settings=settings, actions=actions,
        feature_names=names, input_dimensions=x.shape[1], feature_sets=feature_sets,
        training_rows=len(x), training_tasks=len(set(tasks)), training_groups=len(set(groups)),
        sample_weights=weights.tolist(), train_mean_quality=task_mean(y, tasks).tolist(),
        training_preference=preference.tolist(), folds=audits, fold_assignment=assignment.tolist(),
        external_validation_used=False, test_outcomes_read=False, policies={},
        cv_interpretation='Grouped TRAIN development CV for selection, not unbiased nested evaluation',
        feature_missingness='Only decision-time unavailability; TRAIN-only weighted median plus mask',
        label_independence_contract='Caller must exclude the observed probe repeat from restart outcome labels')
    rows = []
    for policy, columns in feature_sets.items():
        full_preprocessor = fit_preprocessor(x, columns, weights)
        full_design = _kernel_design(transform_features(full_preprocessor, x), weights)
        oof = {regularization: np.full_like(y, np.nan) for regularization in lambdas}
        fold_preprocessors = []
        for fold, (inner, held) in enumerate(folds):
            inner_tasks = [tasks[i] for i in inner]
            inner_weights = task_weights(inner_tasks)
            preprocessor = fit_preprocessor(x[inner], columns, inner_weights)
            fold_preprocessors.append(dict(fold=fold, preprocessor=preprocessor))
            design = _kernel_design(transform_features(preprocessor, x[inner]), inner_weights)
            held_features = transform_features(preprocessor, x[held])
            for regularization in lambdas:
                model = _kernel_from_design(*design, y[inner], regularization)
                oof[regularization][held] = predict_kernel(model, held_features)
        candidates = []
        for regularization in lambdas:
            realized = None
            if folds:
                selected = np.empty(len(x), dtype=int)
                for inner, held in folds:
                    inner_preference = _preference(y[inner], actions, [tasks[i] for i in inner], tolerance)
                    selected[held] = choose_predictions(oof[regularization][held], inner_preference, tolerance)
                realized = float(task_mean(y[np.arange(len(x)), selected], tasks))
            candidates.append(dict(policy=policy, candidate=str(regularization),
                regularization=regularization, oof_quality=realized, folds=len(folds),
                status='cv' if folds else 'no_group_cv', fallback_folds=0))
        if folds:
            highest = max(candidate['oof_quality'] for candidate in candidates)
            regularization = max(candidate['regularization'] for candidate in candidates
                if highest - candidate['oof_quality'] <= tolerance)
        else:
            regularization = max(lambdas)
        for candidate in candidates:
            candidate['selected'] = candidate['regularization'] == regularization
        rows.extend(candidates)
        bundle['policies'][policy] = dict(type='task_weighted_kernel',
            status='available' if len(actions) > 1 else 'degenerate',
            action_indices=list(range(len(actions))), preference=preference.tolist(),
            preprocessor=full_preprocessor, model=_kernel_from_design(*full_design, y, regularization),
            regularization=regularization, selection_oof_quality=next(c['oof_quality'] for c in candidates if c['selected']),
            oof_quality=oof[regularization].tolist() if folds else None,
            cv_preprocessors=fold_preprocessors)
    if train.get('rule_flags') is None:
        bundle['policies']['simple_error_rule'] = dict(type='visible_error_rule', status='unavailable',
            reason='No predeclared legal error/format flags supplied')
    else:
        flags = _rule_flags(train['rule_flags'], len(x))
        candidates = []
        for use_branch in [False, True]:
            selected, fallback = np.empty(len(x), dtype=int), 0
            for inner, held in folds:
                rule = _fit_rule(flags[inner], y[inner], [tasks[i] for i in inner], actions,
                    use_branch, settings['rule_min_leaf_tasks'], tolerance)
                fallback += int(use_branch and rule['degenerate'])
                selected[held] = np.where(flags[held], rule['flagged_action'], rule['clear_action'])
            candidates.append(dict(policy='simple_error_rule', candidate='branch' if use_branch else 'constant',
                use_branch=use_branch, regularization=None,
                oof_quality=float(task_mean(y[np.arange(len(x)), selected], tasks)) if folds else None,
                folds=len(folds), status='cv' if folds else 'no_group_cv', fallback_folds=fallback))
        use_branch = bool(folds and candidates[1]['oof_quality'] > candidates[0]['oof_quality'] + tolerance)
        for candidate in candidates:
            candidate['selected'] = candidate['use_branch'] == use_branch
        rows.extend(candidates)
        rule = _fit_rule(flags, y, tasks, actions, use_branch, settings['rule_min_leaf_tasks'], tolerance)
        bundle['policies']['simple_error_rule'] = dict(rule, type='visible_error_rule',
            status='degenerate' if rule['degenerate'] else 'available', preference=preference.tolist(),
            action_indices=list(range(len(actions))),
            selection_oof_quality=next(c['oof_quality'] for c in candidates if c['selected']))
    return bundle, rows


def predict_quality(bundle, features, policy='text_resource_telemetry', rule_flags=None):
    """Predict scores from a frozen JSON model, with no outcomes or task IDs."""
    x = _feature_matrix(features, bundle['input_dimensions'], allow_empty=True)
    model = bundle['policies'][policy]
    if model['status'] == 'unavailable':
        raise ValueError(model['reason'])
    if model['type'] == 'visible_error_rule':
        return _rule_predictions(model, _rule_flags(rule_flags, len(x)))
    return predict_kernel(model['model'], transform_features(model['preprocessor'], x))


def select_actions(bundle, features, policy='text_resource_telemetry', rule_flags=None):
    """Return action indices, resolving numerical ties using TRAIN only."""
    predictions = predict_quality(bundle, features, policy, rule_flags)
    if not len(predictions):
        return np.empty(0, dtype=int)
    model = bundle['policies'][policy]
    if model['type'] == 'visible_error_rule':
        flags = _rule_flags(rule_flags, len(predictions))
        return np.where(flags, model['flagged_action'], model['clear_action']).astype(int)
    return choose_predictions(predictions, bundle['policies'][policy]['preference'], bundle['settings']['tie_atol'])
