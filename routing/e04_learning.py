"""TRAIN-only E04 selectors; NumPy, local task text, no external requests.

The fitted JSON is sufficient to select actions for new text. IDs and group
labels organize the training split only and are never predictors. CV scores
used to choose hyperparameters are development scores, not unbiased estimates.
"""
from __future__ import annotations

import numpy as np

from paper_router.code.e03_features import vectorize
from paper_router.code.e03_learning import (
    action_bases, choose_predictions, effective_df, fit_ridge,
    matched_regularization, training_quality_preference,
)


DEFAULTS = dict(hash_dimensions=64, ridge_lambda=10.0, tie_atol=1e-12,
    seed=42, cv_folds=5, kernel_lambdas=[0.1, 1.0, 10.0, 100.0],
    length_quantiles=[0.25, 0.5, 0.75], length_min_leaf=5)


def group_folds(groups, max_folds=5, seed=42):
    """Deterministic group-disjoint (inner train, holdout) index pairs."""
    if max_folds < 2:
        raise ValueError("At least two requested CV folds are required")
    groups = np.asarray([str(group) for group in groups])
    unique = np.asarray(sorted(set(groups)))
    if len(unique) < 2:
        return []
    unique = np.random.default_rng(seed).permutation(unique)
    folds = []
    for held_groups in np.array_split(unique, min(max_folds, len(unique))):
        held = np.isin(groups, held_groups)
        folds.append((np.flatnonzero(~held), np.flatnonzero(held)))
    return folds


def _squared_distances(left, right):
    return np.maximum(np.sum(left * left, axis=1)[:, None]
        + np.sum(right * right, axis=1)[None, :] - 2 * left @ right.T, 0.0)


def _kernel_design(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Kernel training features must be a nonempty finite matrix")
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale <= 1e-12] = 1.0
    z = (x - center) / scale
    distances = _squared_distances(z, z)
    positive = distances[np.triu_indices(len(z), k=1)]
    positive = positive[positive > 1e-12]
    bandwidth_squared = float(np.median(positive)) if len(positive) else 1.0
    kernel = np.exp(-distances / (2.0 * bandwidth_squared))
    eigenvalues, eigenvectors = np.linalg.eigh(kernel)
    design = dict(center=center.tolist(), scale=scale.tolist(),
        train_features=z.tolist(), bandwidth_squared=bandwidth_squared,
        feature_dimensions=int(x.shape[1]), training_tasks=len(x))
    return design, np.maximum(eigenvalues, 0.0), eigenvectors


def _kernel_from_design(design, eigenvalues, eigenvectors, y, regularization):
    y = np.asarray(y, dtype=float)
    if (y.ndim != 2 or y.shape[0] != design['training_tasks']
            or not y.shape[1] or not np.isfinite(y).all()):
        raise ValueError("Kernel targets must be a complete finite N by A matrix")
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("Positive finite kernel regularization required")
    offset = y.mean(axis=0)
    alpha = eigenvectors @ ((eigenvectors.T @ (y - offset))
        / (eigenvalues[:, None] + regularization))
    return dict(design, alpha=alpha.tolist(), offset=offset.tolist(),
        regularization=float(regularization),
        loss="SSE + lambda * squared_RKHS_norm; offset fixed to TRAIN target mean")


def fit_kernel(x, y, regularization):
    """Fit TRAIN-only scaling, median bandwidth and residual kernel ridge.

    The offset is the TRAIN target mean. The kernel is exp(-d²/(2 sigma²)),
    where sigma² is the median positive pairwise squared TRAIN distance.
    All-identical features use sigma²=1. Constant feature scales become 1.
    """
    return _kernel_from_design(*_kernel_design(x), y, regularization)


def predict_kernel(model, x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != model['feature_dimensions'] or not np.isfinite(x).all():
        raise ValueError("Prediction features have wrong dimensions or nonfinite values")
    z = (x - np.asarray(model['center'])) / np.asarray(model['scale'])
    distances = _squared_distances(z, np.asarray(model['train_features']))
    kernel = np.exp(-distances / (2.0 * model['bandwidth_squared']))
    return np.asarray(model['offset']) + kernel @ np.asarray(model['alpha'])


def _preference(y, actions, tolerance):
    return training_quality_preference(np.mean(y, axis=0), actions, tolerance)


def _fit_length(lengths, quality, actions, quantile, min_leaf, tolerance):
    preference = _preference(quality, actions, tolerance)
    mean = quality.mean(axis=0).tolist()
    constant = dict(type='length', threshold=None, left_action=int(preference[0]),
        right_action=int(preference[0]), left_mean=mean, right_mean=mean,
        requested_quantile=quantile, degenerate=True)
    if quantile is None:
        return constant
    threshold = float(np.quantile(lengths, quantile))
    left = lengths <= threshold
    if min(int(left.sum()), int((~left).sum())) < min_leaf:
        return constant
    return dict(type='length', threshold=threshold,
        left_action=int(_preference(quality[left], actions, tolerance)[0]),
        right_action=int(_preference(quality[~left], actions, tolerance)[0]),
        left_mean=quality[left].mean(axis=0).tolist(),
        right_mean=quality[~left].mean(axis=0).tolist(),
        requested_quantile=quantile, degenerate=False)


def _length_indices(model, lengths):
    if model['threshold'] is None:
        return np.full(len(lengths), model['left_action'], dtype=int)
    return np.where(lengths <= model['threshold'], model['left_action'], model['right_action'])


def _validate_train(train):
    actions = list(train['actions'])
    if not actions or actions != sorted(set(actions)):
        raise ValueError("TRAIN actions must be nonempty, sorted and unique")
    texts, tasks, groups = list(train['texts']), list(train['tasks']), list(train['groups'])
    quality = np.asarray(train['quality'], dtype=float)
    if (not texts or len(tasks) != len(texts) or len(groups) != len(texts)
            or len(set(tasks)) != len(tasks) or quality.shape != (len(texts), len(actions))):
        raise ValueError("Incomplete or duplicate TRAIN task/action matrix")
    if not np.isfinite(quality).all() or np.any((quality < 0) | (quality > 1)):
        raise ValueError("TRAIN quality must be complete on the native [0,1] scale")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("All TRAIN tasks require legal nonempty task text")
    return actions, texts, groups, quality


def fit_bundle(train, settings=None, restrictions=None):
    """Return (JSON-serializable bundle, tuning rows), accepting TRAIN only.

    Restrictions map policy IDs to global action indices. Each restricted
    generic router tunes selection quality inside its own fixed action set.
    Sharing the kernel eigendecomposition is algebraic reuse, not label reuse:
    action-wise regression targets are independent, and masks have their own
    inner-TRAIN preference and OOF selection objective.
    """
    settings = dict(DEFAULTS, **{k:v for k,v in (settings or {}).items() if k in DEFAULTS})
    tolerance = float(settings['tie_atol'])
    if tolerance < 0 or settings['length_min_leaf'] < 1:
        raise ValueError("Invalid tie tolerance or minimum leaf size")
    lambdas = sorted(set(float(value) for value in settings['kernel_lambdas']))
    if not lambdas or any(not np.isfinite(value) or value <= 0 for value in lambdas):
        raise ValueError("Kernel lambda grid must be finite and positive")
    quantiles = list(settings['length_quantiles'])
    if any(not 0 < value < 1 for value in quantiles) or len(set(quantiles)) != len(quantiles):
        raise ValueError("Length quantiles must be unique and inside (0,1)")
    actions, texts, groups, quality = _validate_train(train)
    factors = train['action_factors']
    x = vectorize(texts, settings['hash_dimensions'])
    preference = _preference(quality, actions, tolerance)
    folds = group_folds(groups, settings['cv_folds'], settings['seed'])
    fold_assignment = np.full(len(texts), -1, dtype=int)
    fold_audit = []
    for index, (inner, held) in enumerate(folds):
        fold_assignment[held] = index
        fold_audit.append(dict(fold=index, training_tasks=len(inner), heldout_tasks=len(held),
            training_groups=len({groups[i] for i in inner}), heldout_groups=len({groups[i] for i in held})))
    bundle = dict(schema_version=1, settings=settings, actions=actions,
        action_factors=factors, training_tasks=len(texts), training_groups=len(set(groups)),
        train_mean_quality=quality.mean(axis=0).tolist(), training_preference=preference.tolist(),
        folds=fold_audit, fold_assignment=fold_assignment.tolist(), policies={},
        feature_source='E03 deterministic 64 signed hash + intercept + 4 log counts',
        external_validation_used=False, test_outcomes_read=False,
        selection_conditional_cv_predictions=True,
        cv_interpretation='TRAIN development CV used for tuning; not nested unbiased performance evaluation')
    tuning_rows = []
    additive_basis, joint_basis = action_bases(actions, factors)
    spectrum = np.linalg.svd(x, compute_uv=False) ** 2
    adjusted = matched_regularization(spectrum, additive_basis.shape[1],
        joint_basis.shape[1], settings['ridge_lambda'])
    for policy, basis, regularization in (
        ('additive', additive_basis, settings['ridge_lambda']),
        ('joint', joint_basis, settings['ridge_lambda']),
        ('joint_df_matched', joint_basis, adjusted),
    ):
        coefficient = fit_ridge(x, quality, basis, regularization)
        bundle['policies'][policy] = dict(type='linear_factor', status='available',
            action_indices=list(range(len(actions))), preference=preference.tolist(),
            coefficient=coefficient.tolist(), action_basis=basis.tolist(),
            regularization=float(regularization), parameter_count=int(coefficient.size),
            effective_df=effective_df(spectrum,basis.shape[1],regularization))
    masks = {'generic_task_only': list(range(len(actions)))}
    for policy, indices in (restrictions or {}).items():
        if policy in set(bundle['policies']) | {'generic_task_only','length_rule'}:
            raise ValueError('Reserved restricted policy ID: ' + policy)
        indices = list(indices)
        if any(not isinstance(i, (int, np.integer)) or i < 0 or i >= len(actions) for i in indices):
            raise ValueError('Invalid restricted action index: ' + policy)
        if len(set(indices)) != len(indices):
            raise ValueError('Duplicate restricted action index: ' + policy)
        masks[policy] = sorted(int(i) for i in indices)
    # One design per fold is shared by independent action-wise target fits.
    oof = {regularization: np.full_like(quality, np.nan) for regularization in lambdas}
    for inner, held in folds:
        design = _kernel_design(x[inner])
        for regularization in lambdas:
            fit = _kernel_from_design(*design, quality[inner], regularization)
            oof[regularization][held] = predict_kernel(fit,x[held])
    full_design = _kernel_design(x)
    for policy, indices in masks.items():
        if not indices:
            bundle['policies'][policy] = dict(type='kernel', status='unavailable',
                reason='No actions in predeclared restricted candidate set', action_indices=[])
            continue
        local_actions = [actions[i] for i in indices]
        local_quality = quality[:,indices]
        local_preference = _preference(local_quality,local_actions,tolerance)
        records = []
        for regularization in lambdas:
            value = None
            if folds:
                selected = np.empty(len(texts), dtype=int)
                for inner, held in folds:
                    inner_preference = _preference(local_quality[inner],local_actions,tolerance)
                    selected[held] = choose_predictions(oof[regularization][held][:,indices],inner_preference,tolerance)
                value = float(local_quality[np.arange(len(texts)),selected].mean())
            records.append(dict(policy=policy,candidate=str(regularization),
                regularization=regularization,quantile=None,oof_quality=value,
                folds=len(folds),status='cv' if folds else 'no_group_cv',fallback_folds=0))
        if folds:
            best = max(row['oof_quality'] for row in records)
            regularization = max(row['regularization'] for row in records if best-row['oof_quality'] <= tolerance)
        else:
            regularization = max(lambdas)
        for row in records:
            row['selected'] = row['regularization'] == regularization
        tuning_rows.extend(records)
        model = _kernel_from_design(*full_design,local_quality,regularization)
        bundle['policies'][policy] = dict(type='kernel',status='degenerate' if len(indices)<2 else 'available',
            reason='Only one available action' if len(indices)<2 else '',
            action_indices=indices,preference=local_preference.tolist(),model=model,
            regularization=regularization,selection_oof_quality=next(row['oof_quality'] for row in records if row['selected']))
        if policy == 'generic_task_only':
            bundle['task_only_model'] = model
            bundle['task_only_oof_quality'] = oof[regularization].tolist() if folds else None
            bundle['selected_regularization'] = regularization
    lengths = np.asarray([len(text) for text in texts])
    length_records = []
    for quantile in [None]+quantiles:
        selected = np.empty(len(texts), dtype=int)
        fallbacks = 0
        for inner, held in folds:
            rule = _fit_length(lengths[inner],quality[inner],actions,quantile,settings['length_min_leaf'],tolerance)
            selected[held] = _length_indices(rule,lengths[held])
            fallbacks += int(quantile is not None and rule['degenerate'])
        length_records.append(dict(policy='length_rule',candidate='constant' if quantile is None else str(quantile),
            regularization=None,quantile=quantile,
            oof_quality=float(quality[np.arange(len(texts)),selected].mean()) if folds else None,
            folds=len(folds),status='cv' if folds else 'no_group_cv',fallback_folds=fallbacks))
    if folds:
        best = max(row['oof_quality'] for row in length_records)
        chosen_rule = next(row for row in length_records if best-row['oof_quality'] <= tolerance)
    else:
        chosen_rule = length_records[0]
    for row in length_records:
        row['selected'] = row is chosen_rule
    tuning_rows.extend(length_records)
    rule = _fit_length(lengths,quality,actions,chosen_rule['quantile'],settings['length_min_leaf'],tolerance)
    rule.update(action_indices=list(range(len(actions))),preference=preference.tolist(),
        status='degenerate' if rule['degenerate'] else 'available',
        selection_oof_quality=chosen_rule['oof_quality'])
    bundle['policies']['length_rule'] = rule
    return bundle,tuning_rows


def predict_quality(bundle, texts, policy):
    """Return N by global-action scores, with -inf outside the policy mask.

    For a length rule these are leaf TRAIN means; selection uses that leaf's
    frozen best action, including its leaf-mean/lexicographic tie resolution.
    """
    texts = list(texts)
    model = bundle['policies'][policy]
    if model['status'] == 'unavailable':
        raise ValueError('Unavailable policy: ' + policy)
    if any(not isinstance(text,str) for text in texts):
        raise ValueError('Prediction inputs must be task text strings')
    if model['type'] == 'length':
        left = np.ones(len(texts),dtype=bool) if model['threshold'] is None else np.asarray([len(t) for t in texts]) <= model['threshold']
        local = np.where(left[:,None],np.asarray(model['left_mean']),np.asarray(model['right_mean']))
    else:
        x = vectorize(texts,bundle['settings']['hash_dimensions'])
        if model['type'] == 'kernel':
            local = predict_kernel(model['model'],x)
        elif model['type'] == 'linear_factor':
            local = x @ np.asarray(model['coefficient']) @ np.asarray(model['action_basis']).T
        else:
            raise ValueError('Unknown model type')
    predictions = np.full((len(texts),len(bundle['actions'])),-np.inf)
    predictions[:,model['action_indices']] = local
    return predictions


def select_actions(bundle, texts, policy):
    """Choose global action indices using a frozen fit, with no label input."""
    texts = list(texts)
    model = bundle['policies'][policy]
    if model['status'] == 'unavailable':
        raise ValueError('Unavailable policy: ' + policy)
    indices = np.asarray(model['action_indices'],dtype=int)
    if model['type'] == 'length':
        if any(not isinstance(text,str) for text in texts):
            raise ValueError('Prediction inputs must be task text strings')
        return indices[_length_indices(model,np.asarray([len(text) for text in texts]))]
    predicted = predict_quality(bundle,texts,policy)[:,indices]
    if not len(texts):
        return np.empty(0,dtype=int)
    local = choose_predictions(predicted,model['preference'],bundle['settings']['tie_atol'])
    return indices[local]
