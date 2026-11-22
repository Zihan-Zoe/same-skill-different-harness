"""Shared and per-k task-weighted evidence-scaling predictors for E06."""
from __future__ import annotations

import numpy as np

from paper_router.code.e03_learning import choose_predictions, training_quality_preference
from paper_router.code.e05_learning import (
    DEFAULTS, _kernel_design, _kernel_from_design, _validate_train,
    fit_bundle, fit_preprocessor, group_folds, predict_kernel, predict_quality,
    select_actions, transform_features,
)
from paper_router.code.e06_inputs import SUBSETS, select_state_rows


def _fit_shared(train, settings):
    """Fit exactly eight unique rows/task with explicit uniform-k loss weights."""
    cfg = dict(DEFAULTS, **{key: value for key, value in (settings or {}).items() if key in DEFAULTS})
    tolerance = float(cfg['tie_atol'])
    lambdas = sorted(set(float(value) for value in cfg['kernel_lambdas']))
    if tolerance < 0 or not lambdas or any(not np.isfinite(value) or value <= 0 for value in lambdas):
        raise ValueError('Invalid numerical tie tolerance or positive regularization grid')
    x, y, actions, tasks, groups, names = _validate_train(train)
    ks = np.asarray(train['k'])
    weights = np.asarray([1/(4*(1 if k in (0, 3) else 3)) for k in ks])
    columns = list(range(x.shape[1]))
    folds = group_folds(groups, cfg['cv_folds'], cfg['seed'])
    preference = training_quality_preference(np.average(y, weights=weights, axis=0), actions, tolerance)
    oof = {regularization: np.full_like(y, np.nan) for regularization in lambdas}
    assignment = np.full(len(x), -1, dtype=int)
    audits = []; preprocessors = []
    for fold, (inner, held) in enumerate(folds):
        assignment[held] = fold
        audits.append(dict(fold=fold, training_rows=len(inner), heldout_rows=len(held),
            training_tasks=len({tasks[i] for i in inner}), heldout_tasks=len({tasks[i] for i in held}),
            training_groups=len({groups[i] for i in inner}), heldout_groups=len({groups[i] for i in held})))
        preprocessor = fit_preprocessor(x[inner], columns, weights[inner])
        preprocessors.append(dict(fold=fold, preprocessor=preprocessor))
        design = _kernel_design(transform_features(preprocessor, x[inner]), weights[inner])
        future = transform_features(preprocessor, x[held])
        for regularization in lambdas:
            model = _kernel_from_design(*design, y[inner], regularization)
            oof[regularization][held] = predict_kernel(model, future)
    candidates = []
    for regularization in lambdas:
        score = None
        if folds:
            selected = np.empty(len(x), dtype=int)
            for inner, held in folds:
                inner_preference = training_quality_preference(np.average(y[inner], weights=weights[inner], axis=0), actions, tolerance)
                selected[held] = choose_predictions(oof[regularization][held], inner_preference, tolerance)
            score = float(np.average(y[np.arange(len(x)), selected], weights=weights))
        candidates.append(dict(policy='evidence', candidate=str(regularization), regularization=regularization,
            oof_quality=score, folds=len(folds), status='cv' if folds else 'no_group_cv', fallback_folds=0))
    best = max(row['oof_quality'] for row in candidates) if folds else None
    regularization = max(row['regularization'] for row in candidates
        if not folds or best-row['oof_quality'] <= tolerance)
    for row in candidates:
        row['selected'] = row['regularization']==regularization
    preprocessor = fit_preprocessor(x, columns, weights)
    full_design = _kernel_design(transform_features(preprocessor, x), weights)
    entry = dict(type='task_weighted_kernel', status='available' if len(actions)>1 else 'degenerate',
        action_indices=list(range(len(actions))), preference=preference.tolist(), preprocessor=preprocessor,
        model=_kernel_from_design(*full_design, y, regularization), regularization=regularization,
        selection_oof_quality=next(row['oof_quality'] for row in candidates if row['selected']),
        oof_quality=oof[regularization].tolist() if folds else None, cv_preprocessors=preprocessors)
    # The E05 numerical backend accepts general positive weights. Here its loss
    # describes a uniform-k then uniform-subset expectation, not uniform rows.
    entry['model']['loss'] = 'sum_task mean_k mean_subset_at_k ||Y - f(X)||^2 + lambda * ||f||_RKHS^2; offset fixed to weighted TRAIN mean'
    bundle = dict(schema_version=1, settings=cfg, actions=actions, feature_names=names,
        input_dimensions=x.shape[1], feature_sets={'evidence': columns},
        training_rows=len(x), training_tasks=len(set(tasks)), training_groups=len(set(groups)),
        sample_weights=weights.tolist(), train_mean_quality=np.average(y, weights=weights, axis=0).tolist(),
        training_preference=preference.tolist(), folds=audits, fold_assignment=assignment.tolist(),
        external_validation_used=False, test_outcomes_read=False, policies={'evidence': entry},
        cv_interpretation='Grouped TRAIN CV selects a uniform-k task-mean quality objective; selected OOF is development diagnostic')
    return bundle, candidates


def fit_scaling_bundle(train, settings=None):
    """Fit one shared predictor on all subsets and four per-k sensitivities.

    Every original task has total weight one within each fit. The shared model
    gives each k weight 1/4, divided among its unique subsets. Each per-k fit
    averages that k's unique subsets per task. All use grouped inner TRAIN CV.
    """
    ks = np.asarray(train['k'])
    if ks.shape != (len(train['task_ids']),) or set(ks.tolist()) != {0, 1, 2, 3}:
        raise ValueError('Shared training requires all four evidence counts')
    for task in train['unique_tasks']:
        rows = [i for i, value in enumerate(train['task_ids']) if value==task]
        if (len(rows) != 8 or sorted(ks[rows].tolist()) != [0, 1, 1, 1, 2, 2, 2, 3]
                or {tuple(train['subsets'][i]) for i in rows} != set(SUBSETS)
                or any(len(train['subsets'][i]) != ks[i] for i in rows)):
            raise ValueError('Each task must provide all eight unique evidence subsets')
        quality = np.asarray(train['quality'])[rows]
        if not np.allclose(quality, quality[0], rtol=0, atol=1e-12):
            raise ValueError('Fixed restart quality targets must be identical across the evidence subsets of a task')
    feature_sets = {'evidence': list(range(len(train['feature_names'])))}
    shared_train = dict(train, rule_flags=None)
    shared, tuning = _fit_shared(shared_train, settings)
    rows = [dict(fit='shared', k='', **row) for row in tuning if row['policy']=='evidence']
    models = {}
    for k in range(4):
        subset = select_state_rows(shared_train, np.flatnonzero(ks==k))
        model, candidates = fit_bundle(subset, settings, feature_sets)
        models[str(k)] = model
        rows.extend(dict(fit='per_k', k=k, **row) for row in candidates if row['policy']=='evidence')
    return dict(schema_version=1, actions=train['actions'], feature_names=train['feature_names'],
        input_dimensions=len(train['feature_names']), shared=shared, per_k=models,
        training_tasks=len(train['unique_tasks']), training_states=len(train['task_ids']),
        weighting='Shared: uniform k then uniform subsets within k; per-k: uniform subsets; each task total loss weight one',
        shared_k_training_weights=[1/4, 1/4, 1/4, 1/4],
        interpretation='Shared model is the primary scaling analysis; per-k refits are separate sensitivity models',
        external_validation_used=False, test_outcomes_read=False), rows


def _k_values(k, count):
    if k is None:
        raise ValueError('Per-k prediction requires the actual evidence count')
    raw = np.asarray(k)
    if raw.ndim == 0:
        raw = np.repeat(raw, count)
    if raw.shape != (count,) or not np.isin(raw, [0, 1, 2, 3]).all():
        raise ValueError('Evidence counts must be 0, 1, 2 or 3 for each prediction')
    return raw.astype(int)


def predict_scaling_quality(bundle, features, k=None, policy='shared'):
    x = np.asarray(features, dtype=float)
    if policy=='shared':
        return predict_quality(bundle['shared'], x, 'evidence')
    if policy!='per_k':
        raise ValueError('Use shared or per_k prediction policy')
    if x.ndim != 2 or x.shape[1] != bundle['input_dimensions']:
        raise ValueError('Expected N by frozen feature dimension inputs')
    ks = _k_values(k, len(x))
    output = np.empty((len(x), len(bundle['actions'])))
    for value in sorted(set(ks)):
        selected = np.flatnonzero(ks==value)
        output[selected] = predict_quality(bundle['per_k'][str(value)], x[selected], 'evidence')
    return output


def select_scaling_actions(bundle, features, k=None, policy='shared'):
    x = np.asarray(features, dtype=float)
    if policy=='shared':
        return select_actions(bundle['shared'], x, 'evidence')
    if policy!='per_k':
        raise ValueError('Use shared or per_k prediction policy')
    if x.ndim != 2 or x.shape[1] != bundle['input_dimensions']:
        raise ValueError('Expected N by frozen feature dimension inputs')
    ks = _k_values(k, len(x))
    output = np.empty(len(x), dtype=int)
    for value in sorted(set(ks)):
        selected = np.flatnonzero(ks==value)
        output[selected] = select_actions(bundle['per_k'][str(value)], x[selected], 'evidence')
    return output
