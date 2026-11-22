"""TRAIN-only token-proxy policies for E04; no target calls or dollar estimates.

Token targets are three-repeat means only when all repeats were observed. The
caller must encode any incomplete task/action token target as NaN. Evaluation
does not fit anything and never removes tasks or candidate actions for coverage.
"""
from __future__ import annotations

import numpy as np

from paper_router.code.e03_features import vectorize
from paper_router.code.e03_learning import choose_predictions, training_quality_preference


DEFAULTS = dict(hash_dimensions=64, seed=42, cv_folds=5, tie_atol=1e-12,
    kernel_lambdas=[.1, 1., 10., 100.], utility_lambdas=[0., .01, .03, .1, .3, 1.])


def _settings(settings):
    cfg = {key: settings.get(key, value) for key, value in DEFAULTS.items()}
    for key in ('kernel_lambdas', 'utility_lambdas'):
        cfg[key] = [float(v) for v in cfg[key]]
        if not cfg[key] or len(set(cfg[key])) != len(cfg[key]):
            raise ValueError(f'{key} must be nonempty and unique')
        if not all(np.isfinite(v) and v >= 0 for v in cfg[key]):
            raise ValueError(f'{key} must contain finite nonnegative values')
    if min(cfg['kernel_lambdas']) <= 0:
        raise ValueError('Kernel regularization must be positive')
    if cfg['tie_atol'] < 0:
        raise ValueError('Nonnegative tie tolerance required')
    return cfg


def _matrix(data):
    actions = list(data['actions'])
    quality = np.asarray(data['quality'], dtype=float)
    tokens = np.asarray(data['tokens'], dtype=float)
    if not actions or len(set(actions)) != len(actions):
        raise ValueError('Actions must be nonempty and unique')
    if quality.ndim != 2 or quality.shape[1] != len(actions) or not len(quality):
        raise ValueError('Expected nonempty task by action quality matrix')
    if not np.isfinite(quality).all() or np.any((quality < 0) | (quality > 1)):
        raise ValueError('Quality must be finite native scores on the 0..1 scale')
    if tokens.shape != quality.shape:
        raise ValueError('Token and quality matrices must have identical shapes')
    valid = np.isfinite(tokens) & (tokens >= 0)
    return actions, quality, tokens, valid


def _inverse_log(values):
    """Inverse log1p with only numerical/nonnegativity guards; zero stays zero."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Cost predictor returned a nonfinite log prediction')
    return np.expm1(np.clip(values, 0., np.log(np.finfo(float).max) - 2.))


def cost_matched_mixture(actions, mean_quality, mean_tokens, target_tokens,
                         tie_atol=1e-12):
    """Maximize TRAIN quality at exactly one TRAIN token target, using <=2 arms.

    This enumerates vertices of the two-equality simplex linear program. A
    target outside the fixed-action cost interval is unavailable, not clipped.
    """
    actions = list(actions)
    q = np.asarray(mean_quality, dtype=float)
    c = np.asarray(mean_tokens, dtype=float)
    target = float(target_tokens)
    if (not actions or len(set(actions)) != len(actions) or q.shape != (len(actions),)
            or c.shape != q.shape or not np.isfinite(q).all()
            or not np.isfinite(c).all() or np.any(c < 0)
            or not np.isfinite(target) or target < 0):
        raise ValueError('Expected finite TRAIN action means and nonnegative token target')
    eps = 1e-10 * max(1., float(c.max()), target)
    base = dict(train_target_tokens=target, train_fixed_token_min=float(c.min()),
        train_fixed_token_max=float(c.max()))
    if target < c.min() - eps or target > c.max() + eps:
        return dict(base, status='unavailable', reason='TRAIN router cost outside fixed-action convex hull',
            weights=None, train_expected_quality=None, train_expected_tokens=None)
    candidates = []
    order = sorted(range(len(actions)), key=lambda i: actions[i])
    for i in order:
        if abs(c[i] - target) <= eps:
            w = np.zeros(len(actions)); w[i] = 1.
            candidates.append(w)
    for pos, i in enumerate(order):
        for j in order[pos + 1:]:
            if abs(c[j] - c[i]) <= eps:
                continue
            wi = (c[j] - target) / (c[j] - c[i])
            if wi < -1e-12 or wi > 1 + 1e-12:
                continue
            w = np.zeros(len(actions)); w[i] = np.clip(wi, 0., 1.); w[j] = 1. - w[i]
            if abs(w @ c - target) <= eps:
                candidates.append(w)
    if not candidates:
        return dict(base, status='unavailable', reason='No numerically feasible exact-cost mixture',
            weights=None, train_expected_quality=None, train_expected_tokens=None)
    best = candidates[0]
    for w in candidates[1:]:
        if float(w @ q) > float(best @ q) + tie_atol:
            best = w
    return dict(base, status='available', reason='', weights=best.tolist(),
        train_expected_quality=float(best @ q), train_expected_tokens=float(best @ c))


def _policy_key(value):
    return format(value, 'g').replace('.', 'p')


def fit_token_router(train, settings, quality_bundle):
    """Fit costs and freeze all utility/mixture recipes using TRAIN only.

    quality_bundle supplies task_only_model and task_only_oof_quality from
    e04_learning. CV-selected-lambda OOF predictions are development quantities,
    not a nested unbiased performance estimate. They define training targets.
    """
    from paper_router.code.e04_learning import fit_kernel, predict_kernel, group_folds

    cfg = _settings(settings)
    actions, quality, tokens, valid = _matrix(train)
    n, a = quality.shape
    base = dict(schema='e04-token-proxy-v1', actions=actions, settings=cfg,
        train_tasks=n, train_actions=a, train_missing_token_cells=int((~valid).sum()),
        cost_unit='observed returned target input+output tokens; resource proxy only',
        selection_conditional_cv_predictions=True,
        cv_scope='TRAIN canonical-group CV; selected-lambda OOF is a development target, not an unbiased nested estimate',
        val_usage='No validation inputs, labels or resources enter this fit')
    if not valid.all():
        reason = 'Incomplete TRAIN token matrix; no candidate or task filtering'
        policies = {}
        for penalty in cfg['utility_lambdas']:
            for prefix, kind in [('token_utility_', 'task_only_token_utility'),
                                 ('train_cost_matched_random_', 'TRAIN_cost_matched_static_mixture')]:
                policies[prefix + _policy_key(penalty)] = dict(status='unavailable', reason=reason,
                    policy_type=kind, utility_lambda=penalty, train_target_tokens=None,
                    token_scale=None, weights=None)
        return dict(base, status='unavailable', reason=reason, token_model=None, policies=policies)
    texts, groups = list(train['texts']), list(train['groups'])
    if len(texts) != n or len(groups) != n:
        raise ValueError('TRAIN texts/groups must align with quality rows')
    if 'actions' in quality_bundle and list(quality_bundle['actions']) != actions:
        raise ValueError('Quality bundle action order mismatch')
    x = vectorize(texts, cfg['hash_dimensions'])
    y = np.log1p(tokens)
    folds = list(group_folds(groups, max_folds=cfg['cv_folds'], seed=cfg['seed']))
    cv, oof_by_lambda = [], {}
    if folds:
        membership = np.zeros(n, dtype=int)
        for learn, hold in folds:
            learn, hold = np.asarray(learn, dtype=int), np.asarray(hold, dtype=int)
            if not len(learn) or not len(hold) or set(learn) & set(hold):
                raise ValueError('Invalid nonempty TRAIN CV partitions')
            if {groups[i] for i in learn} & {groups[i] for i in hold}:
                raise ValueError('Canonical group crosses a CV fold')
            membership[hold] += 1
        if not np.all(membership == 1):
            raise ValueError('Each TRAIN row must be held out exactly once')
        for regularization in cfg['kernel_lambdas']:
            oof = np.full_like(y, np.nan)
            for learn, hold in folds:
                model = fit_kernel(x[learn], y[learn], regularization)
                oof[hold] = predict_kernel(model, x[hold])
            if not np.isfinite(oof).all():
                raise ValueError('Incomplete or nonfinite cost OOF predictions')
            mse = float(np.mean((oof - y) ** 2))
            cv.append(dict(regularization=regularization, log_mse=mse))
            oof_by_lambda[regularization] = oof
        best_mse = min(row['log_mse'] for row in cv)
        selected = max(row['regularization'] for row in cv if row['log_mse'] <= best_mse + cfg['tie_atol'])
        oof_cost = _inverse_log(oof_by_lambda[selected])
    else:
        selected = max(cfg['kernel_lambdas'])
        oof_cost = None
    model = fit_kernel(x, y, selected)
    mean_tokens = float(tokens.mean())
    scale = mean_tokens if mean_tokens > 0 else 1.
    preference = training_quality_preference(quality.mean(axis=0), actions, cfg['tie_atol'])
    raw_oof_quality = quality_bundle.get('task_only_oof_quality')
    oof_quality = None if raw_oof_quality is None else np.asarray(raw_oof_quality, dtype=float)
    if oof_quality is not None and (oof_quality.shape != quality.shape or not np.isfinite(oof_quality).all()):
        raise ValueError('Quality OOF matrix must match TRAIN rows/actions and be finite')
    policies = {}
    for penalty in cfg['utility_lambdas']:
        target = None
        if oof_quality is not None and oof_cost is not None:
            chosen = np.empty(n, dtype=int)
            # Held-fold quality must not decide its own numerical tie breaks.
            # The selected lambda is still explicitly development-CV selected.
            for learn, hold in folds:
                fold_preference = training_quality_preference(quality[learn].mean(axis=0), actions, cfg['tie_atol'])
                chosen[hold] = choose_predictions(oof_quality[hold] - penalty * oof_cost[hold] / scale,
                    fold_preference, cfg['tie_atol'])
            target = float(tokens[np.arange(n), chosen].mean())
        stem = _policy_key(penalty)
        policies['token_utility_' + stem] = dict(status='available', reason='',
            policy_type='task_only_token_utility', utility_lambda=penalty,
            train_target_tokens=target, token_scale=scale)
        mix = (cost_matched_mixture(actions, quality.mean(axis=0), tokens.mean(axis=0), target, cfg['tie_atol'])
            if target is not None else dict(status='unavailable', reason='At least two TRAIN canonical groups and quality/cost OOF predictions required',
                weights=None, train_target_tokens=None, train_expected_quality=None, train_expected_tokens=None))
        policies['train_cost_matched_random_' + stem] = dict(mix,
            policy_type='TRAIN_cost_matched_static_mixture', utility_lambda=penalty, token_scale=scale)
    return dict(base, status='available', reason='', token_model=model,
        selected_regularization=selected, cv_results=cv, cv_folds=len(folds),
        token_target_transform='log1p; inverse expm1 clipped only for nonnegativity/numerical overflow',
        cost_calibration='Inverse mean-log prediction is not an unbiased conditional token mean; report actual held-out target deviation',
        train_mean_all_candidate_tokens=mean_tokens, token_scale=scale,
        scale_zero_fallback=mean_tokens == 0, preference=preference.tolist(),
        train_mean_action_tokens=tokens.mean(axis=0).tolist(),
        train_mean_action_quality=quality.mean(axis=0).tolist(), policies=policies)


def predict_resource_policies(artifact, quality_bundle, texts):
    """Choose before evaluation; this interface has no outcomes/resource input."""
    from paper_router.code.e04_learning import predict_kernel

    texts = list(texts)
    result = dict(status=artifact['status'], reason=artifact.get('reason', ''),
        actions=list(artifact['actions']), n_tasks=len(texts), policies={})
    if artifact['status'] != 'available':
        result['policies'] = {name: dict(policy, choices=None, predicted_tokens=None)
                              for name, policy in artifact['policies'].items()}
        return result
    if not texts:
        raise ValueError('At least one legal task text required')
    if 'actions' in quality_bundle and list(quality_bundle['actions']) != artifact['actions']:
        raise ValueError('Quality bundle action order mismatch')
    cfg = artifact['settings']
    x = vectorize(texts, cfg['hash_dimensions'])
    predicted_q = np.asarray(predict_kernel(quality_bundle['task_only_model'], x), dtype=float)
    predicted_c = _inverse_log(predict_kernel(artifact['token_model'], x))
    expected_shape = (len(texts), len(artifact['actions']))
    if predicted_q.shape != expected_shape or predicted_c.shape != expected_shape or not np.isfinite(predicted_q).all():
        raise ValueError('Cost and quality predictors must cover the complete action matrix')
    for name, definition in artifact['policies'].items():
        policy = dict(definition, choices=None, predicted_tokens=None)
        if definition['status'] == 'available':
            if definition['policy_type'] == 'task_only_token_utility':
                selected = choose_predictions(predicted_q - definition['utility_lambda'] * predicted_c / artifact['token_scale'],
                    artifact['preference'], cfg['tie_atol'])
                policy.update(choices=selected.tolist(), weights=None,
                    predicted_tokens=predicted_c[np.arange(len(texts)), selected].tolist())
            else:
                policy['predicted_tokens'] = (predicted_c @ np.asarray(policy['weights'])).tolist()
        result['policies'][name] = policy
    return result


def evaluate_resources(predictions, validation):
    """Evaluate frozen selections; incomplete VAL tokens invalidate the frontier.

    Quality remains available for every task. For a token-incomplete portfolio,
    selected-execution token vectors remain descriptive (nullable), but aggregate
    tokens/budget comparisons are unavailable even if a policy avoided missing
    actions. No row is dropped. Predicted adherence is a diagnostic, not a cap.
    """
    actions, quality, tokens, valid = _matrix(validation)
    n, a = quality.shape
    if actions != predictions['actions'] or n != predictions['n_tasks']:
        raise ValueError('Validation matrix does not align with frozen predictions')
    complete = bool(valid.all())
    result = dict(status=predictions['status'], reason=predictions.get('reason', ''),
        validation_tasks=n, validation_actions=a, complete_candidate_token_matrix=complete,
        missing_token_cells=int((~valid).sum()), token_frontier_status='available' if complete and predictions['status'] == 'available' else 'unavailable',
        token_frontier_reason=(predictions.get('reason', '') if complete
            else 'Incomplete full VAL token matrix; no task/action filtering'), policies={})
    for name, frozen in predictions['policies'].items():
        row = dict(status=frozen['status'], reason=frozen.get('reason', ''),
            policy_type=frozen['policy_type'], utility_lambda=frozen['utility_lambda'],
            train_target_tokens=frozen.get('train_target_tokens'), token_scale=frozen['token_scale'])
        if row['status'] != 'available':
            result['policies'][name] = row
            continue
        choices, weights = frozen.get('choices'), frozen.get('weights')
        if (choices is None) == (weights is None):
            raise ValueError('Exactly one of frozen choices or mixture weights is required')
        if choices is not None:
            raw = np.asarray(choices)
            if raw.shape != (n,) or not np.issubdtype(raw.dtype, np.integer) or np.any(raw < 0) or np.any(raw >= a):
                raise ValueError('Invalid frozen action indices')
            qv = quality[np.arange(n), raw]
            cv = tokens[np.arange(n), raw].copy()
            cv[~valid[np.arange(n), raw]] = np.nan
        else:
            w = np.asarray(weights, dtype=float)
            if w.shape != (a,) or not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1., atol=1e-12, rtol=0):
                raise ValueError('Invalid frozen mixture probabilities')
            support = w > 0
            qv = quality @ w
            cv = np.full(n, np.nan)
            covered = valid[:, support].all(axis=1)
            cv[covered] = tokens[covered][:, support] @ w[support]
        predicted = np.asarray(frozen['predicted_tokens'], dtype=float)
        if predicted.shape != (n,) or not np.isfinite(predicted).all() or np.any(predicted < 0):
            raise ValueError('Invalid frozen cost predictions')
        actual = float(cv.mean()) if complete else None
        target = row['train_target_tokens']
        predicted_mean = float(predicted.mean())
        row.update(quality=qv.tolist(), quality_mean=float(qv.mean()),
            tokens=[float(v) if np.isfinite(v) else None for v in cv],
            selected_missing_token_tasks=int((~np.isfinite(cv)).sum()), mean_tokens=actual,
            token_frontier_status=result['token_frontier_status'],
            predicted_mean_tokens=predicted_mean,
            actual_minus_train_target_tokens=actual - target if actual is not None and target is not None else None,
            predicted_minus_train_target_tokens=predicted_mean - target if target is not None else None,
            actual_within_train_target=(actual <= target + 1e-10 * max(1., target)) if actual is not None and target is not None else None,
            predicted_within_train_target=(predicted_mean <= target + 1e-10 * max(1., target)) if target is not None else None,
            budget_semantics='TRAIN mean-token target, not a per-task hard cap or VAL cost match')
        result['policies'][name] = row
    return result
