"""Frozen E03 task-conditioned additive versus pairwise-joint quality pilot.

This is an offline development diagnostic needed by E03, not a completed E04
baseline suite or live controller. All model fitting uses E01 training labels;
validation labels are read only to score already chosen actions. No exact
oracle/regret claim is inferred from maxima of noisy historical outcomes.
"""
from __future__ import annotations

from collections import Counter
import itertools
import json
from pathlib import Path
import time

import numpy as np

from paper_router.code.e03_features import vectorize, digest


DEFAULTS = dict(hash_dimensions=64, ridge_lambda=10.0, bootstrap_seed=42,
    bootstrap_samples=2000, repeats=[1, 2, 3], tie_atol=1e-12)
FACTORS = ('model', 'harness', 'skill', 'budget')


def orthonormal_span(raw, tolerance=1e-10):
    u, singular, _ = np.linalg.svd(raw, full_matrices=False)
    rank = int(np.sum(singular > tolerance * max(1.0, singular[0]))) if len(singular) else 0
    return u[:, :rank]


def action_bases(actions, action_factors):
    """Nested main-effect and pairwise spaces, defined on actual candidates.

    Columns are orthonormal under the empirical uniform action measure. No
    missing action is fabricated. On incomplete grids, estimability/rank and
    causal interaction interpretation require the caller's separate audit.
    """
    onehots = {}
    for factor in FACTORS:
        levels = sorted({str(action_factors[a][factor]) for a in actions})
        if len(levels) > 1:
            onehots[factor] = np.array([[float(str(action_factors[a][factor]) == level)
                for level in levels] for a in actions])
    main_raw = np.column_stack([np.ones(len(actions))] + list(onehots.values()))
    additive_unit = orthonormal_span(main_raw)
    pairs = []
    for left, right in itertools.combinations(onehots, 2):
        pairs.extend(onehots[left][:, i] * onehots[right][:, j]
            for i in range(onehots[left].shape[1]) for j in range(onehots[right].shape[1]))
    if pairs:
        raw = np.column_stack(pairs)
        residual = raw - additive_unit @ (additive_unit.T @ raw)
        pair_unit = orthonormal_span(residual)
        # Reorthogonalize after projection for stable near-zero singular spaces.
        pair_unit -= additive_unit @ (additive_unit.T @ pair_unit)
        pair_unit = orthonormal_span(pair_unit) if pair_unit.shape[1] else pair_unit
        joint_unit = np.column_stack([additive_unit, pair_unit])
    else:
        joint_unit = additive_unit.copy()
    scale = np.sqrt(len(actions))
    return additive_unit * scale, joint_unit * scale


def effective_df(squared_singular, action_dimensions, regularization):
    return float(action_dimensions * np.sum(squared_singular / (squared_singular + regularization)))


def matched_regularization(squared_singular, additive_dimensions, joint_dimensions, regularization):
    """Match training-design hat-matrix trace; labels are not an argument."""
    target = effective_df(squared_singular, additive_dimensions, regularization)
    if joint_dimensions == additive_dimensions:
        return float(regularization)
    low, high = float(regularization), max(float(regularization), 1.0)
    while effective_df(squared_singular, joint_dimensions, high) > target:
        high *= 2
    for _ in range(80):
        middle = (low + high) / 2
        if effective_df(squared_singular, joint_dimensions, middle) > target:
            low = middle
        else:
            high = middle
    return float((low + high) / 2)


def fit_ridge(x, quality, basis, regularization):
    """Minimize ||Y-X W B^T||_F²/A + lambda ||W||_F².

    B^T B = A I; all W entries, including intercepts, are penalized. This
    task-normalization convention is fixed, not divided by training size.
    """
    if regularization <= 0:
        raise ValueError('Positive regularization required')
    u, singular, vt = np.linalg.svd(x, full_matrices=False)
    targets = quality @ basis / quality.shape[1]
    coefficient = vt.T @ ((singular / (singular * singular + regularization))[:, None] * (u.T @ targets))
    return coefficient


def choose_predictions(predicted, preference, tolerance=1e-12):
    """Prefer train-quality ranking, then action ID, on numerical ties."""
    maxima = predicted.max(axis=1, keepdims=True)
    eligible = np.abs(predicted - maxima) <= tolerance
    return np.array([next(int(a) for a in preference if row[a]) for row in eligible])


def training_quality_preference(quality, actions, tolerance=1e-12):
    """Rank train means, resolving numerical ties by lexicographic action ID.

    Near-equal means can differ because averaging repeats and tasks associates
    floating-point additions differently. Build descending quality bands using
    each band's maximum as its anchor (not a chain of pairwise-close values),
    then order actions lexicographically inside each band. This uses the same
    absolute tolerance as predicted-score ties and never consults validation.
    """
    values = np.asarray(quality, dtype=float)
    if values.shape != (len(actions),) or not np.isfinite(values).all():
        raise ValueError('Expected one finite training quality per action')
    if tolerance < 0 or len(set(actions)) != len(actions):
        raise ValueError('Tie tolerance must be nonnegative and actions unique')
    ranked = sorted(range(len(actions)), key=lambda i: (-values[i], actions[i]))
    ordered, start = [], 0
    while start < len(ranked):
        anchor = values[ranked[start]]
        end = start + 1
        while end < len(ranked) and anchor - values[ranked[end]] <= tolerance:
            end += 1
        ordered.extend(sorted(ranked[start:end], key=lambda i: actions[i]))
        start = end
    return np.asarray(ordered, dtype=int)


def build_matrix(rows, actions, repeats):
    tasks = sorted({row['task_id'] for row in rows})
    position = {task: i for i, task in enumerate(tasks)}
    q = np.full((len(tasks), len(actions), len(repeats)), np.nan)
    groups = {}
    for row in rows:
        if not 0 <= float(row['score']) <= 1:
            raise ValueError('Quality must use the native [0,1] scale')
        index = (position[row['task_id']], actions.index(row['action']), repeats.index(row['repeat']))
        if np.isfinite(q[index]):
            raise ValueError('Duplicate task/action/repeat in learning portfolio')
        q[index] = row['score']
        if row['task_id'] in groups and groups[row['task_id']] != row['canonical_group']:
            raise ValueError('Inconsistent canonical group')
        groups[row['task_id']] = row['canonical_group']
    if not len(tasks) or not np.isfinite(q).all():
        raise ValueError('Incomplete planned learning matrix; do not filter by outcome')
    return q.mean(axis=2), tasks, [groups[t] for t in tasks]


def group_bootstrap_weights(groups, samples=2000, seed=42):
    unique = sorted(set(groups))
    if not unique:
        raise ValueError('No groups to bootstrap')
    index = {group: i for i, group in enumerate(unique)}
    incidence = np.zeros((len(unique), len(groups)))
    for i, group in enumerate(groups):
        incidence[index[group], i] = 1.0
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=samples)
    weights = counts @ incidence
    return weights / weights.sum(axis=1, keepdims=True)


def interval(values, weights):
    return np.quantile(weights @ values, [.025, .975]).tolist()


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def run_portfolio(name, rows, feature_bank, output_dir, protocol=None):
    """Evaluate one benchmark and one predeclared candidate portfolio.

    rows: benchmark/task_id/canonical_group/split/action/score/repeat, plus
    model/harness/skill/budget factor strings. Input and row ordering cannot
    influence selection. feature_bank keys are (benchmark, task_id).

    Returns {summary_rows, contrast_rows, coverage, paired_path, model_path}.
    Both saved files contain local per-task/fit artifacts, not raw prompts.
    """
    started = time.perf_counter()
    settings = dict(DEFAULTS)
    if protocol:
        settings.update({k: protocol[k] for k in DEFAULTS if k in protocol})
    if not rows or any(row['split'] not in ('train', 'validation') for row in rows):
        raise ValueError('Learning accepts nonempty train/validation rows only')
    benchmarks = {row['benchmark'] for row in rows}
    if len(benchmarks) != 1:
        raise ValueError('Fit each benchmark separately; no benchmark-ID predictor')
    benchmark = next(iter(benchmarks))
    actions = sorted({row['action'] for row in rows})
    factors = {}
    for row in rows:
        value = {factor: str(row[factor]) for factor in FACTORS}
        if row['action'] in factors and factors[row['action']] != value:
            raise ValueError('Action factor metadata changed within portfolio')
        factors[row['action']] = value
    train_rows = [row for row in rows if row['split'] == 'train']
    val_rows = [row for row in rows if row['split'] == 'validation']
    tq, train_tasks, train_groups = build_matrix(train_rows, actions, settings['repeats'])
    vq, val_tasks, val_groups = build_matrix(val_rows, actions, settings['repeats'])
    if set(train_tasks) & set(val_tasks) or set(train_groups) & set(val_groups):
        raise ValueError('Train/validation task-group leakage')
    missing = [task for task in train_tasks + val_tasks if not feature_bank.get((benchmark, task), '').strip()]
    coverage = dict(portfolio=name, benchmark=benchmark, actions=len(actions),
        train_tasks=len(train_tasks), train_groups=len(set(train_groups)),
        validation_tasks=len(val_tasks), validation_groups=len(set(val_groups)),
        missing_feature_tasks=len(missing), status='complete' if not missing else 'blocked_missing_task_text')
    if missing:
        return dict(summary_rows=[], contrast_rows=[], coverage=coverage, paired_path=None, model_path=None)
    x = vectorize([feature_bank[benchmark, task] for task in train_tasks], settings['hash_dimensions'])
    xv = vectorize([feature_bank[benchmark, task] for task in val_tasks], settings['hash_dimensions'])
    add_basis, joint_basis = action_bases(actions, factors)
    spectrum = np.linalg.svd(x, compute_uv=False) ** 2
    adjusted_lambda = matched_regularization(spectrum, add_basis.shape[1],
        joint_basis.shape[1], settings['ridge_lambda'])
    preference = training_quality_preference(tq.mean(axis=0), actions, settings['tie_atol'])
    fixed = int(preference[0])
    fitted, train_quality, val_quality, selected, predictions = {}, {}, {}, {}, {}
    train_quality['best_fixed'] = tq[:, fixed]
    val_quality['best_fixed'] = vq[:, fixed]
    selected['best_fixed'] = [actions[fixed]] * len(val_tasks)
    train_quality['uniform_random'] = tq.mean(axis=1)
    val_quality['uniform_random'] = vq.mean(axis=1)
    selected['uniform_random'] = None  # exact expected score; no random draw
    for method, basis, regularization in (
        ('additive', add_basis, settings['ridge_lambda']),
        ('joint', joint_basis, settings['ridge_lambda']),
        ('joint_df_matched', joint_basis, adjusted_lambda),
    ):
        fit_start = time.perf_counter()
        coefficient = fit_ridge(x, tq, basis, regularization)
        training_prediction = x @ coefficient @ basis.T
        fit_seconds = time.perf_counter() - fit_start
        prediction_start = time.perf_counter()
        prediction = xv @ coefficient @ basis.T
        chosen = choose_predictions(prediction, preference, settings['tie_atol'])
        prediction_seconds = time.perf_counter() - prediction_start
        train_chosen = choose_predictions(training_prediction, preference, settings['tie_atol'])
        train_quality[method] = tq[np.arange(len(tq)), train_chosen]
        val_quality[method] = vq[np.arange(len(vq)), chosen]
        selected[method] = [actions[i] for i in chosen]
        predictions[method] = prediction.tolist()
        fitted[method] = dict(coefficient=coefficient.tolist(), action_basis=basis.tolist(),
            action_dimensions=basis.shape[1], parameter_count=int(coefficient.size),
            task_dimensions=x.shape[1], ridge_lambda=float(regularization),
            effective_df=effective_df(spectrum, basis.shape[1], regularization),
            training_prediction_mse=float(np.mean((training_prediction - tq) ** 2)),
            validation_prediction_mse=float(np.mean((prediction - vq) ** 2)),
            fit_seconds=fit_seconds, validation_predict_and_select_seconds=prediction_seconds)
    weights = group_bootstrap_weights(val_groups, settings['bootstrap_samples'], settings['bootstrap_seed'])
    summary = []
    for method in val_quality:
        lower, upper = interval(val_quality[method], weights)
        summary.append(dict(portfolio=name, benchmark=benchmark, policy=method,
            train_tasks=len(tq), validation_tasks=len(vq), validation_groups=len(set(val_groups)),
            actions=len(actions), train_quality=float(train_quality[method].mean()),
            quality=float(val_quality[method].mean()), quality_ci_low=lower, quality_ci_high=upper,
            ridge_lambda=fitted[method]['ridge_lambda'] if method in fitted else None,
            parameters=fitted[method]['parameter_count'] if method in fitted else 0,
            effective_df=fitted[method]['effective_df'] if method in fitted else None,
            fixed_action=actions[fixed] if method == 'best_fixed' else '',
            unique_validation_actions=len(set(selected[method])) if selected[method] else len(actions)))
    contrasts = []
    for method, baseline in [('additive', 'best_fixed'), ('joint', 'best_fixed'),
        ('joint', 'additive'), ('joint_df_matched', 'additive'),
        ('joint_df_matched', 'best_fixed'), ('additive', 'uniform_random'), ('joint', 'uniform_random')]:
        delta = val_quality[method] - val_quality[baseline]
        lower, upper = interval(delta, weights)
        contrasts.append(dict(portfolio=name, benchmark=benchmark, policy=method, baseline=baseline,
            validation_tasks=len(vq), validation_groups=len(set(val_groups)),
            quality_delta_pp=float(delta.mean() * 100), quality_ci_low_pp=lower * 100,
            quality_ci_high_pp=upper * 100))
    key = digest(name.encode())[:16]
    paired_path = Path(output_dir) / 'learning' / f'{key}_paired.json'
    model_path = Path(output_dir) / 'learning' / f'{key}_model.json'
    _write(paired_path, dict(portfolio=name, benchmark=benchmark, actions=actions,
        validation_tasks=val_tasks, canonical_groups=val_groups, selected_actions=selected,
        observed_quality_per_task={method: values.tolist() for method, values in val_quality.items()},
        predicted_quality=predictions,
        interpretation='Validation actions chosen from task text and TRAIN-fitted coefficients only; stored scores are retrospective historical outcomes.'))
    _write(model_path, dict(portfolio=name, benchmark=benchmark, settings=settings,
        train_tasks=train_tasks, train_groups=train_groups, actions=actions, action_factors=factors,
        train_mean_quality=tq.mean(axis=0).tolist(), training_preference=[actions[i] for i in preference],
        train_feature_text_sha256=[digest(feature_bank[benchmark, task].encode()) for task in train_tasks],
        validation_feature_text_sha256=[digest(feature_bank[benchmark, task].encode()) for task in val_tasks],
        training_squared_singular_values=spectrum.tolist(), fitted=fitted,
        loss='SSE / number_of_actions + lambda * squared_Frobenius_norm(W); all coefficients penalized',
        quality_only=True, task_input_cost='local hashing only; no model or embedding requests',
        bootstrap_conditions='fixed fitted models and historical repeats, cluster resample validation tasks; no multiplicity correction',
        capacity_limit='joint has more parameters; effective-DF match controls total smoother trace only, not all aspects of model capacity',
        validation_used_for_tuning=False, test_outcomes_read=False,
        elapsed_seconds=time.perf_counter() - started))
    return dict(summary_rows=summary, contrast_rows=contrasts, coverage=coverage,
        paired_path=str(paired_path), model_path=str(model_path))
