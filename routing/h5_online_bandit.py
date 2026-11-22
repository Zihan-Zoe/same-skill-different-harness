"""H5 source-only LinUCB: offline replay simulation of online bandit learning.

The replay environment holds the historical four-action outcome matrix, but
reveals exactly the chosen action's reward to ``LinUCB.observe``. This is not a
claim of new online model execution or RL improvement on an untouched test set.
Hyperparameters, normalization, and policy updates use source TRAIN only. All
repeats/actions of a task must carry the same canonical group ID. Evaluation
calls ``predict`` with contexts only and never updates the policy.

H1 is an already-paid diagnostic probe. Reusing it executes no second harness;
other actions restart an independent H0/H2/H3 execution. The caller must add
probe and restart costs, and keep privileged H4 outside this action space.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from itertools import product

import numpy as np


ACTIONS = ('keep_H1', 'restart_H0', 'restart_H2', 'restart_H3')
ALPHAS = (0.1, 1.0)
RIDGES = (1.0, 10.0)
PASSES = (1, 3)
VERSION = 'h5-linucb-source-replay-v1'


def _array(x):
    value = np.asarray(x, dtype=float)
    if value.ndim != 2 or value.shape[1] == 0:
        raise ValueError('Contexts must be a nonempty-feature 2D numeric matrix')
    return value


def fit_preprocessor(x):
    """Fit finite-value imputation and scaling on this fit's TRAIN rows only."""
    x = _array(x)
    if not len(x):
        raise ValueError('No source TRAIN contexts')
    finite = np.isfinite(x)
    medians = np.array([np.median(x[finite[:, j], j]) if finite[:, j].any() else 0.
                        for j in range(x.shape[1])])
    filled = np.where(finite, x, medians)
    mean = filled.mean(axis=0)
    scale = filled.std(axis=0)
    scale[scale < 1e-10] = 1.
    return dict(medians=medians.tolist(), mean=mean.tolist(), scale=scale.tolist(),
                missing_columns=np.flatnonzero(~finite.all(axis=0)).tolist(),
                n_features=x.shape[1], fit_rows=len(x))


def transform(preprocessor, x):
    x = _array(x)
    if x.shape[1] != preprocessor['n_features']:
        raise ValueError('Context feature schema changed')
    finite = np.isfinite(x)
    filled = np.where(finite, x, np.asarray(preprocessor['medians']))
    z = (filled - np.asarray(preprocessor['mean'])) / np.asarray(preprocessor['scale'])
    # Explicit missingness is fitted to a source-only feature roster.
    missing = (~finite[:, preprocessor['missing_columns']]).astype(float)
    return np.column_stack((np.ones(len(x)), z, missing))


class LinUCB:
    """Disjoint linear contextual bandit with a selected-reward update hook.

    ``act`` cannot accept an outcome matrix or reward. ``observe`` updates only
    one arm after its real/source-simulated terminal feedback becomes available.
    Evaluation should call ``act(..., explore=False)`` and omit ``observe``.
    """

    def __init__(self, dimension, alpha=0.1, ridge=1.0):
        if dimension < 1 or not np.isfinite(alpha) or alpha < 0 or not np.isfinite(ridge) or ridge <= 0:
            raise ValueError('Invalid LinUCB dimension, alpha, or ridge')
        self.dimension, self.alpha, self.ridge = int(dimension), float(alpha), float(ridge)
        self.inverse = np.repeat((np.eye(dimension) / ridge)[None, :, :], len(ACTIONS), axis=0)
        self.b = np.zeros((len(ACTIONS), dimension))
        self.pulls = np.zeros(len(ACTIONS), dtype=int)

    def _context(self, context):
        x = np.asarray(context, dtype=float)
        if x.shape != (self.dimension,) or not np.isfinite(x).all():
            raise ValueError('Preprocessed context has invalid shape or values')
        return x

    def values(self, context, explore=False):
        x = self._context(context)
        projected = self.inverse @ x
        values = np.einsum('ad,ad->a', self.b, projected)
        if explore:
            values = values + self.alpha * np.sqrt(np.maximum(projected @ x, 0.))
        return values

    def act(self, context, explore=True):
        return int(np.argmax(self.values(context, explore=explore)))

    def observe(self, context, action, reward):
        x = self._context(context)
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or not 0 <= action < len(ACTIONS):
            raise ValueError('Unknown selected action')
        if not np.isscalar(reward) or not np.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError('Selected terminal reward must be finite and in [0, 1]')
        v = self.inverse[action] @ x
        self.inverse[action] -= np.outer(v, v) / (1. + x @ v)
        self.b[action] += float(reward) * x
        self.pulls[action] += 1

    def to_state(self):
        return dict(dimension=self.dimension, alpha=self.alpha, ridge=self.ridge,
                    inverse=self.inverse.tolist(), b=self.b.tolist(), pulls=self.pulls.tolist(),
                    action_order=list(ACTIONS))

    @classmethod
    def from_state(cls, state):
        if tuple(state['action_order']) != ACTIONS:
            raise ValueError('Serialized action order changed')
        obj = cls(state['dimension'], state['alpha'], state['ridge'])
        inverse, b, pulls = np.asarray(state['inverse'], float), np.asarray(state['b'], float), np.asarray(state['pulls'], int)
        if inverse.shape != obj.inverse.shape or b.shape != obj.b.shape or pulls.shape != obj.pulls.shape:
            raise ValueError('Serialized state has invalid dimensions')
        if not np.isfinite(inverse).all() or not np.isfinite(b).all() or (pulls < 0).any():
            raise ValueError('Serialized state has invalid values')
        obj.inverse, obj.b, obj.pulls = inverse.copy(), b.copy(), pulls.copy()
        return obj


def _replay_fit(x, y, config, seed):
    """TRAIN replay exposes one chosen reward per interaction, never best-arm labels."""
    preprocessing = fit_preprocessor(x)
    z = transform(preprocessing, x)
    learner = LinUCB(z.shape[1], alpha=config['alpha'], ridge=config['ridge'])
    rng = np.random.default_rng(seed)
    curve, cumulative, interactions = [], 0., 0
    for epoch in range(config['passes']):
        reward_sum = 0.
        for row in rng.permutation(len(z)):
            action = learner.act(z[row], explore=True)
            reward = float(y[row, action])  # The only source-outcome query in training.
            learner.observe(z[row], action, reward)
            reward_sum += reward
            cumulative += reward
            interactions += 1
        curve.append(dict(pass_index=epoch + 1, interactions=interactions,
                          mean_selected_reward=reward_sum / len(z),
                          cumulative_mean_selected_reward=cumulative / interactions,
                          action_pulls=learner.pulls.tolist()))
    return dict(preprocessing=preprocessing, model_state=learner.to_state(), learning_curve=curve)


def predict(fit, x):
    """Frozen per-task greedy actions; no labels accepted and no model updates."""
    learner = LinUCB.from_state(fit['model_state'])
    z = transform(fit['preprocessing'], x)
    weights = np.einsum('aij,aj->ai', learner.inverse, learner.b)
    return np.argmax(z @ weights.T, axis=1)


def _group_folds(groups, seed):
    names = sorted(set(groups), key=lambda g: hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest())
    k = min(3, len(names))
    if k < 2:
        return []
    assigned = {name: i % k for i, name in enumerate(names)}
    folds = []
    for fold in range(k):
        valid = np.array([assigned[g] == fold for g in groups])
        train = ~valid
        folds.append((np.flatnonzero(train), np.flatnonzero(valid)))
    return folds


def fit_select(x, y, groups, seed=42):
    """Select a LinUCB configuration by grouped source-TRAIN CV, then refit.

    ``y`` is the source-only four-action historical reward matrix in ``ACTIONS``
    order. Tuning maximizes held-out source mean terminal quality, not cost.
    Exact ties prefer fewer replay passes, stronger ridge, then lower alpha.
    With fewer than two canonical groups, use a predeclared configuration and
    report tuning as unavailable. No development/test contexts or labels enter.
    """
    x, y = _array(x), np.asarray(y, dtype=float)
    groups = [str(group) for group in groups]
    if y.shape != (len(x), len(ACTIONS)) or len(groups) != len(x) or not len(x):
        raise ValueError('Source contexts, four-arm outcomes, and group IDs must align')
    if not np.isfinite(y).all() or (y < 0).any() or (y > 1).any():
        raise ValueError('Source action matrix must be complete and within [0, 1]')
    folds = _group_folds(groups, seed)
    candidates, fold_audit = [], []
    for i, (train, valid) in enumerate(folds):
        tg, vg = sorted({groups[j] for j in train}), sorted({groups[j] for j in valid})
        if set(tg) & set(vg):
            raise AssertionError('A task/repeat group crossed inner validation')
        fold_audit.append(dict(fold=i, train_groups=tg, validation_groups=vg,
                               train_rows=len(train), validation_rows=len(valid),
                               preprocessing_fit='inner_train_only', validation_updates=0))
    for alpha, ridge, passes in product(ALPHAS, RIDGES, PASSES):
        config = dict(alpha=alpha, ridge=ridge, passes=passes)
        fold_values, selected_sum, rows = [], 0., 0
        for i, (train, valid) in enumerate(folds):
            local = _replay_fit(x[train], y[train], config, seed + 1009 * (i + 1))
            actions = predict(local, x[valid])
            # Outcomes are inspected only after the frozen fold decisions exist.
            quality = y[valid, actions]
            selected_sum += float(quality.sum())
            rows += len(valid)
            fold_values.append(float(quality.mean()))
        candidates.append(dict(**config, source_oof_quality=selected_sum / rows if rows else None,
                               fold_quality=fold_values))
    if folds:
        selected = max(candidates, key=lambda c: (c['source_oof_quality'], -c['passes'], c['ridge'], -c['alpha']))
    else:
        selected = next(c for c in candidates if (c['alpha'], c['ridge'], c['passes']) == (0.1, 10., 1))
    config = {key: selected[key] for key in ('alpha', 'ridge', 'passes')}
    result = _replay_fit(x, y, config, seed)
    result.update(version=VERSION, seed=int(seed), selected_config=config,
                  tuning_audit=dict(status='grouped_source_train_cv' if folds else 'insufficient_groups_fixed_fallback',
                    source_rows=len(x), source_groups=len(set(groups)), folds=fold_audit, candidates=candidates,
                    selected_source_oof_quality=selected['source_oof_quality'],
                    criterion='maximum source OOF terminal quality; ties fewer passes, stronger ridge, lower alpha',
                    target_labels_accepted=False, target_updates=0,
                    learning_semantics='offline replay simulation; one selected source reward per interaction'),
                  action_order=list(ACTIONS))
    result['source_predictions'] = predict(result, x).tolist()
    return result


def observe_online(fit, context, action, reward):
    """Return an updated copy using newly obtained external terminal feedback.

    This explicit deployment hook must not be called with DEV/test gold during
    frozen comparison. Normalization stays frozen to the source-training fit.
    """
    updated = deepcopy(fit)
    learner = LinUCB.from_state(updated['model_state'])
    z = transform(updated['preprocessing'], np.asarray(context, float).reshape(1, -1))[0]
    learner.observe(z, action, reward)
    updated['model_state'] = learner.to_state()
    updated['online_updates'] = int(updated.get('online_updates', 0)) + 1
    return updated
