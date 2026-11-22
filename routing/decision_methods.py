"""Development-only, training-frozen E02 decision references.

The inputs describe one benchmark and one paired, complete action set. Costs are
observed resource proxies supplied by the caller (e.g. target tokens / 1,000 or
observed calls), never automatically dollars or total compute. Selection uses
Q - cost_penalty * C. Action order breaks exact ties and must be frozen before
evaluating a validation partition.

The retrospective references select with other repeats' outcomes. Their cost is
ONLY the selected action's execution cost: it excludes acquisition of the labels
used to choose that action. They are neither deployable routers nor true oracles.
Cross-fitting removes direct held-out-repeat selection, but does not eliminate
selection noise or make independent-repeat assumptions universally valid.
"""
from __future__ import annotations

import numpy as np


def _matrix_pair(scores, costs):
    q = np.asarray(scores, dtype=float)
    c = np.asarray(costs, dtype=float)
    if q.ndim != 3 or q.shape != c.shape or min(q.shape) < 1:
        raise ValueError('Expected matching nonempty task x action x repeat arrays')
    if not np.isfinite(q).all() or not np.isfinite(c).all():
        raise ValueError('Incomplete or nonfinite scores/costs; missing cost is not zero')
    if (c < 0).any():
        raise ValueError('Costs must be nonnegative')
    return q, c


def _penalty(value):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError('cost_penalty must be finite and nonnegative')
    return value


def _evaluation(quality_per_repeat, cost_per_repeat, **extra):
    return dict(quality_per_repeat=quality_per_repeat,
                cost_per_repeat=cost_per_repeat,
                quality_per_task=quality_per_repeat.mean(axis=1),
                cost_per_task=cost_per_repeat.mean(axis=1), **extra)


def leave_one_task_out_priors(scores, costs):
    """Action means over other training tasks, excluding every own-task repeat."""
    q, c = _matrix_pair(scores, costs)
    if len(q) < 2:
        raise ValueError('At least two training tasks are required for LOO priors')
    tq, tc = q.mean(axis=2), c.mean(axis=2)
    return ((tq.sum(axis=0, keepdims=True) - tq) / (len(q) - 1),
            (tc.sum(axis=0, keepdims=True) - tc) / (len(q) - 1))


def crossfit_reference(scores, costs, *, prior_scores=None, prior_costs=None,
                       prior_repeats=2.0, cost_penalty=0.0):
    """Choose using remaining repeats plus a fixed-strength training prior.

    ``prior_scores`` and ``prior_costs`` are action means or task x action means.
    A validation call must use training-only priors. For calibration on training
    tasks, use ``leave_one_task_out_priors`` so the held-out repeat never enters
    its own prior. With ``prior_repeats=0`` this is the original raw cross-fit
    reference, with first-declared-action tie breaking.
    """
    q, c = _matrix_pair(scores, costs)
    n, a, r = q.shape
    if r < 2:
        raise ValueError('Cross-fitting requires at least two independent repeats')
    strength = float(prior_repeats)
    if not np.isfinite(strength) or strength < 0:
        raise ValueError('prior_repeats must be finite and nonnegative')
    penalty = _penalty(cost_penalty)
    if strength:
        if prior_scores is None or prior_costs is None:
            raise ValueError('Positive prior_repeats requires training-only priors')
        pq, pc = np.asarray(prior_scores, float), np.asarray(prior_costs, float)
        if pq.shape not in ((a,), (n, a)) or pc.shape != pq.shape:
            raise ValueError('Prior shape must be actions or task x actions')
        if not np.isfinite(pq).all() or not np.isfinite(pc).all() or (pc < 0).any():
            raise ValueError('Priors must be complete with nonnegative costs')
    else:
        pq = pc = np.zeros(a)
    choices = np.empty((n, r), dtype=int)
    selected_q, selected_c = np.empty((n, r)), np.empty((n, r))
    task_index = np.arange(n)
    for heldout in range(r):
        # Sum-minus-heldout also excludes held-out execution cost from selection.
        qhat = (q.sum(axis=2) - q[:, :, heldout] + strength * pq) / (r - 1 + strength)
        chat = (c.sum(axis=2) - c[:, :, heldout] + strength * pc) / (r - 1 + strength)
        choice = np.argmax(qhat - penalty * chat, axis=1)
        choices[:, heldout] = choice
        selected_q[:, heldout] = q[task_index, choice, heldout]
        selected_c[:, heldout] = c[task_index, choice, heldout]
    return _evaluation(selected_q, selected_c, choice_per_repeat=choices,
        prior_repeats=strength,
        unstable_choice_fraction=float(np.any(choices != choices[:, :1], axis=1).mean()))


def optimal_random_mixture(action_quality, action_cost, budget):
    """Maximize training mean quality with nonnegative weights and mean C <= B.

    There is one resource constraint plus sum(weights)=1, so an optimal feasible
    solution has at most two actions. Enumerating singles and boundary pairs is
    an exact small-action-space LP solver. It can validly use less than B; forcing
    equality would sometimes spend more without improving quality.
    """
    q, c = np.asarray(action_quality, float), np.asarray(action_cost, float)
    budget = float(budget)
    if q.ndim != 1 or q.shape != c.shape or not len(q):
        raise ValueError('Expected matching nonempty action vectors')
    if not np.isfinite(q).all() or not np.isfinite(c).all() or not np.isfinite(budget):
        raise ValueError('Mixture inputs must be finite')
    if (c < 0).any() or budget < 0:
        raise ValueError('Mixture costs and budget must be nonnegative')
    candidates = []
    for i in np.flatnonzero(c <= budget):
        weights = np.zeros(len(q)); weights[i] = 1.0
        candidates.append(weights)
    for i in range(len(q)):
        for j in range(i + 1, len(q)):
            if c[i] == c[j] or not min(c[i], c[j]) < budget < max(c[i], c[j]):
                continue
            wi = (c[j] - budget) / (c[j] - c[i])
            weights = np.zeros(len(q)); weights[i], weights[j] = wi, 1.0 - wi
            candidates.append(weights)
    if not candidates:
        return dict(status='infeasible', reason='training reference budget is below every fixed-action mean cost',
                    budget=budget, minimum_action_cost=float(c.min()))
    # Prefer lower resource use for a quality tie, then frozen enumeration order.
    weights = max(candidates, key=lambda w: (float(w @ q), -float(w @ c)))
    return dict(status='available', weights=weights, budget=budget,
                train_quality=float(weights @ q), train_cost=float(weights @ c))


def evaluate_three_references(train_scores, train_costs, validation_scores,
                              validation_costs, *, action_ids=None,
                              cost_penalty=0.0, prior_repeats=2.0):
    """Fit on train; return paired validation outcomes and raw sensitivity.

    The random mixture is fitted to the training LOO-reference cost budget, not
    the validation reference cost. Its held-out mean cost can therefore differ.
    This is training-budget matching, not guaranteed validation-cost equality.

    The fixed policy maximizes training Q-lambda*C. Lambda and prior strength must
    be declared before examining validation outcomes; changing them creates a
    sensitivity analysis rather than a validation-selected primary estimate.
    """
    tq, tc = _matrix_pair(train_scores, train_costs)
    vq, vc = _matrix_pair(validation_scores, validation_costs)
    if tq.shape[1] != vq.shape[1]:
        raise ValueError('Train and validation must have the same action set')
    penalty = _penalty(cost_penalty)
    names = list(action_ids) if action_ids is not None else [str(i) for i in range(tq.shape[1])]
    if len(names) != tq.shape[1] or len(set(names)) != len(names):
        raise ValueError('action_ids must uniquely label every action')
    mean_q, mean_c = tq.mean(axis=(0, 2)), tc.mean(axis=(0, 2))
    fixed = int(np.argmax(mean_q - penalty * mean_c))
    loo_q, loo_c = leave_one_task_out_priors(tq, tc)
    train_reference = crossfit_reference(tq, tc, prior_scores=loo_q, prior_costs=loo_c,
        prior_repeats=prior_repeats, cost_penalty=penalty)
    reference = crossfit_reference(vq, vc, prior_scores=mean_q, prior_costs=mean_c,
        prior_repeats=prior_repeats, cost_penalty=penalty)
    train_raw = crossfit_reference(tq, tc, prior_repeats=0, cost_penalty=penalty)
    raw = crossfit_reference(vq, vc, prior_repeats=0, cost_penalty=penalty)
    budget = float(train_reference['cost_per_task'].mean())
    mixture = optimal_random_mixture(mean_q, mean_c, budget)
    rows = dict(best_fixed=_evaluation(vq[:, fixed, :], vc[:, fixed, :],
        fixed_action=names[fixed], fixed_action_index=fixed,
        choice_per_repeat=np.full((len(vq), vq.shape[2]), fixed, dtype=int),
        train_quality=float(mean_q[fixed]), train_cost=float(mean_c[fixed])))
    if mixture['status'] == 'available':
        w = mixture['weights']
        rows['cost_matched_random'] = _evaluation(
            np.einsum('tar,a->tr', vq, w), np.einsum('tar,a->tr', vc, w),
            mixture_weights=w, train_quality=mixture['train_quality'],
            train_cost=mixture['train_cost'])
    for name, row, tr in (('conservative_reference', reference, train_reference),
                          ('raw_crossfit_sensitivity', raw, train_raw)):
        row['train_quality'] = float(tr['quality_per_task'].mean())
        row['train_cost'] = float(tr['cost_per_task'].mean())
        rows[name] = row
    return dict(rows=rows, action_ids=names, cost_penalty=penalty,
        prior_repeats=float(prior_repeats), train_reference_budget=budget,
        train_action_quality=mean_q, train_action_cost=mean_c,
        mixture_status=mixture['status'], mixture_reason=mixture.get('reason'),
        budget_matching='training LOO-reference mean resource cost; validation cost can differ',
        reference_cost_scope='selected execution only; label acquisition excluded',
        exact_tie_rule='first action in predeclared action_ids order')
