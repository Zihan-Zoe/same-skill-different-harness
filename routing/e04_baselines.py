"""TRAIN-only plans for all fourteen required comparison definitions."""
import numpy as np
from paper_router.code.e03_learning import training_quality_preference


def best_index(train, indices, tolerance):
    actions = train['actions']
    order = training_quality_preference(train['quality'][:, indices].mean(axis=0),
                                       [actions[i] for i in indices], tolerance)
    return int(indices[int(order[0])])


def plan_fixed(train, scope, roster, tolerance=1e-12):
    actions, factors = train['actions'], train['action_factors']
    default = 'Medium' if scope == 'qwen_budget' else 'Default'
    plans = []
    for recipe in roster['strategies']:
        policy = recipe['id']
        if policy in ('additive', 'joint', 'joint_df_matched'): continue
        base = dict(policy=policy, model='', status='available', reason='', choice=None, weights=None)
        if policy in ('best_fixed', 'best_fixed_h1_h2'):
            indices = [i for i, a in enumerate(actions) if policy == 'best_fixed' or factors[a]['harness'] in ('H1', 'H2')]
            base['choice'] = best_index(train, indices, tolerance)
        elif policy == 'uniform_random':
            base['weights'] = [1 / len(actions)] * len(actions)
        elif policy == 'max_train_observed_tokens_fixed':
            if np.isfinite(train['tokens']).all():
                base['choice'] = int(training_quality_preference(train['tokens'].mean(axis=0), actions, tolerance)[0])
            else:
                base.update(status='unavailable', reason='incomplete TRAIN tokens in full candidate set; no fallback')
        elif recipe.get('per_model'):
            for model in sorted({factors[a]['model'] for a in actions}):
                budget = recipe.get('budget', 'Default' if recipe['harness'] == 'H3' else default)
                requested = dict(model=model, skill=recipe['skill'], harness=recipe['harness'], budget=budget)
                indices = [i for i, a in enumerate(actions) if all(factors[a][k] == v for k, v in requested.items())]
                if len(indices) > 1: raise ValueError('Ambiguous fixed recipe')
                plans.append(dict(base, model=model, choice=indices[0] if indices else None,
                    status='available' if indices else 'unavailable', requested=requested,
                    reason='' if indices else 'exact recipe absent; Default is not Medium/High and H3 sweep is unmeasured'))
            continue
        else:
            raise ValueError('Unimplemented required policy: ' + policy)
        plans.append(base)
    return plans


def quality_or_resource(matrix, choices=None, weights=None):
    """NaN costs propagate for selected actions; unselected missing costs do not."""
    if choices is not None:
        return matrix[np.arange(len(matrix)), np.asarray(choices, dtype=int)]
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (matrix.shape[1],) or (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError('Invalid analytic mixture weights')
    used = weights > 0
    return matrix[:, used] @ weights[used]
