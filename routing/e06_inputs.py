"""Legal evidence subsets for fixed-probe k=0,1,2,3 restart evaluation.

Every final action must be a different execution configuration from the fixed
Qwen / NoSkill / H1 / Default probe. Task outcomes never enter aggregation.
Default is not a synonym for a sweep's Medium budget.
"""
from __future__ import annotations

from itertools import permutations

import numpy as np

from paper_router.code.e03_features import vectorize
from paper_router.code.e04_inputs import partition
from paper_router.code.e05_features import RESOURCE_FEATURES, TELEMETRY_FEATURES, feature_registry


PROBE_ACTION = 'Qwen|H1|no_skill|Default'
SUBSETS = ((), (1,), (2,), (3,), (1, 2), (1, 3), (2, 3), (1, 2, 3))
PERMUTATIONS = tuple(permutations((1, 2, 3)))


def _finite_nonnegative(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_)) and np.isfinite(value) and value >= 0)


def _known_sum(values, empty_value=0.0):
    values = list(values)
    if not values:
        return float(empty_value)
    return float(sum(values)) if all(_finite_nonnegative(v) for v in values) else float('nan')


def feature_schema(resource_keys=None, telemetry_keys=None):
    resources = list(RESOURCE_FEATURES if resource_keys is None else resource_keys)
    telemetry = list(TELEMETRY_FEATURES if telemetry_keys is None else telemetry_keys)
    if resources != list(RESOURCE_FEATURES) or telemetry != list(TELEMETRY_FEATURES):
        raise ValueError('E06 freezes all five resource and fifteen telemetry features in registry order')
    source = feature_registry()
    by_name = {entry['name']: entry for entry in source['features']}
    names = ['task_'+str(i) for i in range(69)] + ['evidence.k_div_3']
    for group, keys in [('resource', resources), ('telemetry', telemetry)]:
        for key in keys:
            names.extend(group+'.'+key+'.'+stat for stat in ('mean', 'std', 'availability'))
    names += ['resource.'+key+'.log1p_sum' for key in resources]
    return dict(version='e06-subset-evidence-v1', feature_names=names, dimensions=len(names),
        resource_keys=resources, telemetry_keys=telemetry,
        single_transforms={key: by_name[key]['recommended_transform'] for key in resources+telemetry},
        aggregation='Population mean/std over observed transformed values; availability=count observed/k',
        resource_sum='log1p of raw sum only if every selected observation is measured',
        k0='k/3=0; mean/std unavailable; availability=0; all resource sums and execution probe cost are exactly zero.',
        prohibited='No score, correctness, evaluator/gold, repeat ID, task ID or unselected observation is a feature')


def _aggregate(task_vector, probes, schema):
    if len(probes) not in range(4):
        raise ValueError('E06 accepts between zero and three single-probe observations')
    values = list(np.asarray(task_vector, dtype=float)) + [len(probes)/3.0]
    for group, keys in [('resource_features', schema['resource_keys']), ('telemetry_features', schema['telemetry_keys'])]:
        for key in keys:
            observed = []
            for probe in probes:
                value = probe[group].get(key)
                if value is not None and not _finite_nonnegative(value):
                    raise ValueError('Legal probe features must be nonnegative numbers or None: '+key)
                if value is not None:
                    observed.append(np.log1p(value) if schema['single_transforms'][key]=='log1p' else float(value))
            values += [float(np.mean(observed)) if observed else np.nan,
                float(np.std(observed)) if observed else np.nan,
                len(observed)/len(probes) if probes else 0.0]
    for key in schema['resource_keys']:
        total = _known_sum([probe['resource_features'].get(key) for probe in probes], empty_value=0.0)
        values.append(float(np.log1p(total)) if np.isfinite(total) else np.nan)
    return np.asarray(values, dtype=float)


def evidence_features(text, probes, schema=None):
    """Aggregate only the supplied zero-to-three legal observations for routing."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('A nonempty legal task text is required')
    return _aggregate(vectorize([text])[0], list(probes), schema or feature_schema())


def build_evidence_states(portfolio, text_bank, probe_bank, probe_rows, split,
                          resource_keys=None, telemetry_keys=None):
    """Construct all eight unique subsets per task with outcome-independent X.

    Quality/cost supervision uses all three repeats of each different final
    action. Those rows are separately recorded executions from a different
    configuration; stochastic independence is not established. No synthetic
    continuation state or additional outcome is manufactured.
    """
    base = partition(portfolio, text_bank, split)
    if PROBE_ACTION in base['actions']:
        raise ValueError('Remove the exact fixed-probe action before building the E06 candidate set')
    schema = feature_schema(resource_keys, telemetry_keys)
    benchmark = portfolio['manifest']['benchmark']
    source_lookup = {(row['task_id'], row['action'], row['repeat']): row
        for row in portfolio['rows'] if row['split']==split}
    task_vectors = vectorize(base['texts'])
    features = []; tasks = []; groups = []; subsets = []; ks = []; sources = []
    probe_tokens = []; probe_calls = []
    for i, task in enumerate(base['tasks']):
        observations = {repeat: probe_bank[benchmark, task, repeat] for repeat in (1, 2, 3)}
        rows = {repeat: probe_rows[benchmark, task, repeat] for repeat in (1, 2, 3)}
        for repeat, row in rows.items():
            assert row['split']==split and row['canonical_group']==base['groups'][i]
            assert row['action']==PROBE_ACTION, 'Incorrect probe execution action'
        restart_sources = {source_lookup[task, action, repeat]['source']
            for action in base['actions'] for repeat in (1, 2, 3)}
        assert not restart_sources & {row['source'] for row in rows.values()}, 'Probe execution reused as a final outcome'
        for subset in SUBSETS:
            selected = [observations[repeat] for repeat in subset]
            features.append(_aggregate(task_vectors[i], selected, schema))
            tasks.append(task); groups.append(base['groups'][i]); subsets.append(list(subset)); ks.append(len(subset))
            probe_tokens.append(_known_sum(rows[repeat].get('observed_tokens') for repeat in subset))
            probe_calls.append(_known_sum(rows[repeat].get('observed_calls') for repeat in subset))
            sources.append(dict(probe_sources=[rows[repeat]['source'] for repeat in subset],
                probe_sha256=[rows[repeat]['source_sha256'] for repeat in subset],
                final_repeats=[1, 2, 3], final_configuration_differs_from_probe=True))
    return dict(features=np.asarray(features), quality=np.repeat(base['quality'], 8, axis=0),
        tokens=np.repeat(base['tokens'], 8, axis=0), calls=np.repeat(base['calls'], 8, axis=0),
        actions=base['actions'], task_ids=tasks, groups=groups, subsets=subsets, k=np.asarray(ks),
        probe_tokens=np.asarray(probe_tokens), probe_calls=np.asarray(probe_calls),
        feature_names=schema['feature_names'], feature_schema=schema, sources=sources,
        texts=[text_bank[benchmark, task] for task in tasks], unique_tasks=base['tasks'], base=base,
        training_subset_weighting='Each task has total weight one; each k has weight 1/4, then evenly divide among its subsets',
        no_probe_outcome_in_features=True)


def select_state_rows(state, indices):
    """Subset an evidence state table while retaining its task-level metadata."""
    indices = np.asarray(indices, dtype=int)
    n = len(state['task_ids']); out = dict(state)
    row_fields = ('features', 'quality', 'tokens', 'calls', 'task_ids', 'groups', 'subsets', 'k',
        'probe_tokens', 'probe_calls', 'sources', 'texts')
    for name in row_fields:
        value = state[name]
        if len(value) != n:
            raise ValueError('Inconsistent evidence state row count: '+name)
        out[name] = value[indices] if isinstance(value, np.ndarray) else [value[i] for i in indices]
    selected_tasks = set(out['task_ids'])
    out['unique_tasks'] = [task for task in state['unique_tasks'] if task in selected_tasks]
    out['state_indices'] = indices.tolist()
    return out


def prefix_views(state):
    """Six nested repeat-order prefixes per task and k, reusing subset states.

    k=0 and k=3 each reuse the same state six times. This is an order/rotation
    sensitivity view, not six independent tasks, runs or new model responses.
    """
    lookup = {(task, tuple(subset)): index for index, (task, subset)
        in enumerate(zip(state['task_ids'], state['subsets']))}
    if len(lookup) != len(state['task_ids']):
        raise ValueError('Duplicate task/subset state')
    result = {}
    for k in range(4):
        indices = []; orders = []
        for task in state['unique_tasks']:
            for order in PERMUTATIONS:
                indices.append(lookup[task, tuple(sorted(order[:k]))])
                orders.append(list(order))
        view = select_state_rows(state, indices)
        view['permutations'] = orders
        view['prefix_k'] = k
        view['interpretation'] = 'Six nested-prefix orderings of the same three historical probes; average within original task'
        result[k] = view
    return result
