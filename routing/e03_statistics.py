"""Paired, task-group uncertainty for the frozen E03 development contrasts.

Four cells have order 00, 10, 01, 11. Each task contributes its mean over the
three historical executions, then groups are sampled together across cells.
The confidence interval is conditional on these executions; it does not treat
same-seed repeats as independent trials or recover missing resource usage.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np


def paired_difference(values, groups, *, bootstrap_samples=2000, seed=42):
    """Return task-weighted mean and percentile group-bootstrap CI, in input units.

    Draw G groups with replacement from G distinct groups, retaining every task
    in each drawn group. Unequal group sizes therefore change the denominator
    on each draw. Group means are not averaged with equal weights. Input order
    does not alter the random draws or arithmetic order.
    """
    values = list(values)
    groups = list(groups)
    if not values or len(values) != len(groups):
        raise ValueError('Expected nonempty paired values and groups')
    if (not isinstance(bootstrap_samples, Integral)
            or isinstance(bootstrap_samples, bool) or bootstrap_samples < 1):
        raise ValueError('bootstrap_samples must be a positive integer')
    if any(not isinstance(g, str) or not g for g in groups):
        raise ValueError('Canonical groups must be nonempty strings')
    if any(not isinstance(v, Real) or not math.isfinite(v) for v in values):
        raise ValueError('Differences must be finite numeric values')
    grouped = {}
    for value, group in zip(values, groups):
        grouped.setdefault(group, []).append(float(value))
    keys = sorted(grouped)
    counts = np.array([len(grouped[g]) for g in keys], dtype=float)
    sums = np.array([math.fsum(sorted(grouped[g])) for g in keys])
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)),
                            size=int(bootstrap_samples))
    boot = (draws @ sums) / (draws @ counts)
    lo, hi = np.quantile(boot, [.025, .975])
    return dict(mean=float(math.fsum(sorted(map(float, values))) / len(values)),
                ci_low=float(lo), ci_high=float(hi))


def _resource(value, field):
    if value is None:
        return None
    if (not isinstance(value, Real) or not math.isfinite(value) or value < 0):
        raise ValueError(f'{field} must be a nonnegative finite number or null')
    return float(value)


def paired_interaction(rows, cells, *, bootstrap_samples=2000, seed=42):
    """Evaluate a complete four-cell x three-repeat matrix on every input task.

    Other action rows may be supplied: their task IDs still define the expected
    task set, so a missing entire task in the selected cells cannot silently
    disappear. A missing resource anywhere blocks that resource's aggregate
    contrast, while quality and complete individual resource cells are retained.
    """
    rows = list(rows)
    cells = list(cells)
    if len(cells) != 4 or len(set(cells)) != 4:
        raise ValueError('Expected four distinct actions in 00,10,01,11 order')
    if not rows:
        raise ValueError('Expected nonempty rows')
    if any(not isinstance(a, str) or not a for a in cells):
        raise ValueError('Action IDs must be nonempty strings')
    for field in ('benchmark', 'split'):
        seen = {r[field] for r in rows if field in r}
        if len(seen) > 1:
            raise ValueError(f'Caller must select one {field}')
    groups = {}
    selected = {}
    for row in rows:
        task, group = row['task_id'], row['canonical_group']
        if (not isinstance(task, str) or not task or not isinstance(group, str)
                or not group):
            raise ValueError('Task and canonical group IDs must be nonempty strings')
        if task in groups and groups[task] != group:
            raise ValueError('Canonical group differs across rows of one task')
        groups[task] = group
        if row['action'] not in cells:
            continue
        repeat = row['repeat']
        if (not isinstance(repeat, Integral) or isinstance(repeat, bool)
                or repeat not in (1, 2, 3)):
            raise ValueError('Expected historical repeats 1, 2, 3')
        key = (task, row['action'], repeat)
        if key in selected:
            raise ValueError('Duplicate task/action/repeat')
        score = row['score']
        if (not isinstance(score, Real) or not math.isfinite(score)
                or not 0 <= score <= 1):
            raise ValueError('Score must be finite on the [0,1] scale')
        selected[key] = (float(score),
                         _resource(row.get('observed_tokens'), 'observed_tokens'),
                         _resource(row.get('observed_calls'), 'observed_calls'))
    tasks = sorted(groups)
    if len(selected) != len(tasks) * 4 * 3:
        raise ValueError('Incomplete planned task x four cells x three repeats matrix')
    # Counting plus distinct validated keys suffices for completeness; iterate
    # the explicit Cartesian product as a second guard and stable output order.
    per_task = []
    missing = {'tokens': 0, 'calls': 0}
    suffixes = ('00', '10', '01', '11')
    for task in tasks:
        item = dict(task_id=task, canonical_group=groups[task])
        for suffix, action in zip(suffixes, cells):
            observations = [selected[task, action, repeat] for repeat in (1, 2, 3)]
            item['q' + suffix] = math.fsum(o[0] for o in observations) / 3
            for field, column in (('tokens', 1), ('calls', 2)):
                absent = sum(o[column] is None for o in observations)
                missing[field] += absent
                item[field + suffix] = (None if absent else
                                         math.fsum(o[column] for o in observations) / 3)
        item['interaction_quality'] = (
            item['q11'] - item['q01'] - item['q10'] + item['q00'])
        for field in ('tokens', 'calls'):
            item[field + '_interaction'] = (None if any(
                item[field + suffix] is None for suffix in suffixes) else
                item[field + '11'] - item[field + '01']
                - item[field + '10'] + item[field + '00'])
        per_task.append(item)
    task_groups = [groups[t] for t in tasks]
    quality = {s: math.fsum(p['q' + s] for p in per_task) / len(tasks)
               for s in suffixes}
    effect = paired_difference([p['interaction_quality'] for p in per_task],
                               task_groups, bootstrap_samples=bootstrap_samples, seed=seed)
    summary = dict(n_tasks=len(tasks), n_groups=len(set(task_groups)), n_repeats=3,
                   cells=cells, **{'quality_' + s: quality[s] for s in suffixes},
                   first_effect_at_second0_pp=100 * (quality['10'] - quality['00']),
                   first_effect_at_second1_pp=100 * (quality['11'] - quality['01']),
                   second_effect_at_first0_pp=100 * (quality['01'] - quality['00']),
                   second_effect_at_first1_pp=100 * (quality['11'] - quality['10']),
                   interaction_pp=100 * effect['mean'],
                   ci_low_pp=100 * effect['ci_low'], ci_high_pp=100 * effect['ci_high'])
    for field in ('tokens', 'calls'):
        summary[field + '_missing_records'] = missing[field]
        for suffix in suffixes:
            summary[field + '_' + suffix] = (None if missing[field] else
                math.fsum(p[field + suffix] for p in per_task) / len(tasks))
        resource = (None if missing[field] else paired_difference(
            [p[field + '_interaction'] for p in per_task], task_groups,
            bootstrap_samples=bootstrap_samples, seed=seed))
        for target, source in (('interaction', 'mean'), ('ci_low', 'ci_low'),
                               ('ci_high', 'ci_high')):
            summary[field + '_' + target] = None if resource is None else resource[source]
    return summary, per_task
