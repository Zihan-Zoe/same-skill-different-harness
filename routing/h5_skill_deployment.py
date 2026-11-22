"""Callback-based H5 and fixed-H2/High skill retrieval deployment interfaces.

No LLM client, GPU runner, outcome scorer, or implicit policy update is created.
The caller supplies execution callbacks and externally records terminal feedback
if a later explicit ``h5_online_bandit.observe_online`` update is desired.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from paper_router.code.e03_features import vectorize
from paper_router.code.e05_features import (
    RESOURCE_FEATURES, TELEMETRY_FEATURES, feature_registry, features_from_visible,
)
from paper_router.code import h5_online_bandit as bandit
from paper_router.code import h2_high_skill_retrieval as retrieval


HARNESS = ('H1', 'H0', 'H2', 'H3')
TEXT_DIMENSIONS = 16


def _load(value):
    if isinstance(value, dict):
        return deepcopy(value)
    path = Path(value)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        return json.load(stream)


def _h5_fit(value):
    fit = _load(value)
    bandit.LinUCB.from_state(fit['model_state'])
    if fit.get('action_order') != list(bandit.ACTIONS):
        raise ValueError('H5 action roster must exclude privileged H4')
    return fit


def _scope(fit, model, benchmark, skill=None, budget='Default'):
    # Fits may bind their execution scope at save time. Never silently override it.
    declared = {key: fit[key] for key in ('model', 'benchmark', 'skill', 'budget') if key in fit}
    declared.update(fit.get('execution_scope', {}))
    for key, actual in dict(model=model, benchmark=benchmark, skill=skill, budget=budget).items():
        if key in declared and declared[key] != actual:
            raise ValueError(f'Saved fit execution scope changed: {key}')


def h5_context(task_text, visible_probe, model, benchmark):
    """Same fixed 16-bin text basis and legal H1 summaries as replay training."""
    if not isinstance(task_text, str):
        raise ValueError('Task text must be a string')
    view = deepcopy(visible_probe)
    if view.get('benchmark') != benchmark:
        raise ValueError('Visible H1 probe benchmark mismatch')
    if model == 'GPT-5.6':
        view['target_usage'] = None  # Match historical invalid-provider-usage masking.
    features = features_from_visible(view)  # Exact allowlist; gold/score fields reject.
    transforms = {row['name']: row['recommended_transform'] for row in feature_registry()['features']}
    trajectory = []
    for group, keys in (('resource_features', RESOURCE_FEATURES), ('telemetry_features', TELEMETRY_FEATURES)):
        for key in keys:
            value = features[group][key]
            trajectory.append(np.nan if value is None else np.log1p(value)
                              if transforms[key] == 'log1p' else float(value))
    return np.concatenate((vectorize([task_text], dimensions=TEXT_DIMENSIONS)[0], trajectory))


def route_h5(fit, task_text, visible_probe, *, model, benchmark, skill=None):
    """Route an externally executed H1 probe, without execution or reward input."""
    fit = _h5_fit(fit)
    _scope(fit, model, benchmark, skill)
    context = h5_context(task_text, visible_probe, model, benchmark)
    return bandit.ACTIONS[int(bandit.predict(fit, context[None, :])[0])]


def _measurement(result, name):
    value = result.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not np.isscalar(value) or not np.isfinite(value) or value < 0:
        raise ValueError(f'Execution callback returned invalid {name}')
    return float(value)


def _sum_measurements(parts, name):
    values = [_measurement(part, name) for part in parts]
    return sum(values) if all(value is not None for value in values) else None


def execute_h5(fit, task_text, *, model, benchmark, skill, execute_harness):
    """Execute H1 once, reuse it or cleanly restart selected H0/H2/H3.

    Callback keyword arguments are ``model, benchmark, skill, harness, budget,
    task_text``. Its response provides ``answer, observed_tokens, observed_calls``
    and, for H1, ``visible_probe`` in the exact E05 visible schema. Each restart
    is an independent callback with no prior messages; callback implementations
    must create a fresh execution context. Costs are returned-response proxies.
    """
    fit = _h5_fit(fit)
    _scope(fit, model, benchmark, skill)
    fixed = dict(model=model, benchmark=benchmark, skill=skill, budget='Default', task_text=task_text)
    probe = execute_harness(**fixed, harness='H1')
    started = time.perf_counter()
    action = route_h5(fit, task_text, probe['visible_probe'], model=model, benchmark=benchmark, skill=skill)
    seconds = time.perf_counter() - started
    harness = HARNESS[bandit.ACTIONS.index(action)]
    parts = [probe]
    if action == 'keep_H1':
        final = probe
    else:
        final = execute_harness(**fixed, harness=harness)
        parts.append(final)
    return dict(answer=final['answer'], action=action, selected_harness=harness,
                model=model, benchmark=benchmark, skill=skill, budget='Default',
                observed_tokens=_sum_measurements(parts, 'observed_tokens'),
                observed_calls=_sum_measurements(parts, 'observed_calls'),
                execution_count=len(parts), router_seconds=seconds,
                cost_scope='sum of actually executed returned-response token/call proxies; includes H1 probe; no dollars',
                policy_updates=0, prefix_reuse=(action == 'keep_H1'))


def _retrieval_model(value):
    model = _load(value)
    if model.get('schema') != retrieval.SCHEMA or model.get('skills') != list(retrieval.SKILLS):
        raise ValueError('Unsupported retrieval model')
    if model.get('fixed_harness') != 'H2' or model.get('fixed_budget') != 'High':
        raise ValueError('Retrieval execution must remain H2/High')
    index = model['fit']['index']
    documents = index['documents']
    if len(documents) != len(retrieval.SKILLS) or any(not isinstance(d, str) for d in documents) or documents[0].strip():
        raise ValueError('Invalid whole-document skill roster')
    digests = [hashlib.sha256(doc.encode()).hexdigest() for doc in documents]
    if digests != index['document_sha256']:
        raise ValueError('Frozen skill document digest mismatch')
    return model


def execute_skill_retrieval(fit, task_text, *, model, benchmark, execute_harness):
    """Retrieve frozen content and execute exactly one selected H2/High skill.

    Callback accepts the H5 execution keywords plus ``skill_content`` and
    ``skill_sha256``. It must bind those exact bytes to the execution and return
    ``skill_sha256`` as its receipt; a mismatch fails the result. A skill package
    must additionally be resolved by the callback using its frozen package
    provenance; this interface only verifies the indexed entrypoint content.
    """
    fit = _retrieval_model(fit)
    _scope(fit, model, benchmark, budget='High')
    started = time.perf_counter()
    selected = int(retrieval.predict(fit, [task_text])[0])
    skill = retrieval.SKILLS[selected]
    content = fit['fit']['index']['documents'][selected]
    digest = fit['fit']['index']['document_sha256'][selected]
    seconds = time.perf_counter() - started
    result = execute_harness(model=model, benchmark=benchmark, skill=skill, harness='H2',
                            budget='High', task_text=task_text, skill_content=content, skill_sha256=digest)
    if result.get('skill_sha256') != digest:
        raise ValueError('Executed skill-content SHA does not match the retrieved document')
    return dict(answer=result['answer'], model=model, benchmark=benchmark, skill=skill,
                skill_sha256=digest, harness='H2', budget='High', execution_count=1,
                observed_tokens=_measurement(result, 'observed_tokens'),
                observed_calls=_measurement(result, 'observed_calls'), router_seconds=seconds,
                cost_scope='single executed H2/High returned-response token/call proxies; no probe or dollars',
                policy_updates=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    route = commands.add_parser('route-h5', help='Choose an action from a saved fit and external visible H1 JSON')
    route.add_argument('--fit', required=True, help='JSON or gzipped JSON fit')
    route.add_argument('--task-text', required=True)
    route.add_argument('--visible-probe', required=True)
    route.add_argument('--model', required=True)
    route.add_argument('--benchmark', required=True)
    route.add_argument('--skill')
    args = parser.parse_args()
    print(route_h5(args.fit, args.task_text, _load(args.visible_probe), model=args.model,
                   benchmark=args.benchmark, skill=args.skill))


if __name__ == '__main__':
    main()
