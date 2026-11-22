"""H6: bounded online RL plus source-only harness evolution.

H6 executes real keep/repair/reflect/restart primitives, not an H0--H4 lookup.
The adapter must expose ONE target call per receipt and a conservative input
token upper bound before each call. Opaque multi-call runners are unsupported.
The initial_h1 primitive is the first metered H1-style generation call; tool
adapters must expose subsequent target calls through this same executor.

Only runtime observations enter the controller. A separate post-episode grader
may provide source-training reward. Source validation selects a frozen harness
spec; DEV/TEST neither update the policy nor evolve the spec. Historical action
matrices cannot evaluate newly changed prompts or execution graphs:
benchmark status remains needs_new_rollout until an actual adapter is run.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np

SCHEMA = 'h6_evolving_harness_v1'
PRIMITIVES = ('keep', 'repair', 'reflect', 'restart')
FEATURES = 12
PARTITIONS = ('source_train', 'source_validation', 'dev', 'test')
REPAIR_PROMPTS = {
    'general': 'Repair the previous answer using only the task, your response, and visible runtime feedback. Do not assume access to a gold answer.',
    'runtime': 'Address the visible tool or runtime error, then produce a complete answer. Preserve the task requirements and do not invent evaluator feedback.',
    'format': 'Check the requested answer format and repair observable format violations. Use only the task and the visible execution history.',
}
REFLECTION_PROMPT = 'Inspect your previous answer and visible runtime feedback for contradictions or unsupported steps. Give a concise critique without assuming a gold answer or hidden test result.'


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def resolve_config(base_config, overrides=None):
    """Record a normalized resolved checked-in config plus explicit overrides.

    Caller resolves the benchmark YAML inheritance first. H6 has no implicit
    High budget. An explicit whole-run token/call cap is required because a
    per-completion max_tokens alone is not a complete execution budget.
    """
    base = copy.deepcopy(base_config); overrides = copy.deepcopy(overrides or {})
    effective = dict(base, **overrides)
    required = ('model_id', 'benchmark', 'dataset_id', 'skill_sha256',
                'max_completion_tokens', 'max_total_tokens', 'max_total_calls')
    if any(k not in effective for k in required):
        raise ValueError('Resolve benchmark defaults and explicit whole-run caps before H6')
    for key in ('model_id', 'benchmark', 'dataset_id', 'skill_sha256'):
        if not isinstance(effective[key], str) or not effective[key]:
            raise ValueError('Missing fixed episode identity: ' + key)
    for key in ('max_completion_tokens', 'max_total_tokens', 'max_total_calls'):
        if not isinstance(effective[key], int) or isinstance(effective[key], bool) or effective[key] <= 0:
            raise ValueError('Positive integer hard cap required: ' + key)
    if effective['max_completion_tokens'] > effective['max_total_tokens']:
        raise ValueError('Completion cap exceeds whole-run token cap')
    result = dict(schema=SCHEMA, base_config=base, intentional_overrides=overrides, effective=effective)
    result['config_sha256'] = _hash(result)
    return result


def _config(config):
    raw = {k: v for k, v in config.items() if k != 'config_sha256'}
    if config.get('schema') != SCHEMA or _hash(raw) != config.get('config_sha256'):
        raise ValueError('Resolved configuration changed after freeze')
    return config['effective']


@dataclass(frozen=True)
class HarnessSpec:
    repair_template: str = 'general'
    max_recovery_attempts: int = 1
    outcome_blind_reflection: bool = False
    max_additional_calls: int = 2

    def validate(self, config):
        c = _config(config)
        if self.repair_template not in REPAIR_PROMPTS:
            raise ValueError('Only bounded predeclared repair templates are legal')
        if type(self.outcome_blind_reflection) is not bool:
            raise ValueError('Reflection flag must be Boolean')
        if type(self.max_recovery_attempts) is not int or not 0 <= self.max_recovery_attempts <= 3:
            raise ValueError('Recovery cap must be in [0,3]')
        if type(self.max_additional_calls) is not int or not 0 <= self.max_additional_calls < c['max_total_calls']:
            raise ValueError('Mutable additional-call cap exceeds resolved whole-run cap')
        if self.max_recovery_attempts > self.max_additional_calls:
            raise ValueError('Recovery cap exceeds additional-call cap')
        return self


@dataclass(frozen=True)
class Task:
    task_id: str
    canonical_group: str
    text: str
    partition: str
    model_id: str
    benchmark: str
    dataset_id: str
    skill_sha256: str


@dataclass(frozen=True)
class Observation:
    response_text: str
    runtime_error: str = ''
    format_valid: bool | None = None
    tool_errors: int = 0
    steps: int = 1
    termination: str = 'returned'


@dataclass(frozen=True)
class CallReceipt:
    observation: Observation
    input_tokens: int
    output_tokens: int
    elapsed_seconds: float
    fixed_identity: dict
    status: str = 'returned'
    target_calls: int = 1


@dataclass(frozen=True)
class CallRequest:
    primitive: str
    task: Task
    previous: tuple
    directive: str
    spec: HarnessSpec
    fixed_identity: dict
    max_output_tokens: int
    input_token_upper_bound: int | None = None


class MeteredFailure(Exception):
    """A failed target call still supplies its actual full usage receipt."""
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__(receipt.status)


class LinUCB:
    """Online contextual-bandit policy over H6's four execution primitives.

    Each selected decision is updated from its completed episode's return.
    This is episodic contextual-bandit credit assignment, not PPO or a claim of
    unbiased causal credit for every step in a multi-step execution.
    """
    def __init__(self, exploration=.25, ridge=1., state=None, frozen=False):
        if state is None:
            self.A = np.tile(np.eye(FEATURES)[None, :, :] * ridge, (4, 1, 1))
            self.b = np.zeros((4, FEATURES)); self.updates = 0; self.seen = set()
        else:
            self.A = np.asarray(state['A'], float); self.b = np.asarray(state['b'], float)
            self.updates = int(state['updates']); self.seen = set(state['seen_episodes'])
        if self.A.shape != (4, FEATURES, FEATURES) or self.b.shape != (4, FEATURES):
            raise ValueError('Invalid H6 contextual-bandit state')
        self.exploration = float(exploration); self.ridge = float(ridge); self.frozen = frozen
        self.binding = copy.deepcopy(state.get('binding')) if state is not None else None

    def choose(self, features, feasible):
        x = np.asarray(features, float)
        scores = []
        for name in feasible:
            j = PRIMITIVES.index(name)
            invx = np.linalg.solve(self.A[j], x)
            scores.append(float(self.b[j] @ invx + (0. if self.frozen else self.exploration) * np.sqrt(max(x @ invx, 0.))))
        return feasible[int(np.argmax(scores))]

    def state(self):
        return dict(A=self.A.tolist(), b=self.b.tolist(), updates=self.updates,
                    seen_episodes=sorted(self.seen), exploration=self.exploration,
                    ridge=self.ridge, frozen=self.frozen, actions=list(PRIMITIVES), binding=self.binding)

    def clone(self, frozen=None):
        return LinUCB(self.exploration, self.ridge, self.state(), self.frozen if frozen is None else frozen)

    def freeze_for(self, spec, resolved_config):
        spec.validate(resolved_config)
        result = self.clone(frozen=True)
        result.binding = dict(spec_sha256=_hash(asdict(spec)), config_sha256=resolved_config['config_sha256'])
        return result


def _validate_task(task, config):
    c = _config(config)
    if not isinstance(task, Task) or task.partition not in PARTITIONS:
        raise ValueError('Explicit typed task and source/DEV/TEST role required')
    if not task.task_id or not task.canonical_group or not isinstance(task.text, str):
        raise ValueError('Task identity, canonical group, and allowlisted text required')
    for field in ('model_id', 'benchmark', 'dataset_id', 'skill_sha256'):
        if getattr(task, field) != c[field]:
            raise ValueError('Task does not match fixed episode ' + field)


def _features(task, calls, used_tokens, repairs, spec, config):
    c = _config(config)
    visible = [r['observation'] for r in calls if r.get('observation')]
    last = visible[-1] if visible else {}
    return [1., min(len(task.text) / 10000., 1.),
        min(len(last.get('response_text', '')) / 10000., 1.),
        len(calls) / c['max_total_calls'], used_tokens / c['max_total_tokens'],
        repairs / max(spec.max_recovery_attempts, 1), float(bool(last.get('runtime_error'))),
        float(last.get('format_valid') is False), min(last.get('tool_errors', 0) / 5., 1.),
        min(last.get('steps', 0) / 30., 1.),
        float(any(r['primitive'] == 'reflect' for r in calls)),
        float(last.get('termination') in ('timeout', 'error', 'context_limit'))]


def execute_h6(policy, spec, task, adapter, resolved_config):
    """Execute actual one-call primitives; adapter cannot return hidden scores.

    adapter.input_token_upper_bound(request) is a preflight conservative bound;
    adapter.execute(request) returns CallReceipt (one target call), or raises
    MeteredFailure with one. An unmetered exception aborts and charges the full
    reserved token amount as an estimate, explicitly marking cost incomplete.
    A lying adapter cannot be prevented from spending externally: contract
    violations terminate immediately and remain visible in the saved receipt.
    """
    c = _config(resolved_config); spec.validate(resolved_config); _validate_task(task, resolved_config)
    if task.partition != 'source_train' and not policy.frozen:
        raise ValueError('Source validation/DEV/TEST requires a frozen policy')
    if task.partition != 'source_train' and policy.binding != dict(
            spec_sha256=_hash(asdict(spec)), config_sha256=resolved_config['config_sha256']):
        raise ValueError('Evaluation must use the frozen policy/spec/config binding')
    if not callable(getattr(adapter, 'input_token_upper_bound', None)) or not callable(getattr(adapter, 'execute', None)):
        raise TypeError('Actual metered rollout adapter required; old result matrices cannot execute H6')
    identity = {k: c[k] for k in ('model_id', 'benchmark', 'dataset_id', 'skill_sha256')}
    calls = []; decisions = []; total = 0; repairs = 0; answer = ''; status = 'complete'

    def invoke(primitive):
        nonlocal total, answer, status
        if len(calls) >= min(c['max_total_calls'], 1 + spec.max_additional_calls):
            status = 'call_budget_exhausted'; return False
        directive = (REPAIR_PROMPTS[spec.repair_template] if primitive == 'repair' else
                     REFLECTION_PROMPT if primitive == 'reflect' else 'Solve the task and return the requested answer.')
        previous = () if primitive in ('initial_h1', 'restart') else tuple(copy.deepcopy(r['observation']) for r in calls if r.get('observation'))
        request = CallRequest(primitive, task, previous, directive, spec, copy.deepcopy(identity), c['max_completion_tokens'])
        upper = adapter.input_token_upper_bound(request)
        if type(upper) is not int or upper < 0:
            raise ValueError('Adapter must provide a nonnegative conservative input token bound')
        remaining = c['max_total_tokens'] - total
        output_cap = min(c['max_completion_tokens'], remaining - upper)
        if output_cap <= 0:
            status = 'token_budget_exhausted'; return False
        request = replace(request, max_output_tokens=output_cap, input_token_upper_bound=upper)
        reserved = upper + output_cap; start = time.monotonic(); receipt = None; error = None
        try:
            receipt = adapter.execute(request)
        except MeteredFailure as exc:
            receipt = exc.receipt
        except Exception as exc:
            error = type(exc).__name__ + ': ' + str(exc)
        entry = dict(index=len(calls), primitive=primitive, request=asdict(request),
                     config_sha256=resolved_config['config_sha256'], spec_sha256=_hash(asdict(spec)),
                     reserved_tokens=reserved, cost_is_estimated=False)
        if error is not None:
            entry.update(status='unmetered_failure', error=error, input_tokens=None, output_tokens=None,
                charged_tokens=reserved, elapsed_seconds=time.monotonic()-start,
                observation=None, cost_is_estimated=True, target_calls=1)
            calls.append(entry); total += reserved; status = 'unmetered_failure'; return False
        if not isinstance(receipt, CallReceipt) or not isinstance(receipt.observation, Observation):
            entry.update(status='invalid_receipt', charged_tokens=reserved, cost_is_estimated=True,
                         observation=None, target_calls=1, elapsed_seconds=time.monotonic()-start)
            calls.append(entry); total += reserved; status = 'adapter_contract_violation'; return False
        if (type(receipt.input_tokens) is not int or type(receipt.output_tokens) is not int
                or receipt.input_tokens < 0 or receipt.output_tokens < 0
                or not np.isfinite(receipt.elapsed_seconds) or receipt.elapsed_seconds < 0):
            entry.update(status='invalid_usage', charged_tokens=reserved, cost_is_estimated=True,
                         observation=None, target_calls=1, elapsed_seconds=time.monotonic()-start)
            calls.append(entry); total += reserved; status = 'adapter_contract_violation'; return False
        entry.update(asdict(receipt)); entry['charged_tokens'] = receipt.input_tokens + receipt.output_tokens
        total += entry['charged_tokens']; calls.append(entry)
        if (receipt.target_calls != 1 or receipt.input_tokens > upper or receipt.output_tokens > output_cap
                or receipt.fixed_identity != identity or request.fixed_identity != identity):
            status = 'adapter_contract_violation'; return False
        if primitive != 'reflect' and receipt.observation.response_text:
            answer = receipt.observation.response_text
        return True

    running = invoke('initial_h1')
    while running:
        if len(calls) >= 1 + spec.max_additional_calls:
            break
        feasible = ['keep']
        if repairs < spec.max_recovery_attempts: feasible.append('repair')
        if spec.outcome_blind_reflection and not any(r['primitive'] == 'reflect' for r in calls): feasible.append('reflect')
        feasible.append('restart')
        features = _features(task, calls, total, repairs, spec, resolved_config)
        action = policy.choose(features, feasible)
        if action not in feasible:
            raise ValueError('Policy chose an inadmissible H6 primitive')
        decision = dict(features=features, action=action, feasible=feasible, calls_before=len(calls))
        decisions.append(decision)
        if action == 'keep': break
        if action == 'repair': repairs += 1
        running = invoke(action)
    payload = dict(schema=SCHEMA, task_id=task.task_id, canonical_group=task.canonical_group,
        partition=task.partition, fixed_identity=identity, spec=asdict(spec),
        spec_sha256=_hash(asdict(spec)), config_sha256=resolved_config['config_sha256'],
        policy_sha256=_hash(policy.state()), calls=calls, decisions=decisions,
        total_tokens=total, total_target_calls=sum(r.get('target_calls', 1) for r in calls),
        total_elapsed_seconds=sum(r['elapsed_seconds'] for r in calls),
        cost_complete=all(not r['cost_is_estimated'] for r in calls), status=status,
        final_response=answer, performance=None, benchmark_status='needs_independent_scoring')
    payload['episode_id'] = _hash(payload)
    return payload


def _finite_scalar(value, name):
    if not np.isscalar(value) or isinstance(value, (str, bytes, complex)):
        raise ValueError(name + ' must be a finite real scalar')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(name + ' must be a finite real scalar') from exc
    if not np.isfinite(result):
        raise ValueError(name + ' must be a finite real scalar')
    return result


def _validate_episode(episode, resolved_config):
    """Validate the immutable execution record before trusting feedback data.

    Hash verification catches ordinary mutation. Independent receipt totals and
    feature reconstruction also reject changed derived values if a caller has
    recomputed that public hash. This is provenance/integrity checking, not a
    cryptographic attestation that a malicious adapter made honest API calls.
    """
    c = _config(resolved_config)
    try:
        if not isinstance(episode, dict) or episode.get('schema') != SCHEMA:
            raise ValueError('Unsupported H6 episode schema')
        payload = {k: v for k, v in episode.items() if k != 'episode_id'}
        if _hash(payload) != episode.get('episode_id'):
            raise ValueError('H6 episode changed after execution')
        if episode['config_sha256'] != resolved_config['config_sha256']:
            raise ValueError('Feedback configuration mismatch')
        identity = {k: c[k] for k in ('model_id', 'benchmark', 'dataset_id', 'skill_sha256')}
        if episode['fixed_identity'] != identity or episode['partition'] not in PARTITIONS:
            raise ValueError('Episode fixed identity or partition mismatch')
        spec = HarnessSpec(**episode['spec']).validate(resolved_config)
        if episode['spec_sha256'] != _hash(asdict(spec)):
            raise ValueError('Episode harness spec digest mismatch')
        calls = episode['calls']; decisions = episode['decisions']
        if not isinstance(calls, list) or not isinstance(decisions, list):
            raise ValueError('Malformed call/decision log')
        if len(calls) > min(c['max_total_calls'], 1 + spec.max_additional_calls):
            raise ValueError('Call count exceeds frozen harness budget')
        total = 0; target_calls = 0; elapsed = 0.; task = None
        for i, call in enumerate(calls):
            request = call['request']
            if (call['index'] != i or call['primitive'] != request['primitive']
                    or call['config_sha256'] != resolved_config['config_sha256']
                    or call['spec_sha256'] != episode['spec_sha256']
                    or request['spec'] != episode['spec'] or request['fixed_identity'] != identity):
                raise ValueError('Receipt request/spec/config linkage mismatch')
            current_task = Task(**request['task']); _validate_task(current_task, resolved_config)
            if any(getattr(current_task, key) != episode[key] for key in ('task_id', 'canonical_group', 'partition')):
                raise ValueError('Receipt task identity mismatch')
            if task is not None and task != current_task:
                raise ValueError('Task changed during H6 execution')
            task = current_task
            if (i == 0 and call['primitive'] != 'initial_h1') or (i > 0 and call['primitive'] not in PRIMITIVES[1:]):
                raise ValueError('Invalid executed primitive sequence')
            upper = request['input_token_upper_bound']; cap = request['max_output_tokens']
            if type(upper) is not int or upper < 0 or type(cap) is not int or not 0 < cap <= c['max_completion_tokens']:
                raise ValueError('Invalid per-call input/output token bounds')
            if call['reserved_tokens'] != upper + cap or call['reserved_tokens'] > c['max_total_tokens'] - total:
                raise ValueError('Call reservation violates frozen total token cap')
            charge = call['charged_tokens']
            if type(charge) is not int or charge < 0 or type(call['cost_is_estimated']) is not bool:
                raise ValueError('Invalid charged token accounting')
            n = call['target_calls']
            if type(n) is not int or n <= 0:
                raise ValueError('Invalid actual target-call count')
            if call['cost_is_estimated']:
                if charge != call['reserved_tokens']:
                    raise ValueError('Unmetered failure must retain its full reserved charge')
            else:
                inp = call['input_tokens']; out = call['output_tokens']
                if type(inp) is not int or type(out) is not int or min(inp, out) < 0 or charge != inp + out:
                    raise ValueError('Receipt input/output usage does not match charged total')
                if call['fixed_identity'] != identity:
                    raise ValueError('Receipt actual model/dataset/skill identity mismatch')
                if episode['status'] != 'adapter_contract_violation' and (inp > upper or out > cap or n != 1):
                    raise ValueError('Receipt exceeded its metered call contract')
            duration = _finite_scalar(call['elapsed_seconds'], 'Receipt elapsed_seconds')
            if duration < 0:
                raise ValueError('Negative call duration')
            total += charge; target_calls += n; elapsed += duration
        if (type(episode['total_tokens']) is not int or episode['total_tokens'] != total
                or type(episode['total_target_calls']) is not int or episode['total_target_calls'] != target_calls
                or not np.isclose(_finite_scalar(episode['total_elapsed_seconds'], 'Episode elapsed_seconds'), elapsed, rtol=0., atol=1e-12)
                or episode['cost_complete'] != all(not r['cost_is_estimated'] for r in calls)):
            raise ValueError('Episode aggregate cost disagrees with full call receipts')
        if episode['status'] != 'adapter_contract_violation' and (total > c['max_total_tokens'] or target_calls > c['max_total_calls']):
            raise ValueError('Episode exceeds resolved hard budget')
        previous_count = 0; repairs = 0
        for decision in decisions:
            count = decision['calls_before']; action = decision['action']
            if type(count) is not int or not previous_count < count <= len(calls) or task is None:
                raise ValueError('Decision does not follow an observed call')
            prefix = calls[:count]; feasible = ['keep']
            if repairs < spec.max_recovery_attempts: feasible.append('repair')
            if spec.outcome_blind_reflection and not any(r['primitive'] == 'reflect' for r in prefix): feasible.append('reflect')
            feasible.append('restart')
            if decision['feasible'] != feasible or action not in feasible:
                raise ValueError('Decision uses an inadmissible primitive')
            features = np.asarray(decision['features'], float)
            expected = np.asarray(_features(task, prefix, sum(r['charged_tokens'] for r in prefix), repairs, spec, resolved_config))
            if features.shape != (FEATURES,) or not np.isfinite(features).all() or not np.allclose(features, expected, rtol=0., atol=1e-12):
                raise ValueError('Decision features differ from visible trajectory')
            if action != 'keep':
                if count < len(calls) and calls[count]['primitive'] != action:
                    raise ValueError('Decision action differs from executed primitive')
                if count == len(calls) and episode['status'] not in ('token_budget_exhausted', 'call_budget_exhausted'):
                    raise ValueError('Selected primitive has no actual call receipt')
            elif count != len(calls):
                raise ValueError('Keep decision unexpectedly followed by another call')
            repairs += action == 'repair'; previous_count = count
        if len(calls) > 1 and len([d for d in decisions if d['action'] != 'keep']) < len(calls)-1:
            raise ValueError('A target call has no corresponding policy decision')
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('Malformed H6 episode record') from exc
    return c


def _reward_value(episode, quality, c, token_penalty):
    quality = _finite_scalar(quality, 'quality')
    token_penalty = _finite_scalar(token_penalty, 'token_penalty')
    if not 0 <= quality <= 1 or token_penalty < 0:
        raise ValueError('Reward requires native quality in [0,1] and nonnegative fixed token penalty')
    reward = quality - token_penalty * episode['total_tokens'] / c['max_total_tokens']
    if not np.isfinite(reward):
        raise ValueError('Derived reward is not finite')
    return float(reward)


def episode_reward(episode, quality, resolved_config, token_penalty=0.):
    c = _validate_episode(episode, resolved_config)
    return _reward_value(episode, quality, c, token_penalty)


def update_from_feedback(policy, episode, quality, resolved_config, token_penalty=0.):
    """Post-episode selected-action online updates from source TRAIN only."""
    c = _validate_episode(episode, resolved_config)
    reward = _reward_value(episode, quality, c, token_penalty)
    if policy.frozen or episode['partition'] != 'source_train':
        raise ValueError('Online learning is permitted only on an unfrozen source TRAIN policy')
    if episode['episode_id'] in policy.seen:
        raise ValueError('Feedback for this episode was already consumed')
    if episode['policy_sha256'] != _hash(policy.state()):
        raise ValueError('Episode feedback belongs to a different or stale policy state')
    if not episode['cost_complete'] or episode['status'] == 'adapter_contract_violation':
        raise ValueError('Unmetered or contract-violating execution cannot train H6')
    # Validate first and commit the whole update atomically; an invalid late
    # decision or overflowing statistic must never partially modify the learner.
    next_A = policy.A.copy(); next_b = policy.b.copy()
    for decision in episode['decisions']:
        j = PRIMITIVES.index(decision['action']); x = np.asarray(decision['features'], float)
        next_A[j] += np.outer(x, x); next_b[j] += reward * x
    if not np.isfinite(next_A).all() or not np.isfinite(next_b).all():
        raise ValueError('Online feedback would make policy statistics nonfinite')
    policy.A = next_A; policy.b = next_b; policy.updates += len(episode['decisions'])
    policy.seen.add(episode['episode_id'])
    return reward


def propose_mutations(spec, runtime_summary, resolved_config):
    """Bounded spec-only changes from source runtime summaries, never code."""
    spec.validate(resolved_config)
    allowed = {'partition', 'runtime_errors', 'format_violations', 'budget_exhaustions', 'canonical_groups'}
    if set(runtime_summary) - allowed or runtime_summary.get('partition') != 'source_train':
        raise ValueError('Evolution requires allowlisted source TRAIN runtime summaries')
    proposed = []
    if runtime_summary.get('runtime_errors', 0):
        proposed.append((replace(spec, repair_template='runtime'), 'observed_runtime_errors'))
        if spec.max_recovery_attempts < min(3, spec.max_additional_calls):
            proposed.append((replace(spec, max_recovery_attempts=spec.max_recovery_attempts+1), 'observed_runtime_errors_more_recovery'))
        if spec.max_additional_calls and not spec.outcome_blind_reflection:
            proposed.append((replace(spec, outcome_blind_reflection=True), 'visible_error_reflection'))
    if runtime_summary.get('format_violations', 0):
        proposed.append((replace(spec, repair_template='format'), 'observed_format_violations'))
    if runtime_summary.get('budget_exhaustions', 0) and spec.max_additional_calls:
        cap = spec.max_additional_calls-1
        proposed.append((replace(spec, max_additional_calls=cap, max_recovery_attempts=min(cap, spec.max_recovery_attempts)), 'reduce_observed_budget_pressure'))
    result = []; seen = {_hash(asdict(spec))}
    for candidate, reason in proposed:
        candidate.validate(resolved_config); digest = _hash(asdict(candidate))
        if digest not in seen:
            result.append(dict(spec=asdict(candidate), spec_sha256=digest,
                               parent_spec_sha256=_hash(asdict(spec)), reason=reason)); seen.add(digest)
    return result


def freeze_snapshot(policy, spec, resolved_config, version=1, evidence=None):
    spec.validate(resolved_config)
    frozen = policy.freeze_for(spec, resolved_config)
    snapshot = dict(schema=SCHEMA, version=version, spec=asdict(spec), spec_sha256=_hash(asdict(spec)),
        policy=frozen.state(), policy_sha256=_hash(frozen.state()), resolved_config=resolved_config,
        config_sha256=resolved_config['config_sha256'], evidence=evidence or {},
        benchmark_status='needs_new_rollout', performance=None)
    snapshot['snapshot_sha256'] = _hash(snapshot)
    return snapshot


def _validate_snapshot(snapshot, config):
    _config(config)
    raw = {k: v for k, v in snapshot.items() if k != 'snapshot_sha256'}
    if snapshot.get('schema') != SCHEMA or _hash(raw) != snapshot.get('snapshot_sha256'):
        raise ValueError('Frozen H6 snapshot changed')
    if snapshot['config_sha256'] != config['config_sha256']:
        raise ValueError('Evolution cannot change model/dataset/skill/budget identity')
    if not snapshot['policy'].get('frozen'):
        raise ValueError('Evolution requires an immutable incumbent snapshot')
    if (snapshot['policy_sha256'] != _hash(snapshot['policy'])
            or snapshot['spec_sha256'] != _hash(snapshot['spec'])
            or snapshot['policy']['binding'] != dict(spec_sha256=snapshot['spec_sha256'], config_sha256=snapshot['config_sha256'])):
        raise ValueError('Frozen policy/spec/config binding mismatch')


def execute_frozen(snapshot, task, adapter):
    """Deploy the exact source-selected policy, spec, and effective config."""
    config = snapshot['resolved_config']; _validate_snapshot(snapshot, config)
    state = snapshot['policy']
    policy = LinUCB(state['exploration'], state['ridge'], state, frozen=True)
    return execute_h6(policy, HarnessSpec(**snapshot['spec']), task, adapter, config)


def evolve_source_round(snapshot, train_tasks, validation_tasks, adapter, grader,
                        resolved_config, token_penalty=0.):
    """Actually roll out, train, and validate each legal candidate before promotion.

    grader(episode) is called only after controller execution and returns the
    native quality; it is never passed into execute_h6. Every candidate and the
    incumbent receive separate real source-training and validation executions.
    Source evaluation calls are saved in evidence, not reported as DEV/TEST.
    """
    _validate_snapshot(snapshot, resolved_config)
    token_penalty = _finite_scalar(token_penalty, 'token_penalty')
    if token_penalty < 0:
        raise ValueError('token_penalty must be nonnegative')
    train_tasks = list(train_tasks); validation_tasks = list(validation_tasks)
    if not train_tasks or not validation_tasks or not callable(grader):
        raise ValueError('Actual train/validation tasks, rollout adapter and independent grader required')
    for tasks, partition in [(train_tasks, 'source_train'), (validation_tasks, 'source_validation')]:
        for task in tasks:
            _validate_task(task, resolved_config)
            if task.partition != partition:
                raise ValueError('Evolution accepts source TRAIN and source validation only')
    trgroups = {t.canonical_group for t in train_tasks}; vagroups = {t.canonical_group for t in validation_tasks}
    if trgroups & vagroups:
        raise ValueError('Canonical groups overlap between source train and validation')
    base_spec = HarnessSpec(**snapshot['spec']); prior = snapshot['policy']

    def train_eval(spec):
        policy = LinUCB(prior['exploration'], prior['ridge'], prior, frozen=False)
        train = []; validation = []
        for task in train_tasks:
            ep = execute_h6(policy, spec, task, adapter, resolved_config)
            quality = float(grader(copy.deepcopy(ep)))
            reward = update_from_feedback(policy, ep, quality, resolved_config, token_penalty)
            train.append(dict(episode=ep, quality=quality, net_reward=reward))
        frozen = policy.freeze_for(spec, resolved_config)
        for task in validation_tasks:
            ep = execute_h6(frozen, spec, task, adapter, resolved_config)
            if not ep['cost_complete'] or ep['status'] == 'adapter_contract_violation':
                raise ValueError('Invalid source-validation rollout cannot promote a harness')
            quality = float(grader(copy.deepcopy(ep)))
            validation.append(dict(episode=ep, quality=quality,
                net_reward=episode_reward(ep, quality, resolved_config, token_penalty)))
        return frozen, train, validation

    policy, train, validation = train_eval(base_spec)
    summary = dict(partition='source_train', canonical_groups=sorted(trgroups),
        runtime_errors=sum(bool(c.get('observation', {}).get('runtime_error')) for e in train for c in e['episode']['calls'] if c.get('observation')),
        format_violations=sum(c.get('observation', {}).get('format_valid') is False for e in train for c in e['episode']['calls'] if c.get('observation')),
        budget_exhaustions=sum('budget_exhausted' in e['episode']['status'] for e in train))
    incumbent_value = float(np.mean([v['net_reward'] for v in validation]))
    best_value = incumbent_value; best_spec = base_spec; best_policy = policy
    trials = [dict(kind='incumbent', spec=asdict(base_spec), source_train=train,
                   source_validation=validation, validation_net_reward=incumbent_value)]
    for candidate in propose_mutations(base_spec, summary, resolved_config):
        spec = HarnessSpec(**candidate['spec']); candidate_policy, tr, va = train_eval(spec)
        value = float(np.mean([v['net_reward'] for v in va])); improves = value > best_value + 1e-12
        trials.append(dict(kind='candidate', proposal=candidate, source_train=tr, source_validation=va,
            validation_net_reward=value, accepted_at_comparison=improves,
            reason='strict_source_validation_net_reward_improvement' if improves else 'rejected_and_rolled_back'))
        if improves: best_value = value; best_spec = spec; best_policy = candidate_policy
    changed = best_spec != base_spec
    evidence = dict(source_train_groups=sorted(trgroups), source_validation_groups=sorted(vagroups),
        group_disjoint=True, token_penalty=token_penalty, runtime_summary=summary, trials=trials,
        promoted=changed, incumbent_validation_net_reward=incumbent_value,
        selected_validation_net_reward=best_value,
        final_TEST_evaluated=False, DEV_evaluated=False,
        total_rollout_tokens=sum(row['episode']['total_tokens'] for trial in trials for role in ('source_train', 'source_validation') for row in trial[role]),
        protocol='Actual callbacks for each candidate; identical source partitions; no outcome input to controller')
    # Source TRAIN policy adaptation is also versioned even when spec changes
    # are rejected. The immutable incoming snapshot itself is never modified.
    result = freeze_snapshot(best_policy, best_spec, resolved_config,
                             version=snapshot['version']+1, evidence=evidence)
    return result


def dump(snapshot, path):
    _validate_snapshot(snapshot, snapshot['resolved_config'])
    Path(path).write_text(json.dumps(snapshot, indent=2, allow_nan=False)+'\n')


def load(path):
    snapshot = json.loads(Path(path).read_text())
    _validate_snapshot(snapshot, snapshot['resolved_config'])
    return snapshot
