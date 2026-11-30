"""Allowlisted single-H1 measurements for E05, without evaluator-derived input.

Only frozen router TRAIN/validation source paths are opened. Each feature view
comes from exactly one Qwen / NoSkill / H1 / Default execution. Source result
files contain labels, but the sanitization path never accesses those fields.
Adjacent generation artifacts are newly hashed by E05, not represented as
historically SHA-verified by E03. They contain no post-H1 execution.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

from paper_router.code.paths import ROOT


RESOURCE_FEATURES = (
    'prompt_tokens', 'completion_tokens', 'total_tokens', 'returned_calls',
    'attempt_wall_seconds',
)
TELEMETRY_FEATURES = (
    'assistant_chars', 'assistant_words', 'assistant_lines',
    'assistant_digit_fraction', 'assistant_uncertainty_count',
    'repeated_line_fraction', 'final_output_chars', 'final_output_present',
    'code_syntax_valid', 'tool_call_count', 'tool_unique_count',
    'tool_repeat_fraction', 'tool_error_count', 'protocol_rejection_count',
    'explicit_length_finish_count',
)
VISIBLE_FIELDS = frozenset((
    'schema_version', 'benchmark', 'assistant_texts', 'final_output', 'code',
    'target_usage', 'returned_calls', 'attempt_wall_seconds', 'tool_calls',
    'protocol_rejection_count', 'explicit_length_finish_count',
))
UNCERTAINTY = re.compile(
    r"\b(?:don['’]t know|do not know|not sure|uncertain|cannot determine|"
    r"unable to determine|insufficient information)\b"
    # Chinese equivalents (escaped): "unable to determine", "don't know", "not sure", "insufficient information"
    r"|\u65e0\u6cd5\u786e\u5b9a|\u4e0d\u77e5\u9053|\u4e0d\u786e\u5b9a|\u4fe1\u606f\u4e0d\u8db3",
    re.I,
)
RUNTIME_ERROR = re.compile(r'error|exception|traceback|invalid argument', re.I)
PROBE = dict(model='Qwen', harness='H1', skill='no_skill', budget='Default',
             regime='main_Default')
SOURCE_PROTOCOLS = {
    'Amazon': 'AmazonSOPBench/paper1_final/paper1_aircraft_final_v2/protocol.py',
    'BigCode': 'BigCodeBench/paper1_final/paper1_bigcodebench_hard_final/protocol.py',
    'Hotpot Context': 'HotpotQA/paper1_final/paper1_hotpotqa_final/protocol.py',
    'Hotpot FullWiki': 'HotpotQA/paper1_final/paper1_hotpotqa_final/protocol.py',
    'LiveMath': 'LiveMathematicianBench/paper1_final/paper1_livemath_final/protocol.py',
    'SQuAD': 'SQuAD/paper1_final/paper1_squad_final/protocol.py',
    'SimpleQA': 'SimpleQA/paper1_final/paper1_simpleqa_final/protocol.py',
    'Spreadsheet': 'SpreadsheetBench/paper1_final/paper1_spreadsheet_final/val16_protocol/harness.py',
    'UCSB SOP': 'SOPBench/paper1_final/paper1_sop_final/run_val15.py',
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def _texts(messages):
    if not isinstance(messages, list):
        return None
    return [m['content'] for m in messages if isinstance(m, dict)
            and m.get('role') == 'assistant' and isinstance(m.get('content'), str)]


def _usage(value):
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return None
    # Grader, reflection, retry, and duplicate selected-attempt usage never enter.
    return [({k: u.get(k) for k in ('prompt_tokens', 'completion_tokens')}
             if isinstance(u, dict) else None) for u in value]


def _tool(name, arguments, error):
    return dict(name=str(name or ''),
                argument_signature=digest(json.dumps(arguments, sort_keys=True,
                    ensure_ascii=False).encode()), error=bool(error))


def sanitize_probe(benchmark, raw, sidecars=None, expected_skill='no_skill'):
    """Extract the online-visible payload; all non-allowlisted fields are ignored.

    A historical file may contain correct answers, grade, evaluation, attempted,
    selected attempts, or hidden test failures. None is consulted. The payload
    can also be constructed directly by an online runner for the same H1.
    """
    sidecars = sidecars or {}
    if benchmark not in SOURCE_PROTOCOLS:
        raise ValueError('Unsupported benchmark')
    # Historical Spreadsheet results omit arm; the checked E03 path/row binds
    # the caller-declared expected skill. Other schemas carry an explicit arm.
    arm = raw.get('arm', expected_skill if benchmark == 'Spreadsheet' else None)
    if raw.get('harness') != 'H1' or arm != expected_skill:
        raise ValueError('Probe source differs from the declared H1 skill')
    telemetry = raw.get('telemetry') or {}
    if telemetry.get('oracle_feedback') or telemetry.get('gold_feedback'):
        raise ValueError('Oracle feedback is not a legal probe')
    view = dict(schema_version=1, benchmark=benchmark, assistant_texts=None,
        final_output=None, code=None, target_usage=None, returned_calls=None,
        attempt_wall_seconds=None, tool_calls=None,
        protocol_rejection_count=None, explicit_length_finish_count=None)
    if benchmark in ('Amazon', 'BigCode', 'UCSB SOP'):
        attempts = raw.get('attempts')
        if not isinstance(attempts, list) or len(attempts) != 1:
            raise ValueError('Probe must contain exactly one H1 attempt')
        attempt = attempts[0]
    if benchmark == 'Amazon':
        turns = attempt.get('raw_turns')
        if isinstance(turns, list):
            view['assistant_texts'] = [t['text'] for t in turns
                                      if isinstance(t.get('text'), str)]
            view['returned_calls'] = len(turns)
            if all('finish_reason' in t for t in turns):
                view['explicit_length_finish_count'] = sum(t['finish_reason'] == 'length' for t in turns)
        answer = attempt.get('answer')
        view['final_output'] = (json.dumps(answer, sort_keys=True) if isinstance(answer, dict)
                                else '' if answer is None else str(answer))
        view['target_usage'] = _usage(attempt.get('usage'))
        events = attempt.get('tool_events')
        if isinstance(events, list):
            view['tool_calls'] = [_tool(e.get('request', {}).get('name'),
                e.get('request', {}).get('arguments'), e.get('success') is False) for e in events]
        events = attempt.get('protocol_events')
        if isinstance(events, list):
            view['protocol_rejection_count'] = sum(e.get('kind') == 'rejected_action' for e in events)
    elif benchmark == 'BigCode':
        code = attempt.get('solution')
        view.update(code=code if isinstance(code, str) else None,
            assistant_texts=[code] if isinstance(code, str) else None,
            final_output=code if isinstance(code, str) else None,
            target_usage=_usage(raw.get('usage')), returned_calls=1)
    elif benchmark == 'UCSB SOP':
        interaction = attempt.get('interaction')
        view['assistant_texts'] = _texts(interaction)
        if isinstance(interaction, list):
            view['returned_calls'] = sum(m.get('role') == 'assistant' for m in interaction)
            texts = view['assistant_texts']
            view['final_output'] = texts[-1] if texts else ''
            tools = []
            for index, message in enumerate(interaction):
                if message.get('role') != 'assistant':
                    continue
                for call in message.get('tool_calls') or []:
                    function = call.get('function') or {}
                    name = function.get('name')
                    if not name or str(name).lower() in {'n/a', 'na', 'none', 'null'}:
                        continue
                    # Match actual visible tool response, not backend evaluator_components.
                    following = interaction[index + 1:]
                    response = next((m for m in following if m.get('role') == 'tool'
                        and m.get('tool_call_id') == call.get('id')), None)
                    error = bool(response and RUNTIME_ERROR.search(str(response.get('content') or '')))
                    tools.append(_tool(name, function.get('arguments'), error))
            view['tool_calls'] = tools
        view['target_usage'] = _usage(attempt.get('token_usage'))
        wall = attempt.get('latency_seconds')
        view['attempt_wall_seconds'] = wall if number(wall) else None
    elif benchmark == 'Spreadsheet':
        code = sidecars.get('base_solution.py')
        if isinstance(code, str):
            view.update(code=code, assistant_texts=[code], final_output=code)
        view['returned_calls'] = telemetry.get('base_turns')
        # cases, exec_ok, failure_stage, pass, and recalc are post-generation
        # evaluation artifacts and are deliberately excluded in this version.
    else:
        view['assistant_texts'] = _texts(sidecars.get('conversation.json'))
        output = raw.get('response') if benchmark == 'LiveMath' else raw.get('answer')
        if isinstance(output, str):
            view['final_output'] = output
        if view['assistant_texts'] is None and isinstance(output, str):
            view['assistant_texts'] = [output]
        view['target_usage'] = _usage(raw.get('usage'))
        view['returned_calls'] = telemetry.get('turns')
        if benchmark.startswith('Hotpot'):
            events = telemetry.get('tool_calls')
            if isinstance(events, list):
                view['tool_calls'] = [_tool(e.get('action'), e.get('argument'), bool(e.get('error')))
                                      for e in events]
        # No finish_reason recorded: do not infer truncation from token limits.
    return view


def features_from_visible(view):
    """Pure extraction reused by training and the single-probe online interface."""
    if not isinstance(view, dict) or set(view) != VISIBLE_FIELDS or view.get('schema_version') != 1:
        raise ValueError('Use the E05 visible-probe schema; extra fields are rejected')
    resources = dict.fromkeys(RESOURCE_FEATURES)
    measurements = dict.fromkeys(TELEMETRY_FEATURES)
    calls, wall = view['returned_calls'], view['attempt_wall_seconds']
    resources['returned_calls'] = float(calls) if number(calls) else None
    resources['attempt_wall_seconds'] = float(wall) if number(wall) else None
    usage = view['target_usage']
    complete = (isinstance(usage, list) and len(usage) > 0 and number(calls)
        and len(usage) == calls and all(isinstance(u, dict)
        and number(u.get('prompt_tokens')) and number(u.get('completion_tokens')) for u in usage))
    if complete:
        for key in ('prompt_tokens', 'completion_tokens'):
            resources[key] = float(sum(u[key] for u in usage))
        resources['total_tokens'] = resources['prompt_tokens'] + resources['completion_tokens']
    texts = view['assistant_texts']
    if isinstance(texts, list) and all(isinstance(t, str) for t in texts):
        text = '\n'.join(texts)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        measurements.update(assistant_chars=float(len(text)),
            assistant_words=float(len(re.findall(r'\w+', text))),
            assistant_lines=float(len(lines)),
            assistant_digit_fraction=sum(c.isdigit() for c in text) / max(1, len(text)),
            assistant_uncertainty_count=float(len(UNCERTAINTY.findall(text))),
            repeated_line_fraction=(len(lines) - len(set(lines))) / max(1, len(lines)))
    output = view['final_output']
    if isinstance(output, str):
        measurements.update(final_output_chars=float(len(output)),
                            final_output_present=float(bool(output.strip())))
    code = view['code']
    if isinstance(code, str):
        try:
            ast.parse(code)
            valid = bool(code.strip())
        except (SyntaxError, ValueError, TypeError, RecursionError):
            valid = False
        measurements['code_syntax_valid'] = float(valid)
    tools = view['tool_calls']
    if isinstance(tools, list):
        signatures = {(t['name'], t['argument_signature']) for t in tools}
        measurements.update(tool_call_count=float(len(tools)),
            tool_unique_count=float(len({t['name'] for t in tools})),
            tool_repeat_fraction=(len(tools) - len(signatures)) / max(1, len(tools)),
            tool_error_count=float(sum(t['error'] for t in tools)))
    for key in ('protocol_rejection_count', 'explicit_length_finish_count'):
        value = view[key]
        measurements[key] = float(value) if number(value) else None
    flagged = (measurements['final_output_present'] == 0 or measurements['code_syntax_valid'] == 0
        or any((measurements[k] or 0) > 0 for k in ('tool_error_count',
            'protocol_rejection_count', 'explicit_length_finish_count')))
    return dict(resource_features=resources, telemetry_features=measurements, rule_flag=bool(flagged))


def feature_registry():
    nonnegative_counts = set(RESOURCE_FEATURES) | {
        'assistant_chars', 'assistant_words', 'assistant_lines', 'assistant_uncertainty_count',
        'final_output_chars', 'tool_call_count', 'tool_unique_count', 'tool_error_count',
        'protocol_rejection_count', 'explicit_length_finish_count',
    }
    sources = {
        'prompt_tokens': 'target-call prompt_tokens; every returned response required',
        'completion_tokens': 'target-call completion_tokens; every returned response required',
        'total_tokens': 'sum of target prompt and completion tokens; excludes grader',
        'returned_calls': 'H1 returned target calls / assistant turns; not undocumented retry attempts',
        'attempt_wall_seconds': 'UCSB attempt wall time before extract_evaluation; others unavailable',
        'assistant_chars': 'H1 assistant output text only',
        'assistant_words': 'H1 assistant output text only; Unicode word tokens',
        'assistant_lines': 'H1 assistant nonempty output lines only',
        'assistant_digit_fraction': 'H1 assistant output digits / characters',
        'assistant_uncertainty_count': 'predeclared English/Chinese uncertainty phrase regex',
        'repeated_line_fraction': 'duplicate nonempty assistant lines / nonempty lines',
        'final_output_chars': 'H1 final generated/extracted artifact, without answer comparison',
        'final_output_present': 'nonempty extracted answer/code; Amazon runner acceptance is public protocol',
        'code_syntax_valid': 'local ast.parse on generated code; no execution or hidden tests',
        'tool_call_count': 'actual visible H1 tool requests',
        'tool_unique_count': 'distinct requested tool names',
        'tool_repeat_fraction': 'duplicate name plus argument signature / calls',
        'tool_error_count': 'visible tool transport/parser error indication; no goal success signal',
        'protocol_rejection_count': 'Amazon public action parser rejection; no evaluator access',
        'explicit_length_finish_count': 'Amazon raw finish_reason == length; not inferred from high tokens',
    }
    return dict(version='e05-single-h1-visible-v1', probe=PROBE,
        resource_features=list(RESOURCE_FEATURES), telemetry_features=list(TELEMETRY_FEATURES),
        features=[dict(name=name, group=group, source=sources[name],
            recommended_transform='log1p' if name in nonnegative_counts else 'identity',
            missing='None plus explicit missing indicator; never quality-dependent row removal')
            for group, names in [('resource', RESOURCE_FEATURES), ('telemetry', TELEMETRY_FEATURES)]
            for name in names],
        prohibited_fields=['score', 'hard', 'soft', 'f1', 'exact_match', 'grade', 'grader_records',
            'attempted', 'evaluation', 'evaluator_components', 'database', 'selected', 'predicted_label',
            'cases', 'exec_ok', 'failure_stage', 'pass', 'correct_answer', 'gold', 'hidden tests',
            'future H2/H3 outcomes', 'other repeats'],
        rule='format absent OR syntax invalid OR visible tool/protocol error OR explicit length finish',
        legality='Decision after complete H1; runner-observable signals need not have been fed to H1 model',
        costs='Observed target-returned token subtotal; retries and final grader costs not captured',
        source_sidecars='H1 generation artifacts newly SHA-frozen in E05; source result SHA is E03-verified',
        no_llm_calls=True, no_generated_code_execution=True)


def extract_probes(core_rows, root=ROOT):
    """Return (bank, aggregate audit, registry); bank contains no outcome labels."""
    root = Path(root)
    selected = [r for r in core_rows if all(r.get(k) == value for k, value in PROBE.items())]
    bank, coverage, sidecar_summary = {}, defaultdict(Counter), defaultdict(Counter)
    source_digest_lines = []
    for row in selected:
        if row.get('split') not in ('train', 'validation'):
            raise ValueError('Protected router test source must not be opened')
        if row.get('repeat') not in (1, 2, 3):
            raise ValueError('Unexpected probe repeat')
        key = row['benchmark'], row['task_id'], row['repeat']
        if key in bank:
            raise ValueError('Duplicate single-probe key')
        path = root / row['source']
        raw_bytes = path.read_bytes()
        if digest(raw_bytes) != row['source_sha256']:
            raise ValueError('Frozen E03 H1 source SHA mismatch: ' + str(path))
        raw = json.loads(raw_bytes)
        if raw.get('task_id') != row['task_id']:
            raise ValueError('Probe source task identity mismatch')
        sidecars, provenance = {}, []
        names = (['base_solution.py'] if row['benchmark'] == 'Spreadsheet' else
                 ['conversation.json'] if row['benchmark'] in {'Hotpot Context', 'Hotpot FullWiki',
                 'LiveMath', 'SQuAD', 'SimpleQA'} else [])
        for name in names:
            adjacent = path.parent / name
            if adjacent.is_file():
                data = adjacent.read_bytes()
                sidecars[name] = json.loads(data) if name.endswith('.json') else data.decode()
                provenance.append(dict(path=str(adjacent.relative_to(root)), sha256=digest(data),
                    binding='same H1 source directory; newly SHA-frozen by E05'))
                sidecar_summary[row['benchmark']][name] += 1
            else:
                provenance.append(dict(path=str(adjacent.relative_to(root)), status='unavailable'))
        visible = sanitize_probe(row['benchmark'], raw, sidecars)
        features = features_from_visible(visible)
        record = dict(benchmark=row['benchmark'], task_id=row['task_id'], repeat=row['repeat'],
            split=row['split'], canonical_group=row['canonical_group'],
            source=row['source'], source_sha256=row['source_sha256'],
            sidecars=provenance, visible=visible, **features)
        bank[key] = record
        count = coverage[row['benchmark']]
        count['records'] += 1
        count[row['split']] += 1
        count['rule_flag'] += features['rule_flag']
        for group in ('resource_features', 'telemetry_features'):
            for name, value in features[group].items():
                count['available:' + name] += value is not None
        observed = row.get('observed_tokens')
        measured = features['resource_features']['total_tokens']
        if observed != measured:
            raise ValueError('Probe target token subtotal differs from frozen E03 measurement')
        source_digest_lines.append((row['source'], row['source_sha256'], provenance))
    expected = {(b, t, repeat) for b, t, _ in bank for repeat in (1, 2, 3)}
    if not bank or set(bank) != expected:
        raise ValueError('Incomplete single-H1 probe repeat roster')
    protocol_hashes = {}
    for benchmark in coverage:
        protocol = root / SOURCE_PROTOCOLS[benchmark]
        if protocol.is_file():
            protocol_hashes[SOURCE_PROTOCOLS[benchmark]] = digest(protocol.read_bytes())
    audit = dict(schema_version=1, probe=PROBE, records=len(bank),
        task_views=len({(b, t) for b, t, _ in bank}), repeats=[1, 2, 3],
        rows_are_single_probe=True, multi_repeat_aggregation=False,
        source_sha_all_match_E03=True, target_tokens_all_match_E03=True,
        source_bundle_sha256=digest(json.dumps(sorted(source_digest_lines), sort_keys=True).encode()),
        source_protocol_sha256=protocol_hashes,
        benchmark_coverage={b: dict(c) for b, c in sorted(coverage.items())},
        adjacent_generation_files={b: dict(c) for b, c in sorted(sidecar_summary.items())},
        protected_test_outcomes_parsed=False, outcomes_used_as_features=False,
        grader_tokens_used=False, hidden_test_feedback_used=False,
        source_protocol_caveat='Current source is a field-timing audit, not a claim all historical runtime flags were captured',
        limitations=['UCSB and Spreadsheet target tokens unavailable; retain all rows with missing indicators',
            'No confidence calibration, semantic trajectory encoder, or evaluator-informed progress label',
            'Only explicitly captured finish reasons used; no generic token-exhaustion inference',
            'Adjacent generation artifacts first hashed here, not in E03 source-result checksum'])
    return bank, audit, feature_registry()
