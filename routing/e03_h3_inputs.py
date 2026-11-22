"""Audited development-only H3 NoSkill/SkillOpt inputs; frozen E03 stays intact.

The entire source selection and metadata are frozen before opening H3 outcomes.
H3 includes its own recovery prefix and revision/replay, not a separately sampled
H2 execution. Every cost below is an observed returned-response proxy, not money.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import io
import json
import math
from pathlib import Path
import tarfile

from paper_router.code import cross_model_inputs as base
from paper_router.code.paths import ROOT, E01_DIR, E03_DIR

DEST = E03_DIR / 'h3_extension' / 'inputs'
ARMS = ('no_skill', 'skillopt')
CROSS_BENCHMARKS = ('BigCode', 'LiveMath', 'SQuAD', 'SimpleQA', 'UCSB SOP')
EXTENSIONS = {'simpleqa': 'SimpleQA', 'squad': 'SQuAD', 'bigcode': 'BigCode',
              'hotpot_context': 'Hotpot Context', 'hotpot_fullwiki': 'Hotpot FullWiki'}
EXTENSION_PREFIX = 'outputs/paper1_final/s4_extension_eval42_repeat3_v1/'


def sha(raw):
    return base.sha(raw)


def canonical_sha(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def write_json(path, value, frozen=False):
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()
    if frozen and path.exists() and path.read_bytes() != raw:
        raise ValueError(f'Frozen H3 input differs: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or not frozen:
        path.write_bytes(raw)


def read_gz(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def development_and_parents():
    raw = (E01_DIR / 'freeze_manifest.json').read_bytes()
    freeze, tasks = json.loads(raw), {}
    hashes = {str((E01_DIR / 'freeze_manifest.json').relative_to(ROOT)): sha(raw)}
    for split in ('train', 'validation'):
        path = E01_DIR / f'{split}_outcomes.json'
        raw = path.read_bytes()
        if sha(raw) != freeze['partition_sha256'][split]:
            raise ValueError('Frozen E01 development partition changed')
        hashes[str(path.relative_to(ROOT))] = sha(raw)
        for row in json.loads(raw):
            if freeze['splits'][row['canonical_group']] != split:
                raise ValueError('Task/group partition mismatch')
            key = row['benchmark'], row['task_id']
            location = dict(split=split, canonical_group=row['canonical_group'])
            if key in tasks and tasks[key] != location:
                raise ValueError('Conflicting task location')
            tasks[key] = location
    parents = {}
    for path, audit_path in ((E03_DIR / 'core_records.jsonl.gz', E03_DIR / 'core_input_audit.json'),
                             (E03_DIR / 'cross_skills/records.jsonl.gz', E03_DIR / 'cross_skills/audit.json')):
        audit_raw = audit_path.read_bytes()
        actual = sha(path.read_bytes())
        if actual != json.loads(audit_raw)['records_sha256']:
            raise ValueError('Frozen E03 parent cache changed')
        hashes[str(path.relative_to(ROOT))] = actual
        hashes[str(audit_path.relative_to(ROOT))] = sha(audit_raw)
        for row in read_gz(path):
            if row['budget'] != 'Default' or row['harness'] != 'H2' or row['skill'] not in ARMS:
                continue
            key = row['model'], row['benchmark'], row['task_id'], row['skill'], row['repeat']
            if row['split'] not in ('train', 'validation') or tasks[row['benchmark'], row['task_id']] != {
                    'split': row['split'], 'canonical_group': row['canonical_group']}:
                raise ValueError('Protected task in frozen H2 counterpart')
            value = {k: row[k] for k in ('source', 'source_sha256', 'skill_sha256', 'effective_config')}
            if key in parents and any(parents[key][k] != value[k] for k in (
                    'source', 'source_sha256', 'skill_sha256')):
                raise ValueError('Conflicting frozen H2 counterpart')
            parents[key] = value
    return tasks, parents, hashes


def h3_extension_binding(row, metadata):
    """Parse an H3-qualified runner mapping without altering H1/H2 helpers."""
    source_root = row['source'].split('/S4/', 1)[0]
    code = source_root.removeprefix(EXTENSION_PREFIX)
    if (row['harness'] != 'H3' or row['arm'] not in ARMS
            or not source_root.startswith(EXTENSION_PREFIX)
            or EXTENSIONS.get(code) != row['benchmark']):
        raise ValueError('No exact H3 extension mapping')
    runner = ROOT / 'scripts/run_paper1_s4_extension_cell.py'
    raw = runner.read_bytes()
    mappings, harnesses = {}, None
    for node in ast.parse(raw).body:
        if not isinstance(node, ast.Assign):
            continue
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if 'HARNESSES' in names:
            harnesses = ast.literal_eval(node.value)
        if isinstance(node.value, ast.Dict):
            for name in set(names) & {'QUALIFICATION', 'SKILLS'}:
                value = {}
                for k, v in zip(node.value.keys, node.value.values):
                    if not (isinstance(v, ast.BinOp) and isinstance(v.op, ast.Div)
                            and isinstance(v.left, ast.Name) and v.left.id == 'REPO'
                            and isinstance(v.right, ast.Constant) and isinstance(v.right.value, str)):
                        raise ValueError('Runner path declaration changed structurally')
                    value[ast.literal_eval(k)] = v.right.value
                mappings[name] = value
    if not harnesses or 'H3' not in harnesses:
        raise ValueError('Runner does not declare H3')
    s3 = mappings['QUALIFICATION'][code]
    qualification = metadata[s3]
    if (qualification.get('status') != 'qualified_code_and_interface_only'
            or qualification.get('test_access') is not False
            or 'H3' not in qualification.get('harnesses', [])
            or row['arm'] not in qualification.get('arms', [])):
        raise ValueError('Archived S3 does not qualify the H3 arm')
    root = s3.removesuffix('/S3/qualification_freeze.json')
    entry = metadata.get(root + '/S1/freeze_manifest.json', {}).get('arms', {}).get(row['arm'])
    entry = entry or qualification.get('frozen_arms', {}).get(row['arm'])
    if not entry:
        raise ValueError('H3 extension frozen skill missing')
    path = None
    digest = sha(b'')
    if row['arm'] != 'no_skill':
        path = mappings['SKILLS'][code, row['arm']]
        digest = sha((ROOT / path).read_bytes())
    if entry['sha256'] != digest:
        raise ValueError('H3 extension skill bytes differ from archived freeze')
    return root, dict(provenance_binding='runner_linked_declared_provenance',
        runner_source=str(runner.relative_to(ROOT)), runner_source_sha256=sha(raw),
        qualification_source=s3, qualification_canonical_sha256=canonical_sha(qualification),
        verified_skill_source=path, verified_skill_sha256=digest,
        limitation='Exact checked-in runner and archived qualification link; historical per-result runtime code snapshot not captured.')


def source_provenance(row, metadata, counterpart):
    root = row['source'].split('/S4/', 1)[0]
    if root != counterpart['source'].split('/S4/', 1)[0]:
        raise ValueError('H3 and frozen H2 counterpart originate from different run roots')
    binding = dict(provenance_binding='source_root_archived_freeze')
    if root + '/S0/freeze_manifest.json' not in metadata:
        root, binding = h3_extension_binding(row, metadata)
    s0 = root + '/S0/freeze_manifest.json'
    manifest = metadata[s0]
    found = []
    for filename, field in (('S1/freeze_manifest.json', 'arms'),
                             ('S3/qualification_freeze.json', 'frozen_arms')):
        path = root + '/' + filename
        if row['arm'] in metadata.get(path, {}).get(field, {}):
            found.append((path, metadata[path][field][row['arm']]['sha256']))
    hashes = {digest for _, digest in found}
    if hashes != {counterpart['skill_sha256']}:
        raise ValueError('H3 fixed skill differs from frozen H2 counterpart')
    digest = next(iter(hashes))
    if row['arm'] == 'no_skill' and digest != sha(b''):
        raise ValueError('NoSkill must be empty')
    protocol = manifest['protocol']
    extra = {}
    if row['benchmark'] == 'Spreadsheet':
        path = ROOT / 'SpreadsheetBench/paper1_final/paper1_spreadsheet_final/val16_protocol/protocol_nonfull.json'
        raw = path.read_bytes()
        if sha(raw) != manifest['code']['files']['val16_protocol/protocol_nonfull.json']:
            raise ValueError('Spreadsheet historical H3 protocol binding changed')
        protocol = json.loads(raw)
        extra = dict(protocol_source=str(path.relative_to(ROOT)), protocol_source_sha256=sha(raw))
    harnesses = protocol.get('harnesses', {})
    if 'H3' not in harnesses:
        raise ValueError('Archived protocol does not declare H3')
    definition = protocol.get('definitions', {}).get('H3', harnesses.get('H3') if isinstance(harnesses, dict) else None)
    return dict(**binding, **extra, skill_sha256=digest,
        skill_freeze_sources=[path for path, _ in found], s0_source=s0,
        s0_canonical_sha256=canonical_sha(manifest), declared_protocol=protocol,
        declared_h3_definition=definition, parent_h2_source=counterpart['source'],
        parent_h2_source_sha256=counterpart['source_sha256'],
        parent_effective_config=counterpart['effective_config'])


def select_inputs():
    tasks, parents, parent_hashes = development_and_parents()
    selected, audits, metadata_report, coverage = {}, {}, {}, []
    for model, stem in base.MODELS.items():
        path = base.AUDIT / f'{stem}.json'
        raw = path.read_bytes()
        index = json.loads(raw)
        rows, metadata = index['rows'], index['metadata']
        audits[model] = dict(source=str(path.relative_to(ROOT)), sha256=sha(raw))
        supplement = path.with_name(stem + '_supplement.json')
        if supplement.exists():
            raw = supplement.read_bytes()
            extra = json.loads(raw)
            seen = {r['source'] for r in rows}
            rows = rows + [r for r in extra['rows'] if r['source'] not in seen]
            audits[model]['supplement_sha256'] = sha(raw)
        benches = sorted({b for b, _ in tasks}) if model == 'Qwen' else CROSS_BENCHMARKS
        selected[model], cache = {}, {}
        identities = Counter()
        for row in rows:
            key = row['benchmark'], row['task_id']
            if not (key in tasks and row['benchmark'] in benches and row['stage'] == 'S4'
                    and row['budget'] == 'Default' and row['harness'] == 'H3' and row['arm'] in ARMS):
                continue
            if row['repeat'] not in (1, 2, 3):
                raise ValueError('Unexpected historical H3 repeat')
            parent_key = model, row['benchmark'], row['task_id'], row['arm'], row['repeat']
            counterpart = parents[parent_key]
            binding_key = row['source'].split('/S4/', 1)[0], row['arm']
            if binding_key[0] != counterpart['source'].split('/S4/', 1)[0]:
                raise ValueError('H3 and paired H2 source roots differ within a cell')
            if binding_key not in cache:
                cache[binding_key] = source_provenance(row, metadata, counterpart)
            provenance = dict(cache[binding_key], parent_h2_source=counterpart['source'],
                              parent_h2_source_sha256=counterpart['source_sha256'])
            if provenance['skill_sha256'] != counterpart['skill_sha256']:
                raise ValueError('Parent skill identity varies across tasks')
            sidecar, base_sidecar = None, None
            if row['benchmark'] == 'Spreadsheet':
                path = (ROOT / row['source']).with_name('revision_conversation.json')
                if path.is_file():
                    sidecar = dict(source=str(path.relative_to(ROOT)), sha256=sha(path.read_bytes()))
                path = (ROOT / row['source']).with_name('base_conversation.json')
                if path.is_file():
                    base_sidecar = dict(source=str(path.relative_to(ROOT)), sha256=sha(path.read_bytes()))
            chosen = dict(row, **tasks[key], provenance=provenance, revision_sidecar=sidecar, base_sidecar=base_sidecar)
            if row['source'] in selected[model]:
                raise ValueError('Duplicate H3 source')
            selected[model][row['source']] = chosen
            identities[row['benchmark'], row['task_id'], row['arm'], row['repeat']] += 1
        expected = {(b, t, arm, repeat) for b, t in tasks if b in benches
                    for arm in ARMS for repeat in (1, 2, 3)}
        if set(identities) != expected or any(n != 1 for n in identities.values()):
            raise ValueError(f'Incomplete or duplicate H3 development matrix: {model}')
        metadata_report[model] = [dict(root=root, skill=arm, **p) for (root, arm), p in sorted(cache.items())]
        for b in benches:
            for arm in ARMS:
                count = sum(r['benchmark'] == b and r['arm'] == arm for r in selected[model].values())
                coverage.append(dict(model=model, benchmark=b, skill=arm, records=count, tasks=count // 3, repeats=3))
    return selected, dict(parent_sha256=parent_hashes, source_audits=audits,
                          provenance=metadata_report, coverage=coverage), tasks


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def strict_sum(values):
    return sum(values) if values and all(numeric(v) for v in values) else None


def usage_totals(usage, calls, error=False):
    valid = (isinstance(usage, list) and bool(usage) and calls is not None and len(usage) == calls
             and not error and all(isinstance(u, dict) and numeric(u.get('prompt_tokens'))
                                  and numeric(u.get('completion_tokens')) for u in usage))
    return (sum(u['prompt_tokens'] for u in usage), sum(u['completion_tokens'] for u in usage)) if valid else (None, None)


def h3_measurements(benchmark, model, result, revision_conversation=None, base_conversation=None):
    """Count the entire recorded H3 branch exactly once, including discarded replay."""
    telemetry, attempts = result.get('telemetry') or {}, result.get('attempts') or []
    error = bool(result.get('error'))
    if telemetry.get('oracle_feedback') or telemetry.get('gold_feedback') or result.get('oracle_feedback'):
        raise ValueError('H3 cannot include oracle/gold feedback')
    if telemetry.get('harness', 'H3') != 'H3':
        raise ValueError('H3 telemetry harness mismatch')
    calls, usage = None, []
    branch, call_source, limitation = 'error_or_incomplete_branch', '', ''
    latency, base_counter_matches = None, None
    if benchmark == 'Amazon':
        if not error and (len(attempts) != 2 or 'reflection_usage' not in result):
            raise ValueError('Amazon H3 recovery/reflection/replay evidence missing')
        counts = [len(a['raw_turns']) if isinstance(a.get('raw_turns'), list) else None for a in attempts]
        base_calls = strict_sum(counts)
        # Successful two-attempt records establish one returned reflection call;
        # absent reflection token usage blocks tokens rather than erasing that call.
        calls = base_calls + 1 if base_calls is not None and len(attempts) == 2 and 'reflection_usage' in result else None
        usage = [u for a in attempts for u in (a.get('usage') if isinstance(a.get('usage'), list) else [])]
        usage.append(result.get('reflection_usage'))
        branch, call_source = 'recovery_then_reflection_then_reset_replay', 'sum(attempts[*].raw_turns) + one recorded reflection response'
    elif benchmark == 'UCSB SOP':
        if not error and (len(attempts) != 2 or 'reflection' not in result):
            raise ValueError('UCSB H3 recovery/reflection/replay evidence missing')
        counts = []
        for attempt in attempts:
            messages = attempt.get('interaction')
            count = sum(m.get('role') == 'assistant' for m in messages) if isinstance(messages, list) else None
            if count is not None and attempt.get('telemetry', {}).get('turn_count') not in (None, count):
                raise ValueError('UCSB assistant response count disagrees with counter')
            counts.append(count)
        subtotal = strict_sum(counts)
        calls = subtotal + 1 if subtotal is not None and len(attempts) == 2 and 'reflection' in result else None
        latency = strict_sum([a.get('latency_seconds') for a in attempts])
        branch, call_source = 'recovery_then_reflection_then_reset_replay', 'assistant responses in both attempts + one recorded reflection response; selected is an alias'
        limitation = 'Counts target assistant and reflection responses only; token usage and reflection latency not captured. Historical implementation always selects replay, unlike declared invalid-replay fallback.'
    elif benchmark == 'Spreadsheet':
        if not error and telemetry.get('outcome_blind_reflection') is not True:
            raise ValueError('Spreadsheet H3 reflection flag missing')
        first = sum(m.get('role') == 'assistant' for m in base_conversation) if isinstance(base_conversation, list) else None
        last = sum(m.get('role') == 'assistant' for m in revision_conversation) if isinstance(revision_conversation, list) else None
        base_counter_matches = first == telemetry.get('base_turns') if first is not None else None
        calls = strict_sum([first, last]) if first and last else None
        branch, call_source = 'recovery_then_code_revision_with_execution_fallback', 'SHA-verified base and revision conversation assistant responses; telemetry counter cross-checked'
        limitation = 'Historical runtime omits token usage; missing base/revision sidecar leaves calls null. Base-turn counter can include an unexecuted timeout iteration; conversation responses take precedence.'
    elif benchmark == 'BigCode':
        if not error and (len(attempts) < 2 or attempts[-1].get('stage') != 'reflection'):
            raise ValueError('BigCode final H3 reflection attempt missing')
        calls = len(attempts) if attempts else None
        usage = result.get('usage')
        branch, call_source = 'recovery_then_code_reflection_with_execution_fallback', 'attempts including final stage=reflection; usage includes each generation'
    else:
        if not error and telemetry.get('reflection') is not True:
            raise ValueError('H3 response-level reflection flag missing')
        calls = telemetry.get('turns')
        calls = calls if numeric(calls) and calls > 0 else None
        usage = result.get('usage')
        branch, call_source = 'recovery_then_one_outcome_blind_answer_revision', 'telemetry.turns and result.usage include prefix and final revision'
    if error:
        branch = 'error_retained_' + branch
    inp, out = usage_totals(usage, calls, error)
    if model == 'GPT-5.6':
        inp = None  # Uploaded provider input-token sentinel is not measured usage.
    return dict(observed_tokens=inp + out if inp is not None and out is not None else None,
        observed_calls=calls, observed_input_tokens=inp, observed_output_tokens=out,
        observed_calls_source=call_source, branch=branch, cost_limitation=limitation,
        base_turn_counter_matches_observed_responses=base_counter_matches,
        observed_attempt_wall_seconds=latency, total_cost=None, total_cost_complete=False,
        cost_scope='entire recorded H3 target-response branch, including prefix/reflection/replay; returned-response proxy only',
        token_status='invalid_provider_input_tokens_sentinel' if model == 'GPT-5.6' else
                     ('observed_returned_response_subtotal' if inp is not None and out is not None else 'unavailable_or_incomplete_usage'))


def make_record(model, selected, raw, tasks, grades, revision_raw=None, base_raw=None):
    key = selected['benchmark'], selected['task_id']
    if key not in tasks or tasks[key]['split'] not in ('train', 'validation'):
        raise ValueError('Protected H3 outcome excluded before score parsing')
    if selected['harness'] != 'H3' or selected['arm'] not in ARMS or selected['repeat'] not in (1, 2, 3):
        raise ValueError('Unexpected H3 action identity in selected source')
    if sha(raw) != selected['sha256']:
        raise ValueError('H3 source SHA mismatch')
    result = json.loads(raw)
    arm_matches = result.get('arm') == selected['arm']
    if key[0] == 'Spreadsheet' and 'arm' not in result:
        parts = Path(selected['source']).parts
        arm_matches = selected['arm'] in parts and 'H3' in parts
    if result.get('task_id') != key[1] or result.get('harness') != 'H3' or not arm_matches:
        raise ValueError('H3 result identity mismatch')
    if 'repeat' in result and result['repeat'] != selected['repeat']:
        raise ValueError('H3 embedded repeat mismatch')
    revision, base_conversation = None, None
    sidecar = selected.get('revision_sidecar')
    if revision_raw is not None:
        if not sidecar or sha(revision_raw) != sidecar['sha256']:
            raise ValueError('H3 revision sidecar SHA mismatch')
        revision = json.loads(revision_raw)
    if base_raw is not None:
        if not selected.get('base_sidecar') or sha(base_raw) != selected['base_sidecar']['sha256']:
            raise ValueError('H3 base sidecar SHA mismatch')
        base_conversation = json.loads(base_raw)
    measures = h3_measurements(key[0], model, result, revision, base_conversation)
    if key[0] == 'SQuAD' and tasks[key]['canonical_group'] != 'SQuAD/' + result['article_id']:
        raise ValueError('SQuAD canonical article group mismatch')
    if key[0] == 'SimpleQA':
        grade = grades[selected['source']]
        if grade['source_sha256'] != selected['sha256'] or grade.get('feedback_grader_unharmonized'):
            raise ValueError('H3 common SimpleQA grader mismatch')
        score = grade['new_hard']
    elif key[0] == 'UCSB SOP':
        score = result['selected']['evaluation']['success']
    else:
        score = result['hard'] if 'hard' in result else result['exact_match']
    if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Invalid H3 native quality')
    p = selected['provenance']
    telemetry = result.get('telemetry', {})
    effective = dict(indexed_config=selected.get('config', {}), captured_runtime=result.get('runtime'),
        captured_effective_budget=telemetry.get('effective_budget'), declared_protocol=p['declared_protocol'],
        declared_h3_definition=p['declared_h3_definition'],
        provider_model_id=base.MODEL_IDS[model],
        provider_runtime_caveat='Copied protocol model/sampling fields do not establish actual API model or runtime settings.')
    return dict(benchmark=key[0], task_id=key[1], **tasks[key], model=model,
        model_id=base.MODEL_IDS[model], harness='H3', skill=selected['arm'], budget='Default',
        action='|'.join((model, 'H3', selected['arm'], 'Default')), repeat=selected['repeat'],
        score=float(score), **measures, skill_sha256=p['skill_sha256'],
        source=selected['source'], source_sha256=selected['sha256'], effective_config=effective,
        provenance_binding=p['provenance_binding'], s0_source=p['s0_source'],
        skill_freeze_sources=p['skill_freeze_sources'], revision_sidecar=sidecar, base_sidecar=selected.get('base_sidecar'),
        parent_h2_source=p['parent_h2_source'], parent_h2_source_sha256=p['parent_h2_source_sha256'],
        error_present=bool(result.get('error')), regime='main_Default',
        evaluator='common Qwen final-answer grader 20260907' if key[0] == 'SimpleQA' else 'historical native scorer')


def extract_model(model, chosen, tasks, grades):
    records, seen = [], set()
    def add(source, raw):
        if source in seen:
            raise ValueError('Duplicate H3 source member')
        row = chosen[source]
        revision_raw = (ROOT / row['revision_sidecar']['source']).read_bytes() if row.get('revision_sidecar') else None
        base_raw = (ROOT / row['base_sidecar']['source']).read_bytes() if row.get('base_sidecar') else None
        records.append(make_record(model, row, raw, tasks, grades, revision_raw, base_raw))
        seen.add(source)
    if model in base.ARCHIVES:
        with tarfile.open(base.ARCHIVES[model], mode='r|gz') as archive:
            for member in archive:
                if member.name in chosen:
                    if not member.isfile():
                        raise ValueError('Selected H3 archive member is not regular')
                    add(member.name, archive.extractfile(member).read())
    else:
        for source in sorted(chosen):
            add(source, (ROOT / source).read_bytes())
    if seen != set(chosen):
        raise ValueError('Missing frozen H3 archive source')
    print(f'{model}: {len(records)} complete H3 records SHA verified', flush=True)
    return records


def run(out=DEST, inspect_only=False):
    selected, audit, tasks = select_inputs()
    out.mkdir(parents=True, exist_ok=True)
    selection = [dict(model=model, source=source, source_sha256=r['sha256'],
        benchmark=r['benchmark'], task_id=r['task_id'], split=r['split'], canonical_group=r['canonical_group'],
        harness='H3', skill=r['arm'], budget='Default', repeat=r['repeat'],
        skill_sha256=r['provenance']['skill_sha256'], revision_sidecar=r['revision_sidecar'])
        for model, values in selected.items() for source, r in sorted(values.items())]
    config = dict(version='h3-development-inputs-v1', records=len(selection),
        models=list(base.MODELS), qwen_benchmarks=sorted({b for b, _ in tasks}),
        api_benchmarks=list(CROSS_BENCHMARKS), skills=list(ARMS), harness='H3', budget='Default', repeats=[1, 2, 3],
        target_model_calls=0, gpu_count=0, source_selection_sha256=canonical_sha(selection),
        selection='complete E01 development sources only; exact paired H2 run-root and frozen skill identity; no outcome-based selection',
        cost='whole H3 branch includes own prefix plus revision/replay; missing usage null; no additional separate H2 execution charged')
    write_json(out / 'resolved_input_config.json', config, frozen=True)
    write_json(out / 'source_selection.json', selection, frozen=True)
    write_json(out / 'metadata_audit.json', audit, frozen=True)
    # Separately freeze strengthened Spreadsheet base-response evidence; the
    # original H3 outcome/revision selection remains byte-identical.
    base_sources = [dict(source=r['source'], base_sidecar=r['base_sidecar']) for values in selected.values()
                    for r in sorted(values.values(), key=lambda r: r['source']) if r['benchmark'] == 'Spreadsheet']
    write_json(out / 'base_conversation_sources.json', base_sources, frozen=True)
    print(json.dumps(config, ensure_ascii=False), flush=True)
    if inspect_only:
        write_json(out / 'inspection_code_freeze.json', {'source': str(Path(__file__).relative_to(ROOT)),
                   'sha256': sha(Path(__file__).read_bytes())}, frozen=True)
        samples = {}
        for row in sorted(selected['Qwen'].values(), key=lambda r: r['source']):
            key = row['benchmark'], row['arm']
            if key in samples:
                continue
            raw = (ROOT / row['source']).read_bytes()
            if sha(raw) != row['sha256']:
                raise ValueError('Inspection source changed')
            value = json.loads(raw)
            samples[key] = dict(benchmark=key[0], skill=key[1], keys=sorted(value),
                telemetry=value.get('telemetry'), attempt_count=len(value.get('attempts', [])),
                attempt_keys=sorted(value['attempts'][0]) if value.get('attempts') else [],
                reflection_usage_type=type(value.get('reflection_usage')).__name__,
                revision_sidecar_present=bool(row['revision_sidecar']))
        print(json.dumps(list(samples.values()), ensure_ascii=False), flush=True)
        return config
    write_json(out / 'implementation_freeze.json', {str(Path(__file__).relative_to(ROOT)): sha(Path(__file__).read_bytes()),
        'paper_router/code/cross_model_inputs.py': sha((ROOT / 'paper_router/code/cross_model_inputs.py').read_bytes())}, frozen=True)
    grade_sources = {source for values in selected.values() for source, r in values.items() if r['benchmark'] == 'SimpleQA'}
    grades = base.load_grades(grade_sources)
    if set(grades) != grade_sources:
        raise ValueError('Incomplete H3 common grader coverage')
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(extract_model, model, selected[model], tasks, grades) for model in base.MODELS]
        records = [r for f in futures for r in f.result()]
    records.sort(key=lambda r: (r['benchmark'], r['task_id'], r['action'], r['repeat']))
    payload = io.BytesIO()
    with gzip.GzipFile(fileobj=payload, mode='wb', mtime=0) as compressed:
        for row in records:
            compressed.write((json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n').encode())
    path = out / 'records.jsonl.gz'
    raw = payload.getvalue()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError('Existing H3 normalized records changed')
    path.write_bytes(raw)
    grouped = defaultdict(list)
    for row in records:
        grouped[row['model'], row['benchmark'], row['skill']].append(row)
    coverage = [dict(model=m, benchmark=b, skill=s, records=len(rs),
        tasks=len({r['task_id'] for r in rs}), missing_tokens=sum(r['observed_tokens'] is None for r in rs),
        missing_calls=sum(r['observed_calls'] is None for r in rs), errors_retained=sum(r['error_present'] for r in rs),
        base_counter_disagreements=sum(r['base_turn_counter_matches_observed_responses'] is False for r in rs),
        branches=dict(Counter(r['branch'] for r in rs))) for (m, b, s), rs in sorted(grouped.items())]
    report = dict(config, records_sha256=sha(raw), coverage=coverage,
        parent_sha256=audit['parent_sha256'], source_audits=audit['source_audits'],
        split_counts=dict(Counter(r['split'] for r in records)),
        metadata_audit_sha256=sha((out / 'metadata_audit.json').read_bytes()),
        base_conversation_sources_sha256=sha((out / 'base_conversation_sources.json').read_bytes()),
        common_grader_sha256=sha(base.GRADER.read_bytes()), source_selection_verified=True,
        limitations=['H3 is an independent historical branch execution, not continuation from the separately measured H2 repeat.',
                    'Exact source SHA, own-run-root S0/S1/S3 and frozen H2 counterpart verified; historical runtime equivalence remains limited.',
                    'Observed target-response counts exclude failed requests, environment messages, tools and scoring costs; not dollars.',
                    'UCSB token usage and reflection latency absent; implementation always selects replay despite declared invalid-replay fallback.',
                    'Spreadsheet tokens absent; H3 call proxy requires its separate SHA-verified revision conversation.',
                    'GPT input tokens invalidated; SimpleQA uses the existing shared grader.',
                    'All E01 router-test outcomes excluded before parsing; historical benchmark-test inputs are development partitions, not fresh confirmation.'])
    write_json(out / 'audit.json', report, frozen=True)
    with (out / 'coverage.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage[0]))
        writer.writeheader()
        writer.writerows(dict(r, branches=json.dumps(r['branches'], sort_keys=True)) for r in coverage)
    public_audit = dict(records=len(records), records_sha256=sha(raw), coverage=coverage,
        split_counts=report['split_counts'], parent_sha256=audit['parent_sha256'],
        source_audits=audit['source_audits'], source_selection_sha256=config['source_selection_sha256'],
        identity_checks={'source_sha': 'all verified', 'task_repeat_coverage': 'complete',
                         'same_h2_source_root': 'all paired', 'same_frozen_skill_sha': 'all paired',
                         'simpleqa_common_grader_records': len(grades), 'h3_only': True},
        limitations=report['limitations'])
    write_json(out / 'comparability_resource_audit.json', public_audit, frozen=True)
    print(json.dumps({'records': len(records), 'coverage': coverage}, ensure_ascii=False), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEST)
    parser.add_argument('--inspect-only', action='store_true')
    args = parser.parse_args()
    run(args.out, args.inspect_only)
