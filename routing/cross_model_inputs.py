"""Extract audited, development-only historical model/provider actions for E02.

No model calls. No new outcomes are created. The frozen router test partition
is excluded before opening a result or parsing its score. Archived inputs are
streamed; unrelated members are never extracted or parsed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

from paper_router.code.cost_audit import extract_measurements
from paper_router.code.paths import ROOT, E01_DIR, DECISION_DIR

AUDIT = ROOT / 'outputs/paper1_integrity_audit_20260907'
ARTIFACTS = E01_DIR  # Historical alias for the frozen input partition directory.
DEFAULT_OUT = DECISION_DIR
GRADER = ROOT / 'outputs/simpleqa_common_qwen_grader_20260907/regraded_results.jsonl.gz'
MODELS = {'Qwen': 'qwen', 'Sonnet 4.6': 'sonnet_4.6',
          'Sonnet 5': 'sonnet_5', 'GPT-5.6': 'gpt-5.6'}
ARCHIVES = {
    'Sonnet 5': ROOT / 'outputs/cross_model/sonnet5/paper1_cross_model_claude_sonnet5_outputs_20260903.tar.gz',
    'GPT-5.6': ROOT / 'outputs/cross_model/gpt5_6/paper1_cross_model_openai_gpt56_sol_outputs_20260906.tar.gz',
}
PRIMARY = ('LiveMath', 'SQuAD', 'SimpleQA')
EXPLORATORY = ('Hotpot Context', 'Hotpot FullWiki')
MODEL_IDS = {'Qwen': 'Qwen/Qwen3.5-9B', 'Sonnet 4.6': 'us.anthropic.claude-sonnet-4-6',
             'Sonnet 5': 'us.anthropic.claude-sonnet-5', 'GPT-5.6': 'us.openai.gpt-5.6-sol'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_development_tasks(artifacts=ARTIFACTS):
    """Use hash-frozen train/validation only, including SQuAD article groups."""
    freeze_raw = (artifacts / 'freeze_manifest.json').read_bytes()
    freeze = json.loads(freeze_raw)
    tasks = {}
    for split in ('train', 'validation'):
        raw = (artifacts / f'{split}_outcomes.json').read_bytes()
        if sha(raw) != freeze['partition_sha256'][split]:
            raise ValueError(f'Changed frozen {split} outcomes')
        for row in json.loads(raw):
            if row['benchmark'] not in PRIMARY + EXPLORATORY:
                continue
            group = row['canonical_group']
            if freeze['splits'][group] != split:
                raise ValueError('Canonical task split mismatch')
            key = row['benchmark'], row['task_id']
            value = {'split': split, 'canonical_group': group}
            if key in tasks and tasks[key] != value:
                raise ValueError(f'Conflicting task grouping: {key}')
            tasks[key] = value
    return tasks, sha(freeze_raw)


def load_index(model, tasks):
    stem = MODELS[model]
    path = AUDIT / f'{stem}.json'
    raw = path.read_bytes()
    index = json.loads(raw)
    evidence = {'path': str(path.relative_to(ROOT)), 'sha256': sha(raw)}
    rows = list(index['rows'])
    supplement = AUDIT / f'{stem}_supplement.json'
    if supplement.exists():
        extra_raw = supplement.read_bytes()
        existing = {r['source'] for r in rows}
        rows.extend(r for r in json.loads(extra_raw)['rows'] if r['source'] not in existing)
        evidence['supplement_sha256'] = sha(extra_raw)
    chosen = {}
    for row in rows:
        if (row['stage'] != 'S4' or row['harness'] not in ('H1', 'H2')
                or row['arm'] != 'no_skill'
                or (row['benchmark'], row['task_id']) not in tasks):
            continue
        if row['budget'] != 'Default' or row['repeat'] not in (1, 2, 3):
            raise ValueError('Unexpected action budget or repeat')
        if row['source'] in chosen:
            raise ValueError('Duplicate source index')
        chosen[row['source']] = row
    if len(chosen) != len(tasks) * 6:
        raise ValueError(f'Incomplete preselected development matrix: {model}, {len(chosen)}')
    return chosen, index['metadata'], evidence


def audit_metadata(metadata):
    """Compare captured task/skill hashes and declared harness budgets, not paths."""
    details = {}
    for benchmark, fragment in [('LiveMath', 'livemath'), ('SQuAD', 'squad'),
                                ('SimpleQA', 'simpleqa'), ('Hotpot', 'hotpot')]:
        per_model = {}
        for model, meta in metadata.items():
            s0 = [(k, v) for k, v in meta.items()
                  if fragment in k and k.endswith('/S0/freeze_manifest.json')]
            s1 = [(k, v) for k, v in meta.items()
                  if fragment in k and k.endswith('/S1/freeze_manifest.json')]
            entries = []
            for source, value in s0:
                p = value['protocol']
                entry = {'source': source,
                         'dataset_sha256': {k: v['sha256'] for k, v in value['data'].items()},
                         'declared_harness_budget': {k: p[k] for k in (
                             'default_budget', 'max_tokens', 'max_recovery_attempts',
                             'max_tool_calls', 'search_top_k', 'timeout_seconds', 'harnesses') if k in p},
                         'evaluator_sha256': {k: value[k]['sha256'] for k in (
                             'official_grader', 'official_evaluator') if k in value}}
                entries.append(entry)
            no_skill = [{'source': source, 'sha256': value['arms']['no_skill']['sha256']}
                        for source, value in s1 if 'no_skill' in value.get('arms', {})]
            per_model[model] = {'captured_freezes': entries, 'no_skill': no_skill}
        if benchmark != 'Hotpot':
            baseline = per_model['Qwen']['captured_freezes'][0]
            for model, value in per_model.items():
                if not value['captured_freezes'] or not value['no_skill']:
                    raise ValueError(f'Missing primary freeze: {benchmark}, {model}')
                for entry in value['captured_freezes']:
                    for field in ('dataset_sha256', 'declared_harness_budget', 'evaluator_sha256'):
                        if entry[field] != baseline[field]:
                            raise ValueError(f'Primary provenance mismatch: {benchmark}, {model}, {field}')
                if any(x['sha256'] != sha(b'') for x in value['no_skill']):
                    raise ValueError('No-skill arm is not empty')
        details[benchmark] = {'models': per_model,
                              'status': 'declared_inputs_and_budget_match' if benchmark != 'Hotpot'
                              else 'exploratory_missing_sonnet46_freeze'}
    return details


def load_grades(selected_sources):
    # Extract the source identifier first. Test scores are not parsed or stored.
    source_pattern = re.compile(r'"source"\s*:\s*("(?:[^"\\]|\\.)*")')
    grades = {}
    with gzip.open(GRADER, 'rt') as stream:
        for line in stream:
            match = source_pattern.search(line)
            if not match:
                raise ValueError('Grader record missing source')
            source = json.loads(match.group(1))
            if source in selected_sources:
                if source in grades:
                    raise ValueError('Duplicate common grade')
                grades[source] = json.loads(line)
    return grades


def make_record(model, index_row, raw, tasks, grades):
    source = index_row['source']
    b, task = index_row['benchmark'], index_row['task_id']
    location = tasks[b, task]
    if location['split'] not in ('train', 'validation'):
        raise ValueError('Test outcomes cannot enter E02 extraction')
    if sha(raw) != index_row['sha256']:
        raise ValueError(f'Historical result SHA mismatch: {source}')
    result = json.loads(raw)
    if result['task_id'] != task or result['harness'] != index_row['harness'] or result['arm'] != 'no_skill':
        raise ValueError('Result identity mismatch')
    if b == 'SQuAD' and location['canonical_group'] != 'SQuAD/' + result['article_id']:
        raise ValueError('SQuAD article grouping mismatch')
    if result.get('telemetry', {}).get('oracle_feedback'):
        raise ValueError('Unexpected oracle feedback in H1/H2')
    if b == 'SimpleQA':
        grade = grades[source]
        if grade['source_sha256'] != index_row['sha256'] or grade['feedback_grader_unharmonized']:
            raise ValueError('Common grader mismatch')
        score = grade['new_hard']
    else:
        score = result['hard'] if 'hard' in result else result['exact_match']
    if not isinstance(score, (int, float)) or not 0 <= score <= 1:
        raise ValueError('Unexpected score scale')
    m = extract_measurements(b, result)
    input_tokens = m['observed_input_tokens']
    if model == 'GPT-5.6':
        input_tokens = None  # Uploaded provider usage has known inputTokens=2 sentinel.
    calls = m['observed_returned_calls']
    return dict(benchmark=b, task_id=task, **location, model=model,
                model_id=MODEL_IDS[model], action=f"{model}/{index_row['harness']}/no_skill",
                repeat=index_row['repeat'], score=float(score), source=source,
                source_sha256=index_row['sha256'], input_tokens=input_tokens,
                output_tokens=m['observed_output_tokens'], returned_calls=calls,
                returned_calls_source=m['returned_calls_source'],
                tokens_count_consistent=m['returned_response_tokens_count_consistent'] and model != 'GPT-5.6',
                cost_status='observed_returned_call_proxy' if calls is not None else 'missing_returned_call_proxy',
                token_status='invalid_input_tokens_sentinel' if model == 'GPT-5.6' else 'observed_subtotal',
                total_cost=None, total_cost_complete=False,
                budget_label='historical Default', effective_config=index_row['config'],
                error_present=bool(result.get('error')),
                evaluator='common Qwen final-answer grader 20260907' if b == 'SimpleQA' else 'historical native scorer',
                comparability_scope='declared_inputs_and_budget_match' if b in PRIMARY else
                                    'exploratory_missing_sonnet46_freeze')


def extract_model(model, chosen, tasks, grades):
    records = []
    seen = set()

    def add(source, raw):
        if source in seen:
            raise ValueError('Duplicate archive member')
        seen.add(source)
        records.append(make_record(model, chosen[source], raw, tasks, grades))

    if model in ARCHIVES:
        with tarfile.open(ARCHIVES[model], mode='r|gz') as archive:
            for member in archive:
                if member.name in chosen:
                    if not member.isfile():
                        raise ValueError('Selected archived result is not a regular file')
                    add(member.name, archive.extractfile(member).read())
    else:
        for source in chosen:
            add(source, (ROOT / source).read_bytes())
    if seen != set(chosen):
        raise ValueError(f'Missing archived sources: {model}')
    print(f'{model}: {len(records)} development results SHA-verified', flush=True)
    return records


def run(out=DEFAULT_OUT):
    tasks, freeze_sha256 = load_development_tasks()
    indexes, metadata, evidence = {}, {}, {}
    for model in MODELS:
        indexes[model], metadata[model], evidence[model] = load_index(model, tasks)
    provenance = audit_metadata(metadata)
    selected_grade_sources = {source for index in indexes.values() for source, row in index.items()
                              if row['benchmark'] == 'SimpleQA'}
    grades = load_grades(selected_grade_sources)
    if set(grades) != selected_grade_sources:
        raise ValueError('Incomplete common grader coverage')
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(extract_model, model, indexes[model], tasks, grades) for model in MODELS]
        records = [record for future in futures for record in future.result()]
    records.sort(key=lambda r: (r['benchmark'], r['task_id'], r['action'], r['repeat']))
    cells = defaultdict(set)
    summaries = defaultdict(list)
    seen = set()
    for row in records:
        key = row['benchmark'], row['task_id'], row['action'], row['repeat']
        if key in seen or row['split'] == 'test':
            raise ValueError('Duplicate result or test leakage')
        seen.add(key)
        cells[row['benchmark'], row['action'], row['repeat']].add(row['task_id'])
        summaries[row['benchmark'], row['model']].append(row)
    for b in PRIMARY + EXPLORATORY:
        expected = {task for benchmark, task in tasks if benchmark == b}
        for model in MODELS:
            for h in ('H1', 'H2'):
                for repeat in (1, 2, 3):
                    if cells[b, f'{model}/{h}/no_skill', repeat] != expected:
                        raise ValueError('Unpaired development candidate matrix')
    coverage = []
    for (b, model), rows in sorted(summaries.items()):
        coverage.append(dict(benchmark=b, model=model, records=len(rows),
                             tasks=len({r['task_id'] for r in rows}),
                             missing_returned_calls=sum(r['returned_calls'] is None for r in rows),
                             observed_input_token_records=sum(r['input_tokens'] is not None for r in rows),
                             token_count_consistent_records=sum(r['tokens_count_consistent'] for r in rows),
                             errors_retained=sum(r['error_present'] for r in rows)))
    out.mkdir(parents=True, exist_ok=True)
    output = out / 'cross_model_records.jsonl.gz'
    with gzip.GzipFile(filename=str(output), mode='wb', mtime=0) as gz, io.TextIOWrapper(gz) as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    report = dict(schema_version=1, source_audits=evidence, freeze_sha256=freeze_sha256,
                  records=len(records), records_sha256=sha(output.read_bytes()),
                  common_grader_sha256=sha(GRADER.read_bytes()),
                  primary_benchmarks=list(PRIMARY), exploratory_benchmarks=list(EXPLORATORY),
                  actions=[f'{model}/{h}/no_skill' for model in MODELS for h in ('H1', 'H2')],
                  coverage=coverage, provenance=provenance,
                  call_proxy_eligible_benchmarks=[b for b in PRIMARY if all(
                      r['returned_calls'] is not None for r in records if r['benchmark'] == b)],
                  split_counts=dict(Counter(r['split'] for r in records)),
                  excluded_benchmarks={'Spreadsheet': 'historical execution source differences',
                      'Amazon': 'Sonnet 4.6 v1 versus v2 in other models',
                      'BigCode': 'historical v1 versus checked-in v2 requires separate protocol audit',
                      'UCSB SOP': 'runtime/cost schema requires a separate comparability audit'},
                  limitations=[
                      'Model+provider configurations; not a causal effect of model weights alone.',
                      'API targets do not support seed. Sonnet 5/GPT-5.6 omit unsupported temperature; Qwen uses temperature 0.',
                      'Copied S0 model fields name Qwen; actual provider target identities come from provider/package audit.',
                      'Captured task hashes, declared budget and no-skill hashes match for primary benches; full historical runtime/source equivalence is not established.',
                      'Historical Default is benchmark-specific and is never relabeled sweep Medium.',
                      'Returned calls are an observed response-count proxy, not FLOPs, dollars or comparable model compute.',
                      'Tokens are observed subtotals; failed/retried requests, tools, final graders and probe costs are not complete.',
                      'GPT inputTokens=2 anomaly is invalidated; GPT input-token costs are null.',
                      'SimpleQA uses the previously completed common final-answer grader; no oracle feedback in selected H1/H2.',
                      'Hotpot is exploratory only because Sonnet 4.6 S0/S1 is absent.',
                      'Frozen router train/validation only; historical data was previously exposed, so this is development evidence.'])
    (out / 'cross_model_audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'records': len(records), 'call_proxy_eligible_benchmarks': report['call_proxy_eligible_benchmarks'],
                      'coverage': coverage}, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    run(args.out)
