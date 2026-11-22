"""Additional E02 historical BigCode v1/UCSB actions; preserves earlier freezes."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
from pathlib import Path
import tarfile

from paper_router.code import cross_model_inputs as base
from paper_router.code.cost_audit import extract_measurements

BENCHMARKS = ('BigCode', 'UCSB SOP')


def development_tasks():
    freeze_raw = (base.ARTIFACTS / 'freeze_manifest.json').read_bytes()
    freeze = json.loads(freeze_raw)
    tasks = {}
    for split in ('train', 'validation'):
        raw = (base.ARTIFACTS / f'{split}_outcomes.json').read_bytes()
        if base.sha(raw) != freeze['partition_sha256'][split]:
            raise ValueError('Frozen partition changed')
        for row in json.loads(raw):
            if row['benchmark'] not in BENCHMARKS:
                continue
            if freeze['splits'][row['canonical_group']] != split:
                raise ValueError('Canonical split mismatch')
            key = row['benchmark'], row['task_id']
            value = {'split': split, 'canonical_group': row['canonical_group']}
            if key in tasks and tasks[key] != value:
                raise ValueError('Task split conflict')
            tasks[key] = value
    return tasks, base.sha(freeze_raw)


def declared_signature(benchmark, manifest):
    if benchmark == 'BigCode':
        p = manifest['protocol']
        if p['protocol'] != 'paper1_bigcodebench_hard_instruct_v1':
            raise ValueError('Only historical BigCode v1 is admitted')
        return {'protocol': p['protocol'], 'data': manifest['data'],
                'split_manifest_sha256': manifest['split_manifest_sha256'],
                'evaluator': {key: manifest['official_evaluator'][key] for key in
                              ('revision', 'runner_sha256', 'isolation')},
                'declared_budget_and_harness': {key: p[key] for key in
                    ('harnesses', 'max_recovery_attempts', 'max_tokens', 'timeout_seconds',
                     'official_task_timeout_seconds', 'sandbox_outer_timeout_seconds',
                     'evaluator_backend', 'evaluator_network', 'evaluator_dependency_compatibility')}}
    if manifest['protocol']['protocol'] != 'paper1_ucsb_sop_common_harness_v1':
        raise ValueError('Unexpected UCSB protocol')
    return {'protocol_sha256': manifest['protocol_sha256'],
            'locked_test_sha256': manifest['locked_test']['sha256'],
            'locked_test_count': manifest['locked_test']['count'],
            'protocol': manifest['protocol']}


def audit_metadata(metadata):
    report = {}
    for benchmark, code in [('BigCode', 'bigcode'), ('UCSB SOP', 'ucsb')]:
        all_models = {}
        reference = None
        for model, meta in metadata.items():
            # S9 directories also carry S0; use the main S4 root convention.
            s0 = [(k, v) for k, v in meta.items() if code in k
                  and k.endswith('/S0/freeze_manifest.json') and '/s9_' not in k]
            s1 = [(k, v) for k, v in meta.items() if code in k
                  and k.endswith('/S1/freeze_manifest.json') and '/s9_' not in k]
            if not s0 or not s1:
                raise ValueError(f'Missing metadata: {benchmark}, {model}')
            declarations = []
            for source, value in s0:
                signature = declared_signature(benchmark, value)
                if reference is None:
                    reference = signature
                if signature != reference:
                    raise ValueError(f'Historical manifest mismatch: {benchmark}, {model}, {source}')
                declarations.append({'source': source, 'signature': signature})
            skill = []
            for source, value in s1:
                digest = value['arms']['no_skill']['sha256']
                if digest != base.sha(b''):
                    raise ValueError('No-skill arm is not empty')
                skill.append({'source': source, 'sha256': digest})
            all_models[model] = {'S0': declarations, 'S1_no_skill': skill}
        report[benchmark] = {'status': 'declared_inputs_and_budget_match', 'models': all_models}
    return report


def make_record(model, index, raw, tasks):
    b, task = index['benchmark'], index['task_id']
    location = tasks[b, task]
    if location['split'] not in ('train', 'validation'):
        raise ValueError('Test result excluded before score parsing')
    if base.sha(raw) != index['sha256']:
        raise ValueError(f"Source SHA mismatch: {index['source']}")
    result = json.loads(raw)
    if result['task_id'] != task or result['harness'] != index['harness'] or result['arm'] != 'no_skill':
        raise ValueError('Result identity mismatch')
    if b == 'BigCode':
        score = result['hard']
        if result.get('telemetry', {}).get('oracle_feedback'):
            raise ValueError('Unexpected oracle feedback')
    else:
        score = result['selected']['evaluation']['success']
    if not isinstance(score, (float, int)) or not 0 <= score <= 1:
        raise ValueError('Unexpected score scale')
    m = extract_measurements(b, result)
    calls = m['observed_returned_calls']
    # For UCSB check the stored counter independently. selected is an alias
    # of one attempt, so never sum its interaction a second time.
    if b == 'UCSB SOP':
        for attempt in result.get('attempts', []):
            interaction = attempt.get('interaction')
            count = attempt.get('telemetry', {}).get('turn_count')
            if isinstance(interaction, list) and count is not None:
                if sum(msg.get('role') == 'assistant' for msg in interaction) != count:
                    raise ValueError('UCSB assistant messages disagree with stored turn count')
    token_status = 'unavailable_native_runtime' if b == 'UCSB SOP' else 'observed_subtotal'
    if model == 'GPT-5.6':
        token_status = 'invalid_input_tokens_sentinel_or_unavailable'
    return dict(benchmark=b, task_id=task, **location, model=model,
                model_id=base.MODEL_IDS[model], action=f"{model}/{index['harness']}/no_skill",
                repeat=index['repeat'], score=float(score), source=index['source'],
                source_sha256=index['sha256'],
                input_tokens=None if model == 'GPT-5.6' else m['observed_input_tokens'],
                output_tokens=m['observed_output_tokens'], returned_calls=calls,
                returned_calls_source=m['returned_calls_source'],
                tokens_count_consistent=m['returned_response_tokens_count_consistent'] and model != 'GPT-5.6',
                cost_status='observed_returned_call_proxy' if calls is not None else 'missing_returned_call_proxy',
                token_status=token_status, total_cost=None, total_cost_complete=False,
                budget_label='historical Default', effective_config=index['config'],
                error_present=bool(result.get('error')), evaluator='historical native scorer',
                comparability_scope='declared_inputs_and_budget_match')


def extract_model(model, chosen, tasks):
    records, seen = [], set()
    def add(source, raw):
        if source in seen:
            raise ValueError('Duplicate source member')
        seen.add(source)
        records.append(make_record(model, chosen[source], raw, tasks))
    if model in base.ARCHIVES:
        with tarfile.open(base.ARCHIVES[model], mode='r|gz') as archive:
            for member in archive:
                if member.name in chosen:
                    if not member.isfile():
                        raise ValueError('Non-file result member')
                    add(member.name, archive.extractfile(member).read())
    else:
        for source in chosen:
            add(source, (base.ROOT / source).read_bytes())
    if seen != set(chosen):
        raise ValueError('Incomplete archive extraction')
    print(f'{model}: {len(records)} additional development records SHA verified', flush=True)
    return records


def run(out=base.DEFAULT_OUT):
    tasks, freeze_sha256 = development_tasks()
    indexes, metadata, evidence = {}, {}, {}
    for model in base.MODELS:
        indexes[model], metadata[model], evidence[model] = base.load_index(model, tasks)
    provenance = audit_metadata(metadata)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(extract_model, model, indexes[model], tasks) for model in base.MODELS]
        records = [record for job in jobs for record in job.result()]
    records.sort(key=lambda r: (r['benchmark'], r['task_id'], r['action'], r['repeat']))
    seen, cells, grouped = set(), defaultdict(set), defaultdict(list)
    for r in records:
        key = r['benchmark'], r['task_id'], r['action'], r['repeat']
        if key in seen or r['split'] == 'test':
            raise ValueError('Duplicate record or test leakage')
        seen.add(key)
        cells[r['benchmark'], r['action'], r['repeat']].add(r['task_id'])
        grouped[r['benchmark'], r['model']].append(r)
    for b in BENCHMARKS:
        expected = {task for bench, task in tasks if bench == b}
        for model in base.MODELS:
            for h in ('H1', 'H2'):
                for repeat in (1, 2, 3):
                    if cells[b, f'{model}/{h}/no_skill', repeat] != expected:
                        raise ValueError('Unpaired additional candidate matrix')
    coverage = [dict(benchmark=b, model=m, records=len(rows),
                     tasks=len({r['task_id'] for r in rows}),
                     missing_returned_calls=sum(r['returned_calls'] is None for r in rows),
                     input_token_records=sum(r['input_tokens'] is not None for r in rows),
                     errors_retained=sum(r['error_present'] for r in rows))
                for (b, m), rows in sorted(grouped.items())]
    out.mkdir(parents=True, exist_ok=True)
    output = out / 'cross_model_additional_records.jsonl.gz'
    with gzip.GzipFile(filename=str(output), mode='wb', mtime=0) as gz, io.TextIOWrapper(gz) as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    report = dict(schema_version=1, source_audits=evidence, freeze_sha256=freeze_sha256,
                  records=len(records), records_sha256=base.sha(output.read_bytes()),
                  primary_benchmarks=list(BENCHMARKS), provenance=provenance, coverage=coverage,
                  split_counts=dict(Counter(r['split'] for r in records)),
                  call_proxy_eligible_benchmarks=[b for b in BENCHMARKS if all(
                      r['returned_calls'] is not None for r in records if r['benchmark'] == b)],
                  limitations=[
                      'Supplement after initial scope audit; preserve earlier V3 records and results.',
                      'Historical BigCode S4 is v1 for all models. Current v2 does not invalidate the common v1 comparison.',
                      'UCSB lacks token usage, but assistant messages recover an observed call proxy.',
                      'BigCode attempts measure returned generation responses. UCSB interaction assistant messages measure returned target responses.',
                      'Do not sum UCSB selected and attempts; selected duplicates one attempt.',
                      'All tasks/NoSkill hashes, declared harness budgets, BigCode evaluator revision+runner and UCSB protocol hashes match.',
                      'Historical runtime/OS/dependency equivalence is not fully captured; declarations are not proof of identical execution environments.',
                      'Provider seed, temperature and infrastructure differ. Actions are model+provider configurations, not isolated model causal effects.',
                      'Returned calls omit failed requests and are not dollars, FLOPs, full execution cost, or comparable model compute.',
                      'No inference, grader execution, or router-test outcome read was performed.'])
    (out / 'cross_model_additional_audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'records': len(records), 'coverage': coverage,
                      'call_proxy_eligible_benchmarks': report['call_proxy_eligible_benchmarks']}, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=base.DEFAULT_OUT)
    run(parser.parse_args().out)
