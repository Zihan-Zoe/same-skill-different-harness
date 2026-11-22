"""Audit sweep coverage without extracting scores or changing experiment state.

The source index includes only benchmarks with a complete 72-cell matrix.
An on-disk result alone never makes a cell complete: completion metadata,
budget, input identities, record hashes and infrastructure errors are checked.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path

from paper_router.code.paths import ROOT, REFINEMENT_DIR

AUDIT = ROOT / 'outputs/paper1_integrity_audit_20260907/qwen.json'
SWEEP = ROOT / 'outputs/paper1_budget_sweep_20260908'
DEST = REFINEMENT_DIR
BENCHES = {'simpleqa': ('SimpleQA', 300), 'squad': ('SQuAD', 300),
           'hotpot_context': ('Hotpot Context', 300),
           'hotpot_fullwiki': ('Hotpot FullWiki', 300), 'livemath': ('LiveMath', 124),
           'spreadsheet': ('Spreadsheet', 280), 'ucsb': ('UCSB SOP', 175),
           'amazon': ('Amazon', 50), 'bigcode': ('BigCode', 43)}
ARMS = ('no_skill', 'direct_synthesis', 'skillopt', 'trace2skill')
BUDGETS = {'Low': dict(max_tokens=4096, max_turns=3, timeout_seconds=120),
           'Medium': dict(max_tokens=16384, max_turns=30, timeout_seconds=360),
           'High': dict(max_tokens=32768, max_turns=60, timeout_seconds=720)}
HISTORICAL = {'LiveMath': 'livemathematicianbench/qwen35_9b_seed42_eval42_final_v1',
              'Spreadsheet': 'spreadsheetbench/s9_full_test280_eval42_diagnostic_v1',
              'UCSB SOP': 'ucsb_sop_bench/s9_h2_budget_eval42_repeat3_v1',
              'Amazon': 'amazon_sop_bench/aircraft_strict_actions_v2_qwen_eval42_v1'}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def rel(path):
    return str(Path(path).relative_to(ROOT))


def evidence(path):
    return dict(source=rel(path), sha256=sha(Path(path).read_bytes()))


def infrastructure(error):
    """Use the running scheduler's classification; retain budget/model failures."""
    return bool(error) and not any(s in str(error).lower() for s in
        ('timed out', 'timeout', 'budget exhausted', 'model produced no executable code'))


def old_completion(bench, budget, arm, repeat):
    base = ROOT / 'outputs/paper1_final' / HISTORICAL[bench]
    if bench == 'LiveMath':
        final = base / 'completion_manifest_s9_repeat3.json'
        value = read(final)
        key = f'S9/summaries/test124_{budget}_{arm}_repeat{repeat}.json'
        expected_sha = value['audits']['S9_test']['summary_hashes'][key]
        summary = base / key
        expected_count = 124
    elif bench in ('Spreadsheet', 'Amazon'):
        name = ('test280_repeat3_diagnostic_freeze.json' if bench == 'Spreadsheet'
                else 'TEST50_repeat3_diagnostic_freeze.json')
        final = base / 'S9' / name
        value = read(final)
        entry = value['summaries'][f'{budget}/{arm}/repeat{repeat}']
        summary = ROOT / entry['path']
        expected_sha = entry['sha256']
        expected_count = 280 if bench == 'Spreadsheet' else 50
    else:
        final = base / 'S9/finalize_manifest.json'
        value = read(final)
        key = f'S9/cells/test175_{arm}_repeat{repeat}/run_manifest.json'
        summary = base / key
        expected_sha = next(x['sha256'] for x in value['cells']
                            if x['path'].endswith(key))
        expected_count = 175 * 3  # one manifest covers all three budgets
    meta = read(summary)
    failures = []
    if not value['status'].startswith('complete'):
        failures.append('historical_finalization_not_complete')
    if sha(summary.read_bytes()) != expected_sha:
        failures.append('historical_summary_hash_mismatch')
    if meta.get('status') != 'complete':
        failures.append('historical_summary_not_complete')
    count = meta.get('task_executions', meta.get('records'))
    if count != expected_count:
        failures.append(f'historical_summary_record_count:{count}')
    recorded_budget = meta.get('effective_budget', meta.get('budget'))
    if isinstance(recorded_budget, dict) and recorded_budget != BUDGETS[budget]:
        failures.append('historical_summary_budget_mismatch')
    if meta.get('infrastructure_errors', 0):
        failures.append('historical_summary_infrastructure_errors')
    return dict(finalization=evidence(final), summary=evidence(summary),
                summary_status=meta.get('status'), summary_records=count,
                recorded_budget=recorded_budget), failures


def scan(dest=DEST):
    started = datetime.now().astimezone().isoformat()
    raw_audit = AUDIT.read_bytes()
    audit = json.loads(raw_audit)
    references, old_groups = defaultdict(set), defaultdict(list)
    for row in audit['rows']:
        if row['stage'] == 'S4' and row['harness'] == 'H1' and row['arm'] == 'no_skill' and row['repeat'] == 1:
            references[row['benchmark']].add(row['task_id'])
        if row['stage'] == 'S9' and row['benchmark'] in HISTORICAL:
            old_groups[(row['benchmark'], row['harness'], row['budget'], row['arm'], row['repeat'])].append(row)
    cells, source_rows, configs = [], defaultdict(list), defaultdict(list)
    for slug, (bench, expected) in BENCHES.items():
        if len(references[bench]) != expected:
            raise ValueError(f'Invalid S4 task-ID reference for {bench}')
        for harness, budget, arm, repeat in itertools.product(('H1', 'H2'), BUDGETS, ARMS, (1, 2, 3)):
            key = (bench, harness, budget, arm, repeat)
            old = old_groups.get(key)
            cell = dict(benchmark=bench, harness=harness, budget=budget, arm=arm,
                        repeat=repeat, expected=expected, status='missing', records=0,
                        errors=0, infrastructure_errors=0, issues=[])
            raw_files = []
            if old:
                cell['provenance'] = 'historical_s9'
                meta, issues = old_completion(bench, budget, arm, repeat)
                cell.update(meta)
                cell['issues'].extend(issues)
                raw_files = [(ROOT / r['source'], r['sha256'], r['task_id']) for r in old]
            else:
                folder = SWEEP / 'test' / slug / harness / budget / f'repeat_{repeat}' / arm
                if not folder.exists():
                    cells.append(cell)
                    continue
                cell['provenance'] = 'new_sweep_20260908'
                summary_file, config_file = folder / 'summary.json', folder / 'effective_config.json'
                cell['status'] = 'in_progress'
                if not summary_file.exists():
                    cell['observed_result_files'] = len(list((folder / 'tasks').glob('*/result.json')))
                    cells.append(cell)
                    continue
                meta, config = read(summary_file), read(config_file)
                cell.update(summary=evidence(summary_file), config=evidence(config_file),
                            summary_status=meta['status'], summary_records=meta['records'],
                            recorded_budget=meta['budget'])
                if meta['status'] != 'complete':
                    cell['issues'].append('summary_not_complete')
                if meta['records'] != expected or config['tasks'] != expected:
                    cell['issues'].append('summary_config_record_count_mismatch')
                if meta['config_sha256'] != cell['config']['sha256']:
                    cell['issues'].append('summary_config_hash_mismatch')
                if meta['budget'] != BUDGETS[budget] or config['budget'] != BUDGETS[budget]:
                    cell['issues'].append('budget_mismatch')
                identities = dict(benchmark=slug, harness=harness, budget=BUDGETS[budget], arm=arm, repeat=repeat, role='test')
                if any(config.get(k) != v for k, v in identities.items()):
                    cell['issues'].append('config_cell_identity_mismatch')
                if (config.get('target_model') != 'Qwen/Qwen3.5-9B'
                    or config.get('temperature') != 0 or config.get('top_p') != 1
                    or config.get('seed') != 42
                    or config.get('chat_template_kwargs') != {'enable_thinking': False}):
                    cell['issues'].append('target_runtime_mismatch')
                configs[bench].append(config)
                cell['tasks_sha256'] = config['tasks_sha256']
                cell['skill_sha256'] = config.get('skill_sha256')
                raw_files = [(p, None, None) for p in sorted((folder / 'tasks').glob('*/result.json'))]
            ids, rows = [], []
            for path, expected_sha, expected_id in raw_files:
                raw = path.read_bytes()
                digest = sha(raw)
                data = json.loads(raw)
                task = str(data.get('task_id', data.get('id')))
                ids.append(task)
                if expected_sha is not None and digest != expected_sha:
                    cell['issues'].append('source_hash_changed')
                if expected_id is not None and task != expected_id:
                    cell['issues'].append('source_task_id_changed')
                for field, desired in (('harness', harness), ('arm', arm)):
                    if field in data and data[field] != desired:
                        cell['issues'].append(f'result_{field}_mismatch')
                error = data.get('error', '')
                cell['errors'] += bool(error)
                cell['infrastructure_errors'] += infrastructure(error)
                # Do not extract score, answer, telemetry outcome, or test label.
                rows.append(dict(source=rel(path), sha256=digest, benchmark=bench,
                                 harness=harness, budget=budget, arm=arm, repeat=repeat,
                                 task_id=task, provenance=cell['provenance']))
            cell['records'] = len(ids)
            cell['unique_task_ids'] = len(set(ids))
            cell['task_ids_sha256'] = sha('\n'.join(sorted(set(ids))).encode())
            cell['task_ids_match_reference'] = set(ids) == references[bench]
            if len(ids) != expected or len(set(ids)) != expected or set(ids) != references[bench]:
                cell['issues'].append('task_id_coverage_mismatch')
            if cell['infrastructure_errors']:
                cell['issues'].append('result_infrastructure_errors')
            cell['issues'] = sorted(set(cell['issues']))
            cell['status'] = 'invalid_or_blocked' if cell['issues'] else 'complete'
            if cell['status'] == 'complete':
                source_rows[bench].extend(rows)
            cells.append(cell)
        print(bench, sum(c['status'] == 'complete' for c in cells if c['benchmark'] == bench), '/72 complete', flush=True)

    summaries = []
    for _, (bench, expected) in BENCHES.items():
        selected = [c for c in cells if c['benchmark'] == bench]
        grid = {h: {b: sum(c['status'] == 'complete' for c in selected if c['harness'] == h and c['budget'] == b)
                    for b in BUDGETS} for h in ('H1', 'H2')}
        summaries.append(dict(benchmark=bench, tasks=expected, expected_cells=72,
                             complete_cells=sum(c['status'] == 'complete' for c in selected),
                             complete=sum(c['status'] == 'complete' for c in selected) == 72,
                             complete_cells_by_harness_budget=grid,
                             expected_per_harness_budget=12,
                             issues=sorted(set(issue for c in selected for issue in c['issues']))))
    full = [s['benchmark'] for s in summaries if s['complete']]
    runtime = {}
    for bench, entries in configs.items():
        runtime[bench] = {key: sorted({json.dumps(c.get(key), sort_keys=True) for c in entries})
                          for key in ('target_model', 'temperature', 'seed', 'chat_template_kwargs',
                                      'workers', 'endpoint', 'source_sha256', 'tasks_sha256')}
    lm_base = ROOT / 'outputs/paper1_final' / HISTORICAL['LiveMath']
    lm_s0, lm_s1 = read(lm_base / 'S0/freeze_manifest.json'), read(lm_base / 'S1/freeze_manifest.json')
    lm_input = lm_s0['data']['locked_test124']
    source_dataset = ROOT / 'data/livemathematicianbench_skillopt_val10_ch8_split/test/items.json'
    actual_dataset_sha = sha(source_dataset.read_bytes())
    normalized_dataset_sha = sha(json.dumps(read(source_dataset), sort_keys=True).encode())
    lm_checks = dict(frozen_test_bytes_match=actual_dataset_sha == lm_input['sha256'],
                     new_task_content_hashes_match=all(c['tasks_sha256'] == normalized_dataset_sha for c in configs['LiveMath']),
                     new_skills_match_historical_freeze=all(c.get('skill_sha256') == lm_s1['arms'][c['arm']]['sha256'] for c in configs['LiveMath']))
    if 'LiveMath' in full and not all(lm_checks.values()):
        raise ValueError(f'LiveMath frozen inputs do not match: {lm_checks}')
    coverage = dict(schema_version=1, started_at=started, finished_at=datetime.now().astimezone().isoformat(),
                    source_audit=evidence(AUDIT), scope='Qwen; H1/H2 x Low/Medium/High x four arms x repeats 1,2,3',
                    budgets=BUDGETS, complete_benchmarks=full, benchmarks=summaries, cells=cells,
                    scheduler_snapshot=read(SWEEP / 'scheduler_status.json'),
                    current_schedule_config=read(SWEEP / 'schedule_config.json'),
                    new_runtime_unique_values=runtime, livemath_old_new_input_checks=lm_checks,
                    limitations=[
                        'Coverage is not controlled causal comparability. Old H2 and new H1 for LiveMath differ in collection time; old vLLM command/version and concurrency are not captured by its S0/S1/summary artifacts.',
                        'LiveMath test contents and skill hashes agree; current protocol source hash is captured only for the new sweep. Historical implementation equivalence is not established by coverage.',
                        'Timeout, output tokens and interaction caps change jointly. Each backend retains native recovery limits; these are not three independent token-only experiments.',
                        'Scheduler error classification is reused: timeout/budget exhaustion/model code failure are retained observations. Other recorded errors block completeness.',
                        'No score values are extracted. All task IDs are checked for coverage; downstream E02 must select frozen train/validation before reading scores.',
                        'Three repeats use the same evaluation seed 42; they are repeated executions, not independent random-seed trials.',
                        'Cost completeness and skill-development isolation require separate audits.'])
    rows = sorted((r for b in full for r in source_rows[b]), key=lambda r: (r['benchmark'], r['harness'], r['budget'], r['arm'], r['repeat'], r['task_id']))
    index = dict(schema_version=1, generated_at=coverage['finished_at'], complete_benchmarks=full,
                 records=len(rows), coverage_file='budget_coverage.json', scores_extracted=False, rows=rows)
    dest.mkdir(parents=True, exist_ok=True)
    for name, payload in (('budget_coverage.json', coverage), ('budget_source_index.json', index)):
        (dest / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(complete_benchmarks=full, indexed_records=len(rows), output=str(dest)), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEST)
    scan(parser.parse_args().output_dir)
