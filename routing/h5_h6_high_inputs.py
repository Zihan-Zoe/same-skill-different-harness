"""Read Qwen H1 High on the already frozen E01 DEV tasks only.

Historical native paths contain a directory named ``test``. That is not the
router partition: E01 validation IDs are selected before any task result file
is opened. This loader never scans/decodes the remaining result files and never
substitutes Default for High. No inference or experiment output is generated.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from paper_router.code import budget_coverage as bc
from paper_router.code import routing_study_inputs as io
from paper_router.code.h2_high_skill_retrieval import load_frozen_documents, FROZEN_ROOTS
from paper_router.code.paths import ROOT, E01_DIR


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _evidence(path):
    return dict(path=str(path.relative_to(ROOT)), sha256=_sha(path.read_bytes()))


def _dev_locations():
    freeze_path = E01_DIR / 'freeze_manifest.json'
    freeze = json.loads(freeze_path.read_bytes())
    path = E01_DIR / 'validation_outcomes.json'; raw = path.read_bytes()
    if _sha(raw) != freeze['partition_sha256']['validation']:
        raise ValueError('E01 validation partition changed')
    tasks = {}
    for row in json.loads(raw):
        if freeze['splits'][row['canonical_group']] != 'validation':
            raise ValueError('Non-DEV canonical group in validation partition')
        key = row['benchmark'], row['task_id']
        value = row['canonical_group']
        if key in tasks and tasks[key] != value:
            raise ValueError('Inconsistent E01 task group')
        tasks[key] = value
    return tasks, dict(freeze=_evidence(freeze_path), validation=_evidence(path))


def _skill_binding(benchmark, cfg, arm, audit):
    expected = audit[arm]['sha256']
    if cfg.get('skill_sha256'):
        if cfg['skill_sha256'] != expected:
            raise ValueError('Recorded skill hash differs from frozen document')
        return dict(kind='saved_skill_sha256', sha256=expected)
    if benchmark == 'Spreadsheet':
        package = cfg['package']
        if package['sha256'] != expected or package.get('package_sha256') != audit[arm].get('package_sha256'):
            raise ValueError('Recorded Spreadsheet package differs from S1')
        return dict(kind='saved_frozen_package_record', sha256=expected,
                    package_sha256=package.get('package_sha256'))
    if benchmark == 'Amazon':
        frozen = bc.SWEEP / 'frozen_amazon/protocol.py'
        root = ROOT / 'outputs/paper1_final' / FROZEN_ROOTS[benchmark]
        s0 = json.loads((root / 'S0/freeze_manifest.json').read_bytes())
        digest = _sha(frozen.read_bytes())
        runner = ROOT / 'AmazonSOPBench/paper1_final/paper1_aircraft_final_v2/s9.py'
        if (cfg.get('frozen_runner_sha256') != digest
                or s0['implementation']['runner_sha256'] != digest
                or cfg['source_sha256'] != _sha(runner.read_bytes())):
            raise ValueError('Amazon archived runner/S0/current S9 hashes do not agree')
        # The hash-matched S9 runner calls _require_base_freezes -> _validate_s1
        # before loading an arm. This reconstructs declared binding, rather than
        # inventing a per-run skill_sha256 absent from the historical config.
        if 'base._validate_s1(root)' not in runner.read_text():
            raise ValueError('Amazon S9 no longer checks its frozen skill manifest')
        return dict(kind='reconstructed_frozen_runner_S1_binding', sha256=expected,
            frozen_runner=_evidence(frozen), s9_runner=_evidence(runner),
            caveat='Per-run skill_sha256 was not captured; exact historical environment equivalence is not asserted.')
    raise ValueError('No captured or auditable skill-content binding')


def load_h1_high_dev():
    """Return (records, provenance), omitting entire invalid benchmark blocks.

    Each available benchmark has exactly DEV_tasks × four skills × 3 repeats.
    Missing/invalid blocks receive an explicit reason; they are never zero-filled.
    """
    tasks, freeze = _dev_locations(); records = []; audits = []
    for slug, (benchmark, native_task_count) in bc.BENCHES.items():
        task_ids = sorted(t for b, t in tasks if b == benchmark)
        bench_audit = dict(benchmark=benchmark, status='unavailable', dev_tasks=len(task_ids),
            expected_dev_records=len(task_ids)*12, harness='H1', budget='High', cells=[])
        try:
            if not task_ids:
                raise ValueError('No frozen DEV task IDs for benchmark')
            _, skill_audit = load_frozen_documents(benchmark)
            skill_audit = {r['skill']: r for r in skill_audit}
            selected = []; task_hashes = set()
            # Complete metadata/path preflight before reading this benchmark's
            # first selected score. No unselected task output is decoded.
            for arm in io.SKILLS:
                for repeat in (1, 2, 3):
                    folder = bc.SWEEP / 'test' / slug / 'H1/High' / f'repeat_{repeat}' / arm
                    cfg_path = folder / 'effective_config.json'; summary_path = folder / 'summary.json'
                    raw = cfg_path.read_bytes(); cfg = json.loads(raw)
                    summary = json.loads(summary_path.read_bytes())
                    if (summary['status'] != 'complete' or summary.get('infra_errors')
                            or summary.get('infrastructure_errors') or summary['config_sha256'] != _sha(raw)
                            or summary['records'] != native_task_count or cfg['tasks'] != native_task_count):
                        raise ValueError('Incomplete or hash-inconsistent source cell')
                    if cfg['budget'] != bc.BUDGETS['High'] or summary['budget'] != bc.BUDGETS['High']:
                        raise ValueError('Source is not the frozen High budget')
                    desired = dict(benchmark=slug, harness='H1', arm=arm, repeat=repeat, role='test',
                        target_model='Qwen/Qwen3.5-9B', temperature=0., top_p=1., seed=42,
                        chat_template_kwargs={'enable_thinking': False})
                    if any(cfg.get(k) != v for k, v in desired.items()):
                        raise ValueError('Source runtime/cell identity mismatch')
                    if any(summary.get(k) != v for k, v in dict(harness='H1', arm=arm, repeat=repeat).items()):
                        raise ValueError('Summary cell identity mismatch')
                    paths = {t: folder / 'tasks' / t.replace('/', '__').replace(':', '__') / 'result.json' for t in task_ids}
                    if len(set(paths.values())) != len(task_ids) or any(not p.is_file() for p in paths.values()):
                        raise ValueError('Frozen DEV task-path coverage is incomplete')
                    binding = _skill_binding(benchmark, cfg, arm, skill_audit)
                    task_hashes.add(cfg['tasks_sha256'])
                    cell = dict(skill=arm, repeat=repeat, configuration=_evidence(cfg_path),
                        summary=_evidence(summary_path), native_tasks=native_task_count,
                        selected_dev_tasks=len(task_ids), tasks_sha256=cfg['tasks_sha256'],
                        skill_binding=binding, effective_budget=cfg['budget'],
                        source_sha256=cfg['source_sha256'], grader=cfg.get('grader'))
                    bench_audit['cells'].append(cell); selected.append((arm, repeat, paths, cell))
            if len(task_hashes) != 1:
                raise ValueError('Input content hashes differ across skill/repeat cells')
            bench_records = []
            for arm, repeat, paths, cell in selected:
                source_hashes = []
                for task_id, path in paths.items():
                    raw = path.read_bytes(); result = json.loads(raw); digest = _sha(raw)
                    if str(result.get('task_id', result.get('id'))) != task_id:
                        raise ValueError('Result task ID differs from selected DEV task')
                    if any(k in result and result[k] != v for k, v in [('harness', 'H1'), ('arm', arm)]):
                        raise ValueError('Result action identity differs from cell')
                    bench_records.append(dict(model='Qwen', benchmark=benchmark, task_id=task_id,
                        canonical_group=tasks[benchmark, task_id], skill=arm, repeat=repeat,
                        harness='H1', budget='High', split='validation', score=io.score(benchmark, result),
                        metric=io.METRICS[benchmark], source=str(path.relative_to(ROOT)),
                        source_sha256=digest, **io.costs('Qwen', benchmark, 'H1', result)))
                    source_hashes.append((task_id, digest))
                cell['dev_source_hashes_sha256'] = _sha(json.dumps(source_hashes, sort_keys=True).encode())
            keys = {(r['task_id'], r['skill'], r['repeat']) for r in bench_records}
            expected = {(t, s, r) for t in task_ids for s in io.SKILLS for r in (1, 2, 3)}
            if keys != expected or len(bench_records) != len(expected):
                raise ValueError('Duplicate or incomplete paired DEV result coverage')
            records.extend(bench_records)
            bench_audit.update(status='available_with_reconstructed_skill_binding' if benchmark == 'Amazon' else 'available',
                               records=len(bench_records), tasks_sha256=next(iter(task_hashes)))
        except (OSError, KeyError, ValueError, AssertionError) as exc:
            bench_audit['reason'] = type(exc).__name__ + ': ' + str(exc)
        audits.append(bench_audit)
    provenance = dict(schema='qwen_h1_high_frozen_dev_v1', model='Qwen', harness='H1', budget='High',
        partition='E01 validation only', freeze=freeze, benchmarks=audits, records=len(records),
        locked_TEST_results_opened=False, new_model_calls=0,
        aggregation='equal four skills x three repeats, then mean over the same frozen DEV tasks',
        missing_policy='omit unavailable benchmark; never substitute Default or zero-fill',
        scope_caveat='Native source directory name test is historical; task IDs are filtered to E01 DEV before result parsing.')
    return records, provenance
