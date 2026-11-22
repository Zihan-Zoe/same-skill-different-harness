"""Development-only inputs for H5 and fixed-High skill-content retrieval.

Scores are supervision, never predictor inputs. E01 TEST paths are excluded
before raw result decoding. Historical Default is never relabelled as High.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from paper_router.code.paths import ROOT, E01_DIR, RESULTS_DIR
from paper_router.code.cross_model_inputs import MODELS, ARCHIVES, load_grades
from paper_router.code.e03_features import build_feature_bank
from paper_router.code.e05_features import (sanitize_probe, features_from_visible,
    feature_registry, RESOURCE_FEATURES, TELEMETRY_FEATURES)
from paper_router.code.cost_audit import extract_measurements
from paper_router.code.e03_h3_inputs import h3_measurements
from paper_router.code import budget_coverage as bc

BENCHMARKS = ('Spreadsheet', 'LiveMath', 'UCSB SOP', 'Amazon', 'SimpleQA',
              'SQuAD', 'Hotpot Context', 'Hotpot FullWiki', 'BigCode')
SKILLS = ('no_skill', 'direct_synthesis', 'skillopt', 'trace2skill')
HARNESSES = ('H0', 'H1', 'H2', 'H3', 'H4')
CACHE = RESULTS_DIR / 'routing_inputs_v1'
METRICS = {b: ('field_accuracy' if b == 'Amazon' else 'exact_match' if b in
    ('SQuAD', 'Hotpot Context', 'Hotpot FullWiki') else 'accuracy' if b == 'SimpleQA'
    else 'pass_at_1' if b == 'BigCode' else 'hard_success_rate') for b in BENCHMARKS}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_gz(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def read_gz(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def locations():
    raw = (E01_DIR / 'freeze_manifest.json').read_bytes()
    frozen, tasks = json.loads(raw), {}
    for split in ('train', 'validation'):
        data = (E01_DIR / f'{split}_outcomes.json').read_bytes()
        assert sha(data) == frozen['partition_sha256'][split]
        for r in json.loads(data):
            assert frozen['splits'][r['canonical_group']] == split
            key = r['benchmark'], r['task_id']
            loc = dict(split=split, canonical_group=r['canonical_group'])
            assert key not in tasks or tasks[key] == loc
            tasks[key] = loc
    return tasks, sha(raw)


def indices(model, tasks):
    stem = MODELS[model]
    audit = ROOT / 'outputs/paper1_integrity_audit_20260907'
    data = json.loads((audit / f'{stem}.json').read_text())
    rows = list(data['rows'])
    evidence = {f'{stem}.json': sha((audit / f'{stem}.json').read_bytes())}
    extra = audit / f'{stem}_supplement.json'
    if extra.exists():
        ext = json.loads(extra.read_text())
        have = {r['source'] for r in rows}
        rows.extend(r for r in ext['rows'] if r['source'] not in have)
        evidence[extra.name] = sha(extra.read_bytes())
    chosen = {}
    for r in rows:
        if r['stage'] != 'S4' or r['budget'] != 'Default':
            continue
        b = r['benchmark']
        if b == 'Amazon' and model in ARCHIVES:
            continue  # Uploaded nine-view reports still use obsolete v1.
        if b == 'Amazon v2':
            b = 'Amazon'
        if (b, r['task_id']) not in tasks:
            continue
        if r['harness'] not in HARNESSES or r['arm'] not in SKILLS:
            continue
        assert r['repeat'] in (1, 2, 3)
        chosen[r['source']] = dict(r, benchmark=b)
    assert len(chosen) == len(tasks) * 60, (model, len(chosen), len(tasks))
    return chosen, evidence


def score(benchmark, result):
    if benchmark == 'Amazon':
        value = result['soft']
    elif benchmark == 'UCSB SOP':
        value = float(result['selected']['evaluation']['success'])
    elif benchmark in ('SQuAD', 'Hotpot Context', 'Hotpot FullWiki'):
        value = result['exact_match']
    else:
        value = result['hard']
    assert isinstance(value, (int, float)) and 0 <= value <= 1
    return float(value)


def costs(model, benchmark, harness, result):
    # H4 diagnostics have different feedback chains and no audited cost adapter.
    if harness == 'H4':
        return dict(tokens=None, calls=None, token_status='H4_diagnostic_cost_not_audited')
    try:
        if harness == 'H3':
            m = h3_measurements(benchmark, model, result)
            return dict(tokens=m['observed_tokens'], calls=m['observed_calls'],
                        token_status=m['token_status'])
        m = extract_measurements(benchmark, result)
        total = (m['observed_input_tokens'] + m['observed_output_tokens']
                 if m['returned_response_tokens_count_consistent'] and model != 'GPT-5.6' else None)
        return dict(tokens=total, calls=m['observed_returned_calls'],
                    token_status='invalid_provider_input_sentinel' if model == 'GPT-5.6'
                    else 'returned_response_token_proxy' if total is not None else 'incomplete_or_missing_usage')
    except ValueError as exc:
        # Preserve quality and explicitly mark an unauditable execution chain.
        return dict(tokens=None, calls=None, token_status='schema_not_audited: ' + str(exc))


def probe_features(model, benchmark, result, skill, sidecars=None):
    view = sanitize_probe(benchmark, result, sidecars or {}, expected_skill=skill)
    if model == 'GPT-5.6':
        view['target_usage'] = None  # Invalid provider input-token sentinel.
    features = features_from_visible(view)
    transforms = {f['name']: f['recommended_transform'] for f in feature_registry()['features']}
    values = []
    for group, keys in (('resource_features', RESOURCE_FEATURES), ('telemetry_features', TELEMETRY_FEATURES)):
        for key in keys:
            v = features[group][key]
            values.append(None if v is None else float(np.log1p(v)) if transforms[key] == 'log1p' else float(v))
    return values


def extract_model(model, tasks, chosen, grades):
    rows, pending, sidecars, sidecar_hashes = [], {}, {}, {}
    sheet_sources = {s for s, r in chosen.items() if r['benchmark'] == 'Spreadsheet' and r['harness'] == 'H1'}
    wanted_code = {str(Path(s).parent / 'base_solution.py'): s for s in sheet_sources}

    def add(source, raw):
        r = chosen[source]
        assert sha(raw) == r['sha256'], source
        d = json.loads(raw)
        assert str(d.get('task_id', d.get('id'))) == r['task_id'], source
        for field, desired in (('harness', r['harness']), ('arm', r['arm'])):
            if field in d:
                assert d[field] == desired, (source, field)
        q = score(r['benchmark'], d)
        if r['benchmark'] == 'SimpleQA':
            g = grades[source]
            assert g['source_sha256'] == r['sha256']
            q = float(g['new_hard'])
        row = dict(model=model, benchmark=r['benchmark'], task_id=r['task_id'],
                   **tasks[r['benchmark'], r['task_id']], skill=r['arm'], harness=r['harness'],
                   repeat=r['repeat'], budget='Default', score=q, metric=METRICS[r['benchmark']],
                   source=source, source_sha256=r['sha256'], **costs(model, r['benchmark'], r['harness'], d))
        if r['harness'] == 'H1':
            if r['benchmark'] == 'Spreadsheet':
                pending[source] = (row, d)
            else:
                row['trajectory'] = probe_features(model, r['benchmark'], d, r['arm'])
        rows.append(row)

    if model in ARCHIVES:
        with tarfile.open(ARCHIVES[model], mode='r|gz') as archive:
            for member in archive:
                if member.name in chosen:
                    add(member.name, archive.extractfile(member).read())
                elif member.name in wanted_code:
                    raw = archive.extractfile(member).read()
                    sidecars[wanted_code[member.name]] = raw.decode()
                    sidecar_hashes[member.name] = sha(raw)
    else:
        for source in chosen:
            add(source, (ROOT / source).read_bytes())
        for code, source in wanted_code.items():
            p = ROOT / code
            if p.exists():
                raw = p.read_bytes()
                sidecars[source] = raw.decode()
                sidecar_hashes[code] = sha(raw)
    for source, (row, d) in pending.items():
        sc = {'base_solution.py': sidecars[source]} if source in sidecars else {}
        row['trajectory'] = probe_features(model, 'Spreadsheet', d, row['skill'], sc)
    assert len(rows) == len(chosen)
    keys = {(r['benchmark'], r['task_id'], r['skill'], r['harness'], r['repeat']) for r in rows}
    assert len(keys) == len(rows)
    print(f'{model}: {len(rows)} TRAIN/DEV executions; {len(sidecar_hashes)} code sidecars', flush=True)
    return rows, dict(records=len(rows), sidecar_sha256=sidecar_hashes,
        token_status=dict(Counter(r['token_status'] for r in rows)))


def high_records(tasks):
    old = json.loads(bc.AUDIT.read_text())['rows']
    lookup = defaultdict(list)
    for r in old:
        if r['stage'] == 'S9' and r['harness'] == 'H2' and r['budget'] == 'High':
            lookup[r['benchmark'], r['arm'], r['repeat']].append(r)
    records, configs = [], []
    for slug, (b, _) in bc.BENCHES.items():
        ids = sorted(t for bb, t in tasks if bb == b)
        for skill in SKILLS:
            for repeat in (1, 2, 3):
                entries = lookup[b, skill, repeat]
                if entries:
                    meta, errors = bc.old_completion(b, 'High', skill, repeat)
                    assert not errors, (b, errors)
                    paths = {r['task_id']: (ROOT / r['source'], r['sha256']) for r in entries if r['task_id'] in ids}
                    config = dict(benchmark=b, skill=skill, repeat=repeat, source='historical_S9', **meta)
                    config['binding'] = 'historical_same_action; full skill/task content equivalence needs further audit' if b in ('Amazon', 'Spreadsheet', 'UCSB SOP') else 'prior_LiveMath_input_audit'
                else:
                    folder = bc.SWEEP / 'test' / slug / 'H2' / 'High' / f'repeat_{repeat}' / skill
                    raw = (folder / 'effective_config.json').read_bytes()
                    cfg = json.loads(raw)
                    summary = json.loads((folder / 'summary.json').read_text())
                    assert summary['status'] == 'complete' and not summary['infra_errors']
                    assert summary['config_sha256'] == sha(raw)
                    assert cfg['budget'] == bc.BUDGETS['High'] and cfg['harness'] == 'H2' and cfg['arm'] == skill
                    paths = {t: (folder / 'tasks' / t.replace('/', '__').replace(':', '__') / 'result.json', None) for t in ids}
                    config = dict(benchmark=b, skill=skill, repeat=repeat, source='new_sweep_20260908',
                                  config_source=str((folder / 'effective_config.json').relative_to(ROOT)), config_sha256=sha(raw),
                                  effective=cfg, binding='saved_skill_hash_and_task_hash')
                assert set(paths) == set(ids)
                configs.append(config)
                for task, (path, expected_sha) in paths.items():
                    raw = path.read_bytes()
                    assert expected_sha is None or sha(raw) == expected_sha
                    d = json.loads(raw)
                    assert str(d.get('task_id', d.get('id'))) == task
                    records.append(dict(model='Qwen', benchmark=b, task_id=task, **tasks[b, task],
                        skill=skill, harness='H2', repeat=repeat, budget='High', score=score(b, d),
                        source=str(path.relative_to(ROOT)), source_sha256=sha(raw),
                        metric=METRICS[b], **costs('Qwen', b, 'H2', d)))
    assert len(records) == len(tasks) * 12
    return records, configs


def build():
    CACHE.mkdir(parents=True, exist_ok=True)
    tasks, frozen_sha = locations()
    features, feature_audit = build_feature_bank([dict(benchmark=b, task_id=t, **loc) for (b, t), loc in tasks.items()])
    save(CACHE / 'texts.json', [dict(benchmark=b, task_id=t, text=text, **tasks[b,t]) for (b,t),text in features.items()])
    all_indices, evidence = {}, {}
    for model in MODELS:
        all_indices[model], evidence[model] = indices(model, tasks)
    sources = {s for index in all_indices.values() for s,r in index.items() if r['benchmark'] == 'SimpleQA'}
    grades = load_grades(sources)
    assert set(grades) == sources
    audits = {}
    def run(model):
        rows, audit = extract_model(model, tasks, all_indices[model], grades)
        path = CACHE / (MODELS[model] + '.jsonl.gz')
        write_gz(path, rows)
        return model, dict(audit, records_file=path.name, records_sha256=sha(path.read_bytes()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        for model, audit in pool.map(run, MODELS):
            audits[model] = audit
    high, configs = high_records(tasks)
    write_gz(CACHE / 'qwen_high.jsonl.gz', high)
    save(CACHE / 'high_configs.json', configs)
    save(CACHE / 'audit.json', dict(freeze_sha256=frozen_sha, source_indices=evidence,
        models=audits, high_records=len(high), high_records_sha256=sha((CACHE / 'qwen_high.jsonl.gz').read_bytes()),
        feature_audit=feature_audit, protected_test_opened=False, new_llm_calls=0,
        input_scope='historically exposed router TRAIN/DEV; not fresh system-level TEST',
        train_dev_counts={b:{s:sum(bb==b and v['split']==s for (bb,_),v in tasks.items())
                                for s in ('train','validation')} for b in BENCHMARKS},
        metrics=METRICS, feature_registry=feature_registry()))
    print('Input extraction complete; protected TEST excluded before result parsing.', flush=True)


if __name__ == '__main__':
    build()
