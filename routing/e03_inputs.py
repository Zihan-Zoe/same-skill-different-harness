"""Frozen, development-only input matrices for E03; no target-model calls."""
from __future__ import annotations

from collections import defaultdict
import gzip
import io
import json
from pathlib import Path

from paper_router.code.paths import ROOT, CODE_DIR, E00_DIR, E01_DIR, E03_DIR, REFINEMENT_DIR
from paper_router.code.pipeline import read, write, sha, native_score
from paper_router.code.refine_e02 import dev_records
from paper_router.code.cost_audit import extract_measurements
from paper_router.code.e03_cross_skills import extension_linkage

PROTOCOL_PATH = CODE_DIR / 'e03_protocol.json'
PROTOCOL = read(PROTOCOL_PATH)


def freeze(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f'Frozen E03 content changed: {path}; use a new version')
    if not path.exists():
        write(path, value)


def read_gz(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def save_gz(path, rows):
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode='wb', mtime=0) as stream:
        for row in rows:
            stream.write((json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n').encode())
    raw = buffer.getvalue()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f'Frozen E03 records changed: {path}')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return sha(raw)


def action_id(model, harness, skill, budget='Default'):
    return '|'.join((model, harness, skill, budget))


def skill_provenance(row, metadata):
    source_root = row['source'].split('/S4/', 1)[0]
    harness, skill = row['action'].split('/')
    root = source_root
    binding = {'provenance_binding': 'source_root_archived_freeze'}
    if root + '/S1/freeze_manifest.json' not in metadata:
        root, binding = extension_linkage(dict(row, harness=harness, arm=skill), metadata)
    found = []
    for filename, field in (('S1/freeze_manifest.json', 'arms'),
                            ('S3/qualification_freeze.json', 'frozen_arms')):
        key = root + '/' + filename
        arms = metadata.get(key, {}).get(field, {})
        if isinstance(arms, dict) and skill in arms:
            found.append((key, arms[skill]['sha256']))
    digests = {value for _, value in found}
    if len(digests) != 1:
        raise ValueError(f'Missing or conflicting frozen skill: {source_root}/{skill}')
    digest = next(iter(digests))
    if skill == 'no_skill' and digest != sha(b''):
        raise ValueError('NoSkill must be empty')
    return dict(binding, source_root=source_root, skill_sha256=digest,
                skill_freeze_sources=[path for path, _ in found])


def parent_inputs():
    files = [E00_DIR/'source_metadata.json', E01_DIR/'freeze_manifest.json',
             E01_DIR/'train_outcomes.json', E01_DIR/'validation_outcomes.json',
             REFINEMENT_DIR/'observed_cost_records.jsonl.gz',
             REFINEMENT_DIR/'budget_source_index.json', REFINEMENT_DIR/'budget_coverage.json',
             ROOT/'scripts/run_paper1_s4_extension_cell.py']
    return {str(path.relative_to(ROOT)): sha(path.read_bytes()) for path in files}


def core_records():
    """Bind main skills to source freezes; keep sweep a separate source regime."""
    parents = parent_inputs()
    frozen, dev = dev_records()
    metadata = read(E00_DIR/'source_metadata.json')
    costs = {r['source']: r for r in read_gz(REFINEMENT_DIR/'observed_cost_records.jsonl.gz')}
    provenance, signatures, task_locations = {}, {}, {}
    main = []
    for split, rows in dev.items():
        for row in rows:
            group = row['canonical_group']
            if split not in ('train', 'validation') or frozen['splits'][group] != split:
                raise ValueError('Protected or inconsistent source partition')
            b, t = row['benchmark'], row['task_id']
            h, s = row['action'].split('/')
            location = {'split': split, 'canonical_group': group}
            if (b, t) in task_locations and task_locations[b, t] != location:
                raise ValueError('Task location changed')
            task_locations[b, t] = location
            key = (b, row['source'].split('/S4/', 1)[0], h, s)
            if key not in provenance:
                provenance[key] = skill_provenance(row, metadata)
            prov = provenance[key]
            if (b, s) in signatures and signatures[b, s] != prov['skill_sha256']:
                raise ValueError('Main frozen skill differs across source roots')
            signatures[b, s] = prov['skill_sha256']
            c = costs[row['source']]
            if c['source_sha256'] != row['source_sha256']:
                raise ValueError('Cost provenance differs from score')
            if sha((ROOT/row['source']).read_bytes()) != row['source_sha256']:
                raise ValueError('Historical main source changed')
            total = (c['observed_input_tokens'] + c['observed_output_tokens']
                     if c['returned_response_tokens_count_consistent'] else None)
            main.append(dict(benchmark=b, task_id=t, **location, model='Qwen',
                model_id='Qwen/Qwen3.5-9B', harness=h, skill=s, budget='Default',
                action=action_id('Qwen', h, s), repeat=row['repeat'], score=row['score'],
                observed_tokens=total, observed_calls=c['observed_returned_calls'],
                skill_sha256=prov['skill_sha256'], source=row['source'],
                source_sha256=row['source_sha256'], effective_config=row['effective_config_captured'],
                provenance_binding=prov['provenance_binding'], regime='main_Default',
                evaluator=row['evaluator']))
    print(f'E03: verified {len(main)} Qwen main development sources', flush=True)

    coverage = read(REFINEMENT_DIR/'budget_coverage.json')
    index = read(REFINEMENT_DIR/'budget_source_index.json')
    if set(index['complete_benchmarks']) != set(PROTOCOL['budget_benchmarks']):
        raise ValueError('Frozen budget benchmark set differs from E03 protocol')
    cells = {(r['benchmark'], r['harness'], r['budget'], r['arm'], r['repeat']): r
             for r in coverage['cells']}
    sweep = []
    for row in index['rows']:
        key = row['benchmark'], row['task_id']
        if key not in task_locations:
            continue  # protected score files never opened
        b, t = key
        h, s, budget = row['harness'], row['arm'], row['budget']
        cell = cells[b, h, budget, s, row['repeat']]
        if cell['status'] != 'complete' or not cell['task_ids_match_reference']:
            raise ValueError('Unqualified frozen sweep cell')
        expected_hash = signatures[b, s]
        if cell.get('skill_sha256'):
            if cell['skill_sha256'] != expected_hash:
                raise ValueError('Sweep and main skill hashes differ')
        elif not (b == 'LiveMath' and h == 'H2' and cell['provenance'] == 'historical_s9'
                  and all(coverage['livemath_old_new_input_checks'].values())):
            raise ValueError('Sweep skill binding missing')
        raw = (ROOT/row['source']).read_bytes()
        if sha(raw) != row['sha256']:
            raise ValueError('Frozen sweep result changed')
        result = json.loads(raw)
        if result.get('task_id') != t or result.get('harness') != h or result.get('arm') != s:
            raise ValueError('Sweep result identity mismatch')
        measurement = extract_measurements(b, result)
        total = (measurement['observed_input_tokens'] + measurement['observed_output_tokens']
                 if measurement['returned_response_tokens_count_consistent'] else None)
        sweep.append(dict(benchmark=b, task_id=t, **task_locations[key], model='Qwen',
            model_id='Qwen/Qwen3.5-9B', harness=h, skill=s, budget=budget,
            action=action_id('Qwen', h, s, budget), repeat=row['repeat'],
            score=native_score(result), observed_tokens=total,
            observed_calls=measurement['observed_returned_calls'], skill_sha256=expected_hash,
            source=row['source'], source_sha256=row['sha256'], regime='sweep_Low_Medium_High',
            provenance_binding=cell['provenance'],
            effective_config={'recorded_budget': cell['recorded_budget'],
                              'config_evidence': cell.get('config'), 'provenance': cell['provenance']},
            evaluator='historical benchmark-native score'))
    print(f'E03: verified {len(sweep)} frozen sweep development sources', flush=True)
    audit = dict(parent_inputs=parents, qwen_skill_bindings=[dict(benchmark=k[0], harness=k[2],
        skill=k[3], **v) for k, v in sorted(provenance.items())],
        budget_snapshot=coverage['finished_at'], budget_source_regimes=coverage['limitations'],
        no_default_medium_substitution=True, test_outcomes_read=False)
    return main, sweep, task_locations, audit


def validate_portfolio(rows, expected_locations):
    if not rows:
        raise ValueError('Empty E03 portfolio')
    benchmark = rows[0]['benchmark']
    actions = sorted({r['action'] for r in rows})
    expected = {t: loc for (b, t), loc in expected_locations.items() if b == benchmark}
    seen, factors = set(), {}
    for row in rows:
        if row['benchmark'] != benchmark or row['task_id'] not in expected:
            raise ValueError('Unexpected task in portfolio')
        if row['split'] not in ('train', 'validation') or expected[row['task_id']] != {
                'split': row['split'], 'canonical_group': row['canonical_group']}:
            raise ValueError('Protected or inconsistent task in E03 portfolio')
        key = row['task_id'], row['action'], row['repeat']
        if key in seen:
            raise ValueError('Duplicate task/action/repeat')
        seen.add(key)
        factor = tuple(row[k] for k in ('model', 'harness', 'skill', 'budget', 'skill_sha256'))
        if row['action'] in factors and factors[row['action']] != factor:
            raise ValueError('Action meaning changes across records')
        factors[row['action']] = factor
    required = {(t, a, r) for t in expected for a in actions for r in (1, 2, 3)}
    if seen != required:
        raise ValueError(f'Incomplete paired E03 portfolio {benchmark}')
    return dict(benchmark=benchmark, actions=actions,
        action_factors={a: dict(zip(('model','harness','skill','budget','skill_sha256'), factors[a])) for a in actions},
        train_tasks=sum(loc['split']=='train' for loc in expected.values()),
        validation_tasks=sum(loc['split']=='validation' for loc in expected.values()),
        records=len(rows), source_regimes=sorted({r['regime'] for r in rows}))


def prepare():
    core_path = E03_DIR/'core_records.jsonl.gz'
    cache_config = dict(protocol_sha256=sha(PROTOCOL_PATH.read_bytes()), parent_inputs=parent_inputs())
    freeze(E03_DIR/'core_input_freeze.json', cache_config)
    if core_path.exists():
        core_audit = read(E03_DIR/'core_input_audit.json')
        if sha(core_path.read_bytes()) != core_audit['records_sha256']:
            raise ValueError('E03 core cache changed')
        records = read_gz(core_path)
        main = [r for r in records if r['regime']=='main_Default']
        sweep = [r for r in records if r['regime']=='sweep_Low_Medium_High']
        locations = {(r['benchmark'],r['task_id']):dict(split=r['split'],canonical_group=r['canonical_group']) for r in main}
    else:
        main, sweep, locations, core_audit = core_records()
        records = sorted(main+sweep,key=lambda r:(r['regime'],r['benchmark'],r['task_id'],r['action'],r['repeat']))
        core_audit['records_sha256'] = save_gz(core_path, records)
        freeze(E03_DIR/'core_input_audit.json', core_audit)
    cross_path = E03_DIR/'cross_skills/records.jsonl.gz'
    cross_audit = read(E03_DIR/'cross_skills/audit.json')
    if sha(cross_path.read_bytes()) != cross_audit['records_sha256']:
        raise ValueError('Cross-model shared-skill cache changed')
    cross = read_gz(cross_path)
    for row in cross:
        row['action'] = action_id(row['model'],row['harness'],row['skill'],row['budget'])
        row['regime'] = 'main_Default'
    portfolios = []
    for scope, source, benches in [('qwen_main',main,PROTOCOL['qwen_main_benchmarks']),
            ('cross_model_shared_skills',cross,PROTOCOL['cross_model_benchmarks']),
            ('qwen_budget',sweep,PROTOCOL['budget_benchmarks'])]:
        for benchmark in benches:
            rows = [r for r in source if r['benchmark']==benchmark]
            manifest = validate_portfolio(rows,locations)
            name = scope+'__'+benchmark.replace(' ','_')
            digest = sha(json.dumps([(r['source'],r['source_sha256']) for r in sorted(rows,
                key=lambda r:(r['task_id'],r['action'],r['repeat']))],sort_keys=True).encode())
            portfolios.append(dict(name=name,scope=scope,rows=rows,manifest=dict(manifest,
                name=name,scope=scope,source_list_sha256=digest)))
    manifest = dict(protocol_sha256=sha(PROTOCOL_PATH.read_bytes()),
        core_records_sha256=core_audit['records_sha256'],cross_records_sha256=cross_audit['records_sha256'],
        portfolios=[p['manifest'] for p in portfolios],test_outcomes_read=False,
        candidate_selection='all provenance-qualified complete actions in predeclared scopes; no quality filtering')
    freeze(E03_DIR/'action_manifest.json',manifest)
    return portfolios, core_audit, cross_audit


if __name__ == '__main__':
    prepare()
