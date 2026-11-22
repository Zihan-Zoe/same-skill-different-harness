"""Freeze and extract development-only, hash-matched cross-model skill actions.

E03 extends the E02 NoSkill scope using identical historical skill documents.
Selection uses source coverage and provenance before opening selected outcomes.
No inference, grading, model installation, or router-test outcome read occurs.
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
from pathlib import Path
import tarfile

from paper_router.code import cross_model_inputs as base
from paper_router.code.cross_model_additional import declared_signature
from paper_router.code.cost_audit import extract_measurements
from paper_router.code.paths import E01_DIR, RESULTS_DIR

BENCHMARKS = ('LiveMath', 'SQuAD', 'SimpleQA', 'BigCode', 'UCSB SOP')
SKILLS = ('no_skill', 'direct_synthesis', 'skillopt', 'trace2skill')
DEFAULT_OUT = RESULTS_DIR / 'E03' / 'cross_skills'
EXTENSION_PREFIX = 'outputs/paper1_final/s4_extension_eval42_repeat3_v1/'
EXTENSION_BENCHMARKS = {'simpleqa': 'SimpleQA', 'squad': 'SQuAD', 'bigcode': 'BigCode',
                        'hotpot_context': 'Hotpot Context', 'hotpot_fullwiki': 'Hotpot FullWiki'}


def extension_linkage(row, metadata):
    """Resolve only the exact checked-in extension runner's declared run mapping.

    This is reconstructed declared provenance, not proof that historical code or
    environment was identical. No arbitrary same-benchmark metadata fallback.
    """
    source = row['source']
    root = source.split('/S4/', 1)[0]
    code = root.removeprefix(EXTENSION_PREFIX)
    if not root.startswith(EXTENSION_PREFIX) or EXTENSION_BENCHMARKS.get(code) != row['benchmark']:
        raise ValueError('Missing source-root S0 freeze')
    if row['harness'] not in ('H1', 'H2') or row['arm'] not in SKILLS:
        raise ValueError('Unqualified extension action')
    runner = base.ROOT / 'scripts/run_paper1_s4_extension_cell.py'
    raw = runner.read_bytes()
    module = ast.parse(raw)
    mappings = {}
    for node in module.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in ('QUALIFICATION', 'SKILLS'):
                values = {}
                for k, v in zip(node.value.keys, node.value.values):
                    if not (isinstance(v, ast.BinOp) and isinstance(v.op, ast.Div)
                            and isinstance(v.left, ast.Name) and v.left.id == 'REPO'
                            and isinstance(v.right, ast.Constant) and isinstance(v.right.value, str)):
                        raise ValueError('Extension runner path mapping changed structurally')
                    values[ast.literal_eval(k)] = v.right.value
                mappings[target.id] = values
    s3 = mappings['QUALIFICATION'][code]
    if s3 not in metadata:
        raise ValueError('Missing extension-linked archived S3 freeze')
    qualification = metadata[s3]
    if (qualification.get('status') != 'qualified_code_and_interface_only'
            or row['arm'] not in qualification.get('arms', [])
            or row['harness'] not in qualification.get('harnesses', [])
            or qualification.get('test_access') is not False):
        raise ValueError('Extension-linked S3 does not qualify this action before test')
    linked_root = s3.removesuffix('/S3/qualification_freeze.json')
    s1 = linked_root + '/S1/freeze_manifest.json'
    skill_entry = metadata.get(s1, {}).get('arms', {}).get(row['arm'])
    if skill_entry is None:
        skill_entry = qualification.get('frozen_arms', {}).get(row['arm'])
    if skill_entry is None:
        raise ValueError('Extension linkage has no archived frozen skill hash')
    digest = skill_entry['sha256']
    if row['arm'] == 'no_skill':
        if digest != base.sha(b''):
            raise ValueError('NoSkill document is not empty')
        actual_path, actual_sha = None, base.sha(b'')
    else:
        # Imported optimized arms are explicit runner overrides. DirectSkill is
        # the qualification/S1 frozen protocol package, not an optimizer result.
        path = mappings['SKILLS'].get((code, row['arm']), skill_entry.get('path') or skill_entry.get('entrypoint'))
        if not path:
            raise ValueError('Extension frozen skill path unavailable')
        skill_path = base.ROOT / path
        actual_sha = base.sha(skill_path.read_bytes())
        if actual_sha != digest:
            raise ValueError('Extension runner current skill bytes differ from archived freeze')
        actual_path = str(skill_path.relative_to(base.ROOT))
    return linked_root, dict(
        provenance_binding='runner_linked_declared_provenance', extension_source_root=root,
        linked_freeze_root=linked_root, linked_qualification_source=s3,
        linked_qualification_canonical_sha256=canonical_sha(qualification),
        runner_source=str(runner.relative_to(base.ROOT)), runner_source_sha256=base.sha(raw),
        verified_current_skill_path=actual_path, verified_current_skill_sha256=actual_sha,
        linkage_caveat='Exact checked-in runner mapping links extension actions to archived qualification and skill hashes; historical per-result code/environment snapshot was not captured.')


def canonical_sha(value):
    return base.sha(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def development_tasks(directory=E01_DIR):
    """Read only E01 train/validation partitions and verify their frozen hashes."""
    raw = (directory / 'freeze_manifest.json').read_bytes()
    freeze, tasks = json.loads(raw), {}
    for split in ('train', 'validation'):
        contents = (directory / f'{split}_outcomes.json').read_bytes()
        if base.sha(contents) != freeze['partition_sha256'][split]:
            raise ValueError(f'Frozen {split} partition changed')
        for row in json.loads(contents):
            if row['benchmark'] not in BENCHMARKS:
                continue
            group = row['canonical_group']
            if freeze['splits'][group] != split:
                raise ValueError('Canonical task split mismatch')
            key = row['benchmark'], row['task_id']
            value = dict(split=split, canonical_group=group)
            if key in tasks and tasks[key] != value:
                raise ValueError('Conflicting task grouping')
            tasks[key] = value
    return tasks, base.sha(raw)


def input_indexes(tasks):
    indexes, metadata, evidence = {}, {}, {}
    for model, stem in base.MODELS.items():
        path = base.AUDIT / f'{stem}.json'
        raw = path.read_bytes()
        index = json.loads(raw)
        rows = list(index['rows'])
        metadata[model] = dict(index['metadata'])
        evidence[model] = dict(path=str(path.relative_to(base.ROOT)), sha256=base.sha(raw))
        supplement = base.AUDIT / f'{stem}_supplement.json'
        if supplement.exists():
            extra_raw = supplement.read_bytes()
            extra = json.loads(extra_raw)
            existing = {r['source'] for r in rows}
            rows.extend(r for r in extra['rows'] if r['source'] not in existing)
            for name, value in extra.get('metadata', {}).items():
                if name in metadata[model] and metadata[model][name] != value:
                    raise ValueError('Conflicting supplemented metadata')
                metadata[model][name] = value
            evidence[model]['supplement_sha256'] = base.sha(extra_raw)
        indexes[model] = [r for r in rows if r['stage'] == 'S4'
                          and r['harness'] in ('H1', 'H2') and r['arm'] in SKILLS
                          and r['budget'] == 'Default' and r['repeat'] in (1, 2, 3)
                          and (r['benchmark'], r['task_id']) in tasks]
    return indexes, metadata, evidence


def signature(benchmark, manifest):
    """Use precisely the declared dataset/evaluator/budget gates admitted in E02."""
    if benchmark in ('BigCode', 'UCSB SOP'):
        return declared_signature(benchmark, manifest)
    p = manifest['protocol']
    return dict(
        dataset_sha256={k: v['sha256'] for k, v in manifest['data'].items()},
        declared_harness_budget={k: p[k] for k in (
            'default_budget', 'max_tokens', 'max_recovery_attempts', 'max_tool_calls',
            'search_top_k', 'timeout_seconds', 'harnesses') if k in p},
        evaluator_sha256={k: manifest[k]['sha256'] for k in (
            'official_grader', 'official_evaluator') if k in manifest})


def source_provenance(row, metadata):
    """Bind each S4 source to its own run root, including repeat-specific roots."""
    source = row['source']
    if '/S4/' not in source:
        raise ValueError('S4 source has no unambiguous run root')
    root = source.split('/S4/', 1)[0]
    binding = dict(provenance_binding='source_root_archived_freeze')
    if root + '/S0/freeze_manifest.json' not in metadata:
        root, binding = extension_linkage(row, metadata)
    s0, s1 = root + '/S0/freeze_manifest.json', root + '/S1/freeze_manifest.json'
    if s0 not in metadata:
        raise ValueError('Missing source-root S0 freeze')
    matches = []
    # Qwen BigCode S1 predates imported SkillOpt/Trace2Skill. The pre-S4 S3
    # qualification freeze records their exact document bytes without test use.
    for path, field in ((s1, 'arms'), (root + '/S3/qualification_freeze.json', 'frozen_arms')):
        if path in metadata and row['arm'] in metadata[path].get(field, {}):
            matches.append((path, metadata[path][field][row['arm']]['sha256']))
    if not matches:
        raise ValueError('Missing source-root frozen skill hash in S1/S3')
    digests = {digest for _, digest in matches}
    if len(digests) != 1:
        raise ValueError('Conflicting source-root frozen skill hashes')
    digest = next(iter(digests))
    if row['arm'] == 'no_skill' and digest != base.sha(b''):
        raise ValueError('NoSkill document is not empty')
    manifest = metadata[s0]
    return dict(**binding, skill_sha256=digest, skill_freeze_sources=[p for p, _ in matches],
                skill_freeze_canonical_sha256={p: canonical_sha(metadata[p]) for p, _ in matches},
                s0_source=s0, s0_canonical_sha256=canonical_sha(manifest),
                signature=signature(row['benchmark'], manifest),
                declared_protocol=manifest['protocol'])


def select_sources(indexes, metadata, tasks):
    """Freeze complete cells by source identities; never consult outcome scores."""
    selected, gaps, candidates, roots = {m: {} for m in indexes}, [], [], {}
    reference = {}
    # Stable model order starts with Qwen. Each source root is validated before
    # comparisons, and candidate cells with missing metadata are explicitly out.
    for model in base.MODELS:
        cells = defaultdict(list)
        for row in indexes[model]:
            cells[row['benchmark'], row['harness'], row['arm']].append(row)
        for benchmark in BENCHMARKS:
            expected = {task for b, task in tasks if b == benchmark}
            for harness in ('H1', 'H2'):
                for skill in SKILLS:
                    cell = cells[benchmark, harness, skill]
                    problems, seen, hashes = [], set(), set()
                    annotated = []
                    for row in cell:
                        identity = row['task_id'], row['repeat']
                        if identity in seen:
                            problems.append('duplicate_task_repeat')
                        seen.add(identity)
                        root_key = model, row['source'].split('/S4/', 1)[0], skill
                        if root_key not in roots:
                            try:
                                roots[root_key] = source_provenance(row, metadata[model])
                            except (ValueError, KeyError) as exc:
                                roots[root_key] = dict(error=str(exc))
                        provenance = roots[root_key]
                        if 'error' in provenance:
                            problems.append(provenance['error'])
                            continue
                        if benchmark not in reference:
                            reference[benchmark] = provenance['signature']
                        if reference[benchmark] != provenance['signature']:
                            problems.append('declared_dataset_evaluator_budget_mismatch')
                        hashes.add(provenance['skill_sha256'])
                        annotated.append(dict(row, provenance=provenance))
                    if seen != {(t, repeat) for t in expected for repeat in (1, 2, 3)}:
                        problems.append('incomplete_task_repeat_matrix')
                    if len(hashes) != 1:
                        problems.append('missing_or_inconsistent_skill_hash_within_candidate')
                    action = f'{model}|{harness}|{skill}|Default'
                    summary = dict(benchmark=benchmark, model=model, harness=harness,
                                   skill=skill, budget='Default', action_id=action,
                                   records=len(cell), expected_records=len(expected) * 3,
                                   tasks=len(expected), skill_sha256=next(iter(hashes)) if len(hashes) == 1 else None,
                                   status='excluded' if problems else 'admitted',
                                   reasons=sorted(set(problems)))
                    candidates.append(summary)
                    if problems:
                        gaps.append(summary)
                        continue
                    for row in annotated:
                        if row['source'] in selected[model]:
                            raise ValueError('Repeated chosen source')
                        selected[model][row['source']] = row
    groups = defaultdict(set)
    for c in candidates:
        if c['status'] == 'admitted':
            groups[c['benchmark'], c['harness'], c['skill'], c['skill_sha256']].add(c['model'])
    for c in candidates:
        c['identical_skill_models'] = sorted(groups[c['benchmark'], c['harness'], c['skill'], c['skill_sha256']])
    return selected, dict(candidates=candidates, gaps=gaps,
                         declared_signatures=reference,
                         source_root_provenance=[dict(model=m, root=r, skill=s, **p)
                                                 for (m, r, s), p in sorted(roots.items())])


def make_record(model, index, raw, tasks, grades):
    key = index['benchmark'], index['task_id']
    # Guard runs before json.loads(raw), including when called outside run().
    if key not in tasks or tasks[key]['split'] not in ('train', 'validation'):
        raise ValueError('Router test outcomes excluded before score parsing')
    if base.sha(raw) != index['sha256']:
        raise ValueError(f"Historical source SHA mismatch: {index['source']}")
    result = json.loads(raw)
    benchmark, task = key
    if result['task_id'] != task or result['harness'] != index['harness'] or result['arm'] != index['arm']:
        raise ValueError('Historical result identity mismatch')
    telemetry = result.get('telemetry', {})
    if telemetry.get('oracle_feedback'):
        raise ValueError('Oracle feedback cannot enter primary H1/H2 actions')
    if benchmark == 'SQuAD' and tasks[key]['canonical_group'] != 'SQuAD/' + result['article_id']:
        raise ValueError('SQuAD article group mismatch')
    if benchmark == 'SimpleQA':
        grade = grades[index['source']]
        if grade['source_sha256'] != index['sha256'] or grade['feedback_grader_unharmonized']:
            raise ValueError('Missing or incompatible common SimpleQA grader')
        score = grade['new_hard']
    elif benchmark == 'UCSB SOP':
        score = result['selected']['evaluation']['success']
    else:
        score = result['hard'] if 'hard' in result else result['exact_match']
    if not isinstance(score, (float, int)) or not 0 <= score <= 1:
        raise ValueError('Unexpected score scale or missing outcome')
    measurements = extract_measurements(benchmark, result)
    if benchmark == 'UCSB SOP':
        for attempt in result.get('attempts', []):
            interaction = attempt.get('interaction')
            count = attempt.get('telemetry', {}).get('turn_count')
            if isinstance(interaction, list) and count is not None:
                if sum(message.get('role') == 'assistant' for message in interaction) != count:
                    raise ValueError('UCSB assistant interaction and turn counter disagree')
    inp, out = measurements['observed_input_tokens'], measurements['observed_output_tokens']
    valid_tokens = (model != 'GPT-5.6' and inp is not None and out is not None
                    and measurements['returned_response_tokens_count_consistent'])
    provenance = index['provenance']
    effective = dict(indexed_config=index.get('config', {}),
                     captured_effective_budget=telemetry.get('effective_budget'),
                     historical_declared_protocol=provenance['declared_protocol'],
                     provider_action_model_id=base.MODEL_IDS[model],
                     effective_provider_sampling='unknown/not captured in per-result artifact',
                     runtime_caveat='Copied S0 protocol model/sampling fields are declarations; they do not establish actual API runtime settings.')
    return dict(benchmark=benchmark, task_id=task, **tasks[key], model=model,
                harness=index['harness'], skill=index['arm'], skill_sha256=provenance['skill_sha256'],
                budget='Default', action_id=f"{model}|{index['harness']}|{index['arm']}|Default",
                repeat=index['repeat'], score=float(score),
                observed_tokens=inp + out if valid_tokens else None,
                observed_calls=measurements['observed_returned_calls'],
                observed_calls_source=measurements['returned_calls_source'],
                input_tokens=None if model == 'GPT-5.6' else inp, output_tokens=out,
                token_status='invalid_provider_input_tokens_sentinel' if model == 'GPT-5.6' else
                             ('observed_returned_subtotal' if valid_tokens else 'missing_or_inconsistent_usage'),
                source=index['source'], source_sha256=index['sha256'], effective_config=effective,
                s0_source=provenance['s0_source'], skill_freeze_sources=provenance['skill_freeze_sources'],
                provenance_binding=provenance['provenance_binding'],
                signature_sha256=canonical_sha(provenance['signature']),
                evaluator='common Qwen final-answer grader 20260907' if benchmark == 'SimpleQA' else 'historical native scorer',
                error_present=bool(result.get('error')), total_cost=None, total_cost_complete=False)


def extract_model(model, chosen, tasks, grades, cached=None):
    records, seen = [], set()
    for source, record in (cached or {}).items():
        if source not in chosen:
            continue
        index = chosen[source]
        key = index['benchmark'], index['task_id']
        if (record['source_sha256'] != index['sha256']
                or record['skill_sha256'] != index['provenance']['skill_sha256']
                or record['split'] not in ('train', 'validation')
                or record['split'] != tasks[key]['split']
                or record['canonical_group'] != tasks[key]['canonical_group']
                or record['model'] != model or record['harness'] != index['harness']
                or record['skill'] != index['arm'] or record['repeat'] != index['repeat']
                or record['benchmark'] != key[0] or record['task_id'] != key[1]):
            raise ValueError('Cached development record does not match the newly frozen source')
        records.append(record)
        seen.add(source)
    needed = set(chosen) - seen

    def add(source, raw):
        if source in seen:
            raise ValueError('Duplicate archive member')
        seen.add(source)
        records.append(make_record(model, chosen[source], raw, tasks, grades))

    if model in base.ARCHIVES and needed:
        # A single sequential pass per archive; unselected outcome bodies are
        # not opened, decoded, or scored (streaming gzip necessarily traverses bytes).
        with tarfile.open(base.ARCHIVES[model], mode='r|gz') as archive:
            for member in archive:
                if member.name in needed:
                    if not member.isfile():
                        raise ValueError('Selected member is not a regular file')
                    add(member.name, archive.extractfile(member).read())
    elif model not in base.ARCHIVES:
        for source in sorted(needed):
            add(source, (base.ROOT / source).read_bytes())
    if seen != set(chosen):
        raise ValueError(f'Missing selected sources: {model}')
    print(f'{model}: {len(records)} E03 cross-skill records SHA verified', flush=True)
    return records


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def run(out=DEFAULT_OUT, audit_only=False, reuse_from=None):
    out = out.resolve()
    if reuse_from is not None:
        reuse_from = reuse_from.resolve()
    tasks, partition_hash = development_tasks()
    indexes, metadata, evidence = input_indexes(tasks)
    selected, audit = select_sources(indexes, metadata, tasks)
    out.mkdir(parents=True, exist_ok=True)
    source_list = [dict(model=model, source=source, source_sha256=row['sha256'],
                        benchmark=row['benchmark'], task_id=row['task_id'],
                        split=tasks[row['benchmark'], row['task_id']]['split'],
                        harness=row['harness'], skill=row['arm'], repeat=row['repeat'],
                        skill_sha256=row['provenance']['skill_sha256'])
                   for model, rows in selected.items() for source, row in sorted(rows.items())]
    freeze = dict(schema_version=1, e01_freeze_sha256=partition_hash, source_audits=evidence,
                  selection_rule='S4 Default H1/H2, repeat 1/2/3, E01 development tasks; source-root S0 signature and S1/S3 skill hash; full per-action task/repeat coverage; no outcome-based selection.',
                  source_selection_sha256=canonical_sha(source_list), records=len(source_list),
                  candidates=audit['candidates'])
    cached_path = None
    if reuse_from is not None:
        cached_audit_raw = (reuse_from / 'audit.json').read_bytes()
        cached_audit = json.loads(cached_audit_raw)
        cached_path = reuse_from / 'records.jsonl.gz'
        if (cached_audit['source_audits'] != evidence
                or cached_audit['e01_freeze_sha256'] != partition_hash
                or base.sha(cached_path.read_bytes()) != cached_audit['records_sha256']):
            raise ValueError('Changed cached audit, record bytes, or partition')
        freeze['reused_development_derivative'] = dict(
            path=str(reuse_from.relative_to(base.ROOT)), audit_sha256=base.sha(cached_audit_raw),
            records_sha256=cached_audit['records_sha256'])
    freeze_path = out / 'input_freeze.json'
    if freeze_path.exists() and json.loads(freeze_path.read_text()) != freeze:
        raise ValueError('Existing E03 source freeze differs; use a new output directory')
    write_json(freeze_path, freeze)
    write_json(out / 'source_selection.json', source_list)
    write_json(out / 'metadata_audit.json', audit)
    print(json.dumps(dict(stage='inputs_frozen_before_outcome_extraction', records=len(source_list),
                          admitted=sum(c['status'] == 'admitted' for c in audit['candidates']),
                          gaps=len(audit['gaps'])), ensure_ascii=False), flush=True)
    if audit_only:
        return freeze
    cached = {model: {} for model in base.MODELS}
    if cached_path is not None:
        with gzip.open(cached_path, 'rt') as stream:
            for line in stream:
                record = json.loads(line)
                if record['split'] not in ('train', 'validation'):
                    raise ValueError('Cached derivative contains a locked-test outcome')
                if record['source'] in cached[record['model']]:
                    raise ValueError('Duplicate cached source')
                cached[record['model']][record['source']] = record
    grade_sources = {source for rows in selected.values() for source, row in rows.items()
                     if row['benchmark'] == 'SimpleQA'}
    grades = base.load_grades(grade_sources)
    if set(grades) != grade_sources:
        raise ValueError('Incomplete development-only common SimpleQA grading')
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(extract_model, model, selected[model], tasks, grades, cached[model]) for model in base.MODELS]
        records = [record for future in futures for record in future.result()]
    records.sort(key=lambda r: (r['benchmark'], r['task_id'], r['action_id'], r['repeat']))
    output = out / 'records.jsonl.gz'
    with gzip.GzipFile(filename=str(output), mode='wb', mtime=0) as gz, io.TextIOWrapper(gz) as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    coverage = []
    by_candidate = defaultdict(list)
    for row in records:
        by_candidate[row['benchmark'], row['action_id']].append(row)
    for candidate in audit['candidates']:
        rows = by_candidate[candidate['benchmark'], candidate['action_id']]
        coverage.append(dict(candidate,
                             train_records=sum(r['split'] == 'train' for r in rows),
                             validation_records=sum(r['split'] == 'validation' for r in rows),
                             missing_tokens=sum(r['observed_tokens'] is None for r in rows),
                             missing_calls=sum(r['observed_calls'] is None for r in rows),
                             errors_retained=sum(r['error_present'] for r in rows)))
    report = dict(freeze, records_sha256=base.sha(output.read_bytes()), coverage=coverage,
                  split_counts=dict(Counter(r['split'] for r in records)),
                  metadata_audit_sha256=base.sha((out / 'metadata_audit.json').read_bytes()),
                  limitations=[
                      'Development partitions were historically exposed; this is exploratory E03, not a fresh locked test.',
                      'Skill documents match by SHA, including Qwen BigCode S3 imported-skill freeze.',
                      'Qwen SimpleQA/SQuAD/BigCode extension roots use exact checked-in runner-to-qualification mapping plus archived S1/S3 and verified current skill hashes. This reconstructs declared linkage, not captured historical runtime proof.',
                      'Cross-model effects combine model and provider/runtime differences; no isolated causal model effect is claimed.',
                      'Captured S0 declaration matches do not establish identical effective sampling, hardware, or dependency environments.',
                      'All costs are observed returned-response subtotals or call proxies, excluding missing/failed requests and controller/diagnosis overhead.',
                      'GPT-5.6 uploaded inputTokens sentinel invalidates total token comparisons; missing usage remains null.',
                      'Original E00/E01/E02 files and frozen partitions were not changed.'])
    write_json(out / 'audit.json', report)
    with (out / 'coverage.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, list) else v for k, v in c.items()}
                        for c in coverage)
    print(json.dumps(dict(records=len(records), candidates=len(coverage),
                          gaps=len(audit['gaps']), split_counts=report['split_counts'])), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--reuse-from', type=Path, help='SHA-verified E03 development derivative; source identity and split checked again')
    args = parser.parse_args()
    run(args.out, args.audit_only, args.reuse_from)
