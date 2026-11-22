"""Reproducible full-development leakage and provenance audit for E05 features.

Run with ``uv run --no-sync python -m paper_router.code.validate_e05_features``.
Only the frozen E03 development cache and its explicitly enumerated H1 sources
are opened. No router test outcome, API, GPU, or generated code execution.
"""
import argparse
import copy
import json
from pathlib import Path

from paper_router.code.paths import ROOT, RESULTS_DIR
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e05_features import (
    extract_probes, sanitize_probe, features_from_visible,
)
from paper_router.code.pipeline import sha, write


def validate():
    core_path = RESULTS_DIR / 'E03/core_records.jsonl.gz'
    audit_path = RESULTS_DIR / 'E03/core_input_audit.json'
    if sha(core_path.read_bytes()) != json.loads(audit_path.read_text())['records_sha256']:
        raise ValueError('Frozen E03 cache SHA mismatch')
    bank, audit, registry = extract_probes(read_gz(core_path))
    if len(bank) != 4353 or audit['task_views'] != 1451:
        raise ValueError('E05 declared development roster differs')
    hidden_fields = (
        'score', 'hard', 'soft', 'f1', 'exact_match', 'grade', 'grader_records',
        'attempted', 'evaluation', 'evaluator_components', 'database', 'selected',
        'predicted_label', 'cases', 'error',
    )
    assistant_count_checks, spreadsheet_checks = 0, 0
    for record in bank.values():
        source = ROOT / record['source']
        original = json.loads(source.read_bytes())
        poisoned = copy.deepcopy(original)
        for field in hidden_fields:
            poisoned[field] = {'POISON': 'hidden outcome must not influence feature extraction'}
        for attempt in poisoned.get('attempts', []):
            for field in ('evaluation', 'evaluator_components', 'database', 'selected'):
                attempt[field] = {'POISON': 'hidden outcome'}
            if isinstance(attempt.get('telemetry'), dict):
                attempt['telemetry']['evaluator_components'] = {'success': 'poison'}
        sidecars = {}
        for sidecar in record['sidecars']:
            if 'sha256' not in sidecar:
                continue
            path = ROOT / sidecar['path']
            data = path.read_bytes()
            if sha(data) != sidecar['sha256']:
                raise ValueError('Generation sidecar changed during validation')
            sidecars[path.name] = json.loads(data) if path.name.endswith('.json') else data.decode()
        visible = sanitize_probe(record['benchmark'], poisoned, sidecars)
        expected = {k: record[k] for k in ('resource_features', 'telemetry_features', 'rule_flag')}
        if features_from_visible(visible) != expected:
            raise ValueError('Hidden-field mutation changed probe features')
        if features_from_visible(record['visible']) != expected:
            raise ValueError('Saved visible schema does not replay features')
        if record['benchmark'] in {'Hotpot Context', 'Hotpot FullWiki', 'LiveMath', 'SQuAD', 'SimpleQA'}:
            if len(record['visible']['assistant_texts']) != record['resource_features']['returned_calls']:
                raise ValueError('Generation assistant-message count differs from H1 target calls')
            assistant_count_checks += 1
        if record['benchmark'] == 'Spreadsheet':
            if (source.parent / 'base_solution.py').read_bytes() != (source.parent / 'final_solution.py').read_bytes():
                raise ValueError('H1 final code differs from pre-evaluation base code')
            spreadsheet_checks += 1
        if set(hidden_fields) & set(record):
            raise ValueError('Probe record contains an outcome field')
    return dict(schema_version=1, status='passed', records=len(bank), task_views=audit['task_views'],
        benchmark_count=len(audit['benchmark_coverage']), feature_columns=len(registry['features']),
        all_sources_frozen_sha_match=True, all_target_token_subtotals_equal_E03=True,
        hidden_fields_mutation_invariant=True, sanitized_replay_identical=True,
        assistant_count_matches_returned_calls=True, assistant_count_records=assistant_count_checks,
        spreadsheet_base_equals_final=True, spreadsheet_base_final_records=spreadsheet_checks,
        probe_records_contain_no_outcomes=True, protected_test_outcomes_parsed=False,
        forbidden_field_mutations=list(hidden_fields),
        source_bundle_sha256=audit['source_bundle_sha256'],
        implementation_sha256={str((ROOT / path).relative_to(ROOT)):sha((ROOT / path).read_bytes())
            for path in ('paper_router/code/e05_features.py', 'paper_router/code/validate_e05_features.py')},
        limitations=audit['limitations'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RESULTS_DIR / 'E05/feature_validation.json')
    args = parser.parse_args()
    result = validate()
    write(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
