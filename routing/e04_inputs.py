"""Read frozen development derivatives; never rewrite E00--E03 or live sweeps."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from paper_router.code.paths import ROOT, RESULTS_DIR, E03_DIR
from paper_router.code.pipeline import read, sha
from paper_router.code.e03_inputs import read_gz, action_id, validate_portfolio
from paper_router.code.e03_features import build_feature_bank, live_math_subgroups
from paper_router.code.e03_learning import build_matrix


def historical_snapshot():
    return {str(p.relative_to(ROOT)): sha(p.read_bytes())
            for step in ('E00', 'E01', 'E02', 'E03')
            for p in sorted((RESULTS_DIR / step).rglob('*')) if p.is_file()}


def load_inputs():
    sources = [
        (E03_DIR / 'core_records.jsonl.gz', E03_DIR / 'core_input_audit.json'),
        (E03_DIR / 'cross_skills/records.jsonl.gz', E03_DIR / 'cross_skills/audit.json'),
        (E03_DIR / 'h3_extension/inputs/records.jsonl.gz', E03_DIR / 'h3_extension/inputs/audit.json'),
    ]
    caches, digests = [], {}
    for path, audit in sources:
        digest = sha(path.read_bytes())
        if digest != read(audit)['records_sha256']:
            raise ValueError('Frozen derivative SHA mismatch: ' + str(path))
        caches.append(read_gz(path)); digests[str(path.relative_to(ROOT))] = digest
    core, cross, h3 = caches
    for row in cross:
        row['action'] = action_id(row['model'], row['harness'], row['skill'], row['budget'])
        row['regime'] = 'main_Default'
    main = [r for r in core if r['regime'] == 'main_Default']
    locations = {(r['benchmark'], r['task_id']): dict(split=r['split'], canonical_group=r['canonical_group']) for r in main}
    frozen = read(E03_DIR / 'h3_extension/action_manifest.json')
    portfolios = []
    for manifest in frozen['portfolios']:
        scope, benchmark = manifest['scope'], manifest['benchmark']
        base = cross if scope == 'cross_model_shared_skills' else core
        regime = 'sweep_Low_Medium_High' if scope == 'qwen_budget' else 'main_Default'
        rows = [r for r in base if r['benchmark'] == benchmark and r['regime'] == regime]
        if scope != 'qwen_budget':
            models = {r['model'] for r in rows}
            rows += [r for r in h3 if r['benchmark'] == benchmark and r['model'] in models]
        checked = validate_portfolio(rows, locations)
        if checked['actions'] != manifest['actions'] or checked['action_factors'] != manifest['action_factors']:
            raise ValueError('E04 candidate set differs from audited E03')
        portfolios.append(dict(name=manifest['name'], scope=scope, manifest=manifest, rows=rows))
    bank, features = build_feature_bank(main)
    old_features = read_gz(E03_DIR / 'h3_extension/features.jsonl.gz')
    if features != old_features:
        raise ValueError('Legal task text or canonical partition changed since E03')
    if any(not text.strip() for text in bank.values()):
        raise ValueError('Empty task input')
    return portfolios, bank, live_math_subgroups(features), dict(
        source_sha256=digests, action_manifest_sha256=sha((E03_DIR / 'h3_extension/action_manifest.json').read_bytes()),
        task_text_views=len(bank), features_identical_to_E03=True,
        portfolio_records=sum(len(p['rows']) for p in portfolios),
        unique_records=len({(r['source'], r['source_sha256']) for p in portfolios for r in p['rows']}),
        scopes=dict(Counter(p['scope'] for p in portfolios)),
        protected_test_outcomes_parsed=False, live_sweep_records_read=False,
        data_policy='Frozen derivative cache and original public task inputs only; new budget recovery is a separate source version')


def partition(portfolio, bank, split, repeats=(1, 2, 3)):
    rows = [r for r in portfolio['rows'] if r['split'] == split]
    actions = sorted(portfolio['manifest']['actions'])
    quality, tasks, groups = build_matrix(rows, actions, list(repeats))
    lookup = {(r['task_id'], r['action'], r['repeat']): r for r in rows}
    resources = {}
    for name, key in [('tokens', 'observed_tokens'), ('calls', 'observed_calls')]:
        matrix = np.full(quality.shape, np.nan)
        for i, task in enumerate(tasks):
            for j, action in enumerate(actions):
                values = [lookup[task, action, repeat].get(key) for repeat in repeats]
                if all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) and v >= 0 for v in values):
                    matrix[i, j] = float(np.mean(values))
        resources[name] = matrix
    return dict(actions=actions, action_factors=portfolio['manifest']['action_factors'],
        tasks=tasks, groups=groups, texts=[bank[portfolio['manifest']['benchmark'], t] for t in tasks],
        quality=quality, **resources)


def restriction_masks(actions, factors, scope):
    anchor = dict(model='Qwen', skill='no_skill', harness='H1',
                  budget='Medium' if scope == 'qwen_budget' else 'Default')
    if not any(all(factors[a][k] == v for k, v in anchor.items()) for a in actions):
        raise ValueError('Declared restriction anchor is missing')
    masks = {}
    for policy, varied in [('model_only', 'model'), ('harness_only', 'harness'), ('budget_only', 'budget')]:
        masks[policy] = [i for i, a in enumerate(actions) if all(factors[a][k] == v for k, v in anchor.items() if k != varied)]
    masks['no_hybrid'] = [i for i, a in enumerate(actions) if sum(factors[a][k] != v for k, v in anchor.items()) <= 1]
    return masks, anchor


def candidate_catalog(portfolio):
    """Executable action contract with frozen skill and runtime references.

    Historical provider credentials/endpoints are intentionally not copied.
    Deployment supplies its endpoint and benchmark input/environment; actions
    always mean a fresh execution, never a fabricated checkpoint continuation.
    """
    metadata = read(RESULTS_DIR / 'E00/source_metadata.json')
    artifacts = {}
    def visit(node, source):
        if isinstance(node, dict):
            digest = node.get('sha256')
            for field in ('entrypoint', 'skill_path', 'path'):
                if isinstance(digest, str) and isinstance(node.get(field), str):
                    value = Path(node[field]); options = [value if value.is_absolute() else ROOT / value]
                    for repo_dir in ('/same-skill-different-harness/', '/agent-intervention-matching/'):
                        if repo_dir in str(value):
                            options.append(ROOT / str(value).split(repo_dir, 1)[1])
                    for path in options:
                        if path.is_file() and sha(path.read_bytes()) == digest:
                            artifacts.setdefault(digest, dict(path=str(path), sha256=digest, freeze_source=source))
                            break
            for value in node.values(): visit(value, source)
        elif isinstance(node, list):
            for value in node: visit(value, source)
    for source, node in metadata.items():
        if '/S1/' in source or '/S3/' in source: visit(node, source)
    result = {}
    for action, factors in portfolio['manifest']['action_factors'].items():
        candidates = [r for r in portfolio['rows'] if r['action'] == action and r['split'] == 'train']
        sample = sorted(candidates, key=lambda r: (r['task_id'], r['repeat']))[0]
        config = sample.get('effective_config', {})
        model_id = sample.get('model_id') or config.get('provider_action_model_id') or config.get('provider_model_id')
        if not model_id and factors['model'] == 'Qwen': model_id = 'Qwen/Qwen3.5-9B'
        skill = artifacts.get(factors['skill_sha256'])
        if factors['skill'] == 'no_skill': skill = dict(path=None, sha256=sha(b''), empty=True)
        result[action] = dict(action=action, benchmark=portfolio['manifest']['benchmark'], **factors,
            model_id=model_id, execution_mode='restart', skill_artifact=skill,
            skill_artifact_status='verified' if skill else 'requires_binding_by_frozen_sha256',
            frozen_runtime_evidence=config, budget_is_historical_label=True,
            credentials_and_endpoint='supplied by deployment; never chosen from task text',
            source_contract='benchmark-specific E03 audited harness; H3 own H2 prefix plus one outcome-blind revision/replay',
            caveat='This interface selects a configuration; it does not execute or estimate full runtime costs')
    return result
