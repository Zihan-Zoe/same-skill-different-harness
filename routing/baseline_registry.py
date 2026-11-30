"""Freeze/check the current E03 comparator roster without fitting or evaluation.

The public registry contains definitions, chosen action IDs and artifact hashes.
Task-level records and fitted parameters stay private in their existing folders.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / 'paper_router/code'
PARENT = ROOT / 'paper_router/resuslts/E03'
CURRENT = PARENT / 'h3_extension'
REGISTRY = CODE / 'baseline_registry_v1.json'
CHECKSUM = CODE / 'baseline_registry_v1.sha256'
VERSION = 'paper-router-baselines-v1'
BASELINE_ROLES = {'primary_baseline', 'historical_anchor', 'auxiliary_baseline'}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def policy_definitions(protocol):
    definitions = []
    recipes = [
        ('simple_fixed', 'NoSkill H1', 'primary_baseline'),
        ('no_skill_h2', 'NoSkill H2', 'primary_baseline'),
        ('no_skill_h3', 'NoSkill H3', 'primary_baseline'),
        ('always_hybrid', 'SkillOpt H2', 'primary_baseline'),
        ('skillopt_h3', 'SkillOpt H3', 'primary_baseline'),
        ('simple_fixed_low_budget', 'NoSkill H1 / Low', 'auxiliary_baseline'),
        ('always_hybrid_max_budget', 'SkillOpt H2 / High', 'auxiliary_baseline'),
        ('max_train_observed_tokens_fixed', 'Max TRAIN-token fixed', 'auxiliary_baseline'),
    ]
    for identifier, label, role in recipes:
        definitions.append(dict(id=identifier, label=label, role=role,
            definition=protocol['policies'][identifier], decision_input='fixed action selected before validation',
            result_source='paper_router/resuslts/E03/h3_extension/baselines.csv',
            plot_marker='hollow; unavailable instances not plotted'))
    for identifier, label, role, description, marker in [
        ('best_fixed', 'TRAIN-best fixed, expanded candidates', 'primary_baseline',
         'One action per benchmark/portfolio selected by TRAIN mean quality over the current 10/40/24 candidates. Preserve the actual saved selection.', 'hollow'),
        ('uniform_random', 'Uniform random', 'primary_baseline',
         'Analytic expected quality from equal weight 1/A on every current candidate. No fitted mixture weights; not E02 cost-matched random.', 'hollow'),
        ('additive', 'Additive', 'primary_baseline',
         'TRAIN-fitted task-text quality predictor with component main effects, using the frozen 69-dimensional input and ridge lambda 10.', 'solid'),
        ('joint', 'Joint', 'method',
         'Same task-text input and ridge lambda 10; adds observed pairwise component interactions.', 'solid'),
        ('joint_df_matched', 'Joint, DF matched', 'capacity_sensitivity',
         'Joint penalty chosen from TRAIN design spectrum alone to match Additive effective DF; not an additional primary method claim.', 'solid'),
    ]:
        definitions.append(dict(id=identifier, label=label, role=role, definition=description,
            result_source='paper_router/resuslts/E03/h3_extension/learning_summary.csv', plot_marker=marker))
    definitions.extend([
        dict(id='best_fixed_h1_h2', label='Historical TRAIN-best fixed, H1/H2 candidates', role='historical_anchor',
            definition='Preserve the parent E03 TRAIN-selected action and recorded evaluation for each 8/32/24-candidate portfolio, without reselection. This is not an H2-only or always-SkillOpt policy.',
            result_source='paper_router/resuslts/E03/learning_summary.csv', result_policy='best_fixed',
            comparison_source='paper_router/resuslts/E03/h3_extension/candidate_expansion.csv',
            plot_marker='not a separate point in the current figure; retained in before/after table'),
        dict(id='reference_repeat_crossfit', label='Repeat-crossfit reference, kappa=2', role='privileged_reference',
            definition='For each validation repeat, use other repeats and a TRAIN action-mean prior of strength 2 to select; evaluate the held-out repeat. Uses privileged labels; not deployable, not a strict upper bound.',
            result_source='paper_router/resuslts/E03/h3_extension/reference_gaps.csv',
            plot_marker='not in the baseline/router point figures'),
    ])
    return definitions


def artifact_paths():
    paths = [CODE / name for name in (
        'baseline_registry.py', 'e03_protocol.json', 'e03_baseline_protocol.json', 'e03_h3_protocol.json',
        'e03.py', 'e03_inputs.py', 'e03_cross_skills.py', 'e03_h3.py', 'e03_h3_inputs.py',
        'e03_learning.py', 'e03_features.py', 'e03_statistics.py', 'e03_baselines.py',
        'decision_methods.py', 'pipeline.py', 'paths.py', 'feature_allowlist.csv')]
    paths += [PARENT / name for name in (
        'action_manifest.json', 'learning_summary.csv', 'core_records.jsonl.gz',
        'core_input_freeze.json', 'core_input_audit.json', 'cross_skills/records.jsonl.gz',
        'cross_skills/audit.json', 'feature_audit.json', 'features.jsonl.gz',
        'resolved_analysis_config.json', 'implementation_freeze.json')]
    paths += [CURRENT / name for name in (
        'action_manifest.json', 'selection_freeze.json', 'baselines.csv', 'learning_summary.csv',
        'learning_contrasts.csv', 'baseline_comparisons.csv', 'reference_gaps.csv', 'resources.csv',
        'candidate_expansion.csv', 'h3_fixed_contrasts.csv', 'feature_audit.json', 'features.jsonl.gz',
        'resolved_analysis_config.json', 'implementation_freeze.json', 'selected_sources.jsonl.gz',
        'inputs/records.jsonl.gz', 'inputs/audit.json', 'inputs/source_selection.json',
        'inputs/metadata_audit.json', 'inputs/base_conversation_sources.json',
        'inputs/implementation_freeze.json', 'inputs/resolved_input_config.json')]
    paths += [ROOT / ('paper_router/resuslts/E01/' + name) for name in (
        'freeze_manifest.json', 'analysis_config.json')]
    for folder in (PARENT / 'learning', CURRENT / 'learning', CURRENT / 'baselines_paired'):
        paths.extend(sorted(folder.glob('*.json')))
    if any(not p.is_file() for p in paths):
        raise ValueError('Missing current baseline artifact: ' + ', '.join(str(p) for p in paths if not p.is_file()))
    return sorted(set(paths))


def build_registry():
    protocol = read(CODE / 'e03_h3_protocol.json')
    policies = policy_definitions(protocol)
    roles = {p['id']: p['role'] for p in policies}
    manifest = read(CURRENT / 'action_manifest.json')
    portfolios = {p['name']: p for p in manifest['portfolios']}
    instances = []
    for row in rows(CURRENT / 'baselines.csv'):
        instances.append({key: row[key] for key in (
            'portfolio', 'scope', 'benchmark', 'policy', 'model', 'action', 'status', 'reason')})
    for row in rows(CURRENT / 'learning_summary.csv'):
        p = portfolios[row['portfolio']]
        instances.append(dict(portfolio=row['portfolio'], scope=p['scope'], benchmark=row['benchmark'],
            policy=row['policy'], model='portfolio-wide', action=row['fixed_action'] or None,
            status='available', reason='', actions=int(row['actions'])))
    for row in rows(PARENT / 'learning_summary.csv'):
        if row['policy'] != 'best_fixed':
            continue
        p = portfolios[row['portfolio']]
        if row['fixed_action'] not in p['actions']:
            raise ValueError('Historical fixed anchor missing from current candidate set')
        instances.append(dict(portfolio=row['portfolio'], scope=p['scope'], benchmark=row['benchmark'],
            policy='best_fixed_h1_h2', model=row['fixed_action'].split('|')[0], action=row['fixed_action'],
            status='available', reason='', actions=int(row['actions'])))
    for name, p in portfolios.items():
        instances.append(dict(portfolio=name, scope=p['scope'], benchmark=p['benchmark'],
            policy='reference_repeat_crossfit', model='portfolio-wide', action=None,
            status='available', reason='privileged labels; diagnostic only', actions=len(p['actions'])))
    for instance in instances:
        instance['role'] = roles[instance['policy']]
    baseline_instances = [r for r in instances if r['role'] in BASELINE_ROLES]
    if len(instances) != 360 or len(baseline_instances) != 309:
        raise ValueError('Current comparator instance count differs from audited scope')
    if sum(r['status'] == 'available' for r in baseline_instances) != 237:
        raise ValueError('Current baseline availability differs from audited scope')
    return dict(version=VERSION, frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        source_git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        authorization='User request (translated): What are the current baselines? Freeze the current baselines.',
        change_policy='Freeze this version, including actual selected actions and fitted artifacts, for the existing E03 inputs. New datasets, candidate expansion, methods or baseline rule changes must be explicit and recorded as a new version; retain v1 rather than overwrite or relabel it. Never select or switch baseline using validation/test quality.',
        scope=dict(portfolios=17, models=protocol['models'],
            qwen_main=dict(benchmarks=protocol['qwen_main_benchmarks'], actions=10, budget='Default'),
            cross_model_shared_skills=dict(benchmarks=protocol['cross_model_benchmarks'], actions=40, budget='Default'),
            qwen_budget=dict(benchmarks=protocol['budget_benchmarks'], actions=24, harnesses=['H1', 'H2'], budgets=['Low', 'Medium', 'High']),
            h3_skills=['no_skill', 'skillopt'], h3_budget='Default only', no_default_medium_alias=True),
        policies=policies, instances=instances,
        counts=dict(policy_families=len(policies), by_role=dict(Counter(p['role'] for p in policies)),
            baseline_families=sum(p['role'] in BASELINE_ROLES for p in policies),
            baseline_instances=len(baseline_instances), available_baseline_instances=237,
            unavailable_baseline_instances=72, all_instances=len(instances)),
        learning_settings=protocol['learner'], repeats=protocol['repeats'],
        uncertainty={key: protocol[key] for key in (
            'bootstrap_samples', 'bootstrap_seed', 'bootstrap_unit', 'uncertainty_scope')},
        fixed_controls_policy='Per-model exact recipes; Medium only where that sweep recipe was measured. Missing H3 sweep/High Default/full token coverage stays unavailable, without fallback.',
        uniform_weights={name: dict(actions=len(p['actions']), weight_per_action=1 / len(p['actions']))
            for name, p in portfolios.items()},
        candidate_manifest_sha256=digest(CURRENT / 'action_manifest.json'),
        artifact_sha256={str(p.relative_to(ROOT)): digest(p) for p in artifact_paths()},
        exclusions=['H4 evaluator-feedback execution', 'unmeasured H3 DirectSkill/Trace2Skill or H3 sweep',
            'E02 cost-matched random relabeled as E03 uniform', 'validation-selected best action', 'complete dollar cost claims'],
        side_effects=dict(target_calls=0, gpu_count=0, fits=0, outcome_evaluations=0,
            existing_results_modified=False, new_baseline_candidates=False))


def check():
    expected = CHECKSUM.read_text().split()[0]
    if digest(REGISTRY) != expected:
        raise ValueError('Baseline registry checksum changed; retain v1 and create an explicit new version')
    registry = read(REGISTRY)
    if registry['version'] != VERSION:
        raise ValueError('Unexpected baseline registry version')
    mismatches = [name for name, expected in registry['artifact_sha256'].items()
        if not (ROOT / name).is_file() or digest(ROOT / name) != expected]
    if mismatches:
        raise ValueError('Frozen baseline artifacts changed: ' + ', '.join(mismatches))
    return dict(status='verified', version=VERSION, artifact_files=len(registry['artifact_sha256']),
        registry_sha256=digest(REGISTRY), **registry['counts'])


def freeze():
    if REGISTRY.exists() or CHECKSUM.exists():
        return check()  # Existing definitions/choices are never regenerated.
    value = build_registry()
    with REGISTRY.open('x') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    with CHECKSUM.open('x') as stream:
        stream.write(digest(REGISTRY) + '  ' + REGISTRY.name + '\n')
    return check()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', choices=('freeze', 'check'), default='check')
    args = parser.parse_args()
    print(json.dumps(freeze() if args.command == 'freeze' else check(), ensure_ascii=False, indent=2))
