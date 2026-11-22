"""Replay frozen E04 selectors and independently check outcomes and intervals.

Uses local development derivatives and allowlisted task text. No target calls,
GPU work, refitting, or protected router-test outcomes. The optional snapshot
comparison checks that the subgroup reporting fix changed no fitted policy.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 and
``uv run --no-sync python -m paper_router.code.validate_e04 --run-tests``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import time
import unittest

import numpy as np

from paper_router.code.paths import ROOT, RESULTS_DIR
from paper_router.code.e04_inputs import load_inputs, partition, historical_snapshot
from paper_router.code.e04_learning import select_actions


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def _snapshot_comparison(current, before, counts, issues):
    if before is None or not before.is_dir():
        return dict(status='not_requested_or_snapshot_absent')
    failures_before = len(issues)
    for directory in ('models', 'selections', 'paired'):
        current_files = {p.name:p for p in (current/directory).glob('*.json')}
        previous_files = {p.name:p for p in (before/directory).glob('*.json')}
        if set(current_files) != set(previous_files):
            issues.append('Before/after file set differs: ' + directory)
        for name in sorted(set(current_files) & set(previous_files)):
            counts['before_after_' + directory + '_byte_checks'] += 1
            if current_files[name].read_bytes() != previous_files[name].read_bytes():
                issues.append('Before/after bytes differ: ' + directory + '/' + name)
    unchanged_csvs = ('policy_summary', 'comparisons', 'availability', 'action_distribution',
        'macro_summary', 'decisions', 'resource_comparisons', 'training_tuning')
    for stem in unchanged_csvs:
        counts['before_after_quality_and_tuning_csv_byte_checks'] += 1
        if (current/(stem+'.csv')).read_bytes() != (before/(stem+'.csv')).read_bytes():
            issues.append('Before/after quality/tuning CSV differs: ' + stem)
    key = lambda row:(row['portfolio'],row['subgroup'],row['policy'],row['model'])
    old = {key(row):row for row in csv_rows(before/'resource_summary.csv')}
    new = {key(row):row for row in csv_rows(current/'resource_summary.csv')}
    if set(old) != set(new):
        issues.append('Before/after resource row identities differ')
    changed = 0
    for identity in set(old) & set(new):
        left,right = old[identity],new[identity]
        for field in set(left) | set(right):
            if left.get(field) == right.get(field):
                continue
            if (field == 'predicted_mean_tokens' and right['benchmark'] == 'LiveMath'
                    and right['subgroup'] in ('meta','non_meta')):
                changed += 1
            else:
                issues.append('Unexpected before/after resource change: ' + str(identity) + '/' + field)
    old_implementation = read(before/'implementation_freeze.json')
    new_implementation = read(current/'implementation_freeze.json')
    changed_implementation = sorted(path for path in set(old_implementation) | set(new_implementation)
        if old_implementation.get(path) != new_implementation.get(path))
    return dict(status='passed' if len(issues) == failures_before else 'failed',
        snapshot=str(before), model_selection_and_quality_bytes_unchanged=len(issues) == failures_before,
        changed_resource_subgroup_prediction_cells=changed,
        changed_implementation_paths=changed_implementation,
        permitted_change='LiveMath subgroup predicted-token mean only; no selection, quality or observed-token changes')


def validate(dest=RESULTS_DIR/'E04', compare_before=None, run_tests=False):
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(key) != '1':
            raise ValueError('Set ' + key + '=1 for reproducible CPU-only validation')
    dest = Path(dest).resolve()
    started = time.perf_counter()
    protocol = read(dest/'resolved_analysis_config.json')['protocol']
    settings = protocol['settings']
    counts,issues = Counter(),[]
    max_difference,max_historical_uniform_difference = 0.,0.

    def equal(actual,expected,kind,tag,atol=1e-12):
        nonlocal max_difference
        left,right = np.asarray(actual),np.asarray(expected)
        counts[kind] += 1
        if left.shape != right.shape or not np.allclose(left,right,rtol=0,atol=atol,equal_nan=True):
            issues.append(kind + ': ' + tag)
        if left.shape == right.shape and left.size and np.issubdtype(left.dtype,np.number):
            max_difference = max(max_difference,float(np.max(np.abs(left-right))))

    def weights(groups):
        # Independent reconstruction: index group multiplicities directly into
        # task columns, instead of the production group-incidence matrix path.
        unique = sorted(set(groups)); positions = {group:i for i,group in enumerate(unique)}
        rng = np.random.default_rng(settings['bootstrap_seed'])
        samples = rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=settings['bootstrap_samples'])
        rows = samples[:,[positions[group] for group in groups]].astype(float)
        return rows/rows.sum(axis=1,keepdims=True)

    models = {row['portfolio']:row for row in read(dest/'fit_manifest.json')['models']}
    selections = {row['portfolio']:row for row in read(dest/'selection_manifest.json')['selections']}
    paired = {row['portfolio']:row for row in read(dest/'paired_manifest.json')}
    summaries,contrasts,resources = defaultdict(list),defaultdict(list),defaultdict(list)
    for filename,grouped in [('policy_summary.csv',summaries),('comparisons.csv',contrasts),('resource_summary.csv',resources)]:
        for row in csv_rows(dest/filename):
            grouped[row['portfolio'],row['subgroup']].append(row)
    portfolios,bank,strata,_ = load_inputs()
    total_selected_tasks = 0
    for portfolio in portfolios:
        name = portfolio['name']
        model_path = dest/'models'/Path(models[name]['model_path']).name
        selection_path = dest/'selections'/Path(selections[name]['path']).name
        pair_path = dest/'paired'/Path(paired[name]['path']).name
        for path,expected in [(model_path,models[name]['model_sha256']),
                (selection_path,selections[name]['sha256']),(pair_path,paired[name]['sha256'])]:
            counts['manifest_sha_checks'] += 1
            if sha(path) != expected:
                issues.append('SHA mismatch: ' + str(path))
        bundle,selection,pair = read(model_path),read(selection_path),read(pair_path)
        val = partition(portfolio,bank,'validation',settings['repeats'])
        if val['tasks'] != selection['validation_tasks'] or val['tasks'] != pair['tasks']:
            issues.append('Validation task order differs: ' + name)
        if val['groups'] != selection['groups'] or val['groups'] != pair['groups']:
            issues.append('Validation group order differs: ' + name)
        policies = {row['policy']:row for row in selection['policies'] if not row.get('model')}
        vectors = {key:np.asarray(values) for key,values in pair['quality_per_task'].items()}
        for policy in protocol['learned_strategies']:
            record = bundle['policies'][policy]
            if record['status'] == 'unavailable':
                counts['unavailable_learning_policies'] += 1
                continue
            predicted = select_actions(bundle,val['texts'],policy)
            equal(predicted,policies[policy]['choices'],'serialized_selector_replays',name+'/'+policy,atol=0)
            total_selected_tasks += len(predicted)
            if not set(predicted) <= set(record['action_indices']):
                issues.append('Illegal mask action: ' + name+'/'+policy)
            measured = val['quality'][np.arange(len(predicted)),predicted]
            equal(measured,vectors[policy+'|'],'replayed_quality_vectors',name+'/'+policy,atol=0)
        for spec in selection['policies']:
            if spec['status'] not in ('available','degenerate'):
                continue
            identity = spec['policy']+'|'+spec.get('model','')
            if spec.get('choices') is not None:
                expected = val['quality'][np.arange(len(val['tasks'])),np.asarray(spec['choices'],dtype=int)]
            else:
                expected = val['quality']@np.asarray(spec['weights'])
            equal(expected,vectors[identity],'all_policy_quality_vectors',name+'/'+identity)
        old = read(RESULTS_DIR/'E03/h3_extension/learning'/(model_path.stem+'_paired.json'))
        if old['actions'] != bundle['actions'] or old['validation_tasks'] != val['tasks'] or old['canonical_groups'] != val['groups']:
            issues.append('Historical comparison alignment failed: ' + name)
        for policy in ('best_fixed','uniform_random','additive','joint','joint_df_matched'):
            if policy == 'uniform_random':
                max_historical_uniform_difference = max(max_historical_uniform_difference,float(np.max(np.abs(
                    vectors[policy+'|']-np.asarray(old['observed_quality_per_task'][policy])))))
            equal(vectors[policy+'|'],old['observed_quality_per_task'][policy],
                'historical_E03_quality_vector_matches',name+'/'+policy,atol=1e-12 if policy=='uniform_random' else 0)
            if policy != 'uniform_random':
                selected = [bundle['actions'][i] for i in policies[policy]['choices']]
                counts['historical_E03_selected_action_matches'] += 1
                if selected != old['selected_actions'][policy]:
                    issues.append('Historical actions differ: ' + name+'/'+policy)
        subsets = {'all':np.arange(len(val['tasks']))}
        if portfolio['manifest']['benchmark'] == 'LiveMath':
            subsets.update({group:np.asarray([i for i,task in enumerate(val['tasks']) if strata[task]==group])
                for group in ('meta','non_meta')})
        for subgroup,indices in subsets.items():
            if not len(indices):
                continue
            boot = weights([val['groups'][i] for i in indices])
            for row in summaries[name,subgroup]:
                if not row['quality']:
                    continue
                values = vectors[row['policy']+'|'+row['model']][indices]
                lo,hi = np.quantile(boot@values,[.025,.975])
                equal([float(row['quality']),float(row['quality_ci_low']),float(row['quality_ci_high'])],
                    [values.mean(),lo,hi],'policy_mean_and_bootstrap_CI_checks',name+'/'+subgroup+'/'+row['policy'])
            for row in contrasts[name,subgroup]:
                delta = vectors[row['policy']+'|'][indices]-vectors[row['baseline']+'|'+row['baseline_model']][indices]
                lo,hi = np.quantile(boot@delta,[.025,.975])
                equal([float(row['quality_delta_pp']),float(row['quality_ci_low_pp']),float(row['quality_ci_high_pp'])],
                    [100*delta.mean(),100*lo,100*hi],'paired_difference_and_bootstrap_CI_checks',
                    name+'/'+subgroup+'/'+row['policy']+'/'+row['baseline'])
            for row in resources[name,subgroup]:
                predicted = policies[row['policy']].get('predicted_tokens')
                if predicted is None:
                    counts['unavailable_resource_prediction_checks'] += 1
                    if row['predicted_mean_tokens']:
                        issues.append('Unavailable predicted tokens should be blank: ' + name+'/'+subgroup+'/'+row['policy'])
                else:
                    expected = np.asarray(predicted,dtype=float)[indices].mean()
                    equal(float(row['predicted_mean_tokens']),expected,'resource_subgroup_prediction_mean_checks',
                        name+'/'+subgroup+'/'+row['policy'])
    counts['portfolios'] = len(portfolios)
    counts['replayed_task_policy_choices'] = total_selected_tasks
    before,after = read(dest/'parent_results_freeze.json'),historical_snapshot()
    counts['historical_parent_result_files'] = len(before)
    if before != after:
        issues.append('Historical E00-E03 parent changed')
    for relative,digest in read(dest/'implementation_freeze.json').items():
        counts['implementation_sha_checks'] += 1
        if sha(ROOT/relative) != digest:
            issues.append('Current implementation SHA differs: ' + relative)
    comparison = _snapshot_comparison(dest,Path(compare_before).resolve() if compare_before else None,counts,issues)
    tests = dict(status='not_requested')
    if run_tests:
        suite = unittest.defaultTestLoader.loadTestsFromNames([
            'paper_router.code.test_e04_learning','paper_router.code.test_e04_resources','paper_router.code.test_e04_pipeline'])
        output = io.StringIO()
        result = unittest.TextTestRunner(stream=output,verbosity=1).run(suite)
        tests = dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
            failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped))
        if not result.wasSuccessful():
            issues.append('E04 synthetic test suite failed: ' + output.getvalue())
    report = dict(status='passed' if not issues else 'failed',checks=dict(counts),issues=issues,
        max_numeric_difference=max_difference,parent_E00_E03_unchanged=before==after,
        historical_uniform_max_difference=max_historical_uniform_difference,
        historical_uniform_rounding='E03 row mean versus E04 analytic matrix@uniform weights; tolerance1e-12; all inherited nonuniform action choices and outcomes match exactly',
        serialized_models_and_selections_unchanged=not any('SHA mismatch' in issue for issue in issues),
        all_five_E03_strategies_compared=True,
        selectors_replayed_from_saved_JSON_and_allowlisted_validation_text=True,
        bootstrap=dict(method='Independent group-index multinomial reconstruction, paired percentile95',
            samples=settings['bootstrap_samples'],seed=settings['bootstrap_seed']),
        subgroup_reporting_fix_comparison=comparison,synthetic_tests=tests,
        data_scope='Frozen development derivative caches and allowlisted inputs; no protected router-test outcomes',
        source_script_sha256=sha(Path(__file__)),target_model_calls=0,gpu_count=0,
        elapsed_seconds=time.perf_counter()-started)
    (dest/'learning_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=RESULTS_DIR/'E04')
    parser.add_argument('--compare-before',type=Path,
        help='Optional prior E04 snapshot; otherwise compare the known correction snapshot if it exists')
    parser.add_argument('--run-tests',action='store_true')
    args = parser.parse_args()
    previous = args.compare_before
    if previous is None:
        candidate = args.results.with_name('E04_before_subgroup_predicted_fix')
        previous = candidate if candidate.is_dir() else None
    report = validate(args.results,previous,args.run_tests)
    print(json.dumps(report,indent=2))
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
