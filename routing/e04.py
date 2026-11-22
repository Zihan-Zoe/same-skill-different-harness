"""E04 offline development: freeze TRAIN fits, select from text, evaluate later."""
import csv
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import time

import numpy as np

from paper_router.code.paths import ROOT, CODE_DIR, RESULTS_DIR
from paper_router.code.pipeline import read, write, sha
from paper_router.code.e03_inputs import freeze
from paper_router.code.e03_learning import group_bootstrap_weights, interval
from paper_router.code.e04_inputs import load_inputs, partition, restriction_masks, candidate_catalog, historical_snapshot
from paper_router.code.e04_baselines import plan_fixed, quality_or_resource
from paper_router.code.e04_learning import fit_bundle, select_actions
from paper_router.code.e04_resources import fit_token_router, predict_resource_policies, evaluate_resources

DEST = RESULTS_DIR / 'E04'
PROTOCOL = CODE_DIR / 'e04_protocol.json'
LEARNED = ('additive', 'joint', 'joint_df_matched', 'generic_task_only', 'length_rule',
           'model_only', 'harness_only', 'budget_only', 'no_hybrid')


def csv_save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('status\n'); return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def summarize_policy(meta, spec, train, val, subset, weights):
    available = spec['status'] in ('available', 'degenerate')
    row = dict(meta, policy=spec['policy'], model=spec.get('model', ''),
        status=spec['status'], reason=spec.get('reason', ''), quality=None,
        quality_ci_low=None, quality_ci_high=None, train_quality=None,
        validation_tasks=len(subset), validation_groups=len(set(val['groups'][i] for i in subset)),
        train_tasks=len(train['tasks']), actions=len(val['actions']), unique_validation_actions=None,
        constant_action='', observed_tokens=None, observed_tokens_missing_tasks=None,
        observed_calls=None, observed_calls_missing_tasks=None,
        selected_action_space_size=spec.get('selected_action_space_size', len(val['actions'])))
    if not available: return row, None
    choices = spec.get('choices'); mixture = spec.get('weights')
    observed = quality_or_resource(val['quality'], choices, mixture)[subset]
    low, high = interval(observed, weights)
    row.update(quality=float(observed.mean()), quality_ci_low=float(low), quality_ci_high=float(high))
    if spec.get('train_choices') is not None:
        row['train_quality'] = float(quality_or_resource(train['quality'], spec['train_choices']).mean())
    elif mixture is not None:
        row['train_quality'] = float(quality_or_resource(train['quality'], weights=mixture).mean())
    if choices is not None:
        selected = [val['actions'][choices[i]] for i in subset]
        row['unique_validation_actions'] = len(set(selected))
        if len(set(selected)) == 1: row['constant_action'] = selected[0]
    else:
        row['unique_validation_actions'] = int(sum(w > 0 for w in mixture))
    for key in ('tokens', 'calls'):
        values = quality_or_resource(val[key], choices, mixture)[subset]
        row['observed_' + key + '_missing_tasks'] = int((~np.isfinite(values)).sum())
        row['observed_' + key] = float(values.mean()) if np.isfinite(values).all() else None
    return row, observed


def run():
    started = time.perf_counter()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        if os.environ.get(key) != '1': raise ValueError('Set ' + key + '=1; E04 is CPU only')
    if (DEST / 'summary.json').exists():
        raise ValueError('E04 results already exist; use a separately declared version instead of overwriting')
    protocol, roster = read(PROTOCOL), read(CODE_DIR / 'comparison_strategies_v2.json')
    settings = protocol['settings']
    before = historical_snapshot()
    resolved = dict(protocol=protocol, protocol_sha256=sha(PROTOCOL.read_bytes()),
        roster_sha256=sha((CODE_DIR / 'comparison_strategies_v2.json').read_bytes()),
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e04',
        effective_runtime={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'UV_CACHE_DIR')},
        target_model_calls=0, gpu_count=0, protected_test_outcomes_parsed=False)
    freeze(DEST / 'resolved_analysis_config.json', resolved)
    freeze(DEST / 'parent_results_freeze.json', before)
    print(json.dumps(resolved, ensure_ascii=False), flush=True)
    portfolios, bank, strata, audit = load_inputs()
    assert len(portfolios) == protocol['expected_portfolios']
    audit['coverage'] = [dict(portfolio=p['name'], scope=p['scope'], benchmark=p['manifest']['benchmark'],
        actions=len(p['manifest']['actions']), train_tasks=p['manifest']['train_tasks'],
        validation_tasks=p['manifest']['validation_tasks']) for p in portfolios]
    freeze(DEST / 'input_audit.json', audit)
    freeze(DEST / 'action_manifest.json', dict(portfolios=[p['manifest'] for p in portfolios],
        selection='Same E03 audited candidate sets, including all measured H3; no live budget additions'))
    names = ['e04.py', 'e04_inputs.py', 'e04_baselines.py', 'e04_learning.py', 'e04_resources.py',
             'task_router.py', 'e03_features.py', 'e03_learning.py', 'e03_statistics.py']
    implementation = {str((CODE_DIR / name).relative_to(ROOT)): sha((CODE_DIR / name).read_bytes()) for name in names}
    freeze(DEST / 'implementation_freeze.json', implementation)
    fitted, tuning, coverage = {}, [], []
    # All fits and fixed controls are frozen before any outer validation scoring.
    for portfolio in portfolios:
        train = partition(portfolio, bank, 'train', settings['repeats'])
        masks, anchor = restriction_masks(train['actions'], train['action_factors'], portfolio['scope'])
        fit_started = time.perf_counter()
        bundle, choices = fit_bundle(train, settings, masks)
        fixed = plan_fixed(train, portfolio['scope'], roster, settings['tie_atol'])
        token_fit = fit_token_router(train, settings, bundle)
        catalog = candidate_catalog(portfolio)
        bundle.update(portfolio=portfolio['name'], scope=portfolio['scope'], benchmark=portfolio['manifest']['benchmark'],
            action_catalog=catalog, fixed_policies=fixed, token_router=token_fit,
            protocol_sha256=resolved['protocol_sha256'], restrictions_anchor=anchor,
            train_task_sha256=sha(json.dumps(train['tasks']).encode()),
            train_group_sha256=sha(json.dumps(train['groups']).encode()),
            input_source_sha256=audit['source_sha256'])
        key = sha(portfolio['name'].encode())[:16]
        path = DEST / 'models' / (key + '.json'); freeze(path, bundle)
        fitted[portfolio['name']] = dict(path=path, train=train, fixed=fixed, masks=masks)
        tuning.extend(dict(portfolio=portfolio['name'], scope=portfolio['scope'], benchmark=portfolio['manifest']['benchmark'], **r) for r in choices)
        coverage.append(dict(portfolio=portfolio['name'], model_path=str(path.relative_to(ROOT)), model_sha256=sha(path.read_bytes()),
            train_tasks=len(train['tasks']), train_groups=len(set(train['groups'])),
            fit_seconds=time.perf_counter()-fit_started,
            skill_artifacts_missing=sum(c['skill_artifact_status'] != 'verified' for c in catalog.values()),
            resource_training_status=token_fit.get('status'), resource_training_reason=token_fit.get('reason', '')))
        print('E04 fitted TRAIN only: ' + portfolio['name'], flush=True)
    freeze(DEST / 'fit_manifest.json', dict(models=coverage, frozen_before_validation_scoring=True,
        validation_used_for_tuning=False, test_outcomes_read=False))
    csv_save(DEST / 'training_tuning.csv', tuning)
    pending, selection_manifest, runtime_rows = [], [], []
    for portfolio in portfolios:
        fit = fitted[portfolio['name']]; train = fit['train']; bundle = read(fit['path'])
        val = partition(portfolio, bank, 'validation', settings['repeats'])
        if set(train['tasks']) & set(val['tasks']) or set(train['groups']) & set(val['groups']):
            raise ValueError('TRAIN/validation group leakage')
        prediction_started = time.perf_counter()
        specs = []
        for plan in fit['fixed']:
            spec = dict(plan)
            if plan['choice'] is not None:
                spec.update(choices=[plan['choice']] * len(val['tasks']), train_choices=[plan['choice']] * len(train['tasks']))
            specs.append(spec)
        # ID-only control is exactly per-benchmark TRAIN-best, explicitly duplicated.
        specs.append(dict(next(s for s in specs if s['policy'] == 'best_fixed'), policy='benchmark_level'))
        for policy in LEARNED:
            record = bundle['policies'][policy]
            spec = dict(policy=policy, model='', status=record['status'], reason=record.get('reason', ''),
                        choices=None, weights=None, selected_action_space_size=len(fit['masks'].get(policy, train['actions'])))
            if record['status'] in ('available', 'degenerate'):
                spec.update(choices=select_actions(bundle, val['texts'], policy).tolist(),
                            train_choices=select_actions(bundle, train['texts'], policy).tolist())
            specs.append(spec)
        resource_predictions = predict_resource_policies(bundle['token_router'], bundle, val['texts'])
        for policy, prediction in resource_predictions['policies'].items():
            specs.append(dict(prediction, policy=policy, model='', resource_policy=True))
        key = sha(portfolio['name'].encode())[:16]
        selection = dict(portfolio=portfolio['name'], validation_tasks=val['tasks'], groups=val['groups'],
            policies=specs, resource_predictions=resource_predictions,
            model_sha256=sha(fit['path'].read_bytes()), labels_used_for_selection=False)
        selection_path = DEST / 'selections' / (key + '.json'); freeze(selection_path, selection)
        selection_manifest.append(dict(portfolio=portfolio['name'], path=str(selection_path.relative_to(ROOT)), sha256=sha(selection_path.read_bytes())))
        runtime_rows.append(dict(portfolio=portfolio['name'], validation_tasks=len(val['texts']),
            local_all_policy_prediction_seconds=time.perf_counter()-prediction_started,
            scope='CPU hashing/prediction/control selection; includes TRAIN prediction diagnostics, not model execution'))
        pending.append((portfolio, train, val, specs, resource_predictions))
    freeze(DEST / 'selection_manifest.json', dict(selections=selection_manifest, frozen_before_scoring=True))
    summaries, contrasts, availability, distributions, paired_files, resource_rows = [], [], [], [], [], []
    for portfolio, train, val, specs, resource_predictions in pending:
        base_meta = dict(portfolio=portfolio['name'], scope=portfolio['scope'], benchmark=portfolio['manifest']['benchmark'])
        resource_evaluation=evaluate_resources(resource_predictions,val)
        write(DEST/'resource_evaluations'/(sha(portfolio['name'].encode())[:16]+'.json'),resource_evaluation)
        for required in roster['strategies']:
            instances = [s for s in specs if s['policy'] == required['id']]
            assert instances, 'Required strategy omitted'
            available = [s for s in instances if s['status'] in ('available', 'degenerate')]
            availability.append(dict(base_meta, policy=required['id'], status='available' if available else 'unavailable',
                instances=len(instances), available_instances=len(available), unavailable_instances=len(instances)-len(available),
                reason='; '.join(sorted({s.get('reason', '') for s in instances if s.get('reason')}))))
        subsets = [('all', np.arange(len(val['tasks'])))]
        if base_meta['benchmark'] == 'LiveMath':
            subsets += [(s, np.asarray([i for i,t in enumerate(val['tasks']) if strata[t] == s],dtype=int)) for s in ('meta', 'non_meta')]
        all_vectors = {}
        for subgroup, indices in subsets:
            if not len(indices): continue
            weights = group_bootstrap_weights([val['groups'][i] for i in indices], settings['bootstrap_samples'], settings['bootstrap_seed'])
            vectors = {}
            for spec in specs:
                meta = dict(base_meta, subgroup=subgroup)
                row, observed = summarize_policy(meta, spec, train, val, indices, weights)
                row['fit_scope'] = 'known benchmark and portfolio'
                summaries.append(row)
                identity = (spec['policy'], spec.get('model',''))
                if observed is not None:
                    vectors[identity] = observed
                    if subgroup == 'all': all_vectors['|'.join(identity)] = observed.tolist()
                if spec.get('resource_policy'):
                    complete_tokens = bool(np.isfinite(val['tokens']).all())
                    resource_rows.append(dict(row, observed_tokens=row['observed_tokens'] if complete_tokens else None,
                        utility_lambda=spec.get('utility_lambda'),
                        train_target_tokens=spec.get('train_target_tokens'), token_scale=spec.get('token_scale'),
                        same_candidate_validation_tokens_complete=complete_tokens,
                        resource_frontier_eligible=complete_tokens and observed is not None,
                        validation_cost_minus_train_target=(row['observed_tokens']-spec['train_target_tokens'])
                        if complete_tokens and row['observed_tokens'] is not None and spec.get('train_target_tokens') is not None else None,
                        predicted_mean_tokens=float(np.asarray(spec['predicted_tokens'])[indices].mean())
                        if spec.get('predicted_tokens') is not None else None,
                        cost_scope='returned target token subtotal; not dollars or full end-to-end cost'))
            for spec in specs:
                policy = spec['policy']; current = vectors.get((policy,spec.get('model','')))
                if current is None or (policy not in LEARNED and not policy.startswith('token_utility_')): continue
                for baseline, other in vectors.items():
                    if baseline == (policy,spec.get('model','')): continue
                    delta = current-other; low,high=interval(delta,weights)
                    contrasts.append(dict(base_meta, subgroup=subgroup, policy=policy, baseline=baseline[0], baseline_model=baseline[1],
                        quality_delta_pp=float(delta.mean()*100), quality_ci_low_pp=float(low*100), quality_ci_high_pp=float(high*100),
                        validation_tasks=len(indices), validation_groups=len(set(val['groups'][i] for i in indices))))
        for spec in specs:
            if spec['status'] not in ('available', 'degenerate'): continue
            choices = spec.get('choices')
            counts = Counter(val['actions'][i] for i in choices) if choices is not None else {
                a: float(w)*len(val['tasks']) for a,w in zip(val['actions'],spec['weights']) if w>0}
            for action,count in counts.items():
                distributions.append(dict(base_meta, policy=spec['policy'], model=spec.get('model',''), action=action,
                    selected_tasks=count, fraction=count/len(val['tasks']), analytic_mixture=choices is None))
        key=sha(portfolio['name'].encode())[:16]
        path=DEST/'paired'/(key+'.json')
        write(path,dict(base_meta, tasks=val['tasks'], groups=val['groups'], quality_per_task=all_vectors))
        paired_files.append(dict(portfolio=portfolio['name'],path=str(path.relative_to(ROOT)),sha256=sha(path.read_bytes())))
    macro=[]
    grouped=defaultdict(list)
    for r in summaries:
        if r['subgroup']=='all':grouped[r['scope'],r['policy'],r['model']].append(r)
    for (scope,policy,model),rows in grouped.items():
        usable=[r for r in rows if r['quality'] is not None]
        family=defaultdict(list)
        for r in usable:family['Hotpot' if r['benchmark'].startswith('Hotpot') else r['benchmark']].append(r['quality'])
        macro.append(dict(scope=scope,policy=policy,model=model,benchmarks_available=len(usable),benchmarks_total=len(rows),
            complete_scope=len(usable)==len(rows),macro_quality=float(np.mean([r['quality'] for r in usable])) if usable else None,
            family_macro_quality=float(np.mean([np.mean(v) for v in family.values()])) if family else None,
            families_available=len(family),ci='not computed; overlapping scopes never pooled'))
    for name,rows in [('policy_summary',summaries),('comparisons',contrasts),('availability',availability),
        ('action_distribution',distributions),('resource_summary',resource_rows),('macro_summary',macro),('local_runtime',runtime_rows)]:
        csv_save(DEST/(name+'.csv'),rows)
    csv_save(DEST/'resource_comparisons.csv',[r for r in contrasts if r['policy'].startswith('token_utility_') and (
        r['baseline']=='best_fixed' or r['baseline'].startswith('train_cost_matched_random_'))])
    primary=[r for r in contrasts if r['subgroup']=='all' and r['policy']=='generic_task_only' and r['baseline']=='best_fixed']
    decisions=[]
    for r in primary:
        policy=next(s for s in summaries if s['portfolio']==r['portfolio'] and s['subgroup']=='all' and s['policy']=='generic_task_only')
        decision=('positive_selective_development_signal' if r['quality_ci_low_pp']>0 and policy['unique_validation_actions']>1
                  else 'fixed_configuration_gain' if r['quality_ci_low_pp']>0
                  else 'task_only_harm' if r['quality_ci_high_pp']<0
                  else 'no_observed_taskwise_variation' if policy['unique_validation_actions']==1 else 'inconclusive')
        decisions.append(dict(r,decision=decision,unique_validation_actions=policy['unique_validation_actions'],
            next_step='E05 may test legal single-H1 information; no requirement to force positive E04 gain'))
    csv_save(DEST/'decisions.csv',decisions)
    after=historical_snapshot()
    if after!=before:raise ValueError('Historical E00--E03 changed during E04')
    write(DEST/'parent_unchanged.json',dict(parent_result_files=len(before),parent_results_unchanged=True))
    write(DEST/'paired_manifest.json',paired_files)
    summary=dict(status='completed_E04_offline_quality_and_token_proxy_development',date=protocol['date'],
        portfolios=len(portfolios),required_strategy_families=14,required_availability_rows=len(availability),
        policy_rows=len(summaries),paired_comparisons=len(contrasts),
        generic_vs_fixed_positive_ci=sum(r['quality_ci_low_pp']>0 for r in primary),
        generic_vs_fixed_negative_ci=sum(r['quality_ci_high_pp']<0 for r in primary),
        decisions=dict(Counter(r['decision'] for r in decisions)),training_coverage=coverage,
        input_audit=audit,parent_results_unchanged=True,target_model_calls=0,gpu_count=0,
        protected_test_outcomes_parsed=False,validation_used_for_tuning=False,
        settings=settings,elapsed_seconds=time.perf_counter()-started,
        scope='Known-benchmark offline selection, not fresh deployment or system-unseen confirmation',
        remaining=['Full monetary cost and target latency missing','Actual end-to-end execution requires E07/E13',
                   'Cross-family generalization requires E08','Single legal H1 probe features and intervention results require E05'])
    write(DEST/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


if __name__=='__main__':run()
