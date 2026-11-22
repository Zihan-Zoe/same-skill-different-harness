"""Freeze single-H1 development fits and choices before paired evaluation."""
from collections import Counter,defaultdict
import json
import os
import time
import numpy as np

from paper_router.code.paths import ROOT,CODE_DIR,RESULTS_DIR
from paper_router.code.pipeline import read,write,sha
from paper_router.code.e03_inputs import freeze,read_gz
from paper_router.code.e03_learning import group_bootstrap_weights,interval
from paper_router.code.e04 import csv_save,LEARNED
from paper_router.code.e04_inputs import load_inputs,restriction_masks,candidate_catalog
from paper_router.code.e04_baselines import plan_fixed
from paper_router.code.e04_learning import fit_bundle as fit_text,select_actions as select_text
from paper_router.code.e05_learning import fit_bundle as fit_probe,select_actions as select_probe
from paper_router.code.e05_features import extract_probes
from paper_router.code.e05_inputs import (historical_snapshot,build_states,gate_states,
    shuffled_features,task_means,execution_values)

DEST=RESULTS_DIR/'E05'
PROBE_POLICIES={'probe_task_only':'task_only','probe_resource':'text_resource',
    'single_probe_router':'text_resource_telemetry','probe_error_rule':'simple_error_rule'}
GATE_POLICIES={'gate_task_only':'task_only','gate_resource':'text_resource',
    'gate_telemetry':'text_resource_telemetry','gate_error_rule':'simple_error_rule'}


def key(name):return sha(name.encode())[:16]


def summarize(spec,state,train,meta,tasks,weights):
    row=dict(meta,policy=spec['policy'],model=spec.get('model',''),status=spec['status'],reason=spec.get('reason',''),
        validation_tasks=len(tasks),validation_groups=len(set(state['groups'][state['task_ids'].index(t)] for t in tasks)),
        train_tasks=len(train['unique_tasks']),actions=len(state['actions']),quality=None,quality_ci_low=None,quality_ci_high=None,
        train_quality=None,unique_validation_actions=None,constant_action='',observed_tokens=None,observed_calls=None,
        probe_tokens=None,execution_tokens=None,probe_protocol_total_tokens=None,observed_tokens_missing_tasks=None,
        uses_probe=spec.get('uses_probe',False),cost_mode=spec.get('cost_mode','direct_execution'),
        action_space=spec.get('action_space','primary_restart'),diagnostic_only=spec.get('diagnostic_only',False),
        resource_frontier_eligible=False)
    if spec['status'] not in ('available','degenerate'):return row,None
    probe_only=spec.get('probe_only',False)
    q=state['probe_quality'] if probe_only else execution_values(state['quality'],spec)
    vector=task_means(q,state,tasks)
    low,high=interval(vector,weights)
    row.update(quality=float(vector.mean()),quality_ci_low=float(low),quality_ci_high=float(high))
    if probe_only:row['train_quality']=float(task_means(train['probe_quality'],train).mean())
    elif spec.get('train_choices') is not None or spec.get('weights') is not None:
        ts=dict(spec,choices=spec.get('train_choices'))
        row['train_quality']=float(task_means(execution_values(train['quality'],ts),train).mean())
    selected=[i for i,t in enumerate(state['task_ids']) if t in set(tasks)]
    if probe_only:
        row.update(unique_validation_actions=1,constant_action='keep_current')
    elif spec.get('choices') is not None:
        acts=[state['actions'][spec['choices'][i]] for i in selected]
        row['unique_validation_actions']=len(set(acts))
        if len(set(acts))==1:row['constant_action']=acts[0]
    else:row['unique_validation_actions']=sum(w>0 for w in spec['weights'])
    for field in ('tokens','calls'):
        execution=np.zeros(len(state['task_ids'])) if probe_only else execution_values(state[field],spec)
        probe=state['probe_'+field] if spec.get('uses_probe') else np.zeros(len(execution))
        total=execution+probe
        mean=task_means(total,state,tasks)
        row['observed_'+field]=float(mean.mean()) if np.isfinite(mean).all() else None
        if field=='tokens':
            row['observed_tokens_missing_tasks']=int((~np.isfinite(mean)).sum())
            for name,values in [('probe_tokens',probe),('execution_tokens',execution),
                                ('probe_protocol_total_tokens',execution+state['probe_tokens'])]:
                v=task_means(values,state,tasks);row[name]=float(v.mean()) if np.isfinite(v).all() else None
    row['resource_frontier_eligible']=bool(np.isfinite(state['tokens']).all() and np.isfinite(state['probe_tokens']).all())
    return row,vector


def evaluate(portfolio,train,state,specs,strata,settings,gate=False):
    meta=dict(portfolio=portfolio['name'],scope=portfolio['scope'],benchmark=portfolio['manifest']['benchmark'])
    subsets=[('all',state['unique_tasks'])]
    if meta['benchmark']=='LiveMath':subsets += [(s,[t for t in state['unique_tasks'] if strata[t]==s]) for s in ('meta','non_meta')]
    summary=[];contrasts=[];vectors={};repeats=[]
    for subgroup,tasks in subsets:
        if not tasks:continue
        groups=[state['groups'][state['task_ids'].index(t)] for t in tasks]
        weights=group_bootstrap_weights(groups,settings['bootstrap_samples'],settings['bootstrap_seed'])
        local={}
        for spec in specs:
            row,vector=summarize(spec,state,train,dict(meta,subgroup=subgroup),tasks,weights)
            summary.append(row)
            if vector is not None:local[spec['policy'],spec.get('model','')]=vector
        candidates=GATE_POLICIES if gate else dict(PROBE_POLICIES,probe_shuffled='diagnostic')
        for policy in candidates:
            if (policy,'') not in local:continue
            for (baseline,model),other in local.items():
                if baseline==policy and not model:continue
                delta=local[policy,'']-other;low,high=interval(delta,weights)
                contrasts.append(dict(meta,subgroup=subgroup,policy=policy,baseline=baseline,baseline_model=model,
                    quality_delta_pp=float(delta.mean()*100),quality_ci_low_pp=float(low*100),quality_ci_high_pp=float(high*100),
                    validation_tasks=len(tasks),validation_groups=len(set(groups))))
        if subgroup=='all':vectors={'|'.join(k):v.tolist() for k,v in local.items()}
    distribution=[]
    for spec in specs:
        if spec['status'] not in ('available','degenerate'):continue
        if spec.get('probe_only'):counts={'keep_current':len(state['task_ids'])}
        elif spec.get('choices') is not None:counts=Counter(state['actions'][i] for i in spec['choices'])
        else:counts={a:w*len(state['task_ids']) for a,w in zip(state['actions'],spec['weights']) if w>0}
        for a,n in counts.items():distribution.append(dict(meta,policy=spec['policy'],model=spec.get('model',''),
            action=a,selected_states=n,fraction=n/len(state['task_ids']),analytic_mixture=spec.get('weights') is not None))
        q=state['probe_quality'] if spec.get('probe_only') else execution_values(state['quality'],spec)
        for r in (1,2,3):
            inds=np.flatnonzero(np.asarray(state['repeats'])==r)
            repeats.append(dict(meta,policy=spec['policy'],model=spec.get('model',''),probe_repeat=r,
                quality=float(q[inds].mean()),tasks=len(inds),interpretation='same-task rotation sensitivity; not independent experiments'))
    return summary,contrasts,distribution,repeats,vectors


def freeze_probe_specs(model,state,train,names):
    specs=[]
    for name,method in names.items():
        info=model['policies'][method]
        spec=dict(policy=name,model='',status=info['status'],reason=info.get('reason',''),uses_probe=True,
            cost_mode='probe_then_restart',choices=None,weights=None)
        if info['status'] in ('available','degenerate'):
            spec.update(choices=select_probe(model,state['features'],method,rule_flags=state['rule_flags']).tolist(),
                train_choices=select_probe(model,train['features'],method,rule_flags=train['rule_flags']).tolist())
        specs.append(spec)
    return specs


def run():
    started=time.perf_counter()
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(name)!='1':raise ValueError('Set '+name+'=1')
    if (DEST/'summary.json').exists():raise ValueError('Existing E05 cannot be overwritten; declare a new version')
    protocol=read(CODE_DIR/'e05_protocol.json');settings=protocol['settings'];roster=read(CODE_DIR/'comparison_strategies_v2.json')
    before=historical_snapshot()
    resolved=dict(protocol=protocol,protocol_sha256=sha((CODE_DIR/'e05_protocol.json').read_bytes()),
        roster_sha256=sha((CODE_DIR/'comparison_strategies_v2.json').read_bytes()),
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e05',
        effective_runtime={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','UV_CACHE_DIR')},
        target_calls=0,gpu_count=0)
    freeze(DEST/'resolved_analysis_config.json',resolved);freeze(DEST/'parent_results_freeze.json',before)
    print(json.dumps(resolved),flush=True)
    portfolios,text_bank,strata,input_audit=load_inputs();assert len(portfolios)==protocol['expected_portfolios']
    core=read_gz(RESULTS_DIR/'E03/core_records.jsonl.gz')
    probe_rows={(r['benchmark'],r['task_id'],r['repeat']):r for r in core
        if r['model']=='Qwen' and r['harness']=='H1' and r['skill']=='no_skill' and r['budget']=='Default'}
    assert len(probe_rows)==protocol['expected_probe_records']
    bank,probe_audit,registry=extract_probes(core)
    assert set(bank)==set(probe_rows)
    sample=next(iter(bank.values()));resource_keys=list(sample['resource_features']);telemetry_keys=list(sample['telemetry_features'])
    feature_sets=dict(task_only=list(range(69)),text_resource=list(range(69+len(resource_keys))),
        text_resource_telemetry=list(range(69+len(resource_keys)+len(telemetry_keys))))
    freeze(DEST/'probe_audit.json',probe_audit);freeze(DEST/'feature_registry.json',registry)
    freeze(DEST/'input_audit.json',dict(input_audit,probe_records=len(bank),probe_config=protocol['probe'],
        probe_records_file='probes.json',probe_sha_matched=True,restart_probe_repeat_exclusion=True))
    freeze(DEST/'probes.json',list(bank.values()))
    freeze(DEST/'action_manifest.json',dict(portfolios=[dict(p['manifest'],name=p['name'],scope=p['scope']) for p in portfolios]))
    sources=['e05.py','e05_inputs.py','e05_features.py','e05_learning.py','single_probe_router.py','e05_protocol.json',
        'e04_baselines.py','e04_learning.py','e03_features.py','e03_learning.py']
    freeze(DEST/'implementation_freeze.json',{str((CODE_DIR/n).relative_to(ROOT)):sha((CODE_DIR/n).read_bytes()) for n in sources})
    fitted={};fits=[];tuning=[]
    for p in portfolios:
        t0=time.perf_counter()
        train=build_states(p,text_bank,bank,probe_rows,'train',resource_keys,telemetry_keys)
        masks,anchor=restriction_masks(train['actions'],p['manifest']['action_factors'],p['scope'])
        controls,control_tuning=fit_text(train['base'],settings,masks)
        fixed=plan_fixed(train['base'],p['scope'],roster,settings['tie_atol'])
        probe,rows=fit_probe(train,settings,feature_sets)
        gt=gate_states(train,p);gate,gate_rows=fit_probe(gt,settings,feature_sets)
        catalog=candidate_catalog(p)
        bundle=dict(portfolio=p['name'],benchmark=p['manifest']['benchmark'],scope=p['scope'],actions=train['actions'],
            probe=probe,gate=gate,controls=controls,fixed=fixed,action_catalog=catalog,
            gate_restart_action=gt['restart_action'],resource_keys=resource_keys,telemetry_keys=telemetry_keys,
            protocol_sha256=resolved['protocol_sha256'],probe_config=protocol['probe'],restrictions_anchor=anchor)
        path=DEST/'models'/(key(p['name'])+'.json');freeze(path,bundle)
        fits.append(dict(portfolio=p['name'],model_path=str(path.relative_to(ROOT)),sha256=sha(path.read_bytes()),
            train_tasks=len(train['unique_tasks']),train_groups=len(set(train['groups'])),train_states=len(train['task_ids']),
            feature_dimensions=train['features'].shape[1],fit_seconds=time.perf_counter()-t0))
        fitted[p['name']]=dict(train=train,gate_train=gt,path=path)
        for kind,rs in [('control',control_tuning),('primary',rows),('gate',gate_rows)]:
            tuning.extend(dict(portfolio=p['name'],kind=kind,**r) for r in rs)
        print('Fitted TRAIN: '+p['name'],flush=True)
    freeze(DEST/'fit_manifest.json',dict(models=fits,all_fits_frozen_before_validation_scoring=True))
    csv_save(DEST/'training_tuning.csv',tuning)
    pending=[];selection_manifest=[];runtime=[]
    for p in portfolios:
        t0=time.perf_counter();fit=fitted[p['name']];train=fit['train'];bundle=read(fit['path'])
        val=build_states(p,text_bank,bank,probe_rows,'validation',resource_keys,telemetry_keys)
        assert not set(train['groups'])&set(val['groups'])
        specs=[]
        for definition in bundle['fixed']:
            spec=dict(definition,uses_probe=False,cost_mode='direct_execution')
            if definition['choice'] is not None:
                spec.update(choices=[definition['choice']]*len(val['task_ids']),train_choices=[definition['choice']]*len(train['task_ids']))
            specs.append(spec)
        specs.append(dict(next(s for s in specs if s['policy']=='best_fixed'),policy='benchmark_level'))
        for policy in LEARNED:
            entry=bundle['controls']['policies'][policy]
            spec=dict(policy=policy,model='',status=entry['status'],reason=entry.get('reason',''),uses_probe=False,
                cost_mode='direct_execution',choices=None,weights=None)
            if entry['status'] in ('available','degenerate'):
                spec.update(choices=select_text(bundle['controls'],val['texts'],policy).tolist(),
                    train_choices=select_text(bundle['controls'],train['texts'],policy).tolist())
            specs.append(spec)
        specs.extend(freeze_probe_specs(bundle['probe'],val,train,PROBE_POLICIES))
        shuffled,mapping=shuffled_features(val,settings['seed'])
        specs.append(dict(policy='probe_shuffled',model='',status='available',reason='label-free input permutation diagnostic',
            choices=select_probe(bundle['probe'],shuffled,'text_resource_telemetry').tolist(),weights=None,
            uses_probe=True,cost_mode='probe_then_restart',diagnostic_only=True))
        specs.append(dict(policy='probe_only',model='',status='available',reason='',probe_only=True,
            choices=None,weights=None,uses_probe=True,cost_mode='keep_probe_only',action_space='probe_result_only'))
        gv=gate_states(val,p);gt=fit['gate_train']
        gate_specs=freeze_probe_specs(bundle['gate'],gv,gt,GATE_POLICIES)
        preferred=int(np.argmax(task_means(gt['quality'],gt).mean(axis=0)))
        for name,choice in [('gate_always_keep',0),('gate_always_restart',1),('gate_best_fixed',preferred)]:
            gate_specs.append(dict(policy=name,model='',status='available',reason='',choices=[choice]*len(gv['task_ids']),
                train_choices=[choice]*len(gt['task_ids']),weights=None,uses_probe=True))
        gate_specs.append(dict(policy='gate_uniform_random',model='',status='available',reason='',choices=None,
            weights=[0.5,0.5],uses_probe=True))
        for spec in gate_specs:spec.update(cost_mode='probe_then_keep_or_restart',action_space='secondary_keep_vs_fixed_hybrid')
        selection=dict(portfolio=p['name'],tasks=val['task_ids'],groups=val['groups'],probe_repeats=val['repeats'],
            policies=specs,gate_policies=gate_specs,shuffled_state_mapping=mapping,
            model_sha256=sha(fit['path'].read_bytes()),labels_used_for_selection=False)
        path=DEST/'selections'/(key(p['name'])+'.json');freeze(path,selection)
        selection_manifest.append(dict(portfolio=p['name'],path=str(path.relative_to(ROOT)),sha256=sha(path.read_bytes())))
        runtime.append(dict(portfolio=p['name'],local_all_policy_prediction_seconds=time.perf_counter()-t0,
            includes_training_prediction_diagnostics=True,online_latency=False))
        pending.append((p,train,val,specs,gt,gv,gate_specs))
    freeze(DEST/'selection_manifest.json',dict(selections=selection_manifest,frozen_before_scoring=True))
    all_rows=[];all_contrasts=[];all_dist=[];all_repeats=[];gate_rows=[];gate_contrasts=[];gate_dist=[];availability=[];paired_manifest=[]
    for p,train,val,specs,gt,gv,gs in pending:
        rows,contrasts,dist,repeats,vectors=evaluate(p,train,val,specs,strata,settings)
        grows,gcontrasts,gdist,grepeats,gvectors=evaluate(p,gt,gv,gs,strata,settings,True)
        all_rows+=rows;all_contrasts+=contrasts;all_dist+=dist;all_repeats+=repeats
        gate_rows+=grows;gate_contrasts+=gcontrasts;gate_dist+=gdist
        for required in roster['strategies']:
            instances=[s for s in specs if s['policy']==required['id']];assert instances
            available=sum(s['status'] in ('available','degenerate') for s in instances)
            availability.append(dict(portfolio=p['name'],scope=p['scope'],benchmark=p['manifest']['benchmark'],policy=required['id'],
                status='available' if available else 'unavailable',instances=len(instances),available_instances=available,
                unavailable_instances=len(instances)-available,reason='; '.join(sorted({s.get('reason','') for s in instances if s.get('reason')}))))
        path=DEST/'paired'/(key(p['name'])+'.json')
        write(path,dict(portfolio=p['name'],tasks=val['unique_tasks'],groups=val['base']['groups'],
            quality_per_task=vectors,gate_quality_per_task=gvectors))
        paired_manifest.append(dict(portfolio=p['name'],path=str(path.relative_to(ROOT)),sha256=sha(path.read_bytes())))
    macro=[];grouped=defaultdict(list)
    for row in all_rows:
        if row['subgroup']=='all':grouped[row['scope'],row['policy'],row['model']].append(row)
    for (scope,policy,model),rows in grouped.items():
        valid=[r for r in rows if r['quality'] is not None];family=defaultdict(list)
        for r in valid:family['Hotpot' if r['benchmark'].startswith('Hotpot') else r['benchmark']].append(r['quality'])
        macro.append(dict(scope=scope,policy=policy,model=model,benchmarks_available=len(valid),benchmarks_total=len(rows),
            complete_scope=len(valid)==len(rows),macro_quality=float(np.mean([r['quality'] for r in valid])) if len(valid)==len(rows) else None,
            family_macro_quality=float(np.mean([np.mean(v) for v in family.values()])) if len(valid)==len(rows) else None))
    decisions=[]
    for p in portfolios:
        selected=[r for r in all_contrasts if r['portfolio']==p['name'] and r['subgroup']=='all' and r['policy']=='single_probe_router']
        lookup={r['baseline']:r for r in selected if not r['baseline_model']}
        a,b,c=[lookup[k] for k in ('probe_task_only','probe_resource','best_fixed')]
        decisions.append(dict(portfolio=p['name'],scope=p['scope'],benchmark=p['manifest']['benchmark'],
            delta_vs_text_pp=a['quality_delta_pp'],ci_vs_text_low_pp=a['quality_ci_low_pp'],ci_vs_text_high_pp=a['quality_ci_high_pp'],
            delta_vs_resource_pp=b['quality_delta_pp'],ci_vs_resource_low_pp=b['quality_ci_low_pp'],ci_vs_resource_high_pp=b['quality_ci_high_pp'],
            delta_vs_fixed_pp=c['quality_delta_pp'],ci_vs_fixed_low_pp=c['quality_ci_low_pp'],ci_vs_fixed_high_pp=c['quality_ci_high_pp'],
            decision='positive_telemetry_development_signal' if a['quality_ci_low_pp']>0 and b['quality_ci_low_pp']>0
                else 'negative_vs_text' if a['quality_ci_high_pp']<0 else 'inconclusive',
            next_step='Small E06 evidence scaling or E07 live validation under frozen protocol; no forced positive result'))
    tables=dict(policy_summary=all_rows,comparisons=all_contrasts,availability=availability,action_distribution=all_dist,
        repeat_sensitivity=all_repeats,resource_summary=all_rows,macro_summary=macro,decisions=decisions,
        gate_summary=gate_rows,gate_comparisons=gate_contrasts,gate_action_distribution=gate_dist,local_runtime=runtime)
    for name,rows in tables.items():csv_save(DEST/(name+'.csv'),rows)
    freeze(DEST/'paired_manifest.json',dict(files=paired_manifest))
    after=historical_snapshot();assert before==after,'Historical result changed'
    freeze(DEST/'parent_unchanged.json',dict(unchanged=True,files=len(before),steps='E00-E04'))
    summary=dict(status='completed_E05_single_probe_offline_development',date=protocol['date'],portfolios=len(portfolios),
        probe_records=len(bank),required_strategy_families=14,required_availability_rows=len(availability),
        policy_rows=len(all_rows),paired_comparisons=len(all_contrasts),gate_rows=len(gate_rows),
        telemetry_vs_text_positive_ci=sum(r['ci_vs_text_low_pp']>0 for r in decisions),
        telemetry_vs_text_negative_ci=sum(r['ci_vs_text_high_pp']<0 for r in decisions),
        telemetry_vs_resource_positive_ci=sum(r['ci_vs_resource_low_pp']>0 for r in decisions),
        telemetry_vs_fixed_positive_ci=sum(r['ci_vs_fixed_low_pp']>0 for r in decisions),
        decisions=dict(Counter(r['decision'] for r in decisions)),training_coverage=fits,elapsed_seconds=time.perf_counter()-started,
        target_calls=0,gpu_count=0,protected_test_outcomes_parsed=False,parent_results_unchanged=True,
        remaining=['Live end-to-end execution and full monetary cost require E07','Actual checkpoint continuation not implemented',
            'Historical multi-repeat predictor exact reproduction unavailable','Locked-test confirmation requires E13'])
    write(DEST/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':run()
