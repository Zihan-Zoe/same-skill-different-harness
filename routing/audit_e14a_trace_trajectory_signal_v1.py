"""Independent leakage, source, fit, and metric audit for E14A."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e05_features import (RESOURCE_FEATURES, TELEMETRY_FEATURES,
    digest, feature_registry, features_from_visible, sanitize_probe)
from paper_router.code.e13_selective_skill_override_v1 import ACTIONS, TRACE
from paper_router.code.e14a_trace_trajectory_signal_v1 import (CORE, D, PARENT13,
    VIEWS, features, observation_data, predict, take, trajectory_vector)
from paper_router.code.e11_skill_router_v1 import _slice
from paper_router.code.e13_selective_skill_override_v1 import attach_repeats, repeat_bank


def close(left,right):
    return ((left is None and right is None) or (left is not None and right is not None
      and np.isclose(float(left),float(right),rtol=0,atol=1e-9)))


def ap(label,score,weight):
    label=np.asarray(label,bool);score=np.asarray(score,float);weight=np.asarray(weight,float)
    total=weight[label].sum();value=0.;true=0.;false=0.
    for threshold in sorted(set(score),reverse=True):
        selected=score==threshold;old=true
        true+=weight[selected&label].sum();false+=weight[selected&~label].sum()
        value+=(true/(true+false))*(true-old)/total
    return float(value)


def metrics(gain,pred):
    gain=np.asarray(gain,float);label=gain>0;score=np.asarray(pred,float).max(1)
    weight=np.ones(len(label))/3;positive=weight[label].sum();negative=weight[~label].sum()
    wins=0.;lower_negative=0.
    for threshold in sorted(set(score)):
        selected=score==threshold;pw=weight[selected&label].sum();nw=weight[selected&~label].sum()
        wins+=pw*(lower_negative+.5*nw);lower_negative+=nw
    threshold=float(np.quantile(score,.9));selected=score>=threshold
    return dict(auprc=ap(label,score,weight),auroc=float(wins/(positive*negative)),
      prevalence=float(positive/weight.sum()),gain_weighted_auprc=ap(label,score,weight*(.05+gain)),
      gain_recall_at_10pct=float(gain[selected].sum()/gain.sum()),
      positive_recall_at_10pct=float(weight[selected&label].sum()/positive),
      selected_fraction_at_10pct=float(weight[selected].sum()/weight.sum()))


def sidecars(source,benchmark):
    path=e.ROOT/source;names=(['base_solution.py'] if benchmark=='Spreadsheet' else
      ['conversation.json'] if benchmark in {'Hotpot Context','Hotpot FullWiki','LiveMath','SQuAD','SimpleQA'} else [])
    out={}
    for name in names:
        p=path.parent/name
        if p.is_file():out[name]=json.loads(p.read_text()) if name.endswith('.json') else p.read_text()
    return out


def run():
    assertions=0;summary=e.io.read(D/'summary.json');protocol=e.io.read(D/'protocol.json')
    saved=e.io.read(D/'private/vectors.json');rows=e.io.read(D/'performance.json')
    contrasts=e.io.read(D/'contrasts.json');manifest=e.io.read(D/'fit_manifest.json')['fits']
    source_manifest=e.io.read(D/'source_manifest.json')['source_sha256']
    for path in (CORE,PARENT13/'protocol.json',PARENT13/'summary.json'):
        if source_manifest[str(path.relative_to(e.ROOT))]!=e.io.sha(path.read_bytes()):raise AssertionError('source hash')
        assertions+=1
    for name,value in protocol['code_sha256'].items():
        if e.io.sha((e.ROOT/name).read_bytes())!=value:raise AssertionError('code hash')
        assertions+=1

    registry=e.io.read(D/'feature_registry.json');expected=feature_registry()
    if registry['probe']!={'model':'Qwen','harness':'H1','skill':'trace2skill','budget':'Default','regime':'main_Default'}:raise AssertionError('probe declaration')
    if registry['features']!=expected['features']:raise AssertionError('feature allowlist drift')
    forbidden=('score','correct','evaluation','gold','grader','oracle','pass','success')
    if any(any(word in item['name'].lower() for word in forbidden) for item in registry['features']):raise AssertionError('forbidden feature')
    assertions+=3

    # Replay every raw source and its allowlisted structured feature vector.
    rebuilt_trajectory=[];seen=set()
    for benchmark,source in zip(saved['benchmarks'],saved['probe_sources']):
        path=e.ROOT/source['source'];raw=path.read_bytes()
        if digest(raw)!=source['sha256']:raise AssertionError('raw Trace H1 hash')
        visible=sanitize_probe(benchmark,json.loads(raw),sidecars(source['source'],benchmark),expected_skill='trace2skill')
        if set(visible)-set(('schema_version','benchmark','assistant_texts','final_output','code','target_usage','returned_calls','attempt_wall_seconds','tool_calls','protocol_rejection_count','explicit_length_finish_count')):raise AssertionError('visible payload')
        rebuilt_trajectory.append(trajectory_vector(dict(**features_from_visible(visible))))
        seen.add(source['source']);assertions+=2
    rebuilt_trajectory=np.asarray(rebuilt_trajectory)
    if rebuilt_trajectory.shape!=(len(saved['tasks']),len(RESOURCE_FEATURES)+len(TELEMETRY_FEATURES)):raise AssertionError('trajectory schema')
    assertions+=1

    # Independently rebuild stable advantages from raw H2 repeats.
    raw=[row for row in read_gz(CORE) if row.get('regime')=='main_Default' and row['model']=='Qwen'
      and row['split']=='train' and row['harness']=='H2' and row['benchmark'] in summary['benchmarks']]
    lookup={(row['benchmark'],row['task_id'],row['action'],int(row['repeat'])):float(row['score']) for row in raw}
    for task in sorted(set(saved['tasks'])):
        idx=[i for i,value in enumerate(saved['tasks']) if value==task]
        if sorted(saved['repeats'][i] for i in idx)!=[1,2,3]:raise AssertionError('k1 repeat roster')
        benchmark,task_id=task.split('::',1);score=np.empty((len(ACTIONS),3),float)
        for action_id,action in enumerate(ACTIONS):
            for repeat in (1,2,3):score[action_id,repeat-1]=lookup[benchmark,task_id,action,repeat]
        delta=score[:TRACE]-score[TRACE:TRACE+1];stable=np.zeros(TRACE,float)
        for held in range(3):
            source=[repeat for repeat in range(3) if repeat!=held]
            stable+=(delta[:,source].mean(1)>0)*delta[:,held]/3
        expected_gain=max(float(stable.max()),0.)
        for i in idx:
            if not np.allclose(saved['stable_advantage'][i],stable) or not close(saved['gain'][i],expected_gain):raise AssertionError('stable target replay')
        assertions+=2

    # Rebuild text/trajectory matrices and replay all held-family predictions.
    portfolios,text_bank,_,_=e.load_inputs();selected={p['manifest']['benchmark']:p for p in portfolios
      if p['scope']=='qwen_main' and p['manifest']['benchmark'] in summary['benchmarks']};repeats=repeat_bank();parts=[]
    for benchmark in summary['benchmarks']:
        base=attach_repeats(_slice(selected[benchmark],text_bank,'train'),'train',repeats)
        # observation_data consumes a probe bank; replace its trajectory below
        # after checking the immutable task/repeat order against the saved file.
        dummy={}
        for i,task_id in enumerate(base['original_tasks']):
            for repeat in (1,2,3):dummy[benchmark,'train',task_id,repeat]=dict(canonical_group=base['groups'][i],source='',source_sha256='',sidecars=[],resource_features={k:None for k in RESOURCE_FEATURES},telemetry_features={k:None for k in TELEMETRY_FEATURES})
        parts.append(observation_data(base,dummy))
    all_data={}
    for key in parts[0]:all_data[key]=np.concatenate([part[key] for part in parts]) if isinstance(parts[0][key],np.ndarray) else sum((part[key] for part in parts),[])
    for key in ('tasks','groups','families','benchmarks'):
        if list(all_data[key])!=list(saved[key]):raise AssertionError('observation order '+key)
    if not np.array_equal(all_data['repeats'],saved['repeats']):raise AssertionError('repeat order')
    all_data['trajectory']=rebuilt_trajectory;all_data['gain']=np.asarray(saved['gain']);all_data['stable_advantage']=np.asarray(saved['stable_advantage'])
    assertions+=5

    stored_predictions={key:np.asarray(value,float) for key,value in saved['outer_predictions'].items()}
    mapping_by_family={family:[] for family in summary['families']}
    for item in saved['shuffle_mapping']:mapping_by_family[item['held_family']].append(item)
    for fit in manifest:
        held=fit['held_family'];target_index=np.flatnonzero(np.asarray(all_data['families'])==held);target=take(all_data,target_index)
        if held in fit['source_families'] or set(fit['source_families'])!={x for x in summary['families'] if x!=held}:raise AssertionError('outer family leakage')
        fit_path=e.ROOT/fit['path']
        if e.io.sha(fit_path.read_bytes())!=fit['sha256']:raise AssertionError('fit hash')
        saved_fit=e.io.read(fit_path)
        for inner in fit['inner_folds']:
            if inner['held_family'] not in fit['source_families'] or set(inner['train_families'])!=set(fit['source_families'])-{inner['held_family']}:raise AssertionError('inner family leakage')
        for view in ('text_only','trajectory_only','text_plus_structured'):
            replay=predict(saved_fit['models'][view],features(target,view))
            if not np.allclose(replay,stored_predictions[view][target_index],rtol=0,atol=1e-9):raise AssertionError('prediction replay '+view)
            assertions+=1
        mappings=mapping_by_family[held]
        if len(mappings)!=len(target['tasks']):raise AssertionError('shuffle coverage')
        shuffled=np.empty_like(target['trajectory']);source_indices=[];target_indices=[]
        for item in mappings:
            i,j=item['target'],item['source'];source_indices.append(j);target_indices.append(i)
            if (target['benchmarks'][i]!=target['benchmarks'][j] or target['repeats'][i]!=target['repeats'][j]
                or target['tasks'][i]==target['tasks'][j] or not item['different_task']):raise AssertionError('invalid shuffled pair')
            shuffled[i]=target['trajectory'][j]
        if sorted(source_indices)!=list(range(len(target['tasks']))) or sorted(target_indices)!=list(range(len(target['tasks']))):raise AssertionError('shuffle is not a permutation')
        replay=predict(saved_fit['models']['text_plus_structured'],features(target,'text_plus_structured',shuffled))
        if not np.allclose(replay,stored_predictions['text_plus_shuffled'][target_index],rtol=0,atol=1e-9):raise AssertionError('shuffled prediction replay')
        assertions+=5+len(fit['inner_folds'])

    # Independently replay all per-benchmark and macro metrics.
    base_rows=[row for row in rows if row['benchmark']!='Benchmark-equal macro']
    for benchmark in summary['benchmarks']:
        idx=np.flatnonzero(np.asarray(all_data['benchmarks'])==benchmark)
        for view in VIEWS:
            expected=metrics(all_data['gain'][idx],stored_predictions[view][idx])
            row=next(row for row in base_rows if row['benchmark']==benchmark and row['view']==view)
            for key,value in expected.items():
                if not close(row[key],value):raise AssertionError('metric replay '+benchmark+' '+view+' '+key)
                assertions+=1
    for view in VIEWS:
        macro=next(row for row in rows if row['benchmark']=='Benchmark-equal macro' and row['view']==view)
        for key in ('auprc','auroc','prevalence','gain_weighted_auprc','gain_recall_at_10pct','positive_recall_at_10pct','selected_fraction_at_10pct'):
            expected=float(np.mean([row[key] for row in base_rows if row['view']==view]))
            if not close(macro[key],expected):raise AssertionError('macro metric')
            assertions+=1
    for contrast in contrasts:
        values=[]
        for benchmark in summary['benchmarks']:
            left=next(row['auprc'] for row in base_rows if row['benchmark']==benchmark and row['view']==contrast['left'])
            right=next(row['auprc'] for row in base_rows if row['benchmark']==benchmark and row['view']==contrast['right'])
            values.append(left-right)
        expected=paired_difference(values,summary['benchmarks'])
        if any(not close(contrast[key],expected[key]) for key in ('mean','ci_low','ci_high')):raise AssertionError('contrast replay')
        assertions+=3
    combined=next(row for row in rows if row['benchmark']=='Benchmark-equal macro' and row['view']=='text_plus_structured')
    gate=all(contrast['ci_low']>0 for contrast in contrasts) and combined['auroc']>.5
    if gate!=summary['e14b_enabled'] or gate or protocol['DEV_outcomes_evaluated'] or protocol['final_TEST_evaluated'] or protocol['new_model_calls'] or protocol['gpu_count']:raise AssertionError('scope/gate')
    assertions+=6
    result=dict(status='passed',assertions=assertions,raw_trace_sources=len(seen),tasks=summary['tasks'],observations=summary['single_trajectory_observations'],
      raw_probe_replay=True,stable_target_replay=True,outer_predictions_replayed=True,metrics_replayed=True,
      target_family_fit_leakage=False,inner_family_selection_leakage=False,shuffle_within_benchmark_repeat=True,
      shuffled_self_matches=0,e14b_enabled=False,DEV_outcomes_evaluated=False,final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    e.io.save(D/'independent_validation.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':run()
