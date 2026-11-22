"""Independently audit E04 frozen resource choices and aggregate reporting.

Reads frozen development derivatives only. Reconstructs three-repeat quality
and token matrices without using the production evaluator/partition helpers.
Does not fit a model or change historical artifacts. Writes a safe aggregate
resource_validation.json without task IDs or task text.
"""
from pathlib import Path
from collections import Counter
import csv,gzip,hashlib,json,datetime
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; OLD=ROOT/'paper_router/resuslts/E03'


def validate(output_dir=None):
    OUT=Path(output_dir) if output_dir is not None else ROOT/'paper_router/resuslts/E04'
    def read(p):return json.loads(p.read_text())
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    def gz(p):
     with gzip.open(p,'rt') as f:return [json.loads(x) for x in f]
    def mean3(values):
     return sum(values)/3 if all(isinstance(v,(int,float)) and not isinstance(v,bool) and np.isfinite(v) and v>=0 for v in values) else float('nan')
    source_files=[OLD/'core_records.jsonl.gz',OLD/'cross_skills/records.jsonl.gz',OLD/'h3_extension/inputs/records.jsonl.gz']
    input_audit=read(OUT/'input_audit.json')
    assert all(sha(p)==input_audit['source_sha256'][str(p.relative_to(ROOT))] for p in source_files)
    core,cross,h3=map(gz,source_files)
    for row in cross:
     row['action']='|'.join(row[k] for k in ('model','harness','skill','budget'));row['regime']='main_Default'
    features=gz(OLD/'h3_extension/features.jsonl.gz'); strata={r['task_id']:r['live_math_subgroup'] for r in features if r['benchmark']=='LiveMath'}
    manifest=read(OUT/'action_manifest.json')['portfolios']; table=list(csv.DictReader((OUT/'resource_summary.csv').open())); lookup={(r['portfolio'],r['subgroup'],r['policy']):r for r in table};assert len(lookup)==len(table)
    expected_policies={prefix+suffix for prefix in ['token_utility_','train_cost_matched_random_'] for suffix in ['0','0p01','0p03','0p1','0p3','1']}
    errors=[]; coverage=[]; counts=Counter(); subgroup_predictions=[]; maxdelta=Counter(); hashes={str(p.relative_to(ROOT)):sha(p) for p in source_files+[OUT/'action_manifest.json',OUT/'resource_summary.csv']}
    def near(got,want,context,tolerance=1e-8):
     if want is None:
      if got not in (None,''):errors.append(dict(check=context,expected=None,actual=got))
      return
     if got is None or got=='':errors.append(dict(check=context,expected=float(want),actual=None));return
     diff=abs(float(got)-float(want)); maxdelta[context.split(':')[0]]=max(maxdelta[context.split(':')[0]],diff)
     if not np.isclose(float(got),float(want),atol=tolerance,rtol=1e-10):errors.append(dict(check=context,expected=float(want),actual=float(got)))
    def vector(got,want,context):
     arr=np.asarray([np.nan if x is None else x for x in got],dtype=float)
     if arr.shape!=want.shape or not np.allclose(arr,want,atol=1e-8,rtol=1e-10,equal_nan=True):errors.append(dict(check=context,shape=list(arr.shape),expected_shape=list(want.shape)))
    def matrix(rows,actions,tasks):
     rmap={(r['task_id'],r['action'],r['repeat']):r for r in rows};assert len(rmap)==len(rows)
     assert set(tasks)=={r['task_id'] for r in rows}
     assert len(rows)==len(tasks)*len(actions)*3
     q=np.empty((len(tasks),len(actions)));t=np.empty_like(q);groups=[]
     for i,task in enumerate(tasks):
      groupset=set()
      for j,action in enumerate(actions):
       rs=[rmap[task,action,rep] for rep in (1,2,3)]; q[i,j]=sum(float(r['score']) for r in rs)/3;t[i,j]=mean3([r.get('observed_tokens') for r in rs]);groupset.update(r['canonical_group'] for r in rs)
      assert len(groupset)==1;groups.append(next(iter(groupset)))
     return q,t,groups
    for m in manifest:
     name,scope,bench=m['name'],m['scope'],m['benchmark']; key=hashlib.sha256(name.encode()).hexdigest()[:16]
     files={k:OUT/k/(key+'.json') for k in ['models','selections','resource_evaluations']}
     model,sel,ev=(read(files[k]) for k in ['models','selections','resource_evaluations'])
     hashes.update({str(p.relative_to(ROOT)):sha(p) for p in files.values()})
     assert sel['model_sha256']==sha(files['models']); pred=sel['resource_predictions'];actions=pred['actions'];assert actions==m['actions']==model['actions']
     assert set(pred['policies'])==expected_policies==set(ev['policies'])
     assert {r['policy'] for r in table if r['portfolio']==name and r['subgroup']=='all'}==expected_policies
     base=cross if scope=='cross_model_shared_skills' else core; regime='sweep_Low_Medium_High' if scope=='qwen_budget' else 'main_Default'
     rows=[r for r in base if r['benchmark']==bench and r['regime']==regime]
     if scope!='qwen_budget':
      models={r['model'] for r in rows};rows += [r for r in h3 if r['benchmark']==bench and r['model'] in models]
     trainrows=[r for r in rows if r['split']=='train'];valrows=[r for r in rows if r['split']=='validation'];train_tasks=sorted({r['task_id'] for r in trainrows}); tasks=sel['validation_tasks']
     tq,tt,tg=matrix(trainrows,actions,train_tasks);vq,vt,vg=matrix(valrows,actions,tasks);assert vg==sel['groups'];assert not set(tg)&set(vg)
     complete_train=bool(np.isfinite(tt).all());complete_val=bool(np.isfinite(vt).all());fit=model['token_router'];assert (fit['status']=='available')==complete_train
     assert ev['complete_candidate_token_matrix']==complete_val;assert ev['missing_token_cells']==int((~np.isfinite(vt)).sum());assert pred['n_tasks']==len(tasks)==ev['validation_tasks']
     counts['portfolios']+=1;counts['all_stratum_policies']+=12;counts['complete_train_portfolios' if complete_train else 'unavailable_train_portfolios']+=1
     subsets={'all':np.arange(len(tasks))}
     if bench=='LiveMath':subsets.update({s:np.array([i for i,t in enumerate(tasks) if strata[t]==s],dtype=int) for s in ['meta','non_meta']})
     local=Counter()
     for policy,frozen in pred['policies'].items():
      entry=ev['policies'][policy]; definition=fit['policies'][policy];assert frozen['status']==entry['status']==definition['status']
      counts['frozen_policies']+=1;local[frozen['status']]+=1
      if frozen['status']!='available':
       assert frozen.get('choices') is None and frozen.get('weights') is None
       if complete_train:
        target=frozen['train_target_tokens'];tc=tt.mean(axis=0)
        assert target < tc.min()-1e-8 or target > tc.max()+1e-8
        counts['infeasible_TRAIN_mixtures_verified']+=1
       for subgroup,inds in subsets.items():
        r=lookup[name,subgroup,policy];assert r['status']=='unavailable';assert r['quality']==r['observed_tokens']=='';assert int(r['validation_tasks'])==len(inds);assert r['resource_frontier_eligible']=='False';counts['unavailable_rows_verified']+=1
       continue
      assert complete_train
      if policy=='token_utility_0':
       assert frozen['choices']==next(r['choices'] for r in sel['policies'] if r['policy']=='generic_task_only')
       counts['lambda_zero_equals_generic_quality_router']+=1
      choices=frozen.get('choices');weights=frozen.get('weights')
      if choices is not None:
       idx=np.array(choices,dtype=int);assert len(idx)==len(tasks) and (idx>=0).all() and (idx<len(actions)).all();q=vq[np.arange(len(tasks)),idx];t=vt[np.arange(len(tasks)),idx];counts['task_only_vectors_verified']+=1
      else:
       w=np.asarray(weights);assert w.shape==(len(actions),) and (w>=0).all();near(w.sum(),1.,'mixture_probability');assert np.count_nonzero(w)>0 and np.count_nonzero(w)<=2
       assert np.array_equal(w,np.asarray(definition['weights']));q=vq@w;support=w>0;t=np.array([float(row[support]@w[support]) if np.isfinite(row[support]).all() else np.nan for row in vt])
       tc=tt.mean(axis=0);tquality=tq.mean(axis=0);target=frozen['train_target_tokens'];near(w@tc,target,'TRAIN_mixture_cost');near(definition['train_expected_tokens'],w@tc,'TRAIN_saved_mixture_cost');near(definition['train_expected_quality'],w@tquality,'TRAIN_saved_mixture_quality');assert min(tc)-1e-8<=target<=max(tc)+1e-8
       candidates=[tquality[i] for i in range(len(actions)) if abs(tc[i]-target)<1e-8]
       for i in range(len(actions)):
        for j in range(i+1,len(actions)):
         if abs(tc[i]-tc[j])<1e-12:continue
         u=(target-tc[j])/(tc[i]-tc[j])
         if -1e-12<=u<=1+1e-12:candidates.append(u*tquality[i]+(1-u)*tquality[j])
       near(w@tquality,max(candidates),'TRAIN_mixture_optimality');counts['static_mixtures_verified']+=1
      vector(entry['quality'],q,'per_task_quality');vector(entry['tokens'],t,'per_task_tokens');near(entry['quality_mean'],q.mean(),'evaluation_quality_mean');near(entry['mean_tokens'],t.mean() if complete_val else None,'evaluation_token_mean')
      near(entry['actual_minus_train_target_tokens'],float(t.mean())-frozen['train_target_tokens'] if complete_val else None,'evaluation_budget_deviation')
      predicted=np.array(frozen['predicted_tokens']);near(entry['predicted_mean_tokens'],predicted.mean(),'evaluation_predicted_tokens')
      near(entry['predicted_minus_train_target_tokens'],predicted.mean()-frozen['train_target_tokens'],'evaluation_predicted_deviation')
      assert entry['predicted_within_train_target']==bool(predicted.mean()<=frozen['train_target_tokens']+1e-10*max(1.,frozen['train_target_tokens']))
      if complete_val:assert entry['actual_within_train_target']==bool(t.mean()<=frozen['train_target_tokens']+1e-10*max(1.,frozen['train_target_tokens']))
      for subgroup,inds in subsets.items():
       r=lookup[name,subgroup,policy];assert int(r['validation_tasks'])==len(inds);assert int(r['validation_groups'])==len({vg[i] for i in inds});assert r['same_candidate_validation_tokens_complete']==str(complete_val);assert r['resource_frontier_eligible']==str(complete_val)
       near(r['quality'],q[inds].mean(),'CSV_quality');near(r['observed_tokens'],t[inds].mean() if complete_val else None,'CSV_tokens');near(r['validation_cost_minus_train_target'],t[inds].mean()-frozen['train_target_tokens'] if complete_val else None,'CSV_budget_deviation');near(r['token_scale'],tt.mean() if tt.mean()>0 else 1.,'CSV_token_scale');counts['available_rows_verified']+=1
       expected=float(predicted[inds].mean());observed=None if r['predicted_mean_tokens']=='' else float(r['predicted_mean_tokens'])
       if subgroup=='all':near(observed,expected,'CSV_all_predicted_mean')
       elif observed is None or not np.isclose(observed,expected,atol=1e-8,rtol=1e-10):subgroup_predictions.append(dict(portfolio=name,subgroup=subgroup,policy=policy,saved_predicted_mean_tokens=observed,correct_subgroup_predicted_mean_tokens=expected))
     coverage.append(dict(portfolio=name,train_tasks=len(train_tasks),validation_tasks=len(tasks),actions=len(actions),train_tokens_complete=complete_train,validation_tokens_complete=complete_val,available_policies=local['available'],unavailable_policies=local['unavailable']))
    assert counts['portfolios']==17 and counts['all_stratum_policies']==204 and counts['complete_train_portfolios']==9 and counts['unavailable_train_portfolios']==8
    summary=dict(status='passed' if not errors and not subgroup_predictions else 'findings',audited_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),counts=dict(counts),coverage=coverage,numerical_mismatches=errors,subgroup_predicted_token_mismatches=subgroup_predictions,max_absolute_differences=dict(maxdelta),source_sha256=hashes,checks=['Independent matrices reconstructed from frozen per-repeat records, no current live sweep','All 17 x 12 all-stratum policy rows retained','Canonical groups/tasks unchanged; no selected-task filtering','All available frozen choices/weights replayed directly','All 8 token-incomplete training portfolios preserve 12 unavailable rows','All available static mixtures retain <=2 nonnegative weights summing to one and exactly match frozen TRAIN targets; infeasible targets remain unavailable','TRAIN mixture optimality checked by independent endpoint/pair enumeration','Validation realized token deviation reported without retuning mixtures','Per-task and aggregate quality/token predictions checked','No frozen implementation/model/selection/result modified'],privileged_test_outcomes_read=False,target_calls=0,gpu_count=0,task_ids_in_this_report=False)
    summary['validator_sha256']=sha(Path(__file__))
    previous=OUT.parent/'E04_before_subgroup_predicted_fix'
    if previous.exists() and previous!=OUT:
        comparison={}
        for folder in ['models','selections','resource_evaluations']:
            files=list((previous/folder).glob('*.json'))
            identical=all(sha(p)==sha(OUT/folder/p.name) for p in files)
            comparison[folder]=dict(files=len(files),all_identical=identical)
            assert len(files)==17 and identical
        old_table={(r['portfolio'],r['subgroup'],r['policy']):r
                   for r in csv.DictReader((previous/'resource_summary.csv').open())}
        assert set(old_table)==set(lookup)
        changed=[]
        for key,row in old_table.items():
            fields={field for field in row if row[field]!=lookup[key][field]}
            if fields:
                assert fields=={'predicted_mean_tokens'}
                changed.append(key)
        comparison.update(resource_csv_changed_rows=len(changed),changed_fields=['predicted_mean_tokens'],
            changed_scopes=sorted({k[0] for k in changed}),changed_subgroups=sorted({k[1] for k in changed}))
        summary['subgroup_fix_comparison']=comparison
    (OUT/'resource_validation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:summary[k] for k in ['status','counts','numerical_mismatches']},ensure_ascii=False));print('subgroup predicted-token mismatches:',len(subgroup_predictions))
    return summary


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'paper_router/resuslts/E04')
    args=parser.parse_args()
    result=validate(args.out)
    if result['status'] != 'passed':
        raise SystemExit(1)
