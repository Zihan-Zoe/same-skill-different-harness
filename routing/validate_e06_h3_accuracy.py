"""Independently recompute accuracy-first H3 comparisons from frozen records."""
import csv
from pathlib import Path
import numpy as np
from paper_router.code.paths import ROOT, RESULTS_DIR
from paper_router.code.pipeline import read, write, sha
from paper_router.code.e04_inputs import load_inputs
from paper_router.code.e03_learning import training_quality_preference
from paper_router.code.e03_statistics import paired_difference

DEST=RESULTS_DIR/'E06/h3_accuracy_v1'

def run():
    all_p,_,_,_=load_inputs();original={p['name']:p for p in all_p}
    models={r['case']:r for r in read(DEST/'fit_manifest.json')['models']}
    selections={r['case']:r for r in read(DEST/'selection_manifest.json')['selections']}
    pairs=read(DEST/'paired_manifest.json')['paired']
    with (DEST/'contrasts.csv').open() as f:contrasts=list(csv.DictReader(f))
    for path,digest in read(DEST/'parent_freeze.json').items():assert sha((ROOT/path).read_bytes())==digest
    for path,digest in read(DEST/'implementation_freeze.json').items():assert sha((ROOT/path).read_bytes())==digest
    vectors_checked=0;cis_checked=0
    for entry in pairs:
        case=entry['case'];model=models[case];selection=selections[case]
        for item,pathkey in ((entry,'path'),(selection,'path'),(model,'model_path')):
            assert sha((ROOT/item[pathkey]).read_bytes())==item['sha256']
        bundle=read(ROOT/model['model_path']);picked=read(ROOT/selection['path']);paired=read(ROOT/entry['path'])
        actions=picked['actions'];tasks=picked['tasks'];p=original[model['portfolio']]
        assert 'Qwen|H1|no_skill|Default' not in actions
        if model['condition']=='without_h3':assert all(a.split('|')[1]!='H3' for a in actions)
        expected=24 if p['scope']=='qwen_budget' else (7 if p['scope']=='qwen_main' else 31)+(0 if model['condition']=='without_h3' else (2 if p['scope']=='qwen_main' else 8))
        assert len(actions)==expected
        raw={(r['task_id'],r['action'],r['repeat']):r['score'] for r in p['rows'] if r['split']=='validation'}
        quality=np.array([[sum(raw[t,a,r] for r in (1,2,3))/3 for a in actions] for t in tasks])
        train_tasks=sorted({r['task_id'] for r in p['rows'] if r['split']=='train'})
        lookup={(r['task_id'],r['action'],r['repeat']):r['score'] for r in p['rows'] if r['split']=='train'}
        trainq=np.array([[sum(lookup[t,a,r] for r in (1,2,3))/3 for a in actions] for t in train_tasks])
        fixed=next(s for s in bundle['fixed'] if s['policy']=='best_fixed')
        assert fixed['choice']==int(training_quality_preference(trainq.mean(axis=0),actions)[0])
        random=next(s for s in bundle['fixed'] if s['policy']=='uniform_random')
        np.testing.assert_allclose(random['weights'],np.ones(len(actions))/len(actions))
        vectors={}
        for spec in picked['policies']:
            if spec['status'] not in ('available','degenerate'):continue
            if spec.get('choices') is None:q=quality@np.asarray(spec['weights'])
            elif spec['kind']=='direct':q=quality[np.arange(len(tasks)),spec['choices']]
            else:
                choices=np.asarray(spec['choices']).reshape(len(tasks),6)
                q=quality[np.arange(len(tasks))[:,None],choices].mean(axis=1)
            key='|'.join((spec['policy'],spec.get('model',''),str(spec.get('k',''))))
            np.testing.assert_allclose(q,paired['vectors'][key]['quality'],atol=1e-12)
            vectors[key]=q;vectors_checked+=1
        for row in contrasts:
            if row['condition']!=model['condition'] or row['portfolio']!=model['portfolio'] or row['subgroup']!='all':continue
            q=vectors['|'.join((row['policy'],row['model'],row['k']))];other=vectors[row['baseline']+'||']
            result=paired_difference(q-other,picked['groups'],bootstrap_samples=2000,seed=42)
            for field,source in (('delta_pp','mean'),('ci_low_pp','ci_low'),('ci_high_pp','ci_high')):
                assert np.isclose(float(row[field]),100*result[source],atol=1e-10)
            cis_checked+=1
    result=dict(status='passed',cases=len(pairs),quality_vectors_reconstructed=vectors_checked,
        primary_all_task_contrasts_recomputed=cis_checked,random_uniform=True,train_best_reselected=True,
        exact_action_counts_verified=True,original_results_unchanged=True,target_calls=0,gpu_count=0)
    write(DEST/'validation.json',result);print(result)

if __name__=='__main__':run()
