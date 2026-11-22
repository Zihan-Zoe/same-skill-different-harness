"""Independent result and leakage audit for E13."""
from __future__ import annotations
import json
import numpy as np
from paper_router.code import e08 as e
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e13_selective_skill_override_v1 import D,CORE,PARENT11,PARENT12,METHODS,ROUTERS,TRACE,SKILLS,ACTIONS


def close(a,b):return (a is None and b is None) or (a is not None and b is not None and np.isclose(float(a),float(b),atol=1e-9,rtol=0))


def run():
    assertions=0;summary=e.io.read(D/'summary.json');rows=e.io.read(D/'performance.json');contrasts=e.io.read(D/'contrasts.json');vectors=e.io.read(D/'private/vectors.json');fits=e.io.read(D/'fit_manifest.json')['fits'];src=e.io.read(D/'source_manifest.json')['source_sha256']
    for p in (CORE,PARENT11/'summary.json',PARENT11/'private/vectors.json',PARENT12/'summary.json'):
        if src[str(p.relative_to(e.ROOT))]!=e.io.sha(p.read_bytes()):raise AssertionError('source hash')
        assertions+=1
    for fit in fits:
        if fit['held_family'] in fit['source_families']:raise AssertionError('outer leakage')
        if e.io.sha((e.ROOT/fit['path']).read_bytes())!=fit['sha256']:raise AssertionError('fit hash')
        assertions+=2
        for fold in fit['inner_folds']:
            if fold['held_family'] in fold['retrieval_bank_families'] or not fold['retrieval_validation_family_excluded']:raise AssertionError('retrieval leakage')
            assertions+=2
    base=[r for r in rows if r['benchmark']!='Benchmark-equal macro'];basec=[r for r in contrasts if r['benchmark']!='Benchmark-equal macro']
    for v in vectors:
        b=v['benchmark'];y=np.asarray(v['quality']);tok=np.asarray(v['tokens']);stable=np.asarray(v['stable_advantage']);trace=y[:,TRACE]
        raw=[r for r in read_gz(CORE) if r.get('regime')=='main_Default' and r['model']=='Qwen' and r['split']=='validation' and r['benchmark']==b and r['harness']=='H2']
        lookup={(r['task_id'],r['action'],int(r['repeat'])):float(r['score']) for r in raw}
        score=np.empty((len(v['tasks']),len(ACTIONS),3),float)
        for i,full_task in enumerate(v['tasks']):
            task=full_task.split('::',1)[1]
            for j,action in enumerate(ACTIONS):
                for repeat in (1,2,3):score[i,j,repeat-1]=lookup[task,action,repeat]
        if not np.allclose(score.mean(2),y):raise AssertionError('raw repeat mean')
        delta=score[:,:TRACE,:]-score[:,TRACE:TRACE+1,:];rebuilt=np.zeros_like(stable)
        for repeat in range(3):
            other=[r for r in range(3) if r!=repeat]
            rebuilt+=(delta[:,:,other].mean(2)>0)*delta[:,:,repeat]/3
        if not np.allclose(rebuilt,stable):raise AssertionError('stable per-alternative cross-fit')
        assertions+=2
        vals={k:np.asarray(x,float) for k,x in v['values'].items()};choices={k:np.asarray(x,int) for k,x in v['choices'].items()}
        for p in METHODS:
            if p=='Uniform Random':expected=y.mean(1);c=None
            elif p=='Cross-repeat stable reference':expected=np.asarray(v['stable_reference_values']);c=None
            else:c=choices[p];expected=y[np.arange(len(y)),c]
            if not np.allclose(vals[p],expected):raise AssertionError('value mismatch')
            row=next(r for r in base if r['benchmark']==b and r['policy']==p)
            if not close(row['performance'],100*expected.mean()):raise AssertionError('performance')
            stat=paired_difference(100*(expected-trace),v['groups']);co=next(r for r in basec if r['benchmark']==b and r['policy']==p)
            if any(not close(stat[k],co[k]) for k in ('mean','ci_low','ci_high')):raise AssertionError('contrast')
            if c is not None and p in ROUTERS and np.any((c<0)|(c>=len(SKILLS))):raise AssertionError('choice range')
            assertions+=5
    for fit in fits:
        folder=(e.ROOT/fit['path']).parent
        for path in folder.glob('*_decisions.json'):
            row=e.io.read(path)
            for policy,key in (('Stable-gap RBF','selected_rbf'),('Selective retrieval','selected_retrieval')):
                choices=np.asarray(row['decisions'][policy],int);maximum=np.asarray(row['predicted_max'][policy],float);threshold=fit[key]['threshold']
                if not np.array_equal(choices==TRACE,maximum<=threshold):raise AssertionError('strict fallback mismatch')
                assertions+=1
    macro={r['policy']:r for r in rows if r['benchmark']=='Benchmark-equal macro'}
    for p in METHODS:
        expected=np.mean([r['performance'] for r in base if r['policy']==p])
        if not close(expected,macro[p]['performance']):raise AssertionError('macro')
        assertions+=1
    gap=macro['Cross-repeat stable reference']['performance']-macro['Always Trace2Skill']['performance']
    if not close(gap,summary['stable_headroom_pp']):raise AssertionError('gap')
    assertions+=1
    if summary['final_TEST_evaluated'] or summary['new_model_calls'] or summary['gpu_count']:raise AssertionError('scope')
    assertions+=3
    result=dict(status='passed',independent_source_replay=True,assertions=assertions,fits=len(fits),benchmarks=len(vectors),tasks=sum(len(v['tasks']) for v in vectors),
      stable_labels_cross_fitted_per_alternative=True,retrieval_family_leakage=False,target_family_train_excluded=True,final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    e.io.save(D/'independent_validation.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':run()
