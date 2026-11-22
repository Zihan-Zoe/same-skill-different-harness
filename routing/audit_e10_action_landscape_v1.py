"""Independent source replay for E10 action-landscape artifacts."""
from __future__ import annotations

from collections import Counter
import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e10_action_landscape_v1 import (
    D, PARENT, PROBE_ACTION, SKILLS, HARNESSES, HIGH_ACTIONS, REFERENCE,
    action, floats, oracle_subsets, save,
)


def run():
    summary=e.io.read(D/'summary.json');manifest=e.io.read(PARENT/'candidate_manifest.json')
    actions=manifest['actions'];vectors=e.io.read(PARENT/'private/vectors.json')
    derived=e.io.read(D/'private/vectors.json');transitions=e.io.read(D/'recovery_regression.json')
    interactions=e.io.read(D/'interaction_residual.json');oracles=e.io.read(D/'restricted_oracle.json')
    source=e.io.read(D/'source_manifest.json');checks=0
    assert source['parent_vectors_sha256']==e.io.sha((PARENT/'private/vectors.json').read_bytes());checks+=1
    core_path=e.io.RESULTS_DIR/'E03/core_records.jsonl.gz'
    assert source['core_records_sha256']==e.io.sha(core_path.read_bytes());checks+=1
    assert len(actions)==9 and PROBE_ACTION not in actions and REFERENCE in actions;checks+=1
    definitions=oracle_subsets(actions);assert definitions==e.io.read(D/'oracle_definitions.json');checks+=1
    raw=[r for r in read_gz(core_path) if r['benchmark'] in summary['benchmarks']
         and r['split']=='validation' and r['regime']=='main_Default' and r['model']=='Qwen'
         and r['harness'] in HARNESSES and r['skill'] in SKILLS]
    lookup={(r['benchmark'],r['task_id'],r['action'],r['repeat']):r for r in raw}
    assert len(lookup)==source['raw_default_rows'];checks+=1
    by_transition={(r['benchmark'],r['skill']):r for r in transitions
                   if r['benchmark']!='Benchmark-equal macro'}
    by_interaction={(r['benchmark'],r['skill']):r for r in interactions
                    if r['benchmark']!='Benchmark-equal macro'}
    by_oracle={(r['benchmark'],r['policy']):r for r in oracles
               if r['benchmark']!='Benchmark-equal macro'}
    for v in vectors:
        b=v['benchmark'];prefix=b+'::';tasks=[t[len(prefix):] for t in v['tasks']];groups=v['groups']
        y=np.asarray(v['candidate_quality'],float);cost=floats(v['estimated_candidate_tokens']);n=len(tasks)
        q={a:y[:,actions.index(a)] for a in actions}
        q[PROBE_ACTION]=np.asarray([np.mean([lookup[b,t,PROBE_ACTION,r]['score'] for r in (1,2,3)]) for t in tasks])
        for i,t in enumerate(tasks):
            for a in [x for x in actions if x.endswith('|Default')]:
                replay=np.mean([lookup[b,t,a,r]['score'] for r in (1,2,3)])
                assert abs(replay-q[a][i])<1e-12;checks+=1
        for skill in SKILLS:
            pairs=[(lookup[b,t,action('H1',skill),r]['score'],lookup[b,t,action('H2',skill),r]['score'])
                   for t in tasks for r in (1,2,3)]
            c=Counter(('1->1' if x==z==1 else '0->0' if x==z==0 else '0->1' if x==0 else '1->0') for x,z in pairs)
            row=by_transition[b,skill];m=len(pairs)
            assert abs(row['rescue_pct']-100*c['0->1']/m)<1e-10;checks+=1
            assert abs(row['regression_pct']-100*c['1->0']/m)<1e-10;checks+=1
        for skill in ('direct_synthesis','skillopt','trace2skill'):
            residual=q[action('H2',skill)]-q[action('H1',skill)]-q[action('H2','no_skill')]+q[PROBE_ACTION]
            assert abs(by_interaction[b,skill]['interaction_pp']-100*residual.mean())<1e-10;checks+=1
        for name,subset in definitions.items():
            ids=np.asarray([actions.index(a) for a in subset]);choice=ids[y[:,ids].argmax(axis=1)]
            observed=y[np.arange(n),choice]
            assert abs(by_oracle[b,name]['performance']-100*observed.mean())<1e-10;checks+=1
            assert np.all(observed[:,None]>=y[:,ids]-1e-12);checks+=1
        full=np.asarray(derived['oracles'][summary['benchmarks'].index(b)]['quality']['Full Oracle'])
        assert np.allclose(full,y.max(axis=1));checks+=1
        assert np.all(full+1e-12>=np.asarray(derived['oracles'][summary['benchmarks'].index(b)]['quality']['Skill×Harness Oracle']));checks+=1
    macros={r['policy']:r['performance'] for r in oracles if r['benchmark']=='Benchmark-equal macro'}
    assert abs(macros['Full Oracle']-summary['macro_performance']['Full Oracle'])<1e-12;checks+=1
    assert abs((macros['Full Oracle']-macros['RBF-k0'])-summary['observed_full_gap_pp'])<1e-12;checks+=1
    validation=dict(status='passed',independent_source_replay=True,assertions=checks,
      source_default_rows=len(raw),benchmarks=len(summary['benchmarks']),actions=len(actions),
      performance_matrix_rows=len(e.io.read(D/'performance_matrix.json')),
      transition_rows=len(transitions),interaction_rows=len(interactions),oracle_rows=len(oracles),
      probe_reference_excluded_from_oracle=True,oracle_subsets_predeclared=True,
      final_TEST_evaluated=False,new_model_calls=0,
      audit_code_sha256=e.io.sha((e.ROOT/'paper_router/code/audit_e10_action_landscape_v1.py').read_bytes()))
    save(D/'validation.json',validation);print(validation)


if __name__=='__main__':run()
