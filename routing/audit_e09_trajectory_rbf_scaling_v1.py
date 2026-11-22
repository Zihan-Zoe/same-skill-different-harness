"""Independent saved-artifact audit for E09 trajectory RBF scaling."""
from __future__ import annotations

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e09_trajectory_rbf_scaling_v1 import (
    D, HIGHS, POLICIES, ROUTERS, PARENT, PROBE_ACTION, save,
)


def run():
    summary=e.io.read(D/'summary.json');metrics=e.io.read(D/'performance.json')
    manifest=e.io.read(D/'candidate_manifest.json');fits=e.io.read(D/'fit_manifest.json')
    frozen=e.io.read(D/'private/frozen_decisions.json');vectors=e.io.read(D/'private/vectors.json')
    old={v['benchmark']:v for v in e.io.read(PARENT/'private/vectors.json')}
    actions=manifest['actions'];by={(r['benchmark'],r['policy']):r for r in metrics}
    checks=0
    assert len(actions)==9 and PROBE_ACTION not in actions and set(HIGHS.values())<=set(actions);checks+=1
    assert fits['all_fits_and_decisions_frozen_before_scoring'];checks+=1
    assert len(fits['fits'])==20 and len(frozen)==len(vectors)==6;checks+=1
    for row in fits['fits']:
        path=e.ROOT/row['path'];assert e.io.sha(path.read_bytes())==row['sha256'];checks+=1
        fit=e.io.read(path);assert row['held_family'] not in fit['source_families'];checks+=1
        assert float(fit['lambda_']) in (.1,1.,10.,100.);checks+=1
    for v in vectors:
        b=v['benchmark'];y=np.asarray(v['candidate_quality']);n=len(v['tasks'])
        assert y.shape==(n,9) and np.isfinite(y).all();checks+=1
        for p in ROUTERS:
            q=np.asarray(v['quality'][p]);choices=np.asarray(v['choices'][p],int)
            assert choices.shape==(n*6,) and np.all((choices>=0)&(choices<9));checks+=1
            replay=(np.repeat(y,6,axis=0)[np.arange(n*6),choices].reshape(n,6).mean(axis=1))
            assert np.allclose(q,replay) and abs(100*q.mean()-by[b,p]['performance'])<1e-10;checks+=1
            restart=np.asarray(v['restart_tokens'][p]);probe=np.asarray(v['probe_tokens'][p])
            if by[b,p]['total_tokens'] is not None:
                assert abs(np.mean(restart+probe)-by[b,p]['total_tokens'])<1e-9;checks+=1
        prior=np.asarray(old[b]['decisions']['RBF k=0'],int)
        assert np.array_equal(np.asarray(v['choices']['RBF-k0']).reshape(n,6)[:,0],prior);checks+=1
        oracle=np.asarray(v['quality']['Observed Oracle'])
        assert np.allclose(oracle,y.max(axis=1));checks+=1
    macros={p:np.mean([by[b,p]['performance'] for b in summary['benchmarks']]) for p in POLICIES}
    assert all(abs(macros[p]-summary['performance_macro'][p])<1e-10 for p in POLICIES);checks+=1
    assert summary['stronger_fixed_high_policy']==max(HIGHS,key=lambda p:macros[p]);checks+=1
    validation=dict(independent_saved_artifact_audit=True,assertions=checks,
        main_table_rows=len(metrics),nested_fits=len(fits['fits']),k0_exact_E08=True,
        probe_action_excluded_from_candidates=True,
        probe_feature_contract='E05 allowlist / E06 aggregate; no score, evaluator correctness or gold',
        all_fits_and_decisions_frozen_before_scoring=True,final_TEST_evaluated=False,
        new_target_calls=0,audit_code_sha256=e.io.sha(
            (e.ROOT/'paper_router/code/audit_e09_trajectory_rbf_scaling_v1.py').read_bytes()))
    save(D/'validation.json',validation);print(validation)


if __name__=='__main__':
    run()
