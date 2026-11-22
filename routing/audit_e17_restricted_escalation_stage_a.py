"""Independent integrity audit for the frozen E17 Stage A artifacts."""
import json
from pathlib import Path
import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e17_restricted_escalation_stage_a import (
    CORE, D, VIEWS, gain_bank, macro_metrics, score_view)


def close(a, b):
    if a is None or b is None: return a is b
    return bool(np.isclose(a, b, rtol=1e-10, atol=1e-12))


def main():
    summary=e.io.read(D/'summary.json'); vectors=e.io.read(D/'private/vectors.json')
    metrics=e.io.read(D/'performance.json'); contrasts=e.io.read(D/'contrasts.json')
    protocol=e.io.read(D/'protocol.json'); config=e.io.read(D/'resolved_analysis_config.json')
    assert all(protocol[k] == v for k,v in config.items())
    for relative,digest in protocol['code_sha256'].items(): assert e.io.sha((e.ROOT/relative).read_bytes())==digest
    source=e.io.read(D/'source_manifest.json')['source_sha256']
    assert e.io.sha(CORE.read_bytes()) == source[str(CORE.relative_to(e.ROOT))]
    gains=gain_bank(read_gz(CORE)); expected=[]
    for task,repeat in zip(vectors['tasks'],vectors['repeats']):
        benchmark,task_id=task.split('::',1);expected.append(gains[benchmark,task_id,int(repeat)])
    assert np.allclose(expected,vectors['cross_fitted_gain'])
    predictions={k:np.asarray(v,float) for k,v in vectors['outer_predictions'].items()}
    assert set(predictions)==set(VIEWS) and all(np.isfinite(v).all() for v in predictions.values())
    data=dict(target=np.asarray(vectors['cross_fitted_gain']),positive_gain=np.asarray(vectors['positive_gain']),
              tasks=vectors['tasks'],groups=vectors['groups'],families=vectors['families'],
              benchmarks=vectors['benchmarks'],repeats=np.asarray(vectors['repeats']))
    recomputed=macro_metrics(data,predictions,summary['benchmarks'])
    old={(x['benchmark'],x['view']):x for x in metrics}
    for row in recomputed:
        ref=old[row['benchmark'],row['view']]
        for key in ('auprc','auroc','prevalence','gain_weighted_auprc','rmse'): assert close(row[key],ref[key])
    fits=e.io.read(D/'fit_manifest.json')['fits']; assert len(fits)==len(summary['families'])
    for fit in fits:
        assert fit['held_family'] not in fit['source_families']
        path=e.ROOT/fit['path'];assert e.io.sha(path.read_bytes())==fit['sha256']
    assert all(x['different_task'] for x in vectors['shuffle_mapping'])
    gate=all(x['ci_low']>0 for x in contrasts) and summary['macro_metrics']['text_plus_semantic']['auroc']>.5
    assert gate==summary['stage_b_enabled'] is False
    for item in vectors['probe_sources']:
        path=e.ROOT/item['source'];assert e.io.sha(path.read_bytes())==item['sha256']
    result=dict(status='pass',tasks=len(set(vectors['tasks'])),observations=len(vectors['tasks']),
        source_trajectory_sha_verified=len(vectors['probe_sources']),cross_fitted_targets_reconstructed=True,
        all_predictions_finite=True,all_metrics_recomputed=True,fit_files_sha_verified=len(fits),
        held_family_absent_from_source=True,shuffled_pairs_are_derangements=True,
        frozen_gate_recomputed=True,stage_b_enabled=False,DEV_read=False,TEST_read=False,new_model_calls=0)
    e.io.save(D/'independent_validation.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__': main()
