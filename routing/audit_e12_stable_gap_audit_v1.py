"""Independent arithmetic and source-binding audit for E12."""
from __future__ import annotations
import json
import numpy as np
from paper_router.code import e08 as e
from paper_router.code.e12_stable_gap_audit_v1 import D, E09, CORE, CROSS, HIGH, qwen_data, replication_data, nested_audit, concentration, stability, conditional, decision


def close(a,b): return bool(np.isclose(float(a),float(b),atol=1e-9,rtol=0))


def run():
    assertions=0;summary=e.io.read(D/'summary.json');sources=e.io.read(D/'source_manifest.json')['source_sha256']
    for p in (CORE,CROSS,HIGH,E09/'candidate_manifest.json',E09/'private/vectors.json'):
        if sources[str(p.relative_to(e.ROOT))]!=e.io.sha(p.read_bytes()): raise AssertionError('source hash changed')
        assertions+=1
    qwen,_=qwen_data();gpt=replication_data();nested=nested_audit(qwen,'Qwen')[0]+nested_audit(gpt,'GPT-5.6')[0]
    stored=e.io.read(D/'nested_headroom.json')
    if len(nested)!=len(stored):raise AssertionError('nested row count')
    for a,b in zip(nested,stored):
        for key in ('backend','benchmark','layer','tasks','actions'):
            if a[key]!=b[key]:raise AssertionError('identity mismatch')
        for key in ('fixed_reference_performance','observed_performance','cross_repeat_2to1_performance','cross_repeat_1to2_performance'):
            if not close(a[key],b[key]):raise AssertionError('metric mismatch')
        for kind in ('observed_increment','stable_increment'):
            for key in ('delta_pp','ci_low_pp','ci_high_pp'):
                if not close(a[kind][key],b[kind][key]):raise AssertionError('CI mismatch')
        assertions+=11
    rebuilt_decision=decision(nested)
    if rebuilt_decision!=e.io.read(D/'e13_gate.json'):raise AssertionError('gate mismatch')
    assertions+=1
    checks=[(concentration(qwen)[0],'gap_concentration.json'),(stability(qwen,'Qwen')+stability(gpt,'GPT-5.6'),'winner_stability.json'),
      (conditional(qwen,'Qwen','harness')+conditional(gpt,'GPT-5.6','harness'),'conditional_harness.json'),(conditional(qwen,'Qwen','budget'),'conditional_budget.json')]
    for rebuilt,name in checks:
        if json.dumps(e.serial(rebuilt),sort_keys=True)!=json.dumps(e.io.read(D/name),sort_keys=True):raise AssertionError(name+' mismatch')
        assertions+=1
    if summary['final_TEST_evaluated'] or summary['new_model_calls'] or summary['gpu_count']:raise AssertionError('scope changed')
    assertions+=3
    result=dict(status='passed',independent_source_replay=True,assertions=assertions,qwen_benchmarks=len(qwen),gpt56_benchmarks=len(gpt),
      qwen_tasks=sum(len(x['tasks']) for x in qwen.values()),gpt56_tasks=sum(len(x['tasks']) for x in gpt.values()),
      final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    e.io.save(D/'independent_validation.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':run()
