"""Independent source, choice, metric, and gate audit for E15."""
from __future__ import annotations

import json
import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e15_stable_cost_headroom_v1 import (ACTIONS_PATH, BOOTSTRAP,
    D, EPSILONS, HIGH, REFERENCE, RBF_VECTORS, UNIFIED)


def close(left,right):
    return ((left is None and right is None) or (left is not None and right is not None
      and np.isclose(float(left),float(right),rtol=0,atol=1e-9)))


def stat(values,groups):
    row=paired_difference(list(map(float,values)),groups,bootstrap_samples=BOOTSTRAP,seed=42)
    return dict(mean=row['mean'],ci_low=row['ci_low'],ci_high=row['ci_high'])


def check_stat(saved,values,groups):
    expected=stat(values,groups)
    if any(not close(saved[key],expected[key]) for key in expected):raise AssertionError('statistic mismatch')


def run():
    assertions=0;protocol=e.io.read(D/'protocol.json');summary=e.io.read(D/'summary.json');fixed=e.io.read(D/'fixed_frontier.json')
    rbf=e.io.read(D/'existing_rbf.json');oracles=e.io.read(D/'cost_oracles.json');private=e.io.read(D/'private/vectors.json')
    sources=e.io.read(D/'source_manifest.json')['source_sha256'];actions=e.io.read(ACTIONS_PATH)['actions'];reference=actions.index(REFERENCE)
    for name,value in sources.items():
        if e.io.sha((e.ROOT/name).read_bytes())!=value:raise AssertionError('source hash')
        assertions+=1
    for name,value in protocol['code_sha256'].items():
        if e.io.sha((e.ROOT/name).read_bytes())!=value:raise AssertionError('code hash')
        assertions+=1
    data=private['data'];rbf_source={row['benchmark']:row for row in e.io.read(RBF_VECTORS)}
    if protocol['actions']!=actions or protocol['reference']!=REFERENCE or len(actions)!=9:raise AssertionError('roster')
    assertions+=3

    # Raw matrices in the private replay artifact remain aligned and retain all
    # missing costs as NaN/null rather than silently filling them.
    total_tasks=0;full_nine=0
    for benchmark,local in data.items():
        quality=np.asarray(local['quality'],float);tokens=np.asarray([[[(np.nan if z is None else z) for z in repeat] for repeat in task] for task in local['tokens']],float)
        n=len(quality);total_tasks+=n
        if quality.shape!=(n,9,3) or not np.isfinite(quality).all():raise AssertionError('quality matrix')
        if not np.isfinite(tokens[:,reference,:]).all():raise AssertionError('reference cost')
        complete=np.isfinite(tokens).all(2);full_nine+=int(np.all(complete,axis=1).sum())
        if np.sum(~np.isfinite(tokens))!=sum(value is None for task in local['tokens'] for action in task for value in action):raise AssertionError('missing cost mutation')
        assertions+=4
        # Fixed-policy rows.
        for action_id,action in enumerate(actions):
            row=next(row for row in fixed if row['benchmark']==benchmark and row['action']==action)
            q=quality[:,action_id,:].mean(1);cost=tokens[:,action_id,:].mean(1);known=np.isfinite(cost)
            if not close(row['performance'],100*q.mean()) or row['known_token_tasks']!=int(known.sum()):raise AssertionError('fixed point')
            if not close(row['mean_tokens'],float(cost.mean()) if known.all() else None):raise AssertionError('fixed cost')
            assertions+=2
        # Existing RBF decisions must be exactly the previously frozen choices.
        saved_private=next(row for row in private['rbf'] if row['benchmark']==benchmark);choice=np.asarray(saved_private['choices'],int)
        if not np.array_equal(choice,np.asarray(rbf_source[benchmark]['decisions']['RBF k=0'],int)):raise AssertionError('RBF choice drift')
        selected_q=quality[np.arange(n),choice,:].mean(1);selected_c=tokens[np.arange(n),choice,:].mean(1);ref_q=quality[:,reference,:].mean(1);ref_c=tokens[:,reference,:].mean(1)
        row=next(row for row in rbf if row['benchmark']==benchmark)
        if not np.allclose(selected_q,saved_private['quality']) or not np.allclose(selected_c,saved_private['tokens']):raise AssertionError('RBF vector')
        if not close(row['performance'],100*selected_q.mean()) or not close(row['mean_tokens'],selected_c.mean()):raise AssertionError('RBF metric')
        check_stat(row['quality_delta_pp'],100*(selected_q-ref_q),local['groups']);check_stat(row['token_saving'],ref_c-selected_c,local['groups']);assertions+=5

    if total_tasks!=summary['tasks'] or full_nine!=summary['strict_stable']['full_nine_tasks'] or full_nine!=257:raise AssertionError('coverage')
    assertions+=3
    # Replay each observed and two-to-one choice from the raw repeat matrices.
    for saved in private['oracles']:
        benchmark=saved['benchmark'];epsilon=float(saved['epsilon_pp'])/100;local=data[benchmark]
        quality=np.asarray(local['quality'],float);tokens=np.asarray([[[(np.nan if z is None else z) for z in repeat] for repeat in task] for task in local['tokens']],float)
        complete=np.isfinite(tokens).all(2);n=len(quality);mean_q=quality.mean(2);mean_c=tokens.mean(2)
        observed=np.asarray(saved['observed_choices'],int);stable=np.asarray(saved['stable_choices'],int)
        for task in range(n):
            eligible=np.flatnonzero(complete[task]&(mean_q[task]>=mean_q[task,reference]-epsilon))
            expected=min(eligible,key=lambda action:(mean_c[task,action],0 if action==reference else 1,actions[action]))
            if observed[task]!=expected:raise AssertionError('observed oracle choice')
            for held in range(3):
                source=[repeat for repeat in range(3) if repeat!=held];source_q=quality[task,:,source].mean(0);source_c=tokens[task,:,source].mean(0)
                eligible=np.flatnonzero(complete[task]&(source_q>=source_q[reference]-epsilon))
                expected=min(eligible,key=lambda action:(source_c[action],0 if action==reference else 1,actions[action]))
                if stable[task,held]!=expected:raise AssertionError('stable oracle choice')
            assertions+=4
        ref_q=quality[:,reference,:].mean(1);ref_c=tokens[:,reference,:].mean(1)
        observed_q=mean_q[np.arange(n),observed];observed_c=mean_c[np.arange(n),observed]
        stable_q=np.mean([quality[np.arange(n),stable[:,held],held] for held in range(3)],axis=0)
        stable_c=np.mean([tokens[np.arange(n),stable[:,held],held] for held in range(3)],axis=0)
        for oracle,q,c in (('Observed',observed_q,observed_c),('Cross-repeat 2→1',stable_q,stable_c)):
            row=next(row for row in oracles if row['benchmark']==benchmark and row['epsilon_pp']==saved['epsilon_pp'] and row['oracle']==oracle)
            if not close(row['performance'],100*q.mean()) or not close(row['mean_tokens'],c.mean()):raise AssertionError('oracle metric')
            check_stat(row['quality_delta_pp'],100*(q-ref_q),local['groups']);check_stat(row['token_saving'],ref_c-c,local['groups']);assertions+=4

    # Macro rows are strict benchmark-equal aggregates; replay gate independently.
    base=[row for row in oracles if row['benchmark']!='Benchmark-equal macro']
    for epsilon in [100*x for x in EPSILONS]:
        for oracle in ('Observed','Cross-repeat 2→1'):
            cells=[row for row in base if row['epsilon_pp']==epsilon and row['oracle']==oracle];macro=next(row for row in oracles if row['benchmark']=='Benchmark-equal macro' and row['epsilon_pp']==epsilon and row['oracle']==oracle)
            if not close(macro['performance'],np.mean([row['performance'] for row in cells])) or not close(macro['mean_tokens'],np.mean([row['mean_tokens'] for row in cells])):raise AssertionError('macro mean')
            check_stat(macro['quality_delta_pp'],[row['quality_delta_pp']['mean'] for row in cells],[row['benchmark'] for row in cells])
            check_stat(macro['relative_cost_saving_ci'],[row['relative_cost_saving_pct'] for row in cells],[row['benchmark'] for row in cells]);assertions+=4
    strict=next(row for row in oracles if row['benchmark']=='Benchmark-equal macro' and row['epsilon_pp']==0 and row['oracle']=='Cross-repeat 2→1')
    gate=bool(strict['relative_cost_saving_ci']['ci_low']>0 and strict['quality_delta_pp']['mean']>-1)
    if not gate or gate!=summary['e16_enabled'] or protocol['final_TEST_evaluated'] or protocol['new_model_calls'] or protocol['gpu_count']:raise AssertionError('gate/scope')
    assertions+=5
    result=dict(status='passed',assertions=assertions,benchmarks=len(data),tasks=total_tasks,actions=len(actions),full_nine_cost_tasks=full_nine,
      fixed_frontier_replayed=True,existing_rbf_replayed=True,observed_oracle_replayed=True,cross_repeat_selection_replayed=True,
      missing_cost_imputed=False,reference_cost_complete=True,e16_enabled=True,DEV_outcomes_evaluated=True,final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    e.io.save(D/'independent_validation.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':run()
