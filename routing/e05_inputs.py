"""Single-observation state rows with held-repeat restart supervision."""
from pathlib import Path
import json
import numpy as np

from paper_router.code.paths import ROOT, RESULTS_DIR
from paper_router.code.pipeline import sha
from paper_router.code.e03_features import vectorize
from paper_router.code.e04_inputs import partition


def historical_snapshot():
    return {str(p.relative_to(ROOT)):sha(p.read_bytes())
            for step in ('E00','E01','E02','E03','E04')
            for p in sorted((RESULTS_DIR/step).rglob('*')) if p.is_file()}


def finite_mean(values):
    if all(isinstance(v,(int,float)) and not isinstance(v,bool) and np.isfinite(v) and v>=0 for v in values):
        return float(np.mean(values))
    return float('nan')


def state_features(text, probe, resource_keys, telemetry_keys):
    from paper_router.code.e05_features import feature_registry
    transforms={r['name']:r['recommended_transform'] for r in feature_registry()['features']}
    values=[]
    for group,keys in [('resource_features',resource_keys),('telemetry_features',telemetry_keys)]:
        for name in keys:
            value=probe[group].get(name)
            values.append(np.nan if value is None else float(np.log1p(value)) if transforms[name]=='log1p' else float(value))
    return vectorize([text])[0].tolist()+values


def build_states(portfolio, text_bank, probe_bank, probe_rows, split, resource_keys, telemetry_keys):
    base=partition(portfolio,text_bank,split)
    lookup={(r['task_id'],r['action'],r['repeat']):r for r in portfolio['rows'] if r['split']==split}
    benchmark=portfolio['manifest']['benchmark']; actions=base['actions']
    xs=[];ys=[];tokens=[];calls=[];tasks=[];groups=[];repeats=[];flags=[]
    pq=[];pt=[];pc=[];sources=[]
    for i,task in enumerate(base['tasks']):
        for repeat in (1,2,3):
            probe=probe_bank[benchmark,task,repeat]
            row=probe_rows[benchmark,task,repeat]
            assert row['split']==split and row['canonical_group']==base['groups'][i]
            xs.append(state_features(base['texts'][i],probe,resource_keys,telemetry_keys))
            held=[r for r in (1,2,3) if r!=repeat]
            observed=[lookup[task,a,r] for a in actions for r in held]
            assert all(r['source']!=row['source'] for r in observed), 'Probe reused as restart outcome'
            ys.append([float(np.mean([lookup[task,a,r]['score'] for r in held])) for a in actions])
            tokens.append([finite_mean([lookup[task,a,r].get('observed_tokens') for r in held]) for a in actions])
            calls.append([finite_mean([lookup[task,a,r].get('observed_calls') for r in held]) for a in actions])
            tasks.append(task);groups.append(base['groups'][i]);repeats.append(repeat);flags.append(bool(probe['rule_flag']))
            pq.append(float(row['score']));pt.append(finite_mean([row.get('observed_tokens')]));pc.append(finite_mean([row.get('observed_calls')]))
            sources.append(dict(probe_source=row['source'],probe_sha256=row['source_sha256'],restart_repeats=held))
    names=['task_'+str(i) for i in range(69)]+['resource.'+k for k in resource_keys]+['telemetry.'+k for k in telemetry_keys]
    state=dict(features=np.asarray(xs),quality=np.asarray(ys),tokens=np.asarray(tokens),calls=np.asarray(calls),
        task_ids=tasks,groups=groups,repeats=repeats,rule_flags=np.asarray(flags),actions=actions,feature_names=names,
        probe_quality=np.asarray(pq),probe_tokens=np.asarray(pt),probe_calls=np.asarray(pc),sources=sources,
        texts=[text_bank[benchmark,t] for t in tasks],unique_tasks=base['tasks'],base=base)
    # Rotating the excluded repeat preserves each task's historical mean label.
    assert np.allclose(state['quality'].reshape(len(base['tasks']),3,len(actions)).mean(axis=1),base['quality'],atol=1e-12)
    return state


def gate_states(state, portfolio):
    budget='Medium' if portfolio['scope']=='qwen_budget' else 'Default'
    target='|'.join(('Qwen','H2','skillopt',budget))
    index=state['actions'].index(target)
    out=dict(state)
    out.update(actions=['keep_current','restart_fixed_hybrid'],
        quality=np.column_stack((state['probe_quality'],state['quality'][:,index])),
        tokens=np.column_stack((np.zeros(len(state['task_ids'])),state['tokens'][:,index])),
        calls=np.column_stack((np.zeros(len(state['task_ids'])),state['calls'][:,index])),
        restart_action=target)
    return out


def shuffled_features(state, seed=42):
    """Label-free held-out diagnostic; not a deployable input source."""
    features=state['features'].copy(); mapping=[]
    rng=np.random.default_rng(seed)
    for repeat in (1,2,3):
        indices=np.flatnonzero(np.asarray(state['repeats'])==repeat)
        perm=rng.permutation(indices)
        features[indices,69:]=state['features'][perm,69:]
        mapping.extend(zip(indices.tolist(),perm.tolist()))
    return features,mapping


def task_means(values, state, selected_tasks=None):
    values=np.asarray(values)
    tasks=state['unique_tasks'] if selected_tasks is None else selected_tasks
    indices={t:[] for t in tasks}
    for i,t in enumerate(state['task_ids']):
        if t in indices:indices[t].append(i)
    return np.asarray([values[indices[t]].mean(axis=0) for t in tasks])


def execution_values(matrix, spec):
    matrix=np.asarray(matrix)
    if spec.get('choices') is not None:
        return matrix[np.arange(len(matrix)),np.asarray(spec['choices'],dtype=int)]
    weights=np.asarray(spec['weights']);support=weights>0
    return np.asarray([row[support]@weights[support] if np.isfinite(row[support]).all() else np.nan for row in matrix])
