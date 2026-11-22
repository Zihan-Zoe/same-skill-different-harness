"""Assemble auditable E02 comparisons, with explicitly partial resource costs."""
from __future__ import annotations

from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np

from paper_router.code.pipeline import read, write, sha, csv_write, native_score
from paper_router.code.paths import ROOT, REFINEMENT_DIR, DECISION_DIR
from paper_router.code.refine_e02 import dev_records, visible_meta, ITEMS
from paper_router.code.cost_audit import extract_measurements
from paper_router.code.decision_methods import evaluate_three_references

DEST=DECISION_DIR
PROTOCOL=Path(__file__).with_name('decision_protocol.json')
CONFIG=read(PROTOCOL)


def gz_rows(path):
    with gzip.open(path,'rt') as f:
        return [json.loads(x) for x in f]


def main_qwen():
    _,dev=dev_records()
    costs={r['source']:r for r in gz_rows(REFINEMENT_DIR/'observed_cost_records.jsonl.gz')}
    result=[]
    for split,rows in dev.items():
        for r in rows:
            c=costs[r['source']]
            if c['source_sha256']!=r['source_sha256']:
                raise ValueError('Cost provenance differs from outcome')
            ok=c['returned_response_tokens_count_consistent']
            cost=(c['observed_input_tokens']+c['observed_output_tokens'])/1000 if ok else None
            result.append(dict(r,split=split,cost=cost))
    return result


def budget_qwen():
    frozen,dev=dev_records()
    lookup={(r['benchmark'],r['task_id']):r['canonical_group'] for rs in dev.values() for r in rs}
    index=read(REFINEMENT_DIR/'budget_source_index.json')['rows']
    result=[]
    for r in index:
        group=lookup.get((r['benchmark'],r['task_id']))
        if group is None:
            continue  # protected task scores never opened
        raw=(ROOT/r['source']).read_bytes()
        if sha(raw)!=r['sha256']:
            raise ValueError('Budget outcome source changed')
        data=json.loads(raw)
        c=extract_measurements(r['benchmark'],data)
        cost=(c['observed_input_tokens']+c['observed_output_tokens'])/1000 if c['returned_response_tokens_count_consistent'] else None
        result.append(dict(r,canonical_group=group,split=frozen['splits'][group],
            action=f"{r['harness']}/{r['arm']}/{r['budget']}",score=native_score(data),cost=cost))
    return result


def arrays(rows,actions):
    tasks=sorted({r['task_id'] for r in rows})
    pos={t:i for i,t in enumerate(tasks)}
    q=np.full((len(tasks),len(actions),3),np.nan);c=q.copy()
    groups={}
    for r in rows:
        ix=(pos[r['task_id']],actions.index(r['action']),r['repeat']-1)
        if np.isfinite(q[ix]):
            raise ValueError('Duplicate task/action/repeat')
        q[ix]=r['score'];c[ix]=r['cost'];groups[r['task_id']]=r['canonical_group']
    if not len(q) or not np.isfinite(q).all() or not np.isfinite(c).all():
        raise ValueError('Incomplete planned matrix')
    return q,c,tasks,[groups[t] for t in tasks]


def bootstrap_weights(groups):
    """Cluster bootstrap weights reusable for paired quality/resource contrasts."""
    unique=sorted(set(groups));positions={g:i for i,g in enumerate(unique)}
    incidence=np.zeros((len(unique),len(groups)))
    for j,g in enumerate(groups):incidence[positions[g],j]=1
    rng=np.random.default_rng(CONFIG['bootstrap_seed'])
    counts=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=CONFIG['bootstrap_samples'])
    weights=counts@incidence
    return weights/weights.sum(axis=1,keepdims=True)


def interval(values,weights):
    return np.quantile(weights@values,[.025,.975]).tolist()


def compare(scope,benchmark,subgroup,rows,unit,penalties):
    actions=sorted({r['action'] for r in rows})
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    planned=dict(scope=scope,benchmark=benchmark,subgroup=subgroup,actions=len(actions),
        train_records=len(train),validation_records=len(val),cost_unit=unit)
    missing=sum(r['cost'] is None for r in rows)
    if missing:
        return [],[],dict(planned,status='proxy_comparison_blocked',missing_cost_records=missing,
            reason='whole benchmark/action-set retained as missing; no complete-case task filtering')
    tq,tc,_,_=arrays(train,actions);vq,vc,tasks,groups=arrays(val,actions)
    if len(tq)<2:
        raise ValueError('Need at least two training tasks for LOO reference calibration')
    weights=bootstrap_weights(groups)
    output,contrasts=[],[]
    for penalty in penalties:
        result=evaluate_three_references(tq,tc,vq,vc,action_ids=actions,
            cost_penalty=penalty,prior_repeats=CONFIG['reference_prior_repeats'])
        policies=result['rows']
        # Persist all training choices and individual paired observations locally.
        def serial(v):
            if isinstance(v,np.ndarray):return v.tolist()
            if isinstance(v,np.generic):return v.item()
            if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
            if isinstance(v,(list,tuple)):return [serial(x) for x in v]
            return v
        key=scope.replace('/','_')+'__'+benchmark.replace(' ','_')+'__'+subgroup+'__'+str(penalty)
        write(DEST/'paired'/f'{key}.json',dict(tasks=tasks,canonical_groups=groups,**serial(result)))
        for name,p in policies.items():
            q=np.asarray(p['quality_per_task']);c=np.asarray(p['cost_per_task'])
            qlo,qhi=interval(q,weights);clo,chi=interval(c,weights)
            params=({'fixed_action':p['fixed_action']} if name=='best_fixed' else
                {'weights':{a:float(w) for a,w in zip(actions,p['mixture_weights']) if w>0}}
                if name=='cost_matched_random' else {'prior_repeats':p.get('prior_repeats',0),
                    'unstable_choice_fraction':p.get('unstable_choice_fraction')})
            output.append(dict(scope=scope,benchmark=benchmark,subgroup=subgroup,penalty=penalty,
                policy=name,train_tasks=len(tq),validation_tasks=len(vq),actions=len(actions),cost_unit=unit,
                policy_parameters=json.dumps(params,sort_keys=True),
                train_quality=p['train_quality'],train_cost=p['train_cost'],
                train_reference_budget=result['train_reference_budget'],mixture_status=result['mixture_status'],
                quality=float(q.mean()),quality_ci_low=qlo,quality_ci_high=qhi,
                cost=float(c.mean()),cost_ci_low=clo,cost_ci_high=chi,
                utility=float((q-penalty*c).mean())))
        ref=policies['conservative_reference']
        for baseline in ('best_fixed','cost_matched_random','raw_crossfit_sensitivity'):
            if baseline not in policies:continue
            other=policies[baseline]
            dq=np.asarray(ref['quality_per_task'])-other['quality_per_task']
            dc=np.asarray(ref['cost_per_task'])-other['cost_per_task']
            du=dq-penalty*dc
            qlo,qhi=interval(dq,weights);clo,chi=interval(dc,weights);ulo,uhi=interval(du,weights)
            contrasts.append(dict(scope=scope,benchmark=benchmark,subgroup=subgroup,penalty=penalty,
                baseline=baseline,quality_delta_pp=float(dq.mean()*100),quality_ci_low_pp=qlo*100,
                quality_ci_high_pp=qhi*100,cost_delta=float(dc.mean()),cost_ci_low=clo,cost_ci_high=chi,
                utility_delta=float(du.mean()),utility_ci_low=ulo,utility_ci_high=uhi,
                cost_unit=unit,mixture_status=result['mixture_status']))
    return output,contrasts,dict(planned,status='complete_proxy_comparison',missing_cost_records=0,reason='')


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    frozen,dev=dev_records()
    protocol=dict(CONFIG,inputs={
        'parent_train':frozen['partition_sha256']['train'],
        'parent_validation':frozen['partition_sha256']['validation'],
        'recovered_costs':sha((REFINEMENT_DIR/'observed_cost_records.jsonl.gz').read_bytes()),
        'cross_model_inputs':sha((DEST/'cross_model_records.jsonl.gz').read_bytes()),
        'cross_model_audit':sha((DEST/'cross_model_audit.json').read_bytes()),
        'budget_sources':sha(json.dumps(read(REFINEMENT_DIR/'budget_source_index.json')['rows'],sort_keys=True).encode())})
    freeze=DEST/'decision_freeze.json'
    if freeze.exists() and read(freeze)!=protocol:
        raise ValueError('Frozen comparison changed; use new namespace')
    write(freeze,protocol)
    label={x['id']:'meta' if visible_meta(x) else 'non_meta' for x in read(ITEMS)}
    cross=gz_rows(DEST/'cross_model_records.jsonl.gz')
    # Restrict to audited, matching freeze-backed configurations. Provider/sampling
    # differences remain action attributes, not isolated model causal effects.
    strict={'LiveMath','SQuAD','SimpleQA'}
    cross=[dict(r,cost=r['returned_calls']) for r in cross if r['benchmark'] in strict]
    if any(r['split'] not in ('train','validation') for r in cross):
        raise ValueError('Protected records reached analysis')
    analyses=[('qwen_main_tokens',main_qwen(),'observed_target_k_tokens',CONFIG['qwen_token_penalties']),
        ('qwen_budget_tokens',budget_qwen(),'observed_target_k_tokens',CONFIG['qwen_token_penalties']),
        ('cross_model_calls',cross,'observed_returned_model_calls',CONFIG['cross_model_call_penalties']),
        ('qwen_only_matched_calls',[r for r in cross if r['model']=='Qwen'],
         'observed_returned_model_calls',CONFIG['cross_model_call_penalties'])]
    results=[];contrasts=[];coverage=[]
    for scope,records,unit,penalties in analyses:
        for b in sorted({r['benchmark'] for r in records}):
            br=[r for r in records if r['benchmark']==b]
            for subgroup in (('all','meta','non_meta') if b=='LiveMath' else ('all',)):
                chosen=br if subgroup=='all' else [r for r in br if label[r['task_id']]==subgroup]
                rs,cs,status=compare(scope,b,subgroup,chosen,unit,penalties)
                results.extend(rs);contrasts.extend(cs);coverage.append(status)
                print(scope,b,subgroup,status['status'],flush=True)
    csv_write(DEST/'three_references.csv',results)
    csv_write(DEST/'paired_contrasts.csv',contrasts)
    csv_write(DEST/'comparison_coverage.csv',coverage)
    write(DEST/'decision_summary.json',dict(protocol_version=CONFIG['version'],
        comparison_groups=len(coverage),complete_groups=sum(x['status']=='complete_proxy_comparison' for x in coverage),
        primary_penalty=CONFIG['primary_cost_penalty'],test_scores_read=False,
        actual_dollar_cost_complete=False,online_probe_cost_included=False,
        interpretation='conditional development reference; quality/resource proxy comparison, not deployment evidence'))


if __name__=='__main__':
    main()
