"""E08 frozen historical leave-one-family-out router development evaluation.

No model calls/GPU use. Target-family TRAIN is excluded, DEV only scored after
all source-only fits and decisions freeze. Protected router TEST is never opened.
"""
from collections import Counter
from pathlib import Path
import json
import os
import time
import numpy as np
import yaml
from paper_router.code import e07 as io
from paper_router.code.e04_inputs import load_inputs,partition
from paper_router.code.e04_baselines import plan_fixed
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e06_inputs import evidence_features
from paper_router.code.e06 import json_finite
from paper_router.code import e08_learning as learn

ROOT=io.ROOT;DEST=io.RESULTS_DIR/'E08';CODE=io.CODE_DIR
MODELS=('Qwen','Sonnet 4.6','Sonnet 5','GPT-5.6')
POLICIES=('additive','joint','joint_df_matched','generic_task_only','length_rule','shared_k0','shared_k1')


def family(benchmark):return 'Hotpot' if benchmark.startswith('Hotpot ') else benchmark


def serial(value):
    if isinstance(value,np.ndarray):return serial(value.tolist())
    if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serial(v) for v in value]
    if isinstance(value,(np.integer,np.bool_)):return value.item()
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    return value


def save(path,value):io.save(path,serial(value))


def data_for(portfolios,text_bank,probe_bank,split):
    actions=sorted(portfolios[0]['manifest']['actions'])
    assert all(sorted(p['manifest']['actions'])==actions for p in portfolios)
    out=dict(actions=actions,factors={a:{k:portfolios[0]['manifest']['action_factors'][a][k] for k in ('model','skill','harness','budget')} for a in actions},
        texts=[],tasks=[],original_tasks=[],groups=[],families=[],benchmarks=[],quality=[],tokens=[],features=[],probe_tokens=[])
    for p in sorted(portfolios,key=lambda p:p['name']):
        bench=p['manifest']['benchmark'];base=partition(p,text_bank,split)
        for i,tid in enumerate(base['tasks']):
            probes=[probe_bank[bench,tid,r] for r in (1,2,3)]
            assert all(pr['split']==split and pr['canonical_group']==base['groups'][i] for pr in probes)
            text=base['texts'][i]
            out['texts'].append(text);out['tasks'].append(bench+'::'+tid);out['original_tasks'].append(tid)
            out['groups'].append(base['groups'][i]);out['families'].append(family(bench));out['benchmarks'].append(bench)
            out['quality'].append(base['quality'][i]);out['tokens'].append(base['tokens'][i])
            out['features'].append(evidence_features(text,[]))
            for pr in probes:out['features'].append(evidence_features(text,[pr]))
            out['probe_tokens'].append([pr['resource_features']['total_tokens'] for pr in probes])
    for key in ('quality','tokens','features','probe_tokens'):out[key]=np.asarray(out[key],dtype=float)
    assert len(set(out['tasks']))==len(out['tasks'])
    return out


def cases(scenario,actions):
    conditions=('budget_h1_h2',) if scenario=='qwen_budget' else ('without_h3','with_h3')
    strata=['all_models']+list(MODELS) if scenario=='cross_model_shared_skills' else ['Qwen']
    for condition in conditions:
        for model in strata:
            indices=[i for i,a in enumerate(actions) if (condition!='without_h3' or '|H3|' not in a)
                and (model=='all_models' or a.split('|')[0]==model)
                and not a.endswith('|H1|no_skill|Default')]
            assert indices
            yield condition,model,indices


def prepare():
    if (DEST/'protocol.json').exists():return io.read(DEST/'protocol.json')
    if DEST.exists():raise ValueError('Partial E08 preparation must be inspected')
    ps,bank,strata,audit=load_inputs();root=ROOT/'configs/_base_/default.yaml';base=yaml.safe_load(root.read_text())
    probes_path=io.RESULTS_DIR/'E05/probes.json';digest=io.sha(probes_path.read_bytes())
    assert digest==io.read(io.RESULTS_DIR/'E06/validation_manifest.json')['frozen_probes_sha256']
    codepaths=[CODE/name for name in ('e08.py','e08_learning.py','e04_inputs.py','e04_baselines.py','e03_features.py','e03_learning.py','e03_statistics.py','e05_learning.py','e06_inputs.py','comparison_strategies_v2.json')]
    configs=[root,ROOT/'configs/livemathematicianbench/default.yaml',ROOT/'configs/spreadsheetbench/default.yaml']
    cfg=dict(version='e08-lofo-development-v1',date=time.strftime('%Y%m%d'),
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e08 run',
        seed=42,split_seed=42,bootstrap_seed=42,bootstrap_samples=2000,kernel_lambdas=list(learn.GRID),ridge_lambda=10.,
        source='Frozen E03/E05 audited historical TRAIN/validation derivatives; no live sweep ingestion; protected router TEST not opened.',
        outer_split='Leave one benchmark family out entirely. Hotpot Context/FullWiki together; LiveMath meta/non_meta together. Fit source E01 TRAIN only; evaluate target E01 validation only. Target TRAIN never fits its fold.',
        inner_split='Leave one source family out inside source TRAIN; source heldout families select kernel regularization and length quantile. Preprocessing/bandwidth/ties refit in each inner fold.',
        weighting='Source benchmark-task views equal training weight, so related Hotpot views count twice when in source; keep canonical groups together. Evaluation per-benchmark mean and equal-benchmark macro; repeats averaged inside task.',
        actions='Transfer semantic recipe labels, bind benchmark-specific native harness/skill artifact. Remove every model NoSkill H1 Default from restart candidates to keep fixed-executor strata comparable. Supplemental simple-fixed remains outside restart space. Low/Medium/High are never aliased to Default.',
        models='Cross-model all-action routing and each fixed-executor stratum are distinct. All evidence uses existing Qwen H1 NoSkill Default; alternative probe-model data unavailable, no claim of changing diagnostic model.',
        shared='New source-trained Shared01 RBF with k0 and each of three k1 observations; loss weights .5 and 1/6 each. This is an explicit k0/k1 transfer fit, not reuse of E06 per-benchmark all-k fits. Exact feature duplicate collapse only.',
        policies='All14 original rows/availability; Additive/Joint/capacity match, generic task-only, length rule, Shared01 k0/k1, own TRAIN-modal, unseen-family fallback to source-best. Candidate-specific fits/selections refit; kernel design reuse is independent action-wise algebra.',
        fallback='Each target catalog prebound from outcome-independent action manifest. Unknown action -> source-best if legal, otherwise lexicographic first legal action. Missing requested fixed recipes remain NA; do not silently replace a baseline.',
        cost='Historical observed token subtotal including one actual recorded Qwen probe for k1 and separate-configuration three-repeat restart means. Unknown stays NA. No new live latency/GPU/dollar cost. Utility lambda*[tokens/source TRAIN mean full-candidate tokens] only on complete sets; not cost-optimized or dollar-matched.',
        utility_lambdas=[0.,.01,.03,.1,.3,1.],
        interpretation='Exploratory historical router-family holdout, not untouched final/OOD confirmation. Task text has domain cues; benchmark ID/task ID/gold not predictors. Target skills remain historical and may be in-domain trained; base-LLM pretraining contamination unknown.',
        gpu_count=0,target_calls=0,optimizer_calls=0,environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','UV_CACHE_DIR')},
        default_qwen={k:base['model'][k] for k in base['model'] if 'qwen' in k and any(s in k for s in ('temperature','thinking','max_tokens'))},
        configuration_scope='Current checked-in defaults snapshotted as context; offline historical quality retains actual captured runtime, never relabeled as current defaults. No target training/evaluation launch.',
        bindings={str(p.relative_to(ROOT)):io.sha(p.read_bytes()) for p in codepaths+configs+[probes_path]},input_audit=audit)
    cfg['bindings'].update(audit['source_sha256'])
    inventory=[]
    for scenario in ('qwen_main','cross_model_shared_skills','qwen_budget'):
        selected=[p for p in ps if p['scope']==scenario]
        for fam in sorted({family(p['manifest']['benchmark']) for p in selected}):
            sources=[p['manifest']['benchmark'] for p in selected if family(p['manifest']['benchmark'])!=fam]
            target=[p['manifest']['benchmark'] for p in selected if family(p['manifest']['benchmark'])==fam]
            inventory.append(dict(scenario=scenario,family=fam,sources=sources,targets=target,
                cases=[dict(condition=co,model=m,actions=len(ids)) for co,m,ids in cases(scenario,selected[0]['manifest']['actions'])]))
    save(DEST/'fold_inventory.json',inventory)
    cfg['bindings'][str((DEST/'fold_inventory.json').relative_to(ROOT))]=io.sha((DEST/'fold_inventory.json').read_bytes())
    save(DEST/'default_config_snapshots.json',{str(p.relative_to(ROOT)):yaml.safe_load(p.read_text()) for p in configs})
    save(DEST/'protocol.json',cfg);print(json.dumps(cfg,ensure_ascii=False),flush=True)
    return cfg


def fitted_specs(case,train,kernels,scope,roster):
    indices=case['indices'];actions=case['actions']
    narrowed=dict(actions=actions,action_factors=case['factors'],quality=train['quality'][:,indices],tokens=train['tokens'][:,indices])
    specs=plan_fixed(narrowed,scope,roster)
    fixed=next(r['choice'] for r in specs if r['policy']=='best_fixed')
    for r in specs:
        r['id']=r['policy']+('::'+r['model'] if r.get('model') else '')
        if r['policy']=='simple_fixed' and r['status']=='unavailable':
            requested='|'.join(r['requested'][k] for k in ('model','harness','skill','budget'))
            if requested in train['actions']:
                r.update(status='available',reason='Supplemental direct fixed outside restart candidates; no probe paid',external_action=requested)
    kp={k:v['train_predictions'] for k,v in kernels.items()}
    for policy in POLICIES:
        choices=learn.select(case,policy,train['texts'],train['features'],kp)
        counts=Counter(map(int,choices));mode=max(range(len(actions)),key=lambda i:(counts.get(i,0),-i))
        specs.append(dict(id=policy,policy=policy,status='available',kind='learned',model=''))
        specs.append(dict(id='train_modal_'+policy,policy='train_modal_'+policy,status='available',kind='modal',choice=mode,model='',train_prediction_counts={actions[i]:n for i,n in counts.items()}))
    specs.append(dict(id='family_fallback',policy='family_fallback',status='available',choice=fixed,model='',reason='Unseen family -> source pooled TRAIN-best; overlaps best_fixed'))
    case['specs']=specs;case['fallback']=actions[fixed]
    cost=train['tokens'][:,indices]
    case['source_token_scale']=float(cost.mean()) if np.isfinite(cost).all() else None
    return case


def freeze_decisions(case,target,kp):
    n=len(target['tasks']);decisions=[]
    for spec in case['specs']:
        d=dict(spec)
        if spec['status']!='available':decisions.append(d);continue
        if spec.get('external_action'):
            d['external_action']=spec['external_action']
        elif spec.get('kind')=='learned':
            choices=learn.select(case,spec['policy'],target['texts'],target['features'],kp)
            selected=[];fallback=0
            for i in choices:
                action,used=learn.legal_action(case['actions'][int(i)],target['actions'],case['fallback']);selected.append(case['actions'].index(action));fallback+=int(used)
            d.update(choices=selected,fallback_count=fallback)
        elif spec.get('weights') is not None:d['weights']=spec['weights']
        else:d['choices']=[spec['choice']]*n
        decisions.append(d)
    return decisions


def score(case,target,decisions,identity,strata):
    n=len(target['tasks']);y=target['quality'][:,case['indices']];cost=target['tokens'][:,case['indices']]
    vectors={};rows=[];contrasts=[];av=[]
    for d in decisions:
        av.append(dict(**identity,policy=d['id'],status=d['status'],reason=d.get('reason','')))
        if d['status']!='available':continue
        k1=d['policy']=='shared_k1'
        if d.get('external_action'):
            idx=target['actions'].index(d['external_action']);q=target['quality'][:,idx];tok=target['tokens'][:,idx];counts={d['external_action']:n}
        elif d.get('weights') is not None:
            w=np.asarray(d['weights']);q=y@w;tok=cost@w;counts={a:n/len(case['actions']) for a in case['actions']}
        else:
            choices=np.asarray(d['choices'],dtype=int)
            if k1:
                selected_q=np.repeat(y,3,axis=0)[np.arange(n*3),choices];q=selected_q.reshape(n,3).mean(axis=1)
                selected_cost=np.repeat(cost,3,axis=0)[np.arange(n*3),choices].reshape(n,3)
                tok=(selected_cost+target['probe_tokens']).mean(axis=1)
            else:q=y[np.arange(n),choices];tok=cost[np.arange(n),choices]
            counts=dict(Counter(case['actions'][int(i)] for i in choices))
        vectors[d['id']]=dict(quality=q,tokens=tok)
        subsets={'all':np.arange(n)}
        if identity['benchmark']=='LiveMath':
            subsets.update({s:np.asarray([i for i,t in enumerate(target['original_tasks']) if strata[t]==s],dtype=int) for s in ('meta','non_meta')})
        for subgroup,ids in subsets.items():
            if not len(ids):continue
            rows.append(dict(**identity,subgroup=subgroup,policy=d['id'],tasks=len(ids),groups=len({target['groups'][i] for i in ids}),
                performance=100*float(q[ids].mean()),mean_tokens=float(tok[ids].mean()) if np.isfinite(tok[ids]).all() else None,
                known_token_tasks=int(np.isfinite(tok[ids]).sum()),source_token_scale=case['source_token_scale'],action_counts=counts,action_counts_scope='full benchmark, not subgroup',
                fallback_count=d.get('fallback_count',0),probe='Qwen NoSkill H1 Default' if k1 else 'none'))
    for policy in POLICIES:
        baselines=['uniform_random','best_fixed','train_modal_'+policy]
        if policy=='shared_k1':baselines.append('shared_k0')
        for baseline in baselines:
            for subgroup in ('all','meta','non_meta') if identity['benchmark']=='LiveMath' else ('all',):
                ids=np.arange(n) if subgroup=='all' else np.asarray([i for i,t in enumerate(target['original_tasks']) if strata[t]==subgroup],dtype=int)
                if not len(ids):continue
                delta=100*(vectors[policy]['quality'][ids]-vectors[baseline]['quality'][ids])
                stat=paired_difference(delta,[target['groups'][i] for i in ids])
                contrasts.append(dict(**identity,subgroup=subgroup,policy=policy,baseline=baseline,metric='performance_pp',**stat))
                for lam in (0.,.01,.03,.1,.3,1.):
                    if case['source_token_scale'] is None or case['source_token_scale']<=0:continue
                    if not np.isfinite(vectors[policy]['tokens'][ids]).all() or not np.isfinite(vectors[baseline]['tokens'][ids]).all():continue
                    diff=delta/100-lam*(vectors[policy]['tokens'][ids]-vectors[baseline]['tokens'][ids])/case['source_token_scale']
                    contrasts.append(dict(**identity,subgroup=subgroup,policy=policy,baseline=baseline,metric='token_proxy_utility',lambda_=lam,
                        **paired_difference(diff,[target['groups'][i] for i in ids])))
    return rows,contrasts,av,dict(tasks=target['tasks'],groups=target['groups'],vectors=vectors)


def run():
    start=time.perf_counter();cfg=prepare()
    if (DEST/'summary.json').exists():raise ValueError('Completed E08 immutable; use report to re-read')
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):assert os.environ.get(k)=='1'
    for path,digest in cfg['bindings'].items():assert io.sha((ROOT/path).read_bytes())==digest,path
    ps,bank,strata,audit=load_inputs();probes={(r['benchmark'],r['task_id'],r['repeat']):r for r in io.read(io.RESULTS_DIR/'E05/probes.json')}
    roster=io.read(CODE/'comparison_strategies_v2.json');inventory=io.read(DEST/'fold_inventory.json');index=[]
    for fold in inventory:
        scenario,fam=fold['scenario'],fold['family'];key=io.key(scenario+'|'+fam);directory=DEST/'private'/key
        if (directory/'complete.json').exists():index+=io.read(directory/'complete.json');continue
        source=[p for p in ps if p['scope']==scenario and family(p['manifest']['benchmark'])!=fam]
        targets=[p for p in ps if p['scope']==scenario and family(p['manifest']['benchmark'])==fam]
        train=data_for(source,bank,probes,'train');assert fam not in train['families']
        print('FIT '+scenario+' held='+fam+' source_tasks='+str(len(train['tasks'])),flush=True)
        kernels=learn.train_kernels(train,lambda msg:print(scenario+' / '+fam+' / '+msg,flush=True))
        save(directory/'kernels.json',{k:v['fit'] for k,v in kernels.items()})
        save(directory/'train_membership.json',dict(tasks=train['tasks'],groups=train['groups'],families=train['families']))
        casefiles=[]
        for condition,model,ids in cases(scenario,train['actions']):
            case=learn.fit_case(train,ids,kernels);case=fitted_specs(case,train,kernels,scenario,roster)
            case['scope']=scenario;case['condition']=condition;case['model_stratum']=model;case['heldout_family']=fam
            ck=io.key(condition+'|'+model);save(directory/f'{ck}_model.json',case)
            for p in targets:
                target=data_for([p],bank,probes,'validation');assert not set(target['groups'])&set(train['groups'])
                kp={'text':learn.predict_grid(kernels['text']['fit'],vectorize(target['texts'])),
                    'shared01':learn.predict_grid(kernels['shared01']['fit'],target['features'])}
                decisions=freeze_decisions(case,target,kp)
                identity=dict(scenario=scenario,family=fam,benchmark=p['manifest']['benchmark'],condition=condition,model_stratum=model)
                sk=io.key(json.dumps(identity,sort_keys=True));sp=directory/f'{sk}_decisions.json'
                save(sp,dict(identity=identity,decisions=decisions,tasks=target['tasks'],groups=target['groups'],labels_used=False,
                    target_action_contract=p['manifest']['action_factors']))
                casefiles.append(dict(**identity,model_path=str((directory/f'{ck}_model.json').relative_to(ROOT)),
                    model_sha256=io.sha((directory/f'{ck}_model.json').read_bytes()),kernel_path=str((directory/'kernels.json').relative_to(ROOT)),
                    kernel_sha256=io.sha((directory/'kernels.json').read_bytes()),selection_path=str(sp.relative_to(ROOT)),selection_sha256=io.sha(sp.read_bytes()),
                    source_membership=str((directory/'train_membership.json').relative_to(ROOT)),source_tasks=len(train['tasks']),source_families=sorted(set(train['families']))))
        save(directory/'complete.json',casefiles);index+=casefiles
    save(DEST/'fit_manifest.json',dict(cases=index,all_frozen_before_target_scoring=True))
    print('All source fits and target decisions frozen; scoring starts',flush=True)
    rows=[];contrasts=[];availability=[];paired=[]
    for entry in index:
        case=io.read(ROOT/entry['model_path']);sel=io.read(ROOT/entry['selection_path'])
        p=next(p for p in ps if p['scope']==entry['scenario'] and p['manifest']['benchmark']==entry['benchmark'])
        target=data_for([p],bank,probes,'validation')
        r,c,a,pair=score(case,target,sel['decisions'],sel['identity'],strata)
        rows+=r;contrasts+=c;availability+=a
        path=DEST/'private'/('paired_'+io.key(entry['selection_path'])+'.json');save(path,pair)
        paired.append(dict(**sel['identity'],path=str(path.relative_to(ROOT)),sha256=io.sha(path.read_bytes())))
    save(DEST/'performance.json',dict(rows=rows));save(DEST/'contrasts.json',contrasts);save(DEST/'availability.json',availability);save(DEST/'paired_manifest.json',paired)
    save(DEST/'summary.json',dict(status='completed_offline_development',outer_folds=len(inventory),benchmark_cases=len(index),rows=len(rows),
        target_calls=0,gpu_count=0,locked_test_used=False,elapsed_seconds=time.perf_counter()-start))
    print(json.dumps(io.read(DEST/'summary.json')),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run'));args=parser.parse_args()
    (prepare if args.command=='prepare' else run)()
