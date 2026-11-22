"""Accuracy-first E06 comparison with and without H3; frozen TRAIN refits."""
from collections import Counter
import copy
import json
import os
import time
import numpy as np
from paper_router.code import e06 as base
from paper_router.code.paths import ROOT, CODE_DIR, RESULTS_DIR
from paper_router.code.pipeline import read, write, sha
from paper_router.code.e03_inputs import freeze, read_gz
from paper_router.code.e04 import csv_save
from paper_router.code.e04_inputs import load_inputs
from paper_router.code.e04_baselines import plan_fixed
from paper_router.code.e04_learning import fit_bundle
from paper_router.code.e06_inputs import build_evidence_states, prefix_views, PROBE_ACTION
from paper_router.code.e06_learning import fit_scaling_bundle
from paper_router.code.e03_statistics import paired_difference

DEST = RESULTS_DIR/'E06/h3_accuracy_v1'


def without_h3(portfolio):
    p = copy.deepcopy(portfolio)
    keep = [a for a in p['manifest']['actions'] if p['manifest']['action_factors'][a]['harness'] != 'H3']
    p['rows'] = [r for r in p['rows'] if r['action'] in keep]
    p['manifest']['actions'] = keep
    p['manifest']['action_factors'] = {a:p['manifest']['action_factors'][a] for a in keep}
    p['manifest']['records'] = len(p['rows'])
    p['manifest']['excluded_h3_actions'] = [a for a in portfolio['manifest']['actions'] if a not in keep]
    return p


def classify(delta, low, high):
    return dict(exceeds_random_point=delta>1e-12,
        evidence='positive_CI' if low>1e-12 else 'negative_CI' if high < -1e-12 else 'uncertain_or_equal')


def protocol():
    return dict(version='e06-h3-accuracy-v1', source='Frozen E06/E03 TRAIN and validation; no live sweep or locked test',
        request='Primary accuracy comparison: router vs uniform random and TRAIN-best fixed, separately with/without H3. Router may trail fixed while exceeding random.',
        metric='Native benchmark quality in [0,1], reported as accuracy/performance percent; do not binarize graded scores',
        primary_display='Shared evidence router k=1 (single-probe condition); all k=0/1/2/3 and all learned controls are reported, never choose best validation k',
        candidates='Same E06 exact probe-action exclusion in both conditions. Main 9 vs 7 actions; cross-model 39 vs 31. Budget portfolios have 24 H1/H2 actions already; report once, H3 unavailable.',
        fitting='Refit every learned policy and reselect TRAIN-derived fixed policies after H3 removal. Reuse frozen original fits where candidate set is unchanged.',
        decision='Point accuracy above random is the requested development threshold; CI determines strength of evidence, not a replacement for that threshold. Below fixed is allowed but is not superiority over fixed.',
        h3='Keep both results visible. Prioritizing no-H3 after inspection is exploratory scope selection; later independent evaluation must freeze it.',
        statistics='Task means then paired canonical-group percentile bootstrap, 2000 seed42, fixed models, no multiplicity correction',
        settings=read(CODE_DIR/'e06_protocol.json')['settings'],
        runtime=dict(target_calls=0,gpu_count=0), required_roster='comparison_strategies_v2.json')


def run():
    started=time.perf_counter()
    if (DEST/'summary.json').exists():raise ValueError('Completed version is immutable')
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(k)!='1':raise ValueError('Set '+k+'=1')
    cfg=protocol();settings=cfg['settings'];roster=read(CODE_DIR/'comparison_strategies_v2.json')
    parents={str(p.relative_to(ROOT)):sha(p.read_bytes()) for step in ('E00','E01','E02','E03','E04','E05','E06')
        for p in (RESULTS_DIR/step).rglob('*') if p.is_file() and DEST not in p.parents}
    resolved=dict(protocol=cfg,command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e06_h3_accuracy',
        environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','UV_CACHE_DIR')})
    freeze(DEST/'resolved_config.json',resolved);freeze(DEST/'parent_freeze.json',parents)
    freeze(DEST/'implementation_freeze.json',{str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in
        [CODE_DIR/'e06_h3_accuracy.py',CODE_DIR/'e06.py',CODE_DIR/'e06_learning.py',CODE_DIR/'e06_inputs.py',CODE_DIR/'e04_learning.py',CODE_DIR/'e04_baselines.py']})
    print(json.dumps(resolved),flush=True)
    portfolios,texts,strata,audit=load_inputs()
    bank_path=RESULTS_DIR/'E05/probes.json'
    # E06 independent audit bound these exact sanitized probes and original sources.
    old_audit=read(RESULTS_DIR/'E06/validation_manifest.json')
    assert sha(bank_path.read_bytes())==old_audit['frozen_probes_sha256']
    bank={(r['benchmark'],r['task_id'],r['repeat']):r for r in read(bank_path)}
    core=read_gz(RESULTS_DIR/'E03/core_records.jsonl.gz')
    probes={(r['benchmark'],r['task_id'],r['repeat']):r for r in core if r['action']==PROBE_ACTION}
    old_models={r['portfolio']:r for r in read(RESULTS_DIR/'E06/fit_manifest.json')['models']}
    cases=[];fits=[];tuning=[]
    for original in portfolios:
        isolated=base.isolated_portfolio(original)
        modes=['budget_h1_h2'] if original['scope']=='qwen_budget' else ['with_h3','without_h3']
        for mode in modes:
            p=without_h3(isolated) if mode=='without_h3' else isolated
            name=p['name'];identity=mode+'__'+name
            train=build_evidence_states(p,texts,bank,probes,'train')
            if mode=='without_h3':
                masks,anchor=base.restriction_masks(train['actions'],p['manifest']['action_factors'],p['scope'])
                controls,tr=fit_bundle(train['base'],settings,masks)
                fixed=plan_fixed(train['base'],p['scope'],roster,settings['tie_atol'])
                scaling,sr=fit_scaling_bundle(train,settings)
                bundle=dict(actions=train['actions'],controls=controls,fixed=fixed,scaling=scaling)
                path=DEST/'models'/(base.key(identity)+'.json');freeze(path,bundle)
                tuning += [dict(case=identity,kind='text',**r) for r in tr]+[dict(case=identity,kind='scaling',**r) for r in sr]
            else:
                old=old_models[name];path=ROOT/old['model_path'];assert sha(path.read_bytes())==old['sha256']
                bundle=read(path)
            assert bundle['actions']==train['actions']
            fits.append(dict(case=identity,portfolio=name,condition=mode,actions=len(train['actions']),
                model_path=str(path.relative_to(ROOT)),sha256=sha(path.read_bytes()),
                refitted=mode=='without_h3',train_tasks=len(train['unique_tasks'])))
            cases.append((identity,mode,p,train,path))
            print('TRAIN frozen: '+identity,flush=True)
    freeze(DEST/'fit_manifest.json',dict(models=fits,all_train_fits_before_validation=True));csv_save(DEST/'tuning.csv',tuning)
    pending=[];selections=[]
    for identity,mode,p,train,path in cases:
        bundle=read(path);val=build_evidence_states(p,texts,bank,probes,'validation')
        assert not set(train['groups'])&set(val['groups'])
        ev,tv,vv,shuffle=base._evidence_specs(bundle,train,val,settings)
        specs=base._direct_specs(bundle,train,val)+ev
        sp=DEST/'selections'/(base.key(identity)+'.json')
        freeze(sp,dict(case=identity,actions=val['actions'],tasks=val['unique_tasks'],groups=val['base']['groups'],
            policies=specs,labels_used_for_selection=False,shuffle=shuffle))
        selections.append(dict(case=identity,path=str(sp.relative_to(ROOT)),sha256=sha(sp.read_bytes())))
        pending.append((identity,mode,p,train,val,specs,tv,vv))
    freeze(DEST/'selection_manifest.json',dict(selections=selections,all_frozen_before_scoring=True))
    summary_rows=[];contrasts=[];availability=[];pairfiles=[]
    for identity,mode,p,train,val,specs,tv,vv in pending:
        rs,paired=base.summarize_specs(p,train,val,specs,tv,vv,strata,settings)
        summary_rows += [dict(condition=mode,**r) for r in rs]
        availability += [dict(condition=mode,**r) for r in base.availability_rows(p,specs,roster)]
        vectors=base._vector_map(specs,val,vv)
        for spec in specs:
            key=(spec['policy'],spec.get('model',''),spec.get('k',''))
            if key[0] not in base.DIRECT_LEARNED+('evidence_shared','evidence_separate'):continue
            if vectors[key] is None:continue
            for subgroup,indices in base._subgroups(p,val,strata):
                groups=[val['base']['groups'][i] for i in indices]
                for baseline in ('uniform_random','best_fixed'):
                    delta=vectors[key]['quality'][indices]-vectors[baseline,'','']['quality'][indices]
                    stat=paired_difference(delta,groups,bootstrap_samples=settings['bootstrap_samples'],seed=settings['bootstrap_seed'])
                    contrasts.append(dict(condition=mode,portfolio=p['name'],scope=p['scope'],benchmark=p['manifest']['benchmark'],
                        subgroup=subgroup,policy=key[0],model=key[1],k=key[2],baseline=baseline,
                        router_accuracy=float(vectors[key]['quality'][indices].mean()),baseline_accuracy=float(vectors[baseline,'','']['quality'][indices].mean()),
                        delta_pp=100*stat['mean'],ci_low_pp=100*stat['ci_low'],ci_high_pp=100*stat['ci_high'],
                        validation_tasks=len(indices),validation_groups=len(set(groups)),
                        exceeds_baseline_point=stat['mean']>1e-12,
                        evidence=classify(stat['mean'],stat['ci_low'],stat['ci_high'])['evidence']))
        pp=DEST/'paired'/(base.key(identity)+'.json');write(pp,base.json_finite(paired))
        pairfiles.append(dict(case=identity,path=str(pp.relative_to(ROOT)),sha256=sha(pp.read_bytes())))
    freeze(DEST/'paired_manifest.json',dict(paired=pairfiles))
    csv_save(DEST/'accuracy.csv',summary_rows);csv_save(DEST/'contrasts.csv',contrasts);csv_save(DEST/'availability.csv',availability)
    counts=[]
    for condition in ('with_h3','without_h3','budget_h1_h2'):
        for k in range(4):
            for baseline in ('uniform_random','best_fixed'):
                rs=[r for r in contrasts if r['condition']==condition and r['policy']=='evidence_shared' and r['k']==k and r['subgroup']=='all' and r['baseline']==baseline]
                counts.append(dict(condition=condition,policy='evidence_shared',k=k,baseline=baseline,n=len(rs),
                    above=sum(r['delta_pp']>1e-10 for r in rs),below=sum(r['delta_pp'] < -1e-10 for r in rs),
                    equal=sum(abs(r['delta_pp'])<=1e-10 for r in rs),positive_ci=sum(r['evidence']=='positive_CI' for r in rs)))
    csv_save(DEST/'decision_counts.csv',counts)
    assert all(sha((ROOT/p).read_bytes())==digest for p,digest in parents.items())
    result=dict(status='completed',cases=len(cases),new_train_fits=14,reused_fits=17,
        primary_display_k=1,all_k_reported=True,quality_rows=len(summary_rows),contrasts=len(contrasts),
        required_availability_rows=len(availability),historical_files_unchanged=len(parents),
        target_calls=0,gpu_count=0,protected_test_read=False,elapsed_seconds=time.perf_counter()-started)
    freeze(DEST/'summary.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':run()
