"""Source-family CV shrinkage calibration, no target-family fitting or tuning."""
from collections import Counter
import time, json
import numpy as np
from paper_router.code import e08 as e, e08_learning as l
from paper_router.code.e03_learning import choose_predictions
from paper_router.code.e03_statistics import paired_difference
D=e.DEST/'calibration_v1'
ALPHAS=(0.,.25,.5,.75,1.)


def prior(y,families):
    # Family balanced, not dominated by the largest source dataset.
    return np.mean([y[np.asarray(families)==f].mean(axis=0) for f in sorted(set(families))],axis=0)


def calibrate(train,kernels,ids,policy):
    y=train['quality'][:,ids];families=np.asarray(train['families']);actions=[train['actions'][i] for i in ids]
    cache=kernels['shared01'];grid=[]
    for lam in l.GRID:
        for alpha in ALPHAS:
            scores=[]
            for inner,held,fam in l.family_folds(families):
                anchor=prior(y[inner],families[inner]);pref=l.preference(y[inner],actions)
                preds=cache['oof'][str(lam)].reshape(len(y),4,-1)[held][:,:,ids]
                preds=preds[:,0] if policy=='shared_k0' else preds[:,1:].reshape(-1,len(ids))
                choices=choose_predictions(alpha*preds+(1-alpha)*anchor,pref)
                target=y[held] if policy=='shared_k0' else np.repeat(y[held],3,axis=0)
                scores.append(float(target[np.arange(len(target)),choices].mean()))
            grid.append(dict(lambda_=str(lam),alpha=alpha,source_family_macro_quality=float(np.mean(scores)),source_fold_quality=scores))
    # Prespecified tie rule favors more shrinkage, then stronger ridge.
    best=max(grid,key=lambda r:(round(r['source_family_macro_quality'],12),-r['alpha'],float(r['lambda_'])))
    return dict(**best,anchor=prior(y,families),preference=l.preference(y,actions),grid=grid)


def predict(cal,preds,policy,ids):
    z=preds[cal['lambda_']][:,ids].reshape(-1,4,len(ids))
    z=z[:,0] if policy=='shared_k0' else z[:,1:].reshape(-1,len(ids))
    return choose_predictions(cal['alpha']*z+(1-cal['alpha'])*np.asarray(cal['anchor']),cal['preference'])


def run():
    if (D/'summary.json').exists():raise ValueError('Completed immutable calibration')
    start=time.time();ps,bank,strata,audit=e.load_inputs();ps=[p for p in ps if p['scope']=='cross_model_shared_skills']
    probes={(r['benchmark'],r['task_id'],r['repeat']):r for r in e.io.read(e.io.RESULTS_DIR/'E05/probes.json')}
    cfg=dict(version='E08-calibration-v1',seed=42,alphas=ALPHAS,lambdas=l.GRID,
        method='Shrink each predicted action score toward source-family-balanced action mean; alpha and lambda selected jointly by leave-one-source-family-out mean accuracy; ties smaller alpha then larger lambda. Alpha0 is fixed, explicitly labeled.',
        split='Target family entirely excluded from fitting/preprocessing/calibration; only source E01 TRAIN used. Freeze all decisions before target DEV scoring. Historical DEV not untouched confirmation.',
        scope='Four-model all-action no H3, same28 E08 candidates, shared k0/k1. Diagnostic calibration, no API/GPU calls; k1 retains recorded Qwen probe.',
        baseline_roster='All original E08 availability/strategies retained as frozen comparator artifacts; new calibrated policies and own source-TRAIN modal.',
        command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e08_calibrate',
        bindings={str(__file__):e.io.sha(open(__file__,'rb').read())},input_audit=audit)
    e.io.freeze(D/'protocol.json',e.serial(cfg));print(json.dumps(e.serial(cfg)),flush=True)
    pending=[];manifest=[]
    for targetp in ps:
        fam=e.family(targetp['manifest']['benchmark']);directory=D/'private'/e.io.key(fam)
        if (directory/'frozen.json').exists():pending.append(e.io.read(directory/'frozen.json'));continue
        tr=e.data_for([p for p in ps if e.family(p['manifest']['benchmark'])!=fam],bank,probes,'train');assert fam not in tr['families']
        ids=next(ids for co,model,ids in e.cases('cross_model_shared_skills',tr['actions']) if co=='without_h3' and model=='all_models')
        kernels=l.train_kernels(tr,lambda msg:print(fam+' '+msg,flush=True))
        calibrations={policy:calibrate(tr,kernels,ids,policy) for policy in ('shared_k0','shared_k1')}
        e.save(directory/'calibrations.json',calibrations);e.save(directory/'kernel.json',kernels['shared01']['fit'])
        e.save(directory/'source_membership.json',dict(tasks=tr['tasks'],families=tr['families'],groups=tr['groups']))
        target=e.data_for([targetp],bank,probes,'validation');preds=l.predict_grid(kernels['shared01']['fit'],target['features'])
        decisions={};modals={}
        for policy,cal in calibrations.items():
            decisions[policy]=predict(cal,preds,policy,ids)
            choices=predict(cal,kernels['shared01']['train_predictions'],policy,ids);counts=Counter(map(int,choices));modals[policy]=max(range(len(ids)),key=lambda i:(counts[i],-i))
        frozen=dict(benchmark=targetp['manifest']['benchmark'],ids=ids,actions=[tr['actions'][i] for i in ids],tasks=target['tasks'],groups=target['groups'],decisions=decisions,modals=modals,source_families=sorted(set(tr['families'])),labels_used=False,calibrations=calibrations)
        e.save(directory/'frozen.json',frozen);pending.append(e.serial(frozen))
    print('All calibrations and DEV decisions frozen; scoring now',flush=True)
    metrics=[];contrasts=[];diagnosis=[];vectors=[]
    oldrows=e.io.read(e.DEST/'performance.json')
    for frozen in pending:
        bench=frozen['benchmark'];target=e.data_for([p for p in ps if p['manifest']['benchmark']==bench],bank,probes,'validation');assert target['tasks']==frozen['tasks']
        ids=frozen['ids'];y=target['quality'][:,ids];tok=target['tokens'][:,ids];n=len(y)
        old=next(r for r in e.io.read(e.DEST/'fit_manifest.json')['cases'] if r['scenario']=='cross_model_shared_skills' and r['benchmark']==bench and r['condition']=='without_h3' and r['model_stratum']=='all_models')
        oldcase=e.io.checked(old['model_path'],old['model_sha256']);olddec=e.io.checked(old['selection_path'],old['selection_sha256'])['decisions']
        vs={};ts={}
        for policy in ('shared_k0','shared_k1'):
            for name,choices in [(policy+'_calibrated',frozen['decisions'][policy]),(policy,next(r['choices'] for r in olddec if r['id']==policy))]:
                choices=np.asarray(choices);rep=3 if policy=='shared_k1' else 1
                vs[name]=np.repeat(y,rep,axis=0)[np.arange(n*rep),choices].reshape(n,rep).mean(axis=1)
                c=np.repeat(tok,rep,axis=0)[np.arange(n*rep),choices].reshape(n,rep)
                ts[name]=(c+target['probe_tokens'] if rep==3 else c).mean(axis=1)
                counts=Counter(frozen['actions'][int(i)] for i in choices)
                diagnosis.append(dict(benchmark=bench,policy=name,action_counts=counts,model_counts=Counter({m:sum(v for a,v in counts.items() if a.startswith(m+'|')) for m in e.MODELS}),changes_from_modal=int(sum(choices!=frozen['modals'][policy]))))
            vs['modal_'+policy]=y[:,frozen['modals'][policy]];ts['modal_'+policy]=tok[:,frozen['modals'][policy]]
        fixed=next(r['choice'] for r in oldcase['specs'] if r['id']=='best_fixed')
        vs['best_fixed']=y[:,fixed];ts['best_fixed']=tok[:,fixed];vs['uniform_random']=y.mean(axis=1);ts['uniform_random']=tok.mean(axis=1)
        for name,q in vs.items():metrics.append(dict(benchmark=bench,policy=name,tasks=n,performance=100*q.mean(),mean_tokens=ts[name].mean() if np.isfinite(ts[name]).all() else None))
        for policy in ('shared_k0','shared_k1'):
            for baseline in (policy,'uniform_random','best_fixed','modal_'+policy):contrasts.append(dict(benchmark=bench,policy=policy+'_calibrated',baseline=baseline,**paired_difference(100*(vs[policy+'_calibrated']-vs[baseline]),target['groups'])))
        vectors.append(dict(benchmark=bench,tasks=target['tasks'],groups=target['groups'],quality=vs,tokens=ts))
    e.save(D/'performance.json',metrics);e.save(D/'contrasts.json',contrasts);e.save(D/'diagnosis.json',diagnosis);e.save(D/'private/vectors.json',vectors)
    e.save(D/'calibrations.json',[dict(benchmark=r['benchmark'],source_families=r['source_families'],calibrations=r['calibrations']) for r in pending])
    e.save(D/'availability.json',dict(original_e08=e.io.read(e.DEST/'availability.json'),live_four_model='Not executed; historical outcome calibration only'))
    e.save(D/'summary.json',dict(benchmarks=len(pending),elapsed_seconds=time.time()-start,macro={p:float(np.mean([r['performance'] for r in metrics if r['policy']==p])) for p in sorted({r['policy'] for r in metrics})}))

if __name__=='__main__':run()
