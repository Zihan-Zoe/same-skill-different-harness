"""Source-only gap stopping calibration for frozen E08 Shared01, max one probe."""
import json
import numpy as np
from paper_router.code import e08 as e, e08_learning as l
from paper_router.code.e03_learning import choose_predictions
D=e.io.RESULTS_DIR/'E09'

def gap(pred):
    best=np.sort(np.asarray(pred),axis=1)[:,-2:]
    return best[:,1]-best[:,0]

def stop_rule(gaps,threshold):
    return np.asarray(gaps)<=threshold if threshold is not None else np.zeros(len(gaps),dtype=bool)

def run():
    if (D/'calibrations.json').exists():return
    cfg=dict(version='E09-gap-v1',seed=42,k_max=1,utility_lambda=.03,
      overrides=['Max one probe to match E08 Shared01 model; fixed2/3 from E06 are historical availability only, not same fitted model','Threshold source-family TRAIN OOF only, not target DEV','Threshold objective quality minus .03 times tokens/source mean action tokens; cost proxy, no time/dollar model'],
      method='Empirical top-two predicted quality gap threshold, not exact EVSI; source CV quantile candidates none, .1,.25,.5,.75,1.0; ties fewer probes. Frozen Qwen E08 source model; Qwen H1 NoSkill probe, separate restart final action.',
      scope='SQuAD/Hotpot Context original E07 deterministic DEV12 each; final TEST locked; historical exploratory DEV.',
      comparisons=['fixed_k0','fixed_k1','adaptive_gap','random_stop_source_matched'],
      matching='Random stop uses source adaptive probe probability; not target-rematched, not exact token-matched. Full original14 availability linked E08 live.',
      configuration_source='E08 native live resolved Qwen/default configuration, same service, no target generation overrides',
      command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e09_prepare')
    e.io.freeze(D/'protocol.json',cfg);print(json.dumps(cfg),flush=True)
    ps,bank,_,_=e.load_inputs();probes={(r['benchmark'],r['task_id'],r['repeat']):r for r in e.io.read(e.io.RESULTS_DIR/'E05/probes.json')};out={}
    for bench in e.io.BENCHES:
        source=[p for p in ps if p['scope']=='qwen_main' and e.family(p['manifest']['benchmark'])!=e.family(bench)]
        tr=e.data_for(source,bank,probes,'train')
        entry=next(r for r in e.io.read(e.DEST/'fit_manifest.json')['cases'] if r['scenario']=='qwen_main' and r['condition']=='without_h3' and r['benchmark']==bench)
        case=e.io.checked(entry['model_path'],entry['model_sha256']);ids=case['indices'];lam=case['policies']['shared_k0']['lambda_']
        # OOF source predictions must recompute preprocessors without heldout source families.
        x=tr['features'];y=np.repeat(tr['quality'],4,axis=0);w=np.tile([.5,1/6,1/6,1/6],len(tr['tasks']));families=np.repeat(tr['families'],4)
        preds=np.full_like(y,np.nan)
        for inner,held,fam in l.family_folds(families):
            fit=l.fit_grid(x[inner],y[inner],w[inner]);preds[held]=l.predict_grid(fit,x[held])[lam]
            print(bench+' source OOF '+fam,flush=True)
        pred=preds[:,ids].reshape(-1,4,len(ids));choices=np.empty(pred.shape[:2],dtype=int)
        for inner,held,fam in l.family_folds(tr['families']):
            pref=l.preference(tr['quality'][inner][:,ids],case['actions'])
            choices[held]=choose_predictions(pred[held].reshape(-1,len(ids)),pref).reshape(-1,4)
        q=tr['quality'][:,ids];tokens=tr['tokens'][:,ids];n=len(q)
        q0=q[np.arange(n),choices[:,0]];q1=np.take_along_axis(q,choices[:,1:],axis=1).mean(axis=1)
        c0=tokens[np.arange(n),choices[:,0]];c1=(np.take_along_axis(tokens,choices[:,1:],axis=1)+tr['probe_tokens']).mean(axis=1)
        complete=np.isfinite(tokens).all() and np.isfinite(tr['probe_tokens']).all()
        scale=float(tokens.mean()) if complete else None
        gains=q1-q0-(.03*(c1-c0)/scale if complete else 0)
        g=gap(pred[:,0]);grid=[]
        for quantile in (None,.1,.25,.5,.75,1.):
            threshold=None if quantile is None else float(np.quantile(g,quantile));use=stop_rule(g,threshold)
            score=float(np.mean([np.mean((use*gains)[np.asarray(tr['families'])==f]) for f in sorted(set(tr['families']))]))
            grid.append(dict(quantile=quantile,threshold=threshold,source_incremental_utility=score,probe_probability=float(use.mean())))
        best=max(grid,key=lambda r:(round(r['source_incremental_utility'],12),-r['probe_probability']))
        out[bench]=dict(**best,grid=grid,entry=entry,source_families=case['source_families'],source_tasks=n,source_cost_complete=bool(complete),source_token_scale=scale,
                       objective='quality-token proxy' if complete else 'quality-only (cost incomplete; no net-utility claim)')
        e.save(D/'private'/e.io.key(bench)/'source_oof.json',dict(tasks=tr['tasks'],groups=tr['groups'],gap=g,gain=gains,choices=choices))
    e.save(D/'calibrations.json',out)

if __name__=='__main__':run()
