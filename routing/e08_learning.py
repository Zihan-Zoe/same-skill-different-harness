"""Source-family-only transfer learners; action-wise kernel algebra is shared.

Collapsing identical transformed feature rows is exact weighted least squares,
not subsampling. Candidate-specific CV, means, factor fits and ties remain separate.
"""
import numpy as np
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_learning import action_bases,fit_ridge,matched_regularization,choose_predictions,training_quality_preference
from paper_router.code.e05_learning import fit_preprocessor,transform_features,_kernel_design,_kernel_from_design,predict_kernel

GRID=(.1,1.,10.,100.)


def family_folds(families):
    families=np.asarray(families)
    if len(set(families))<2:raise ValueError('Need at least two source families for inner family CV')
    return [(np.flatnonzero(families!=f),np.flatnonzero(families==f),str(f)) for f in sorted(set(families))]


def collapse(x,y,w):
    unique,inverse=np.unique(x,axis=0,return_inverse=True)
    weights=np.bincount(inverse,weights=w,minlength=len(unique))
    totals=np.zeros((len(unique),y.shape[1]));np.add.at(totals,inverse,y*w[:,None])
    return unique,totals/weights[:,None],weights


def fit_grid(x,y,w):
    pp=fit_preprocessor(x,list(range(x.shape[1])),w)
    transformed=transform_features(pp,x)
    u,v,weights=collapse(transformed,y,w)
    design=_kernel_design(u,weights)
    return dict(preprocessor=pp,models={str(lam):_kernel_from_design(*design,v,lam) for lam in GRID},
        input_rows=len(x),unique_rows=len(u),collapse='Exact weighted duplicate-feature collapse; no sampling')


def predict_grid(bundle,x):
    z=transform_features(bundle['preprocessor'],x)
    return {key:predict_kernel(model,z) for key,model in bundle['models'].items()}


def train_kernels(data,progress=lambda message:None):
    outputs={}
    for name,x,y,w,families in (
        ('text',vectorize(data['texts']),data['quality'],np.ones(len(data['texts'])),data['families']),
        ('shared01',data['features'],np.repeat(data['quality'],4,axis=0),np.tile([.5,1/6,1/6,1/6],len(data['texts'])),np.repeat(data['families'],4))):
        oof={str(l):np.full_like(y,np.nan) for l in GRID};folds=[]
        for inner,held,family in family_folds(families):
            fitted=fit_grid(x[inner],y[inner],w[inner]);pred=predict_grid(fitted,x[held])
            for lam in oof:oof[lam][held]=pred[lam]
            folds.append(dict(inner=inner.tolist(),held=held.tolist(),family=family))
            progress(f'{name} inner family {family}; {fitted["unique_rows"]} unique rows')
        fitted=fit_grid(x,y,w)
        outputs[name]=dict(fit=fitted,oof=oof,folds=folds,train_predictions=predict_grid(fitted,x),weights=w)
        progress(f'{name} full source fit; {fitted["unique_rows"]} unique rows')
    return outputs


def preference(y,actions,w=None):
    return training_quality_preference(np.average(y,axis=0,weights=w),actions,1e-12).tolist()


def fit_case(data,indices,kernels):
    actions=[data['actions'][i] for i in indices];y=data['quality'][:,indices];x=vectorize(data['texts'])
    factors={a:data['factors'][a] for a in actions};pref=preference(y,actions)
    add,joint=action_bases(actions,factors);spectrum=np.linalg.svd(x,compute_uv=False)**2
    match=matched_regularization(spectrum,add.shape[1],joint.shape[1],10.)
    policies={};tuning=[]
    for name,basis,lam in [('additive',add,10.),('joint',joint,10.),('joint_df_matched',joint,match)]:
        policies[name]=dict(kind='factor',coefficient=fit_ridge(x,y,basis,lam).tolist(),basis=basis.tolist(),lambda_=lam)
    for name,kind in [('generic_task_only','text'),('shared_k0','shared01')]:
        cache=kernels[kind];target=y if kind=='text' else np.repeat(y,4,axis=0);w=cache['weights']
        candidates=[]
        for lam,preds in cache['oof'].items():
            choices=np.zeros(len(target),dtype=int)
            for fold in cache['folds']:
                inner=np.asarray(fold['inner']);held=np.asarray(fold['held'])
                ip=preference(target[inner],actions,w[inner])
                choices[held]=choose_predictions(preds[held][:,indices],ip)
            score=float(np.average(target[np.arange(len(target)),choices],weights=w))
            candidates.append(dict(policy=name,lambda_=float(lam),source_inner_quality=score))
        best=max(r['source_inner_quality'] for r in candidates)
        lam=max(r['lambda_'] for r in candidates if best-r['source_inner_quality']<=1e-12)
        tuning += [dict(r,selected=r['lambda_']==lam) for r in candidates]
        policies[name]=dict(kind='kernel',cache=kind,lambda_=str(lam))
        if name=='shared_k0':policies['shared_k1']=dict(policies[name])
    # Fixed length rule: tune threshold quantile using only source-family inner CV.
    lengths=np.asarray([len(t) for t in data['texts']])
    def rule(ids,q):
        lp=preference(y[ids],actions);constant=dict(threshold=None,left=lp[0],right=lp[0])
        if q is None:return constant
        threshold=float(np.quantile(lengths[ids],q));left=ids[lengths[ids]<=threshold];right=ids[lengths[ids]>threshold]
        if min(len(left),len(right))<5:return constant
        return dict(threshold=threshold,left=preference(y[left],actions)[0],right=preference(y[right],actions)[0])
    def use(r,ids):return np.full(len(ids),r['left']) if r['threshold'] is None else np.where(lengths[ids]<=r['threshold'],r['left'],r['right'])
    qs=[None,.25,.5,.75];scores=[]
    for q in qs:
        choices=np.zeros(len(y),dtype=int)
        for inner,held,_ in family_folds(data['families']):choices[held]=use(rule(inner,q),held)
        scores.append(float(y[np.arange(len(y)),choices].mean()))
    q=next(q for q,s in zip(qs,scores) if max(scores)-s<=1e-12)
    policies['length_rule']=dict(kind='length',**rule(np.arange(len(y)),q))
    tuning += [dict(policy='length_rule',quantile=q0,source_inner_quality=s,selected=q0==q) for q0,s in zip(qs,scores)]
    return dict(actions=actions,indices=indices,factors=factors,preference=pref,policies=policies,tuning=tuning,
        train_mean_quality=y.mean(axis=0).tolist(),source_families=sorted(set(data['families'])),labels_scope='Source-family TRAIN only')


def select(case,policy,texts,features,kernel_predictions):
    entry=case['policies'][policy];indices=case['indices'];pref=case['preference']
    if entry['kind']=='factor':
        pred=vectorize(texts)@np.asarray(entry['coefficient'])@np.asarray(entry['basis']).T
    elif entry['kind']=='length':
        return np.full(len(texts),entry['left'],dtype=int) if entry['threshold'] is None else np.where(np.asarray([len(t) for t in texts])<=entry['threshold'],entry['left'],entry['right'])
    else:
        pred=kernel_predictions[entry['cache']][entry['lambda_']][:,indices]
        if policy=='shared_k0':pred=pred[::4]
        elif policy=='shared_k1':pred=pred.reshape(len(texts),4,len(indices))[:,1:].reshape(-1,len(indices))
    return choose_predictions(pred,pref)


def legal_action(requested,legal,fallback):
    """Legal catalog only, never scores. Frozen fallback must itself be legal."""
    if not legal:raise ValueError('No legal action bound for target')
    fallback=fallback if fallback in legal else sorted(legal)[0]
    return (requested,False) if requested in legal else (fallback,True)
