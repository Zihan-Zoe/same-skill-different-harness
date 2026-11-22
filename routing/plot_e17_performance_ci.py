"""Plot E17 Stage-A predictor performance with hierarchical cluster CIs."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from paper_router.code import e08 as e


VERSION='restricted_selective_escalation_v1'
D=e.io.RESULTS_DIR/'E17'/VERSION/'stage_a'
R=e.ROOT/'paper_router/report/E17'/VERSION/'stage_a'
VIEWS=('text_only','trajectory_only','text_plus_semantic','text_plus_mechanism','text_plus_shuffled')
LABELS={
    'text_only':'Text only',
    'trajectory_only':'H1 trajectory',
    'text_plus_semantic':'Text + semantic H1',
    'text_plus_mechanism':'Text + mechanism H1',
    'text_plus_shuffled':'Text + shuffled H1',
}
SEED=42
N_BOOT=2000


def ranked_metrics(label, score):
    label=np.asarray(label,bool);score=np.asarray(score,float)
    if not label.any() or label.all():return np.nan,np.nan
    order=np.argsort(-score,kind='mergesort');s=score[order];y=label[order].astype(float)
    starts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1]
    group_pos=np.add.reduceat(y,starts);group_n=np.diff(np.r_[starts,len(y)])
    tp=np.cumsum(group_pos);fp=np.cumsum(group_n-group_pos)
    ap=float(np.sum((tp/(tp+fp))*group_pos)/group_pos.sum())
    # Pairwise AUROC with half credit for tied positive/negative pairs.
    pos=group_pos.sum();neg=len(y)-pos;neg_group=group_n-group_pos
    lower_neg=np.cumsum(neg_group[::-1])[::-1]-neg_group
    auc=float(np.sum(group_pos*(lower_neg+.5*neg_group))/(pos*neg))
    return ap,auc


def task_groups(tasks,benchmarks):
    tasks=np.asarray(tasks);benchmarks=np.asarray(benchmarks)
    return {b:{t:np.flatnonzero(tasks==t) for t in np.unique(tasks[benchmarks==b])}
            for b in sorted(set(benchmarks))}


def run():
    vectors=e.io.read(D/'private/vectors.json');performance=e.io.read(D/'performance.json')
    target=np.asarray(vectors['cross_fitted_gain'],float);label=target>0
    predictions={k:np.asarray(v,float) for k,v in vectors['outer_predictions'].items()}
    groups=task_groups(vectors['tasks'],vectors['benchmarks']);benchmarks=list(groups)
    rng=np.random.default_rng(SEED)
    # Each draw resamples task clusters within every benchmark, then resamples
    # benchmarks for the equal-benchmark macro. All views share identical draws.
    local={v:{b:np.full((N_BOOT,2),np.nan) for b in benchmarks} for v in VIEWS}
    for draw in range(N_BOOT):
        for b in benchmarks:
            bank=groups[b];names=np.asarray(list(bank));chosen=rng.choice(names,len(names),replace=True)
            idx=np.concatenate([bank[t] for t in chosen])
            for v in VIEWS:local[v][b][draw]=ranked_metrics(label[idx],predictions[v][idx])
    macro={v:np.full((N_BOOT,2),np.nan) for v in VIEWS}
    benchmark_draws=[]
    for draw in range(N_BOOT):
        chosen=rng.choice(benchmarks,len(benchmarks),replace=True);benchmark_draws.append(chosen.tolist())
        for v in VIEWS:
            values=np.asarray([local[v][b][draw] for b in chosen],float)
            macro[v][draw]=np.nanmean(values,axis=0)
    existing={(x['view'],x['benchmark']):x for x in performance}
    rows=[]
    for v in VIEWS:
        point=existing[v,'Benchmark-equal macro']
        row=dict(view=v,label=LABELS[v])
        for j,key in enumerate(('auprc','auroc')):
            vals=macro[v][:,j];vals=vals[np.isfinite(vals)]
            row[key]=float(point[key]);row[key+'_ci_low']=float(np.quantile(vals,.025));row[key+'_ci_high']=float(np.quantile(vals,.975));row[key+'_bootstrap_draws']=len(vals)
        rows.append(row)
    contrasts=[]
    for left,right in (('text_plus_semantic','text_only'),('text_plus_semantic','text_plus_shuffled'),
                       ('text_plus_mechanism','text_only'),('text_plus_mechanism','text_plus_shuffled')):
        for j,key in enumerate(('auprc','auroc')):
            vals=macro[left][:,j]-macro[right][:,j];vals=vals[np.isfinite(vals)]
            point=next(x[key] for x in rows if x['view']==left)-next(x[key] for x in rows if x['view']==right)
            contrasts.append(dict(left=left,right=right,metric=key,mean=float(point),ci_low=float(np.quantile(vals,.025)),ci_high=float(np.quantile(vals,.975)),bootstrap_draws=len(vals)))
    valid_prevalence=[existing[v,'Benchmark-equal macro']['prevalence'] for v in ('text_only',)]
    # Random AUPRC baseline must use the same benchmark support on which AUPRC
    # is defined (SimpleQA has no positive cross-fitted gains and is excluded).
    random_auprc=float(np.mean([x['prevalence'] for x in performance if x['view']=='text_only' and x['benchmark']!='Benchmark-equal macro' and x['auprc'] is not None]))
    result=dict(version='e17-stage-a-performance-ci-v1',seed=SEED,bootstrap_samples=N_BOOT,
        estimand='benchmark-equal macro predictor performance',
        bootstrap='task clusters resampled within benchmark, followed by benchmark resampling; paired across views',
        simpleqa='AUPRC/AUROC undefined because cross-fitted positive-gain prevalence is zero; retained for RMSE but omitted from rank-metric macro',
        random_baselines=dict(auprc=random_auprc,auroc=.5),rows=rows,paired_contrasts=contrasts,
        source_sha256={str((D/'private/vectors.json').relative_to(e.ROOT)):e.io.sha((D/'private/vectors.json').read_bytes()),str((D/'performance.json').relative_to(e.ROOT)):e.io.sha((D/'performance.json').read_bytes())})
    e.io.save(D/'performance_ci.json',result)
    plot(result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


def plot(result):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=result['rows'];y=np.arange(len(rows));colors=['#8a8a8a','#6baed6','#2171b5','#d95f0e','#bdbdbd']
    fig,axes=plt.subplots(1,2,figsize=(12,5.2),sharey=True)
    for ax,key,title in zip(axes,('auprc','auroc'),('Positive H1→H2 gain detection: AUPRC','Ranking quality: AUROC')):
        point=np.asarray([100*x[key] for x in rows]);lo=np.asarray([100*x[key+'_ci_low'] for x in rows]);hi=np.asarray([100*x[key+'_ci_high'] for x in rows])
        for p,l,h,yy,color in zip(point,lo,hi,y,colors):
            ax.errorbar(p,yy,xerr=np.asarray([[p-l],[h-p]]),fmt='o',color=color,ecolor=color,
                        markersize=7,capsize=4,elinewidth=2,markeredgecolor='white',markeredgewidth=.8,zorder=3)
        baseline=100*result['random_baselines'][key];ax.axvline(baseline,color='#555',linestyle='--',linewidth=1,label=f'Random = {baseline:.1f}%')
        ax.set_title(title);ax.set_xlabel(f'{key.upper()} (%)');ax.grid(axis='x',alpha=.2);ax.legend(frameon=False,loc='lower right')
        for p,yy in zip(point,y):ax.text(p+.7,yy,f'{p:.1f}',va='center',fontsize=9)
    axes[0].set_yticks(y,[x['label'] for x in rows]);axes[0].invert_yaxis()
    fig.suptitle('E17 Stage A: benchmark-equal performance with 95% hierarchical cluster CI',fontsize=13)
    fig.tight_layout();
    for suffix in ('svg','png'):
        path=R/f'stage_a_performance_ci.{suffix}';fig.savefig(path,dpi=300,bbox_inches='tight',metadata={'Date':None})
        if suffix=='svg':path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


if __name__=='__main__':run()
