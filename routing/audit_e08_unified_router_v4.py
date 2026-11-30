"""Audit the full quality-model main table and unchanged nested tuning."""
from pathlib import Path
import copy
import json
import numpy as np
from paper_router.code import e08 as e, e08_unified_router_v4 as u
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_learning import choose_predictions
from paper_router.code.e03_statistics import paired_difference

OLD_NAMES={'additive':'Old Additive','joint':'Old Joint','joint_df_matched':'Old Joint-Reg','router_k0':'Old RBF'}
NOTE=e.ROOT/'paper_router/report/dated/20260910/paper_router_unified_v4.md'


def isolation_check(actions,factors):
    """Excluded family's labels AND features cannot influence a fitted expert."""
    rng=np.random.default_rng(42);data={}
    for family in ('A','B','C'):
        data[family]=dict(texts=[f'{family} algebra {i}' for i in range(5)],tasks=[f'{family}:{i}' for i in range(5)],
            groups=[f'{family}:{i}' for i in range(5)],families=[family]*5,benchmarks=[family]*5,
            quality=rng.random((5,len(actions))),tokens=np.zeros((5,len(actions))))
    modified=copy.deepcopy(data);modified['C']['quality'][:]=1000;modified['C']['texts']=['modified held-out text']*5
    first=u.Trainer(data,actions,factors).experts(['A','B'])
    second=u.Trainer(modified,actions,factors).experts(['A','B'])
    assert first['rbf_lambda']==second['rbf_lambda']
    assert first['rbf_tuning']==second['rbf_tuning']
    x=vectorize(['a new algebra question'])
    assert np.array_equal(u.Trainer.predict(first,x),u.Trainer.predict(second,x))


def run():
    manifest=e.io.read(u.D/'candidate_manifest.json');actions=manifest['actions']
    isolation_check(actions,manifest['factors'])
    frozen=e.io.read(u.D/'frozen_manifest.json')
    for name,sha in frozen['bindings'].items():assert e.io.sha((e.ROOT/name).read_bytes())==sha
    audit=e.io.read(u.D/'private/nested_audit.json');selections=e.io.read(u.D/'private/expert_selection_audit.json')
    lookup={tuple(row['source_families']):row for row in selections}
    for row in audit:
        assert row['held'] not in row['training']
        key=tuple(sorted(row['training']))
        if row['kind']=='rbf_tuning':assert set(row['training'])==set(row['allowed'])-{row['held']}
        else:assert key in lookup
        for subset in row.get('expert_oof_training_subsets',[]):
            assert row['held'] not in subset and set(subset)<set(row['training'])
            assert tuple(sorted(subset)) in lookup
    for key,selection in lookup.items():
        folds=[r for r in audit if r['kind']=='rbf_tuning' and tuple(r['allowed'])==key]
        assert {r['held'] for r in folds}==set(key)
        assert selection['rbf_lambda']==max(selection['rbf_tuning'],key=lambda r:(r['quality'],float(r['lambda_'])))['lambda_']

    # Compare full source RBF and all three linear experts to the saved old fits.
    ps,bank,_,_=e.load_inputs();matched=[]
    for path in (u.D/'private').glob('*/fit.json'):
        fitted=e.io.read(path);old=e.io.read(u.inputs.D/'private'/path.parent.name/'fit.json');expert=fitted['experts']
        assert fitted['source_families']==old['source_families']
        assert fitted['source_tasks']==old['source_tasks'] and fitted['source_groups']==old['source_groups']
        assert expert['rbf_lambda']==old['models']['router_k0']['lambda_']
        for a,b in zip(expert['rbf_tuning'],old['tuning']):
            assert a['lambda_']==b['lambda_'] and np.isclose(a['quality'],b['quality'],atol=1e-14)
        for p in ps:
            bench=p['manifest']['benchmark']
            if p['scope']!='qwen_main' or e.family(bench) in fitted['source_families']:continue
            if bench not in e.io.read(u.D/'summary.json')['benchmarks']:continue
            target=e.partition(p,bank,'validation');x=vectorize(target['texts'])
            pp=u.Trainer.predict(expert,x)
            for k,name in enumerate(OLD_NAMES):
                model=old['models'][name]
                pred=u.learn.predict_grid(old['kernel'],x)[model['lambda_']] if k==3 else x@np.asarray(model['coefficient'])@np.asarray(model['basis']).T
                assert np.allclose(pp[:,k],pred,rtol=1e-12,atol=1e-12)
                assert np.array_equal(choose_predictions(pp[:,k],expert['preference']),choose_predictions(pred,old['preference']))
            matched.append(dict(benchmark=bench,rbf_lambda=expert['rbf_lambda'],four_expert_predictions_match_old=True))

    rows=e.io.read(u.D/'performance.json');vectors=e.io.read(u.D/'private/vectors.json')
    oldvectors={r['benchmark']:r for r in e.io.read(u.inputs.D/'private/vectors.json')}
    v1vectors={r['benchmark']:r for r in e.io.read(e.DEST/'unified_router_v1/private/vectors.json')}
    v2vectors={r['benchmark']:r for r in e.io.read(e.DEST/'unified_router_v2/private/vectors.json')}
    v3vectors={r['benchmark']:r for r in e.io.read(e.DEST/'unified_router_v3/private/vectors.json')}
    cc=e.io.read(u.D/'contrasts.json');comp=[];table=[];count=0
    for v in vectors:
        b=v['benchmark'];y=np.asarray(v['quality']);n=len(y);groups=v['groups']
        old=oldvectors[b];v1=v1vectors[b];v2=v2vectors[b];v3=v3vectors[b]
        assert v['tasks']==old['tasks']==v1['tasks']==v2['tasks']==v3['tasks'] and groups==old['groups']==v1['groups']==v2['groups']==v3['groups']
        assert np.array_equal(y,np.asarray(old['candidate_quality'])) and np.array_equal(y,np.asarray(v1['quality'])) and np.array_equal(y,np.asarray(v2['quality'])) and np.array_equal(y,np.asarray(v3['quality']))
        for policy in u.ROUTERS+['RBF k=0']:
            assert np.array_equal(v['decisions'][policy],v3['decisions'][policy])
        qualities={name:y[np.arange(n),np.asarray(choices,int)] for name,choices in v['decisions'].items()}
        qualities.update({label:np.asarray(old['quality'][key]) for key,label in OLD_NAMES.items()})
        qualities.update({'v1 '+name:y[np.arange(n),np.asarray(v1['decisions'][name],int)] for name in u.POLICIES[:2]})
        for current,historical in [('RBF k=0','Old RBF'),('Additive','Old Additive'),
                ('Joint','Old Joint'),('Joint Capacity-Matched','Old Joint-Reg')]:
            assert np.array_equal(qualities[current],qualities[historical])
        for policy,q in qualities.items():table.append(dict(benchmark=b,policy=policy,performance=100*q.mean()))
        for policy in u.POLICIES:
            row=next(r for r in rows if r['benchmark']==b and r['subgroup']=='all' and r['policy']==policy)
            q=qualities[policy];assert np.isclose(row['performance'],100*q.mean());assert sum(row['actions'].values())==n
            for field,matrix in [('mean_tokens','tokens'),('estimated_mean_tokens','estimated_tokens')]:
                tokens=np.asarray(v[matrix],float)[np.arange(n),np.asarray(v['decisions'][policy],int)]
                assert (np.isfinite(tokens).all() and np.isclose(row[field],tokens.mean())) or (not np.isfinite(tokens).all() and row[field] is None)
            if policy=='Observed Oracle':assert np.array_equal(q,y.max(axis=1))
            for baseline in u.HIGHS:
                ci=paired_difference(100*(q-qualities[baseline]),groups)
                saved=next(r for r in cc if r['benchmark']==b and r['subgroup']=='all' and r['policy']==policy and r['baseline']==baseline and r['metric']=='performance_pp')
                assert all(np.isclose(ci[k],saved[k]) for k in ci)
            count+=1
        for policy in u.POLICIES[:2]:
            for baseline in list(OLD_NAMES.values())+['v1 Static','v1 Adaptive']:
                comp.append(dict(benchmark=b,policy=policy,baseline=baseline,**paired_difference(100*(qualities[policy]-qualities[baseline]),groups)))
    report=dict(main_rows_recomputed=count,frozen_hashes_verified=True,nested_RBF_folds_checked=sum(r['kind']=='rbf_tuning' for r in audit),
        tuned_expert_subsets=len(lookup),excluded_source_perturbation_invariant=True,old_expert_equivalence=matched,
        v3_existing_decisions_identical=True,main_quality_model_equivalence=True,
        final_TEST_evaluated=False,paired_quality_CIs_verified=True)
    report['code_sha256']={str(p.relative_to(e.ROOT)):e.io.sha(p.read_bytes()) for p in [Path(__file__),Path(u.__file__),e.CODE/'e08_learning.py',e.CODE/'e03_learning.py',e.CODE/'e03_features.py',e.CODE/'e05_learning.py']}
    e.save(u.D/'independent_audit.json',report);e.save(u.D/'historical_comparison.json',table);e.save(u.D/'historical_contrasts.json',comp)
    write_report(rows,vectors,table,comp,matched)
    print(json.dumps(report),flush=True)


def write_report(rows,vectors,table,comp,matched):
    bs=e.io.read(u.D/'summary.json')['benchmarks']
    def quality(b,p):return next(r['performance'] for r in table if r['benchmark']==b and r['policy']==p)
    names=list(OLD_NAMES.values())+['v1 Static','v1 Adaptive','Static','Adaptive']
    text='\n## Full predictor comparison and method decision\n\nSame six benchmarks and nine candidates, same raw tasks and quality/tokens. The four single quality models are now in the main table above; this section keeps the old labels to check against the historical implementation. The full-source fit predictions of the four internal experts match the old version within numerical precision, and the actions match.\n\n| Benchmark | '+' | '.join(names)+' |\n|---|'+'---:|'*len(names)+'\n'
    for b in bs:text+=f'| {b} | '+' | '.join(f'{quality(b,p):.2f}' for p in names)+' |\n'
    text+='| Benchmark equal-weight mean | '+' | '.join(f'{np.mean([quality(b,p) for b in bs]):.2f}' for p in names)+' |\n'
    macro={p:float(np.mean([quality(b,p) for b in bs])) for p in
        ['Old Additive','Old Joint','Old Joint-Reg','Old RBF','Static','Adaptive']}
    decision=dict(
        macro_performance=macro,
        selected_quality_model_for_next_protocol='RBF k=0',
        evidence='RBF has the highest six-benchmark macro point estimate; Static and Adaptive do not improve on it overall.',
        main_method_focus=['configuration routing','cost-performance Pareto control','transfer'],
        status='development decision; requires a frozen independent evaluation',
        static_adaptive_role='ablation/sensitivity rather than central method')
    e.save(u.D/'method_decision.json',decision)
    text+=f"\n**Method decision: RBF k=0 can be fixed as the quality model for the next version, with Static/Adaptive demoted to ablations.** Equal-weight means over the six benchmarks are RBF {macro['Old RBF']:.2f}%, Adaptive {macro['Adaptive']:.2f}%, Static {macro['Static']:.2f}%, Joint {macro['Old Joint']:.2f}%, Joint Capacity-Matched {macro['Old Joint-Reg']:.2f}%, Additive {macro['Old Additive']:.2f}%. Static/Adaptive do not beat RBF overall, and no per-benchmark interval against RBF has a strictly positive lower bound. There is therefore currently no evidence supporting a main method built on 'static/dynamic selection of predictor structure'.\n\nThe method contribution of the paper can shift to **configuration routing, cost-performance Pareto control and transfer**, with RBF as the quality estimator within them. This is a methodological choice, not a final effect claim: the current DEV has been used repeatedly for development and the final TEST remains locked; Pareto and transfer gains also need later independent experiments and cannot be claimed in advance from this table. The current router also does not yet stably reach the quality goal against the stronger of the two Highs.\n"
    text+='\nThe wins/ties/losses and macro averages below are point estimates and do not indicate significance. Picking the best old expert per benchmark on DEV cannot be treated as a deployable policy.\n\n'
    summary=[]
    for p in ['Static','Adaptive']:
        for reference in ['Old RBF','v1 '+p,'best old expert per benchmark']:
            ds=[quality(b,p)-(max(quality(b,x) for x in OLD_NAMES.values()) if reference.startswith('best') else quality(b,reference)) for b in bs]
            summary.append(dict(policy=p,reference=reference,macro_delta_pp=float(np.mean(ds)),wins=sum(d>1e-9 for d in ds),ties=sum(abs(d)<=1e-9 for d in ds),losses=sum(d<-1e-9 for d in ds)))
            text+=f"- {p} vs {reference}: {sum(d>1e-9 for d in ds)} wins / {sum(abs(d)<=1e-9 for d in ds)} ties / {sum(d<-1e-9 for d in ds)} losses; benchmark equal-weight mean difference {np.mean(ds):+.2f} pp.\n"
    e.save(u.D/'comparison_summary.json',summary)
    text+='\n**Verdict: restoring tuning improves on the v1 macro average, but Static/Adaptive still do not beat the old RBF overall, and no per-benchmark paired quality interval against the old RBF has a strictly positive lower bound.** The LiveMath point estimates of both routers exceed the old RBF by 1.28 pp, but the intervals still touch zero. Static recovers +9.09 pp on FullWiki relative to v1 but remains below the old RBF; Adaptive ties the old RBF on FullWiki and loses on SQuAD and SimpleQA. There is no evidence yet of a stable gain from dynamic mixing. The quality goal against the stronger High is also not yet reliably met. A possible next step is to check whether within-source action rankings generalize and why the gate down-weights RBF on SQuAD/SimpleQA; this is only a direction for later diagnosis, and parameters will not be tuned further on the DEV of this round.\n'
    text+='\n| Benchmark | Router | Δ vs old RBF [95% CI], pp | Δ vs own v1 [95% CI], pp |\n|---|---|---|---|\n'
    for b in bs:
        for p in ['Static','Adaptive']:
            vals=[]
            for ref in ['Old RBF','v1 '+p]:
                z=next(z for z in comp if z['benchmark']==b and z['policy']==p and z['baseline']==ref)
                vals.append(f"{z['mean']:+.2f} [{z['ci_low']:+.2f}, {z['ci_high']:+.2f}]")
            text+=f'| {b} | {p} | '+' | '.join(vals)+' |\n'
    text+='\nThese intervals are paired canonical-group bootstrap intervals, without retraining/method-selection uncertainty or multiple-comparison correction; macro averages are descriptive only, and no spurious independent benchmark interval is built for them. Full paired results against the four old methods are saved in historical_contrasts.json.\n\n## Nested protocol and checks\n\nThe outer level excludes the target family; one level of within-source validation selects the Static structure or the Adaptive gate regularization; gate training features come from expert out-of-fold predictions one level further in; the RBF of each expert also runs λ CV within the source subset it is actually allowed. The deepest experts have two usable source families, so RBF tuning trains on one family and validates on the other, never borrowing an upper-level validation family. The two Hotpot views belong to the same family. All preprocessing and action tie preferences use only the current fitting sources.\n\n| Target benchmark | Full-source RBF λ | Matches old four-expert predictions/actions |\n|---|---:|---|\n'
    for r in matched:text+=f"| {r['benchmark']} | {r['rbf_lambda']} | yes |\n"
    text+='\nλ scores for each source subset and the training/validation families at every level are saved. Checks cover: nested subset exclusion, that excluded-family scores and text perturbations do not affect fits, agreement with the predictions/actions of the old four experts, raw array consistency, frozen-file hashes, main-table tokens/quality and paired quality CIs. TEST stays locked throughout. New software dependencies are the same as v1: SciPy 1.15.3.\n\n## Splits, cost coverage and High overflows\n\nCost rules are identical to v1; context events below are audited only for selected High actions, and unaudited Default events are not treated as zero. Oracle cost is the counterfactual execution tokens of the selected action, excluding the cost of learning all answers.\n\n| Benchmark | Policy | Measured token task coverage | High context errors / selected High repeats |\n|---|---|---:|---:|\n'
    high=e.io.read(u.inputs.D/'private/high.json');actions=e.io.read(u.D/'candidate_manifest.json')['actions']
    for v in vectors:
        for p in u.POLICIES:
            b=v['benchmark'];r=next(r for r in rows if r['benchmark']==b and r['subgroup']=='all' and r['policy']==p);records=[]
            for task,j in zip(v['tasks'],v['decisions'][p]):
                action=actions[j]
                if action in u.inputs.HIGHS:records.extend(z for z in high[action]['validation'][b]['records'] if z['task_id']==task.split('::',1)[1])
            text+=f"| {b} | {p} | {r['known_token_tasks']}/{r['tasks']} | {sum(z['context_limit_exceeded'] for z in records)}/{len(records)} |\n"
    text+='\n| Benchmark | Source TRAIN tasks | Target DEV tasks |\n|---|---:|---:|\n'
    for d in e.io.read(u.D/'diagnostics.json'):
        n=next(r['tasks'] for r in rows if r['benchmark']==d['benchmark'] and r['subgroup']=='all')
        text+=f"| {d['benchmark']} | {d['source_tasks']} | {n} |\n"
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,5))
    for k,p in enumerate(['Old RBF','v1 Static','v1 Adaptive','Static','Adaptive']):
        ax.plot(np.arange(len(bs))+(k-2)*.10,[quality(b,p) for b in bs],linestyle='none',marker=['s','v','^','o','D'][k],markerfacecolor='none' if k<3 else None,label=p)
    ax.set_xticks(range(len(bs)),bs,rotation=15);ax.set_ylabel('Performance (%)');ax.grid(alpha=.2);ax.legend(ncol=3);fig.tight_layout()
    fig.savefig(u.R/'historical_comparison.svg');fig.savefig(u.R/'historical_comparison.png');plt.close(fig)
    svg=u.R/'historical_comparison.svg';svg.write_text('\n'.join(s.rstrip() for s in svg.read_text().splitlines())+'\n')
    text+='\n![Historical comparison](historical_comparison.svg)\n'
    for path in [u.R/'analysis.md',NOTE]:
        base=path.read_text().split('\n## Full predictor comparison and method decision')[0]
        content=text if path!=NOTE else text.replace('(historical_comparison.svg)','(paper_router_unified_v4_historical.svg)')
        path.write_text(base+content)
    (NOTE.parent/'paper_router_unified_v4_historical.svg').write_bytes(svg.read_bytes())

if __name__=='__main__':run()
