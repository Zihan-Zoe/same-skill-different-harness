"""Independent recomputation of saved unified-router metrics and decisions."""
import numpy as np
from paper_router.code import e08 as e
from paper_router.code import e08_unified_router as u
from paper_router.code.e03_statistics import paired_difference


def run():
    rows=e.io.read(u.D/'performance.json');vectors=e.io.read(u.D/'private/vectors.json')
    contrasts=e.io.read(u.D/'contrasts.json');count=0
    for v in vectors:
        y=np.asarray(v['quality']);cost=np.asarray(v['tokens'],float);est=np.asarray(v['estimated_tokens'],float)
        b=v['benchmark'];n=len(y)
        for policy,choices in v['decisions'].items():
            choices=np.asarray(choices,int);r=next(r for r in rows if r['benchmark']==b and r['subgroup']=='all' and r['policy']==policy)
            q=y[np.arange(n),choices]
            assert np.isclose(r['performance'],100*q.mean())
            assert sum(r['actions'].values())==n
            for metric,array in [('mean_tokens',cost),('estimated_mean_tokens',est)]:
                c=array[np.arange(n),choices]
                if np.isfinite(c).all():assert np.isclose(r[metric],c.mean())
                else:assert r[metric] is None
            if policy=='Observed Oracle':assert np.allclose(q,y.max(axis=1))
            for h in u.POLICIES[2:4]:
                baseline=y[np.arange(n),np.asarray(v['decisions'][h],int)]
                ci=paired_difference(100*(q-baseline),v['groups'])
                saved=next(c for c in contrasts if c['benchmark']==b and c['subgroup']=='all' and c['policy']==policy and c['baseline']==h and c['metric']=='performance_pp')
                assert all(np.isclose(ci[k],saved[k]) for k in ci)
            count+=1
    frozen=e.io.read(u.D/'frozen_manifest.json')
    for path,sha in frozen['bindings'].items():assert e.io.sha((e.ROOT/path).read_bytes())==sha
    for row in e.io.read(u.D/'private/nested_audit.json'):
        assert row['held'] not in row['training']
        for subset in row.get('expert_oof_training_subsets',[]):assert row['held'] not in subset
    report=dict(recomputed_main_rows=count,paired_quality_CIs_verified=True,frozen_hashes_verified=True,nested_exclusions_verified=True)
    e.save(u.D/'independent_audit.json',report);print(report)

if __name__=='__main__':run()

# Reproducible report supplement from saved aggregates and High call records.
def supplement():
    rows=e.io.read(u.D/'performance.json');vectors=e.io.read(u.D/'private/vectors.json')
    high=e.io.read(u.inputs.D/'private/high.json');actions=e.io.read(u.D/'candidate_manifest.json')['actions']
    diagnostics=e.io.read(u.D/'diagnostics.json')
    text='\n## Interpretation and supplementary audit\n\nBoth routers choose multiple actions within every benchmark and are no longer constant choices, but this does not translate into general superiority over the two Highs. Static beats the stronger High on LiveMath by 1.28 pp, but its paired interval has a lower bound of zero and its interval against SkillOpt High also contains zero, so it cannot be claimed to reliably exceed both. Adaptive has no benchmark where its point estimate exceeds the stronger High. On FullWiki, Adaptive improves over Static but remains below both Highs; on SQuAD it also remains below Trace2Skill High. On LiveMath non-meta, both routers are clearly below SkillOpt High and must be analyzed separately from meta.\n\nPossible causes are that structures/gates selected on source families do not generalize to the target family, and that quality-prediction MSE does not directly optimize the ranking of the best action; these are hypotheses to be tested, not causal conclusions confirmed in this round. Oracle headroom or dynamic weights alone cannot prove that the space is learnable. The FullWiki drop of Static also involves the protocol change of fixing RBF λ=10 and cannot be attributed to the unified method itself.\n\n### Splits and context-limit overflows\n\n| Benchmark | Source TRAIN tasks | Target DEV tasks |\n|---|---:|---:|\n'
    for d in diagnostics:
        n=next(r['tasks'] for r in rows if r['benchmark']==d['benchmark'] and r['subgroup']=='all')
        text+=f"| {d['benchmark']} | {d['source_tasks']} | {n} |\n"
    text+='\nCost coverage below covers all selected actions; overflow events are audited only for the two Highs among the selections of this round, and other Default actions are not inferred to have zero failures. Failed quality stays in the denominator.\n\n| Benchmark | Policy | Measured token task coverage | High context failures / selected High repeats |\n|---|---|---:|---:|\n'
    for v in vectors:
        b=v['benchmark']
        for policy in u.POLICIES:
            r=next(r for r in rows if r['benchmark']==b and r['subgroup']=='all' and r['policy']==policy)
            rr=[]
            for task,j in zip(v['tasks'],v['decisions'][policy]):
                a=actions[j]
                if a in u.inputs.HIGHS:
                    raw=task.split('::',1)[1]
                    rr.extend(z for z in high[a]['validation'][b]['records'] if z['task_id']==raw)
            text+=f"| {b} | {policy} | {r['known_token_tasks']}/{r['tasks']} | {sum(z['context_limit_exceeded'] for z in rr)}/{len(rr)} |\n"
    text+='\nAn independent audit recomputed the 30-row main table, the paired quality CIs against both Highs, frozen-file hashes and nested exclusion relations; all passed. The extra environment dependency SciPy 1.15.3 is recorded in `paper_router/code/unified_router_requirements.txt`.\n'
    for path in [u.R/'analysis.md',e.ROOT/'paper_router/report/dated/20260910/paper_router_unified_v1.md']:
        old=path.read_text().split('\n## Interpretation and supplementary audit')[0]
        path.write_text(old+text)

if __name__=='__main__':supplement()
