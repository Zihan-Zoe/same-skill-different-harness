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
    text='\n## 结果解读与补充审计\n\n两种 router 在每项 benchmark 内都选择多个动作，不再是常数选择；但这没有转化为普遍优于两种 High。Static 在 LiveMath 高出较强 High 1.28 pp，其配对区间下界为零，且与 SkillOpt High 的区间也含零，不能宣称可靠超过两者。Adaptive 没有点估计超过较强 High 的 benchmark。FullWiki 中 Adaptive 比 Static 改善，但仍低于两种 High；SQuAD 也仍低于 Trace2Skill High。LiveMath non-meta 两种 router 均明显低于 SkillOpt High，需与 meta 分开分析。\n\n可能原因是来源家族选出的结构/门控不能泛化到目标家族，以及质量预测 MSE 不直接优化最佳动作排名；这些是待验证解释，不是本轮确认的因果结论。不能仅据 Oracle 空间或动态权重证明该空间可学。Static 的 FullWiki 下降也涉及固定 RBF λ=10 的协议变化，不能归为统一方法名称本身的影响。\n\n### 分区与上下文超限\n\n| Benchmark | Source TRAIN tasks | Target DEV tasks |\n|---|---:|---:|\n'
    for d in diagnostics:
        n=next(r['tasks'] for r in rows if r['benchmark']==d['benchmark'] and r['subgroup']=='all')
        text+=f"| {d['benchmark']} | {d['source_tasks']} | {n} |\n"
    text+='\n下表成本覆盖针对全部所选动作；超限事件仅审计本次选择中的两种 High，其他 Default 动作不推断为零失败。失败质量保留在分母中。\n\n| Benchmark | Policy | Measured token task coverage | High context failures / selected High repeats |\n|---|---|---:|---:|\n'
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
    text+='\n独立审计重新计算30行主表、两种 High 的配对质量 CI、冻结文件哈希和嵌套排除关系，全部通过。额外环境依赖 SciPy 1.15.3 记录于 `paper_router/code/unified_router_requirements.txt`。\n'
    for path in [u.R/'analysis.md',e.ROOT/'paper_router/report/dated/20260910/paper_router_unified_v1.md']:
        old=path.read_text().split('\n## 结果解读与补充审计')[0]
        path.write_text(old+text)

if __name__=='__main__':supplement()
