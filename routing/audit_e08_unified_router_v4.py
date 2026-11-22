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
    text='\n## 完整预测器比较与方法决定\n\n同六项九候选、相同原始任务和质量/token。四个单一 quality model 已进入上方主表；本节保留旧标签用于核对历史实现。四个内部专家的完整来源拟合预测与旧版在数值精度内一致，动作一致。\n\n| Benchmark | '+' | '.join(names)+' |\n|---|'+'---:|'*len(names)+'\n'
    for b in bs:text+=f'| {b} | '+' | '.join(f'{quality(b,p):.2f}' for p in names)+' |\n'
    text+='| benchmark 等权平均 | '+' | '.join(f'{np.mean([quality(b,p) for b in bs]):.2f}' for p in names)+' |\n'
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
    text+=f"\n**方法决定：可以把 RBF k=0 固定为下一版 quality model，并把 Static/Adaptive 降为消融。** 六项 benchmark 等权平均为 RBF {macro['Old RBF']:.2f}%、Adaptive {macro['Adaptive']:.2f}%、Static {macro['Static']:.2f}%、Joint {macro['Old Joint']:.2f}%、Joint Capacity-Matched {macro['Old Joint-Reg']:.2f}%、Additive {macro['Old Additive']:.2f}%。Static/Adaptive 没有整体超过 RBF，也没有相对 RBF 下界严格为正的逐 benchmark 区间。因此目前没有证据支持把主方法建立在‘静态/动态选择预测器结构’上。\n\n论文的方法贡献可以转向 **configuration routing、cost-performance Pareto 控制和 transfer**，RBF 作为其中的质量估计器。这个结论是方法取舍，不是最终效果结论：当前 DEV 已反复用于开发，最终 TEST 仍锁定；Pareto 与 transfer 的增益也需要后续独立实验，不能由本表提前宣称。当前 router 相对两种 High 的较强者也尚未稳定达到质量目标。\n"
    text+='\n以下胜/平/负和宏平均为点估计，不代表显著性。不能按 DEV 选每个 benchmark 上最好的旧专家再当作可部署策略。\n\n'
    summary=[]
    for p in ['Static','Adaptive']:
        for reference in ['Old RBF','v1 '+p,'best old expert per benchmark']:
            ds=[quality(b,p)-(max(quality(b,x) for x in OLD_NAMES.values()) if reference.startswith('best') else quality(b,reference)) for b in bs]
            summary.append(dict(policy=p,reference=reference,macro_delta_pp=float(np.mean(ds)),wins=sum(d>1e-9 for d in ds),ties=sum(abs(d)<=1e-9 for d in ds),losses=sum(d<-1e-9 for d in ds)))
            text+=f"- {p} vs {reference}：{sum(d>1e-9 for d in ds)} 胜 / {sum(abs(d)<=1e-9 for d in ds)} 平 / {sum(d<-1e-9 for d in ds)} 负，benchmark 等权平均差 {np.mean(ds):+.2f} pp。\n"
    e.save(u.D/'comparison_summary.json',summary)
    text+='\n**判定：恢复调参改善了 v1 的宏平均结果，但当前 Static/Adaptive 仍未整体超过旧 RBF，也没有相对旧 RBF 下界严格为正的逐 benchmark 配对质量区间。** 两种 router 的 LiveMath 点估计高出旧 RBF 1.28 pp，区间仍触及零。Static 在 FullWiki 相对 v1 恢复 +9.09 pp，但仍低于旧 RBF；Adaptive 在 FullWiki 持平旧 RBF，在 SQuAD 和 SimpleQA 出现损失。动态混合尚无稳定增益证据。与较强 High 的质量目标也尚未可靠达成。可能的下一步是检查来源内动作排名能否泛化，以及门控为何在 SQuAD/SimpleQA 降权 RBF；这只是后续诊断方向，不据本轮 DEV 继续挑参数。\n'
    text+='\n| Benchmark | Router | Δ vs old RBF [95% CI], pp | Δ vs own v1 [95% CI], pp |\n|---|---|---|---|\n'
    for b in bs:
        for p in ['Static','Adaptive']:
            vals=[]
            for ref in ['Old RBF','v1 '+p]:
                z=next(z for z in comp if z['benchmark']==b and z['policy']==p and z['baseline']==ref)
                vals.append(f"{z['mean']:+.2f} [{z['ci_low']:+.2f}, {z['ci_high']:+.2f}]")
            text+=f'| {b} | {p} | '+' | '.join(vals)+' |\n'
    text+='\n这些区间为 canonical-group 配对 bootstrap，未包含重训/方法选择不确定性，未多重比较校正；宏平均只作描述，不为它构造虚假的独立 benchmark 区间。完整对旧四种方法的配对结果保存在 historical_contrasts.json。\n\n## 嵌套协议与核对\n\n外层排除目标家族；来源内一层验证选择 Static 结构或 Adaptive 门控正则；门控训练特征来自再内一层的专家折外预测；每个专家的 RBF 还在它实际允许的来源子集内做 λ CV。最深处专家有两个可用来源家族，RBF 调参用一个家族训练、另一个验证，始终不借用上层验证家族。Hotpot 两视图属于同一家族。所有预处理、动作并列偏好都只用当前拟合来源。\n\n| Target benchmark | 完整来源 RBF λ | 与旧四专家预测/动作一致 |\n|---|---:|---|\n'
    for r in matched:text+=f"| {r['benchmark']} | {r['rbf_lambda']} | 是 |\n"
    text+='\n保存每个来源子集的 λ 分数和每层训练/验证家族。核对覆盖：嵌套子集排除、排除家族分数及文本扰动不影响拟合、旧四专家预测/动作一致、原始数组一致、冻结文件哈希、主表 token/quality 和配对质量 CI。TEST 始终锁定。软件新增依赖与 v1 相同：SciPy 1.15.3。\n\n## 分区、成本覆盖和 High 超限\n\n成本规则与 v1 完全相同；下面只对选中的 High 审计上下文事件，未把 Default 未审计事件当作零。Oracle 的成本是被选动作的反事实执行 token，不含获知全部答案的开销。\n\n| Benchmark | Policy | Measured token task coverage | High context errors / selected High repeats |\n|---|---|---:|---:|\n'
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
        base=path.read_text().split('\n## 完整预测器比较与方法决定')[0]
        content=text if path!=NOTE else text.replace('(historical_comparison.svg)','(paper_router_unified_v4_historical.svg)')
        path.write_text(base+content)
    (NOTE.parent/'paper_router_unified_v4_historical.svg').write_bytes(svg.read_bytes())

if __name__=='__main__':run()
