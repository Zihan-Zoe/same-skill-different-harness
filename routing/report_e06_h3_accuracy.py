"""Accuracy-first tables and points for both frozen H3 candidate conditions."""
import csv
import json
from pathlib import Path
from paper_router.code.paths import ROOT, RESULTS_DIR, REPORT_DIR
from paper_router.code.pipeline import read,write,sha
from paper_router.code.report_e03 import table,fmt
from paper_router.code.report_e06 import E06Canvas

SOURCE=RESULTS_DIR/'E06/h3_accuracy_v1';REPORT=REPORT_DIR/'E06/h3_accuracy_v1'

def rows(name):
    with (SOURCE/name).open() as f:return list(csv.DictReader(f))

def run():
    REPORT.mkdir(parents=True,exist_ok=True)
    accuracy=rows('accuracy.csv');contrasts=rows('contrasts.csv');counts=rows('decision_counts.csv')
    lookup={(r['condition'],r['portfolio'],r['subgroup'],r['policy'],r['model'],r['k']):r for r in accuracy}
    delta={(r['condition'],r['portfolio'],r['subgroup'],r['policy'],r['model'],r['k'],r['baseline']):r for r in contrasts}
    cases=sorted({(r['condition'],r['scope'],r['portfolio'],r['benchmark']) for r in accuracy})
    main=[]
    for condition,scope,p,b in cases:
        for subgroup in (('all','meta','non_meta') if b=='LiveMath' else ('all',)):
            def get(policy,k=''):return lookup[condition,p,subgroup,policy,'',str(k)]
            d=delta[condition,p,subgroup,'evidence_shared','','1','uniform_random']
            fixed=delta[condition,p,subgroup,'evidence_shared','','1','best_fixed']
            main.append(dict(condition=condition,scope=scope,portfolio=p,benchmark=b,subgroup=subgroup,
                random_accuracy=float(get('uniform_random')['quality']),fixed_accuracy=float(get('best_fixed')['quality']),
                **{'router_k'+str(k):float(get('evidence_shared',k)['quality']) for k in range(4)},
                delta_random_pp=float(d['delta_pp']),ci_random_low_pp=float(d['ci_low_pp']),ci_random_high_pp=float(d['ci_high_pp']),
                delta_fixed_pp=float(fixed['delta_pp']),ci_fixed_low_pp=float(fixed['ci_low_pp']),ci_fixed_high_pp=float(fixed['ci_high_pp']),
                above_random=float(d['delta_pp'])>1e-10,random_evidence=d['evidence'],
                validation_tasks=int(d['validation_tasks']),validation_groups=int(d['validation_groups']),
                actions=int(get('evidence_shared',1)['actions'])))
    from paper_router.code.e04 import csv_save
    csv_save(REPORT/'primary_accuracy.csv',main)
    figures=[]
    colors={'random_accuracy':'#999999','fixed_accuracy':'#2171B5','router_k1':'#D73027'}
    for condition in ('without_h3','with_h3','budget_h1_h2'):
        for scope in ('qwen_main','cross_model_shared_skills','qwen_budget'):
            selected=[r for r in main if r['condition']==condition and r['scope']==scope and r['subgroup']=='all']
            if not selected:continue
            c=E06Canvas(1450,580);left,right,top,bottom=85,1405,100,420
            c.text(35,35,'Router vs uniform random and TRAIN-best fixed',size=23,bold=True)
            c.text(35,65,condition+' / '+scope+'; shared router k=1; native accuracy/performance',size=14)
            for tick in range(5):
                y=bottom-tick/4*(bottom-top);c.line(left,y,right,y);c.text(left-15,y+4,str(tick*25),anchor='end',size=12)
            for i,r in enumerate(selected):
                x=left+(i+.5)*(right-left)/len(selected)
                c.text(x,bottom+28,r['benchmark'],anchor='middle',size=11)
                for j,field in enumerate(colors):
                    y=bottom-r[field]*(bottom-top)
                    c.marker(x+(j-1)*12,y,field,color=colors[field],solid=field=='router_k1',radius=5)
            for j,(field,label) in enumerate([('random_accuracy','Uniform random'),('fixed_accuracy','TRAIN-best fixed'),('router_k1','Shared router k=1')]):
                x=110+j*440;c.marker(x,495,field,color=colors[field],solid=field=='router_k1');c.text(x+15,500,label,size=14)
            c.text(35,550,'All k and per-k refits are reported separately. No validation-best router/k is selected. H3 budget cells are unavailable.',size=12)
            stem=condition+'_'+scope;c.save(REPORT/stem);figures.append(stem)
    lines=['# E06：Accuracy 主比较，包含与不包含 H3','',
        '**主问题改为 router 是否超过同候选集合的均匀随机，而不是要求 k 增加时质量必须提高。允许 router 低于 TRAIN 强固定；两项差距都报告。** 超过随机说明优于不加区分地选配置，不足以证明超过强固定、逐题适配有效或同成本有效。','',
        '本次显示 shared router k=1 作为单次诊断条件，另完整展示 k=0/1/2/3、Generic、Additive、Joint、容量匹配与全部14策略。k=1是展示约定，不是用户指定的最优k，也没有按本次validation挑选k；无H3的优先级调整仍是开发阶段选择，最终test保持锁定。','',
        '## 判定标准','',
        '- router accuracy > random：满足用户要求的开发点估计门槛；低于强固定仍允许继续。\n- 配对95% CI下界>0：额外标记为更明确的正向证据；跨零时不能把点估计领先写成已证实。\n- 不含H3：重新拟合全部学习器、重新选择强固定并重算均匀随机。\n- 包含H3：保留原结果作为对照；若未超过随机，可以暂不把该动作空间作为主方向。\n- 原生指标有分数型任务，表中accuracy/performance不擅自二值化，也不改变grader。','',
        '## Shared k=1 汇总','',table(['候选条件','比较集合','超过random / 持平 / 低于','对random CI全正','超过强固定 / 持平 / 低于'],[
            [condition,rand['n'],f"{rand['above']} / {rand['equal']} / {rand['below']}",rand['positive_ci'],f"{fixed['above']} / {fixed['equal']} / {fixed['below']}"]
            for condition in ('without_h3','with_h3','budget_h1_h2')
            for rand in [next(r for r in counts if r['condition']==condition and r['k']=='1' and r['baseline']=='uniform_random')]
            for fixed in [next(r for r in counts if r['condition']==condition and r['k']=='1' and r['baseline']=='best_fixed')]]),'',
        '主实验与跨模型集合有任务重叠，这些计数不是独立试验成功次数。Budget三集合只有H1/H2，不能比较H3。','',
        '本次无H3、k=1达到点估计门槛的为13/14集合；Qwen SimpleQA是唯一低于random的集合。含H3仍有12/14集合超过random，因此不能说H3让router普遍无效。可优先以无H3作为较简单的开发主范围，同时保留含H3对照。两组对强固定都没有95%区间全正的优势；这不违反本次超过random的开发门槛。','']
    macro=[]
    for condition in ('without_h3','with_h3','budget_h1_h2'):
        for scope in ('qwen_main','cross_model_shared_skills','qwen_budget'):
            selected=[r for r in main if r['condition']==condition and r['scope']==scope and r['subgroup']=='all']
            if selected:
                macro.append(dict(condition=condition,scope=scope,benchmarks=len(selected),
                    **{field:sum(r[field] for r in selected)/len(selected) for field in ('router_k1','random_accuracy','fixed_accuracy')}))
    csv_save(REPORT/'macro_accuracy.csv',macro)
    lines += ['## Benchmark等权宏平均','',table(['条件','范围','Router k1 %','Random %','强固定 %'],[
        [r['condition'],r['scope'],fmt(r['router_k1'],percent=True),fmt(r['random_accuracy'],percent=True),fmt(r['fixed_accuracy'],percent=True)] for r in macro]),'',
        '各benchmark等权平均，不是混合任务的统一accuracy，也不跨范围合并；Qwen九项中两个Hotpot视图各占一项。宏平均不替代逐benchmark配对CI。','']
    for condition in ('without_h3','with_h3','budget_h1_h2'):
        lines += ['## '+condition,'',table(['范围 / Benchmark','动作','任务 / 组','Random %','强固定 %','Router k0 / k1 / k2 / k3 %','k1−Random pp [95% CI]','k1−强固定 pp [95% CI]'],[
            [r['scope']+' / '+r['benchmark']+(' / '+r['subgroup'] if r['subgroup']!='all' else ''),r['actions'],str(r['validation_tasks'])+' / '+str(r['validation_groups']),
             fmt(r['random_accuracy'],percent=True),fmt(r['fixed_accuracy'],percent=True),
             ' / '.join(fmt(r['router_k'+str(k)],percent=True) for k in range(4)),
             f"{r['delta_random_pp']:+.2f} [{r['ci_random_low_pp']:.2f}, {r['ci_random_high_pp']:.2f}]",
             f"{r['delta_fixed_pp']:+.2f} [{r['ci_fixed_low_pp']:.2f}, {r['ci_fixed_high_pp']:.2f}]"] for r in main if r['condition']==condition]),'']
        for stem in figures:
            if stem.startswith(condition+'_'):lines += ['!['+stem+']('+stem+'.png)', '']
    lines += ['## 各 k 的完整计数','',table(['候选条件','k','Baseline','超过 / 持平 / 低于','CI全正'],[
        [r['condition'],r['k'],r['baseline'],f"{r['above']} / {r['equal']} / {r['below']}",r['positive_ci']] for r in counts]),'',
        '## 配置与复现','',
        '复用E06冻结数据与E01 canonical TRAIN/validation：TRAIN内5折CV、seed42、RBF λ={0.1,1,10,100}；文本69维，证据135维。shared每task总权重1、每k权重1/4。六嵌套排列先在任务内平均，2000次分组配对bootstrap；未校正多重比较。所有模型和选择在计算validation成绩前冻结。','',
        'H3主实验动作9→7、跨模型39→31；预算保持24。两组均沿用E06排除精确Qwen NoSkill H1 Default probe动作的约定，不恢复成8/32或把Default当Medium。每个候选集合内random等权1/A；强固定只由TRAIN平均质量选取。H3移除造成的候选集合变化也会改变random难度，因此“超过random”不能直接比较成两个动作空间的绝对优劣。','',
        '14个无H3集合重新训练；原14个含H3集合与3个预算集合复用已校验E06模型。当前只比较accuracy，未重跑目标模型、未使用GPU。历史模型ID、backend、温度、thinking、budget与skill来源沿用[E06配置](../resolved_analysis_config.json)及[Qwen runtime记录](../qwen_runtime_config.json)，未知项不套当前默认。新分析配置见[resolved_config.json](resolved_config.json)。','',
        '## 如何使用结论','',
        '先按无H3表识别超过random的benchmark与router条件；点估计领先但CI跨零的保留为待验证。低于强固定不再自动判为失败，但它限制了方法优于强基线的论文主张。还应核对动作分布，避免把始终选择一个较好动作解释为逐题路由能力。','',
        'H3完整结果保留；是否暂时从主研究范围移除属于下一阶段开发协议，不能删除不利结果或把范围选择后的同一validation重称独立test。E06原来的“更多probe没有稳定增益”只回答证据增量问题，与本次“router超过random”可以同时成立。','',
        '全部策略与LiveMath分层见[accuracy.csv](accuracy.csv)，逐router/k对random和强固定的配对差见[contrasts.csv](contrasts.csv)，14策略可用性见[availability.csv](availability.csv)。模型和逐题数据仅保留本地。','',
        '运行：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e06_h3_accuracy`；校验：`python -m paper_router.code.validate_e06_h3_accuracy`（通过uv运行）；报告：`uv run --no-sync python -m paper_router.code.report_e06_h3_accuracy`。','']
    for name in ('accuracy.csv','contrasts.csv','availability.csv','decision_counts.csv','resolved_config.json','summary.json','validation.json'):
        (REPORT/name).write_bytes((SOURCE/name).read_bytes())
    (REPORT/'analysis.md').write_text('\n'.join(lines).rstrip()+'\n')
    write(REPORT/'report_summary.json',dict(figures=figures,primary_rows=len(main),primary_k=1,all_k_reported=True))
    note=ROOT/'paper_router/report/dated/20260909/paper_router_e06_h3_accuracy.md'
    note.write_text('# E06 accuracy主比较\n\n[报告、全部配置与图](../../../report/E06/h3_accuracy_v1/analysis.md)。\n\n分别比较包含/不包含H3的router、均匀随机与TRAIN强固定；无H3重新训练，允许低于强固定但必须明确与random的差异。没有新增GPU/API调用。\n\n![无H3 Qwen](../../../report/E06/h3_accuracy_v1/without_h3_qwen_main.png)\n')
    print(json.dumps(read(REPORT/'report_summary.json')))

if __name__=='__main__':run()
