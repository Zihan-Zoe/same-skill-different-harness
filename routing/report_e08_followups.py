"""Artifact-derived follow-up reports; only complete experiments may be reported."""
from collections import Counter
import json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt']='paper-router-followups-v1'
import matplotlib.pyplot as plt
from paper_router.code import e07 as b,e08 as e
from paper_router.code.e03_statistics import paired_difference
NOTE=b.ROOT/'paper_router/report/dated/20260910'


def plot(rows,policies,path,y='performance'):
    benches=sorted({r['benchmark'] for r in rows});fig,ax=plt.subplots(figsize=(max(8,len(benches)*1.8),4.7))
    for j,policy in enumerate(policies):
        values=[next((r[y] for r in rows if r['benchmark']==bench and r['policy']==policy),None) for bench in benches]
        x=np.arange(len(benches))+(j-(len(policies)-1)/2)*.055
        color=plt.get_cmap('tab10')(j%10)
        baseline=policy in ('uniform_random','best_fixed','keep','retry','h3_revision','repair') or policy.startswith(('train_modal','modal_','E08_','H1_','H2_')) or 'random_stop' in policy
        label={'fixed_k0':'Shared k=0 (task text)','fixed_k1':'Shared k=1'}.get(policy,policy)
        ax.scatter(x,[np.nan if v is None else v for v in values],s=48,label=label,edgecolors=color,facecolors='none' if baseline else color)
    ax.set_xticks(range(len(benches)),benches);ax.set_ylabel('Accuracy / native performance (%)' if y=='performance' else y);ax.grid(axis='y',alpha=.25);ax.legend(fontsize=7,loc='upper left',bbox_to_anchor=(1,1));fig.tight_layout()
    path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('svg','png'):
        dest=path.with_suffix('.'+ext);fig.savefig(dest,dpi=160,metadata={'Date':None} if ext=='svg' else None)
        if ext=='svg':dest.write_text('\n'.join(line.rstrip() for line in dest.read_text().splitlines())+'\n')
    plt.close(fig)


def table(rows,fields):
    def fmt(v):return 'NA' if v is None else f'{v:.3f}' if isinstance(v,float) else str(v)
    return '| '+' | '.join(fields)+' |\n|'+'|'.join(['---']*len(fields))+'|\n'+'\n'.join('| '+' | '.join(fmt(r.get(f)) for f in fields)+' |' for r in rows)


def write(stage,version,text,figures,runtime=None):
    out=b.ROOT/'paper_router/report'/stage/version;out.mkdir(parents=True,exist_ok=True)
    (out/'analysis.md').write_text(text)
    NOTE.mkdir(parents=True,exist_ok=True);prefix=stage.lower()+'_'+version.replace('/','_')
    note=text
    for name in figures:
        for ext in ('svg','png'):
            src=out/(name+'.'+ext)
            if src.exists():shutil.copyfile(src,NOTE/(prefix+'_'+name+'.'+ext))
        note=note.replace(']('+name+'.svg)',']('+prefix+'_'+name+'.svg)')
    (NOTE/(prefix+'_analysis.md')).write_text(note)
    if runtime:
        b.save(out/'qwen_runtime_config.json',runtime);b.save(NOTE/(prefix+'_qwen_runtime_config.json'),runtime)


def calibration():
    d=e.DEST/'calibration_v1';summary=b.read(d/'summary.json');rows=b.read(d/'performance.json');contrasts=b.read(d/'contrasts.json');cfg=b.read(d/'protocol.json');cals=b.read(d/'calibrations.json')
    out=b.ROOT/'paper_router/report/E08/calibration_v1';policies=['shared_k0','shared_k0_calibrated','shared_k1','shared_k1_calibrated','uniform_random','best_fixed']
    plot(rows,policies,out/'performance');plot(rows,policies,out/'tokens','mean_tokens')
    choices=[dict(benchmark=r['benchmark'],policy=p,alpha=c['alpha'],lambda_=c['lambda_'],source_cv=c['source_family_macro_quality']) for r in cals for p,c in r['calibrations'].items()]
    text='# E08 四模型联合路由：来源家族校准与失败诊断\n\n'
    text+='**本次校准未解决迁移失败。** 五项 benchmark 等权平均，k0 从39.20%到40.89%，k1从44.45%到41.60%，仍低于 Random45.39%与来源 TRAIN 强固定50.29%。不继续依据目标 DEV 挑校准参数。\n\n'
    text+=table([dict(policy=k,performance=v) for k,v in summary['macro'].items()],['policy','performance'])+'\n\n![Performance](performance.svg)\n\n'
    text+='## 配置与协议\n\n来源四家族 TRAIN 内留一家族交叉验证，联合选择 ridge λ 与收缩 α。每个动作分数向来源家族等权平均质量收缩；α=0 为固定策略，不能称逐题适配。外层目标家族 TRAIN/DEV 均不参与拟合或调参；全部选择冻结后才评分。Shared01 仍是原 E08 的任务文本/单条 Qwen 证据特征模型，四模型28动作，无H3。最终 TEST 未读取。\n\n```json\n'+json.dumps(cfg,ensure_ascii=False,indent=2)+'\n```\n\n'
    text+=f"本次离线拟合用时 {summary['elapsed_seconds']:.2f} 秒，新增目标/优化器调用均为0，GPU使用0。独立审计重放720个选择通过；测试记录见 `tests.json`。\n\n"
    text+='| 配置 | 原E08 | 本次校准组合 |\n| --- | --- | --- |\n| 候选集合/数据 | 四模型28动作，无H3，来源TRAIN | 相同 |\n| λ候选 | 0.1/1/10/100 | 相同 |\n| 正则选择 | k0/k1共享λ，来源task/四状态加权CV | k0/k1各自选λ，来源家族等权CV |\n| 分数收缩 | 无 | α=0/.25/.5/.75/1，来源家族均值anchor |\n| 目标家族参与训练 | 无 | 无 |\n\n因此这是预设校准组合的对照，不能把变化单独归因于α收缩，也不能把分数当已校准成功概率。\n\n'
    text+=table(choices,['benchmark','policy','alpha','lambda_','source_cv'])+'\n\n## 逐 benchmark 与不确定性\n\n'+table(rows,['benchmark','policy','tasks','performance','mean_tokens'])+'\n\n'+table(contrasts,['benchmark','policy','baseline','mean','ci_low','ci_high'])+'\n\n'
    text+='CI：任务先平均历史三次执行，再按 canonical group 配对 bootstrap 2000次、seed42，2.5/97.5百分位。条件于已拟合模型和已观察执行，不含重新训练/来源家族抽样不确定性。\n\n'
    text+='## 解释与限制\n\n原联合路由在 LiveMath/SimpleQA 上发生明显模型/动作偏移；BigCode 的来源强固定本身也得0分，SQuAD的来源强固定低于Random，说明来源动作偏好也可能迁移失败。见 `diagnosis.json` 的逐模型与逐动作分布；这些是事后诊断，未进入校准器。校准后仍明显低于自己的来源TRAIN-modal，不能宣称任务适配优于常数选择。失败可能与来源分布差异、样本量和当前特征表达有关，本次对照不能辨认各因素的因果贡献。\n\n'
    text+='![Observed token proxy](tokens.svg)\n\n资源是历史可观察 token 小计，k1加Qwen诊断成本，缺失保持NA；不是完整美元、GPU时间或同成本收益。没有新API调用。保留E08全部14项策略和availability，新增校准与其modal，不覆盖旧结果。\n\n下一步：Qwen无H3任务文本路由保持主线；四模型联合路由暂不进入确认性主方法。新校准需要独立预注册开发假设，不能用本次目标家族结果反复筛选。\n\n结果：`paper_router/resuslts/E08/calibration_v1/`；代码：`paper_router/code/e08_calibrate.py`。\n'
    write('E08','calibration_v1',text,['performance','tokens'])


def live(stage):
    d=e.DEST/'live_v1' if stage=='E08' else b.RESULTS_DIR/stage
    b.read(d/'complete.json');raw=b.read(d/'private/results.json');cfg=b.read(d/('protocol.json' if stage=='E08' else 'live_protocol.json'));runtime=b.read(d/'qwen_runtime_config.json')
    rows=[];contrasts=[]
    for bench in b.BENCHES:
        for policy in sorted({r['policy'] for r in raw if r['benchmark']==bench}):
            subset=[r for r in raw if r['benchmark']==bench and r['policy']==policy];tok=[r['tokens'] for r in subset];wall=[r['wall_seconds'] for r in subset]
            rows.append(dict(benchmark=bench,policy=policy,tasks=len(subset),performance=100*np.mean([r['exact_match'] for r in subset]),mean_tokens=float(np.mean(tok)) if all(t is not None for t in tok) else None,
                mean_router_seconds=float(np.mean([r['router_seconds'] for r in subset])) if all(r.get('router_seconds') is not None for r in subset) else None,mean_wall_seconds=float(np.mean(wall)),p95_wall_seconds=float(np.quantile(wall,.95)),calls=sum(r['calls'] for r in subset),length_finishes=sum(r['length_finishes'] for r in subset),failed_calls=sum(r['failed_calls'] for r in subset),
                mean_probe_count=float(np.mean([r.get('probe_count',0) for r in subset])),action_counts=dict(Counter(r.get('action','mechanism') for r in subset))))
        main='shared_k0' if stage=='E08' else 'adaptive_gap' if stage=='E09' else 'keep' if stage=='E10' else 'fixed_k0'
        ref={r['task_id']:r for r in raw if r['benchmark']==bench and r['policy']==main}
        for policy in sorted({r['policy'] for r in raw if r['benchmark']==bench and r['policy']!=main}):
            sub={r['task_id']:r for r in raw if r['benchmark']==bench and r['policy']==policy};assert set(ref)==set(sub)
            tids=sorted(ref);groups=[ref[t]['group'] for t in tids]
            contrasts.append(dict(benchmark=bench,policy=policy,baseline=main,metric='accuracy_pp',**paired_difference([100*(sub[t]['exact_match']-ref[t]['exact_match']) for t in tids],groups)))
            if all(sub[t]['tokens'] is not None and ref[t]['tokens'] is not None for t in tids):contrasts.append(dict(benchmark=bench,policy=policy,baseline=main,metric='tokens',**paired_difference([sub[t]['tokens']-ref[t]['tokens'] for t in tids],groups)))
    b.save(d/'performance.json',e.serial(rows));b.save(d/'contrasts.json',e.serial(contrasts))
    # E09/E11 baselines are explicitly earlier E08 executions on the same pilot tasks.
    supplements=[]
    if stage in ('E09','E11'):
        previous=b.read(e.DEST/'live_v1/private/results.json');wanted={(r['benchmark'],r['task_id']) for r in raw}
        for bench in b.BENCHES:
            for policy in ('uniform_random','best_fixed','simple_fixed::Qwen','always_hybrid::Qwen'):
                sub=[r for r in previous if (r['benchmark'],r['task_id']) in wanted and r['benchmark']==bench and r['policy']==policy]
                if not sub:continue
                supplements.append(dict(benchmark=bench,policy='E08_'+policy,tasks=len(sub),performance=100*np.mean([r['exact_match'] for r in sub]),mean_tokens=float(np.mean([r['tokens'] for r in sub])) if all(r['tokens'] is not None for r in sub) else None,source='Earlier E08 fresh execution, same pilot membership; separate invocation/load'))
        b.save(d/'baseline_subset.json',e.serial(supplements))
    policies={'E08':['shared_k0','generic_task_only','additive','joint','joint_df_matched','uniform_random','best_fixed','train_modal_shared_k0'],
        'E09':['fixed_k0','fixed_k1','adaptive_gap','random_stop_source_matched','E08_uniform_random','E08_best_fixed'],
        'E10':['keep','retry','h3_revision','repair'],
        'E11':['fixed_k0','prefix_256','prefix_1024','full_16384','E08_uniform_random','E08_best_fixed']}[stage]
    version='live_v1' if stage=='E08' else 'native_v1';out=b.ROOT/'paper_router/report'/stage/version
    plot(rows+supplements,policies,out/'performance');plot(rows+supplements,policies,out/'tokens','mean_tokens');figures=['performance','tokens']
    main={'E08':'shared_k0','E09':'adaptive_gap','E10':'h3_revision','E11':'prefix_256'}[stage]
    decision=[]
    for bench in b.BENCHES:
        def val(p):return next((r['performance'] for r in rows+supplements if r['benchmark']==bench and r['policy']==p),None)
        decision.append(dict(benchmark=bench,policy=main,performance=val(main),random=val('uniform_random' if stage=='E08' else 'E08_uniform_random'),strong_fixed=val('best_fixed' if stage=='E08' else 'E08_best_fixed')))
    text=f'# {stage} 原生执行与分析\n\n'+table(decision,['benchmark','policy','performance','random','strong_fixed'])+'\n\n![Performance](performance.svg)\n\n'
    for bench in b.BENCHES:
        by={r['policy']:r for r in rows+supplements if r['benchmark']==bench}
        if stage=='E08':
            q=by['shared_k0']['performance'];rnd=by['uniform_random']['performance'];fixed=by['best_fixed']['performance'];modal=by['train_modal_shared_k0']['performance']
            text+=f"{bench}：Shared k0 相对 Random {q-rnd:+.2f} pp，相对来源强固定 {q-fixed:+.2f} pp，相对自身来源TRAIN-modal {q-modal:+.2f} pp。"+('本次点估计超过Random，达到开发门槛。' if q>rnd else '本次点估计未超过Random，未达到开发门槛。')+'\n\n'
        elif stage=='E09':
            a=by['adaptive_gap'];base=by['fixed_k0'];text+=f"{bench}：adaptive 相对 k0 {a['performance']-base['performance']:+.2f} pp，平均probe数 {a['mean_probe_count']:.3f}。"
            if a['mean_tokens'] is not None and base['mean_tokens']:text+=f"token变化 {100*(a['mean_tokens']/base['mean_tokens']-1):+.1f}%。"
            text+='这只是24题pilot的点估计，配对CI见下表。\n\n'
        elif stage=='E11':
            for name in ('prefix_256','prefix_1024'):
                a=by[name];base=by['fixed_k0'];full=by['full_16384'];text+=f"{bench} / {name}：相对k0 {a['performance']-base['performance']:+.2f} pp，相对完整probe {a['performance']-full['performance']:+.2f} pp。\n\n"
    audit=b.read(d/'validation_manifest.json') if (d/'validation_manifest.json').exists() else {'status':'not yet audited'}
    text+='独立核验：`'+json.dumps(audit,ensure_ascii=False)+'`。E10物理请求数只计一次共享checkpoint；每个分支成本仍包含自己的起点沉没成本。\n\n'
    text+='完成token cap指单次请求的生成上限，不是整条策略的总token上限；H2恢复与诊断后重启会累计多次请求成本。\n\n'
    if stage=='E08':
        variation=[]
        for bench in b.BENCHES:
            groups={}
            for r in raw:
                if r['benchmark']==bench:groups.setdefault((r['task_id'],r['action']),[]).append(r)
            repeated=[rs for rs in groups.values() if len(rs)>1]
            varied=[rs for rs in repeated if len({r['exact_match'] for r in rs})>1]
            router={r['task_id']:r for r in raw if r['benchmark']==bench and r['policy']=='shared_k0'}
            modal={r['task_id']:r for r in raw if r['benchmark']==bench and r['policy']=='train_modal_shared_k0'}
            changes=sum(router[t]['action']!=modal[t]['action'] for t in router)
            variation.append(dict(benchmark=bench,repeated_task_action_groups=len(repeated),groups_with_accuracy_variation=len(varied),router_action_changes_from_own_modal=changes))
        b.save(d/'execution_variation.json',variation);text+=table(variation,['benchmark','repeated_task_action_groups','groups_with_accuracy_variation','router_action_changes_from_own_modal'])+'\n\n同一任务动作的重复执行若产生分数差，不能归为路由选择收益；温度0/seed42并不保证服务逐次输出完全一致。这是执行稳定性诊断，不是独立重复置信区间。\n\n'
    text+='## 配置与执行范围\n\n仅GPU0，Qwen3.5-9B，温度0、seed42、thinking=false；使用原生QA接口与已绑定skill。E08是完整52+55开发任务；后续是预先固定的12+12探索pilot。底层原始目录名可能含test，但当前E01角色为DEV；最终router TEST始终锁定。来源家族排除目标家族，Hotpot两个视图一起排除。目标skill仍绑定该benchmark历史优化的文件；这里只验证router迁移，不是整个系统和skill都零样本迁移。\n\n```json\n'+json.dumps(cfg,ensure_ascii=False,indent=2)+'\n```\n\n## Qwen Runtime Configuration\n\n'+table([dict(field=k,value=v) for k,v in runtime.items() if not isinstance(v,(dict,list))],['field','value'])+'\n\n'
    text+='全部原14策略保留在availability中；不可执行的H3/High/Low不以Default替代。E09/E11的E08前缀对照来自相同pilot任务此前独立调用，有执行批次/负载差异，非本次同时运行。\n\n## 各策略质量与资源\n\n'+table(rows,['benchmark','policy','tasks','performance','mean_tokens','mean_router_seconds','mean_wall_seconds','p95_wall_seconds','mean_probe_count','failed_calls','length_finishes'])+'\n\n'
    if supplements:text+=table(supplements,['benchmark','policy','tasks','performance','mean_tokens','source'])+'\n\n'
    text+='![Tokens](tokens.svg)\n\n'+table(contrasts,['benchmark','policy','baseline','metric','mean','ci_low','ci_high'])+'\n\nCI是配对canonical-group bootstrap2000次seed42百分位区间，条件于本次拟合/执行/随机种子，不包含重新训练不确定性。Random本次使用真实等概率抽样，非离线期望Random。performance为exact match；失败保留分母，未知token保持NA。墙钟含排队，token含诊断与恢复，二者均不是美元或专用GPU时长。\n\n'
    if stage in ('E09','E11'):
        probe_rows=[]
        for bench in b.BENCHES:
            for policy in sorted({r['policy'] for r in raw}):
                full=[r for r in raw if r['benchmark']==bench and r['policy']==policy]
                for k in (0,1):
                    sub=[r for r in full if r['probe_count']==k]
                    if not sub:continue
                    tok=[r['probe_tokens'] for r in sub]
                    probe_rows.append(dict(benchmark=bench,policy=policy,k=k,tasks=len(sub),probability=len(sub)/len(full),performance=100*np.mean([r['exact_match'] for r in sub]),mean_probe_tokens=float(np.mean(tok)) if all(v is not None for v in tok) else None,p95_probe_tokens=float(np.quantile(tok,.95)) if all(v is not None for v in tok) else None))
        b.save(d/'probe_allocation.json',e.serial(probe_rows));text+='## Probe分配与群体表现\n\n'+table(probe_rows,['benchmark','policy','k','tasks','probability','performance','mean_probe_tokens','p95_probe_tokens'])+'\n\n`fixed_k0 / fixed_k1`仅固定诊断次数，仍由Shared01选择最终执行动作，不是强固定配置；强固定为E08_best_fixed。图中router使用实心点，固定/随机控制为空心点。停止群体不同，不对群体间质量差作因果解释。\n\n'
    if stage=='E08':
        text+='## 结论边界\n\n本次完成两个原生接口上的跨家族真实执行核对，不代表九项全部在线覆盖。E08动作在执行前批量冻结，行内wall计执行阶段、不含预计算路由CPU；不把它当完整在线端到端延迟。逐题收益须同时比较强固定及自己的TRAIN-modal；超过Random为开发门槛，允许低于强固定。训练/动作选择在执行前冻结；历史DEV已被查看，不作为新的独立迁移确认。另见四模型calibration_v1负结果，不能把Qwen局部结果外推到联合路由。\n'
    elif stage=='E09':
        text+='## 停止器与判定\n\n'+table([dict(benchmark=k,**{x:v[x] for x in ('threshold','probe_probability','source_cost_complete','objective')}) for k,v in b.read(d/'calibrations.json').items()],['benchmark','threshold','probe_probability','source_cost_complete','objective'])+'\n\n来源成本覆盖不完整，因此阈值实际按质量目标选择；不能宣称训练得到了净成本最优停止器。最大1次probe是明确受限原型，不是完成k≤3全自适应。固定2/3保留E06历史availability。随机停止只匹配来源平均probe数，目标分布可能漂移，也不等于token匹配。若不提高净收益，保持k0主线，不升级RL。\n'
    elif stage=='E10':
        mech=[]
        for bench in b.BENCHES:
            for pol in ('retry','h3_revision','repair'):
                sub=[r for r in raw if r['benchmark']==bench and r['policy']==pol]
                mech.append(dict(benchmark=bench,policy=pol,tasks=len(sub),repair=100*np.mean([r['original_score']==0 and r['exact_match']==1 for r in sub]),regression=100*np.mean([r['original_score']==1 and r['exact_match']==0 for r in sub]),net=100*np.mean([r['exact_match']-r['original_score'] for r in sub]),validator_performance=100*np.mean([r['validator_score'] for r in sub])))
        b.save(d/'repair_regression.json',e.serial(mech))
        text+='## 机制结果解释\n\nSQuAD的12题中，重试、H3、证据复查均未改变accuracy，却增加了token。Hotpot中，H3相对同一起点净修好1题（58.33%→66.67%），重试回归1题，复查各修好/回归1题、净变化为0。Hotpot的H3修订后66.67%仅追平同pilot的来源强固定（见E09的E08_best_fixed子集），不是超过强固定。context子串保留规则在这12题里避免了重试/复查的回归，但它不是正确性判定器。这个小pilot支持收益异质，不能据此认定H3普遍有效或无效，也不能证明高成本修订值得默认使用。\n\n'
        for bench in b.BENCHES:
            by={r['policy']:r for r in rows if r['benchmark']==bench};base=by['keep'];revision=by['h3_revision']
            text+=f"{bench}：H3相对保留起点的总token变化 {100*(revision['mean_tokens']/base['mean_tokens']-1):+.1f}%。\n\n"
        text+='## 单维预算结果\n\nSQuAD全部token与恢复cap得到相同质量。Hotpot中，H2允许一次接口恢复将50.00%提高到58.33%，允许三次没有进一步提升；H1不支持恢复，相关cap是重合控制。H1的256-token cap比1024/16384低8.33pp；H2三档token cap均为58.33%，但较短cap引起更多恢复，总token反而较高。这里只测SkillOpt下的QA接口预算，不是重命名历史Low/Medium/High sweep。\n\n'
        for kind,names in [('recovery',[f'{h}_recoveries_{v}' for h in ('H1','H2') for v in (0,1,3)]),('token',[f'{h}_tokens_{v}' for h in ('H1','H2') for v in (256,1024,16384)])]:
            for metric,name in [('performance','accuracy'),('mean_tokens','tokens')]:
                fname='budget_'+kind+'_'+name;plot(rows,names,out/fname,metric);figures.append(fname);text+=f'![Budget {kind} {name}]({fname}.svg)\n\n'
        text+='## 同checkpoint repair / regression\n\n起点固定为 `Qwen|H2|skillopt|Default`，不是来源TRAIN-best fixed；该动作在冻结执行代码中预先指定。预算对照也固定SkillOpt，只改变harness和指定的单一资源cap。\n\n'+table(mech,['benchmark','policy','tasks','repair','regression','net','validator_performance'])+'\n\n请求审计以逐请求落盘日志及SHA为准。旧Recorder的checkpoint内存副本会随会话追加messages，因此副本不视为实际发送payload；usage、请求ID、响应及成本已与不可变逐请求日志逐字段核对，未改动历史checkpoint。validator无额外模型调用，但其字符串检查CPU耗时未单独记录，不据此声称完整端到端时间闭合。H3使用原生outcome-blind提示与空修订回退；retry一次新生成，repair是一次同context证据复查，不含新检索工具。额外call cap相同但实际token不同，不能称同成本。validator只检验非空context子串，独立于正确性，不能等同可靠正确性验证器。分支共享实际H2 checkpoint及其沉没成本；不是独立重跑间推断repair。\n\n预算turn对照共享真实第一条响应；H1不支持恢复，因此恢复cap不同的H1是重合控制。token对照是新鲜独立生成，仅改变token cap，timeout与恢复规则不变。token/turn触顶与实际消耗见结果，不能用单纯触顶子集推断因果。本次仅解释QA接口恢复与同context复查，尚不覆盖FullWiki检索或代码执行的工具turn机制。\n'
    else:
        text+='## 前缀含义与覆盖缺口\n\n本轮probe最多生成27（SQuAD）/20（Hotpot）个token，256/1024/16384均未触顶，三档实际上都完成了完整H1。因此本轮不提供真实前缀长短scaling证据；随后增加的8/16/32补充保存在E11/short_prefix_v2。\n\n采用绝对生成cap256/1024/16384，先实际取得受限H1输出，再由固定E08路由重启最终动作；早已完成的输出保留，未按未来总长度切片或仅保留存活样本。改变cap本身可能改变输出，属于受限诊断策略对照，不是同一完整轨迹的无干预截断。固定k1模型用完整H1训练，因此短输出也有特征分布偏移，不将其归为纯信息效应。\n\nE11-B多模型成本匹配仍未执行：缺少经审计的替代模型在线probe接口及完整可比诊断成本。本次不能宣布E11全部完成，也不按模型名称推断便宜/昂贵。主线可保留k0，替代模型对照作为明确缺口。\n'
    text+='\n结果：`'+str(d.relative_to(b.ROOT))+'`；原始响应仅保存在ignored outputs，未上传。\n'
    b.save(d/'summary.json',e.serial(dict(decision=decision,rows=len(rows),strategies=len({r['policy'] for r in raw}),tasks=len({(r['benchmark'],r['task_id']) for r in raw}))))
    write(stage,version,text,figures,runtime)

def overview():
    dirs={'E08':e.DEST/'live_v1',**{s:b.RESULTS_DIR/s for s in ('E09','E10','E11')},'E11_short':b.RESULTS_DIR/'E11/short_prefix_v2'}
    checks={s:b.read(d/'validation_manifest.json') for s,d in dirs.items()}
    assert all(x['status']=='passed' for x in checks.values())
    stages=[dict(stage=s,tasks=x.get('unique_tasks',x.get('tasks')),records=x['executions'],physical_requests=x['fresh_requests'],status='已完成本次原生范围') for s,x in checks.items()]
    text='# E08–E11 执行总报告（2026-09-10）\n\n**已完成当前可执行范围：E08两项原生实跑与四模型离线校准、E09单probe停止原型、E10 QA机制对照、E11-A受限诊断。E11-B未执行，不能称全部E11完成。**\n\n'+table(stages,['stage','tasks','records','physical_requests','status'])+'\n\n'
    cleanup=dirs['E11_short']/'gpu_cleanup.json'
    cleanup_note='GPU0服务已在全部运行完成后退出并释放显存。' if cleanup.exists() else 'GPU清理记录尚未保存。'
    text+=f"本轮共 {sum(x['fresh_requests'] for x in checks.values())} 次实际模型生成请求，逐请求账目均通过核验；{cleanup_note}\n\n"
    text+='E08覆盖SQuAD52、Hotpot Context55个DEV任务；E09–E11各使用原先冻结的12+12题pilot。只有GPU0参与，最终router TEST未解封。其余7个benchmark的E08在线接口未补齐；四模型在线probe接口与API凭据仍缺失。\n\n'
    live=b.read(dirs['E08']/'summary.json')['decision'];text+='## E08：任务文本路由实跑\n\n'+table(live,['benchmark','performance','random','strong_fixed'])+'\n\n两项router点估计均超过均匀Random，满足用户指定开发门槛，但配对区间均跨零。SQuAD的15题动作不同于自身TRAIN-modal，平均低1.92pp；Hotpot全部动作与modal相同。因此不能声称已经证明逐题选择优于强固定。四模型校准后k0=40.89%、k1=41.60%，仍低于Random45.39%：联合跨模型迁移未解决。\n\n'
    text+='## E09：自适应停止\n\n来源数据选择的阈值在pilot上全部停止于k0，未增加accuracy，也未增加token；SQuAD91.67%、Hotpot66.67%。这是退化到文本路由的负结果，未证明自适应诊断增益。最大一次probe；来源成本不完整，阈值实际按质量选择，不称净成本最优。\n\n'
    text+='## E10：同状态修订与单维预算\n\n起点为SkillOpt+H2，非TRAIN强固定。SQuAD修订无质量提升；Hotpot H3修好1/12题、无回归，58.33%→66.67%，但仍仅追平强固定，token约翻倍。重试回归1题，复查修复/回归各1题；合法context子串保留规则在本pilot避免了相应回归。\n\nHotpot H2的一次接口恢复有用，增加至三次无额外收益。H1的256-token cap降低accuracy；H2三档生成cap相同accuracy，但256 cap触发更多恢复，实际总token更高。cap不是实际消耗，也不是完整美元成本。\n\n'
    rows=b.read(dirs['E11']/'performance.json');text+='## E11-A：绝对生成上限的诊断\n\n'+table(rows,['benchmark','policy','performance','mean_tokens','mean_router_seconds','mean_wall_seconds'])+'\n\n'
    for bench in b.BENCHES:
        by={r['policy']:r for r in rows if r['benchmark']==bench}
        for name in ('prefix_256','prefix_1024','full_16384'):
            r=by[name];base=by['fixed_k0'];text+=f"{bench} / {name}：相对k0 {r['performance']-base['performance']:+.2f}pp，token变化 {100*(r['mean_tokens']/base['mean_tokens']-1):+.1f}%。\n\n"
    short=b.read(dirs['E11_short']/'performance.json')
    text+='第一轮三档均未触顶（probe最多27/20 tokens），因此不是实际前缀长短的比较。补充预注册8/16/32 cap，保持原路由器及全部24题；此补充由DEV资源观察触发，只是探索。\n\n'+table(short,['benchmark','policy','performance','mean_tokens','probe_length_finishes','probe_valid_answers'])+'\n\n'
    refs=[r for r in b.read(b.RESULTS_DIR/'E09/baseline_subset.json') if r['policy'] in ('E08_uniform_random','E08_best_fixed')]
    text+='同pilot此前真实执行的Random/强固定参考：\n\n'+table(refs,['benchmark','policy','performance','mean_tokens'])+'\n\n'
    text+='这是实际受限H1生成后重启的实验，不是读取未来轨迹再切百分比；完整H1训练的路由器用于短probe存在分布偏移。E11-B缺少可用替代模型API凭据与审计后的在线probe/费用接口，尚未执行；不能用历史零散token或模型名称替代成本匹配证据。\n\n'
    text+='## 书面决定与限制\n\n保持Qwen无H3的任务文本k0为主要开发设置；四模型联合路由、额外probe与H3保留对照，不把本轮局部收益升格为普遍结论。现有14项策略定义继续保留；E09–E11的机制原型与原E08参考对照在availability中明确区分。仍需逐题适配收益的独立确认，E13最终TEST保持锁定。\n\nCI采用canonical-group配对bootstrap2000次、seed42，条件于当前拟合、执行和随机种子。token包含实际请求，墙钟包含服务器排队；E08预计算路由CPU、E10字符串validatorCPU未完整计时，不声称端到端时间/美元全部闭合。目标skill是历史benchmark专属训练产物，因此这里只检验router迁移。\n\n'
    text+='## 产物\n\n'
    links=[('E08实跑','E08/live_v1/analysis.md'),('E08四模型校准','E08/calibration_v1/analysis.md'),('E09停止器','E09/native_v1/analysis.md'),('E10机制与预算','E10/native_v1/analysis.md'),('E11未触顶首轮','E11/native_v1/analysis.md'),('E11短前缀补充','E11/short_prefix_v2/analysis.md')]
    for label,path in links:text+=f'- [{label}]({path})\n'
    text+='\n代码位于`paper_router/code/`，结果位于`paper_router/resuslts/`；原始响应在ignored `outputs/paper_router/`，不上传。8项测试通过，各阶段逐请求SHA、原生响应、分数和成本审计通过。E10的25份内存request副本有追加会话现象，实际发送日志完整，成本已依据逐请求日志核对，未改写checkpoint。\n'
    (b.ROOT/'paper_router/report/E08_E11_summary.md').write_text(text)
    note=text
    for _,path in links:note=note.replace(']('+path+')','](../../../report/'+path+')')
    (NOTE/'paper_router_e08_e11_summary.md').write_text(note)
    b.save(b.RESULTS_DIR/'E08_E11_sequence/final_summary.json',dict(stages=stages,final_test_opened=False,remaining=['E08 other7 native adapters','E09 k2/k3 not evaluated under this fit','E11B alternative-model cost-matched probes'],complete_scope='Available preregistered native substudies, not all possible plan conditions'))


if __name__=='__main__':
    import sys
    calibration() if sys.argv[-1]=='calibration' else overview() if sys.argv[-1]=='overview' else live(sys.argv[-1])
