"""Audit expanded E07; separate new DEV executions from previously inspected pilot."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_router.code import report_e07 as old
from paper_router.code import e07_expand as ex
from paper_router.code.e07 import read,save,BENCHES,key
from paper_router.code.paths import ROOT,RESULTS_DIR
from paper_router.code.pipeline import sha
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e06_inputs import evidence_features
from paper_router.code.e05_features import features_from_visible
from paper_router.code.e06_learning import select_scaling_actions
from paper_router.code.e03_features import visible_text

REPORT=ROOT/'paper_router/report/E07/expanded_v1'
CORE=('uniform_random','best_fixed','shared_k0','shared_k1','train_modal_k0','train_modal_k1')
LABEL=dict(old.LABELS,train_modal_k0='TRAIN-modal k0 fixed',train_modal_k1='TRAIN-modal k1 fixed')
SOLID={'shared_k0','shared_k1','additive','joint','joint_df_matched','generic_task_only','length_rule'}


def audit():
    old.DEST=ex.DEST;old.RAW=ex.RAW;old.sources=ex.expanded_sources;old.selected_action=ex.selected_action
    rows=old.audit()
    plan=read(ex.DEST/'private/task_schedule.json')
    pilot=read(RESULTS_DIR/'E07/private/task_schedule.json')
    assert len(rows)==1494 and len(plan)==83
    assert not {(r['benchmark'],r['task_id']) for r in plan}&{(r['benchmark'],r['task_id']) for r in pilot}
    for b in BENCHES:
        source=next(m for m in read(RESULTS_DIR/'E06/h3_accuracy_v1/selection_manifest.json')['selections'] if m['case']=='without_h3__qwen_main__'+b.replace(' ','_'))
        allids=set(read(ROOT/source['path'])['tasks'])
        assert {r['task_id'] for r in plan+pilot if r['benchmark']==b}==allids
    verify_train_modal()
    manifest=read(ex.DEST/'validation_manifest.json')
    manifest.update(all_remaining_dev_verified=True,no_pilot_task_overlap=True,train_modal_recomputed=True)
    save(ex.DEST/'validation_manifest.json',manifest)
    return rows


def verify_train_modal():
    probe_bank=read(RESULTS_DIR/'E05/probes.json')
    mode_audit=[]
    for b in BENCHES:
        bundle,_,items,_,_=ex.ORIGINAL_SOURCES(b)
        train=[r for r in probe_bank if r['benchmark']==b and r['split']=='train']
        tids=sorted({r['task_id'] for r in train})
        for k in (0,1):
            if k==0:
                features=[evidence_features(visible_text(b,items[t]),[],bundle['feature_schema']) for t in tids]
            else:
                features=[evidence_features(visible_text(b,items[r['task_id']]),[features_from_visible(r['visible'])],bundle['feature_schema']) for r in train]
            choices=select_scaling_actions(bundle['scaling'],features,k=k,policy='shared')
            counts=dict(Counter(bundle['actions'][int(i)] for i in choices))
            control=read(ex.DEST/'train_modal_controls.json')[b]['train_modal_k'+str(k)]
            assert counts==control['prediction_counts']
            assert ex.modal(counts,bundle['actions'])==control['action']
            mode_audit.append(dict(benchmark=b,k=k,train_tasks=len(tids),predictions=len(choices),modal_action=control['action'],counts=counts))
    save(ex.DEST/'train_modal_validation.json',dict(status='passed',recomputed_from_train_only=True,rows=mode_audit))


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['benchmark'],r['policy']].append(r)
    summaries=[];contrasts=[]
    for (b,p),rs in sorted(groups.items()):
        rs.sort(key=lambda r:r['task_id']);all_tokens=all(r['tokens'] is not None for r in rs)
        summaries.append(dict(benchmark=b,policy=p,tasks=len(rs),groups=len({r['group'] for r in rs}),
            accuracy=100*float(np.mean([r['exact_match'] for r in rs])),f1=100*float(np.mean([r['f1'] for r in rs])),
            mean_tokens=float(np.mean([r['tokens'] for r in rs])) if all_tokens else None,
            mean_wall_seconds=float(np.mean([r['wall_seconds'] for r in rs])),median_wall_seconds=float(np.median([r['wall_seconds'] for r in rs])),
            p95_wall_seconds=float(np.quantile([r['wall_seconds'] for r in rs],.95)),
            p99_wall_seconds=float(np.quantile([r['wall_seconds'] for r in rs],.99)),max_wall_seconds=max(r['wall_seconds'] for r in rs),
            mean_router_ms=1000*float(np.mean([r['router_seconds'] for r in rs])),
            calls=sum(r['calls'] for r in rs),failed_calls=sum(r['failed_calls'] for r in rs),final_errors=sum(bool(r['error']) for r in rs),
            empty_answers=sum(not r['answer'] for r in rs),length_finishes=sum(r['length_finishes'] for r in rs),
            budget_violations=sum(r['budget_violations'] for r in rs),probe_tokens=sum(r['probe_tokens'] or 0 for r in rs) if all(r['probe_tokens'] is not None for r in rs) else None,
            probe_share=sum(r['probe_tokens'] or 0 for r in rs)/sum(r['tokens'] for r in rs) if all_tokens else None,
            restarts=sum(r['restart'] for r in rs),keeps=sum(r['keep'] for r in rs),action_counts=dict(Counter(r['action'] for r in rs))))
        if p in SOLID:
            for baseline in ('uniform_random','best_fixed','train_modal_k0','train_modal_k1','shared_k0'):
                if p==baseline:continue
                ref=sorted(groups[b,baseline],key=lambda r:r['task_id'])
                assert [r['task_id'] for r in rs]==[r['task_id'] for r in ref]
                for metric in ('exact_match','tokens'):
                    if any(r[metric] is None for r in rs+ref):continue
                    factor=100 if metric=='exact_match' else 1
                    stat=paired_difference([factor*(r[metric]-s[metric]) for r,s in zip(rs,ref)],[r['group'] for r in rs])
                    contrasts.append(dict(benchmark=b,policy=p,baseline=baseline,metric=metric,**stat))
    return summaries,contrasts


def figures(summaries):
    REPORT.mkdir(parents=True,exist_ok=True)
    policies=sorted({r['policy'] for r in summaries});colors={p:plt.get_cmap('tab20')(i) for i,p in enumerate(policies)}
    fig,ax=plt.subplots(figsize=(13,6))
    for i,p in enumerate(policies):
        rs=[next(r for r in summaries if r['benchmark']==b and r['policy']==p) for b in BENCHES]
        ax.scatter(np.arange(2)+(i-(len(policies)-1)/2)*.024,[r['accuracy'] for r in rs],s=65,
            facecolors=[colors[p]] if p in SOLID else 'none',edgecolors=[colors[p]],label=LABEL.get(p,p))
    ax.set(xticks=[0,1],xticklabels=['SQuAD (40 tasks)','Hotpot Context (43 tasks)'],ylabel='Fresh exact-match accuracy (%)',ylim=(-3,103),title='E07 expansion: all remaining DEV tasks, no H3')
    ax.legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8);ax.grid(axis='y',alpha=.2);fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(REPORT/f'accuracy.{ext}',dpi=160)
    plt.close(fig)
    for field,name,xlabel in [('mean_tokens','quality_tokens','Mean total measured tokens'),('mean_wall_seconds','quality_wall','Mean client wall time (s; shared GPU load)')]:
        fig,axs=plt.subplots(1,2,figsize=(12,5))
        for ax,b in zip(axs,BENCHES):
            for r in summaries:
                if r['benchmark']!=b or r[field] is None:continue
                p=r['policy'];ax.scatter(r[field],r['accuracy'],s=65,facecolors=[colors[p]] if p in SOLID else 'none',edgecolors=[colors[p]],label=LABEL.get(p,p))
                if p in ('shared_k0','shared_k1','uniform_random'):ax.annotate(LABEL[p],(r[field],r['accuracy']),fontsize=7,xytext=(3,5),textcoords='offset points')
            ax.set(title=b,xlabel=xlabel,ylabel='Accuracy (%)');ax.grid(alpha=.2)
        handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.16),ncol=4,fontsize=7);fig.tight_layout()
        for ext in ('png','svg'):fig.savefig(REPORT/f'{name}.{ext}',dpi=160,bbox_inches='tight')
        plt.close(fig)
    for f in REPORT.glob('*.svg'):f.write_text('\n'.join(line.rstrip() for line in f.read_text().splitlines())+'\n')


def main():
    rows=audit();summaries,contrasts=summarize(rows);figures(summaries)
    cfg=read(ex.DEST/'protocol.json');controls=read(ex.DEST/'train_modal_controls.json')
    save(ex.DEST/'summary.json',dict(status='completed_expanded_dev',rows=summaries));save(ex.DEST/'contrasts.json',contrasts)
    identical=defaultdict(list)
    for task in read(ex.DEST/'private/task_schedule.json'):
        for policy in task['policies']:
            folder=ex.RAW/key(task['benchmark']+'|'+task['task_id'])/policy/'requests'
            for path in sorted(folder.glob('*.json')):
                q=read(path)
                if q['status']=='ok':
                    identical[q['request_sha256']].append(dict(benchmark=task['benchmark'],task_hash=key(task['task_id']),policy=policy,response_sha256=sha(q['text'].encode()),finish_reason=q['finish_reason'],completion_tokens=(q['usage'] or {}).get('completion_tokens')))
    variations=[dict(request_sha256=h,calls=len(v),response_variants=len({r['response_sha256'] for r in v}),records=v) for h,v in identical.items() if len(v)>1 and len({r['response_sha256'] for r in v})>1]
    save(ex.DEST/'identical_request_variation.json',dict(interpretation='Exact same serialized request fields and same endpoint produced different responses; underlying cause not isolated. Do not attribute this to different routing decisions.',request_groups_with_variation=len(variations),groups=variations))
    length_cases=[dict(benchmark=r['benchmark'],policy=r['policy'],task_hash=key(r['task_id']),action=r['action'],length_finishes=r['length_finishes'],tokens=r['tokens'],wall_seconds=r['wall_seconds'],accuracy=r['exact_match']) for r in rows if r['length_finishes']]
    save(ex.DEST/'length_finish_audit.json',length_cases)
    failures=[dict(benchmark=r['benchmark'],policy=r['policy'],task_hash=key(r['task_id']),action=r['action'],accuracy=r['exact_match'],f1=r['f1'],error=r['error'],empty=not bool(r['answer'])) for r in rows if r['exact_match']!=1 or r['error']]
    save(ex.DEST/'failure_audit.json',failures)
    def tab(headers,rs):return old.table(headers,rs)
    primary=tab(['Benchmark','策略','Accuracy','Mean tokens','Wall median / P95 / max(s)'],[
        [r['benchmark'],LABEL[r['policy']],f"{r['accuracy']:.2f}%",'NA' if r['mean_tokens'] is None else f"{r['mean_tokens']:.1f}",f"{r['median_wall_seconds']:.2f} / {r['p95_wall_seconds']:.2f} / {r['max_wall_seconds']:.2f}"] for r in summaries if r['policy'] in CORE])
    comparison=tab(['Benchmark','Router','参照','Δ Accuracy (pp)','95% 配对 CI'],[
        [r['benchmark'],LABEL[r['policy']],LABEL[r['baseline']],f"{r['mean']:+.2f}",f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"] for r in contrasts if r['metric']=='exact_match' and r['policy'] in ('shared_k0','shared_k1')])
    learned_rows=[]
    for r in summaries:
        if r['policy'] in ('additive','joint'):
            c=next(x for x in contrasts if x['benchmark']==r['benchmark'] and x['policy']==r['policy'] and x['baseline']=='best_fixed' and x['metric']=='exact_match')
            learned_rows.append([r['benchmark'],r['policy'],f"{r['accuracy']:.2f}%",len(r['action_counts']),f"{c['mean']:+.2f} [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}]"])
    learned_table=tab(['Benchmark','文本 router','Accuracy','动作数','相对强固定 Δ pp [95% CI]'],learned_rows)
    cost_rows=[]
    for b in BENCHES:
        r=next(x for x in summaries if x['benchmark']==b and x['policy']=='shared_k1')
        r0=next(x for x in summaries if x['benchmark']==b and x['policy']=='shared_k0')
        probe=r['probe_tokens']/r['tasks'] if r['probe_tokens'] is not None else None
        final=r['mean_tokens']-probe if r['mean_tokens'] is not None and probe is not None else None
        cost_rows.append([b,round(probe,2) if probe is not None else 'NA',round(final,2) if final is not None else 'NA',round(r0['mean_tokens'],2) if r0['mean_tokens'] is not None else 'NA'])
    cost_table=tab(['Benchmark','k1 probe 平均 tokens','k1 final 平均 tokens','k0 final 平均 tokens'],cost_rows)
    full=tab(['Benchmark','策略','Accuracy','F1','Mean tokens','动作数'],[
        [r['benchmark'],r['policy'],f"{r['accuracy']:.2f}%",f"{r['f1']:.2f}%",'NA' if r['mean_tokens'] is None else f"{r['mean_tokens']:.1f}",len(r['action_counts'])] for r in summaries])
    conclusions=[];actions=[]
    for b in BENCHES:
        rs={r['policy']:r for r in summaries if r['benchmark']==b}
        r=rs['shared_k1'];r0=rs['shared_k0'];rnd=rs['uniform_random'];fixed=rs['best_fixed'];mode=rs['train_modal_k1']
        extra=100*(r['mean_tokens']/r0['mean_tokens']-1) if r['mean_tokens'] is not None and r0['mean_tokens'] else None
        conclusions.append(f"- **{b}**：k=1 {r['accuracy']:.2f}%，random {rnd['accuracy']:.2f}%，强固定 {fixed['accuracy']:.2f}%，TRAIN-modal k1 固定 {mode['accuracy']:.2f}%。"
            +('达到超过 random 点估计的开发门槛。' if r['accuracy']>rnd['accuracy'] else '没有达到超过 random 点估计的开发门槛。')
            +f" k=1 相比 k=0 accuracy 变化 {r['accuracy']-r0['accuracy']:+.2f} pp；token 变化 "+('NA' if extra is None else f'{extra:+.1f}%')+'。'
            +f" k=0/k=1 分别使用 {len(r0['action_counts'])}/{len(r['action_counts'])} 种动作。")
        for name,control in controls[b].items():actions.append([b,name,control['action'],control['train_tasks'],control['predictions_per_task'],json.dumps(control['prediction_counts'])])
    long_table=tab(['Benchmark','策略','任务哈希','截断次数','总tokens','Wall(s)','EM'],[[r['benchmark'],r['policy'],r['task_hash'],r['length_finishes'],r['tokens'],round(r['wall_seconds'],2),r['accuracy']] for r in length_cases]) if length_cases else '本轮没有 length finish。'
    coverage=tab(['范围','本轮状态','剩余工作'],[
        ['SQuAD','40 新题 + 首轮12 = 全部52 DEV','最终 test 锁定；不是新家族泛化'],
        ['Hotpot Context','43 新题 + 首轮12 = 全部55 DEV','最终 test 锁定；不是新家族泛化'],
        ['Amazon / BigCode / Hotpot FullWiki / LiveMath / SimpleQA / Spreadsheet / UCSB SOP','本轮未执行','尚未接入逐请求记账并审计的 E07 native adapter；不表示原 benchmark 实验缺失'],
        ['四模型 / H3 / High-Low','本轮未执行','保留原定义及 availability，不以 Default 替代'],
        ['同成本 retry / 美元费用','未完成','独立 DEV 校准后再评估；本轮不做事后成本匹配']])
    av=read(ex.DEST/'availability.json')
    avtable=tab(['Benchmark','策略','状态','说明'],[[r['benchmark'],r['policy'],r['status'],r['reason'] or '独立实际执行'] for r in av])
    totals=dict(tasks=83,executions=len(rows),requests=sum(r['calls'] for r in rows),failed_requests=sum(r['failed_calls'] for r in rows),final_errors=sum(bool(r['error']) for r in rows),budget_violations=sum(r['budget_violations'] for r in rows),length_finishes=sum(r['length_finishes'] for r in rows))
    save(ex.DEST/'completion_summary.json',totals)
    coverage_rows=[dict(benchmark=b,e07_executed=b in BENCHES,scope='all remaining router DEV' if b in BENCHES else 'native live adapter not integrated/audited in this expansion',historical_experiment_completeness='not reassessed by this live-adapter coverage table') for b in ('Amazon','BigCode','Hotpot Context','Hotpot FullWiki','LiveMath','SQuAD','SimpleQA','Spreadsheet','UCSB SOP')]
    save(ex.DEST/'benchmark_coverage.json',coverage_rows)
    runtime=read(ex.DEST/'qwen_runtime_config.json');save(REPORT/'qwen_runtime_config.json',runtime)
    examples=[]
    for b in BENCHES:
        index={(r['task_id'],r['policy']):r for r in rows if r['benchmark']==b}
        for tid in sorted({r['task_id'] for r in rows if r['benchmark']==b}):
            vals=[index[tid,p]['exact_match'] for p in ('shared_k1','uniform_random','best_fixed','train_modal_k1')]
            if len(set(vals))>1:examples.append([b,key(tid),*vals,index[tid,'shared_k1']['action']])
    examples_table=tab(['Bench','任务哈希','k1','Random','强固定','TRAIN-modal k1','Router 动作'],examples)
    groups={b:len({r['group'] for r in rows if r['benchmark']==b}) for b in BENCHES}
    body=f'''# E07 完善：全部剩余 DEV 与 TRAIN-modal 固定对照

本轮完成 **83 个新执行 DEV 任务、18 种策略、{len(rows)} 个策略执行、{totals['requests']} 次模型请求**。与首轮24题严格按 task ID 不重叠；两项 benchmark 的 E01 router DEV 现已全部执行。原有16种共同策略已覆盖全部107题；新增两个 TRAIN-modal 控制仅在本轮83题执行，首轮24题未补这两个控制。报告主结果统一比较本轮83题，不把首轮和扩展的时段混在一起调参或计算延迟。

## 主要结果与结论

{primary}

{chr(10).join(conclusions)}

超过 random 点估计是用户指定的开发门槛，允许低于强固定；CI 描述证据强弱。若 router 与 TRAIN-modal 固定动作相同，则不能把超过 random 解释为逐题路由的价值。即使个别重复执行得分不同，相同选择规则的差值也应先视为运行噪声，而非适配收益。本轮不根据结果调整候选、seed、门槛或样本数。

{comparison}

配对 CI 使用同题差值、E01 canonical group bootstrap 2000 次、seed42、2.5/97.5百分位；SQuAD {groups['SQuAD']} 组，Hotpot Context {groups['Hotpot Context']} 组。固定拟合模型、固定一轮 random 抽样，不覆盖重新训练、跨 random seed、共享服务时段或多重比较。random 是同七动作的真实均匀抽样执行，不是解析期望，也不是费用匹配混合。

![accuracy](accuracy.svg)

## 其他文本 router：不能泛化为所有路由都无效

{learned_table}

Shared k0/k1 的常量选择结论不替代 Additive/Joint 的结果。Joint 在 SQuAD、Additive 在 Hotpot 有局部正向点估计；这些相对强固定的 CI 仍包含零。新增 TRAIN-modal 对照只对应 Shared k0/k1，不能冒充 Additive/Joint 各自的 modal 对照，也不据这些 DEV 结果事后选定最终方法。

## 同一请求的执行差异

本轮发现 {len(variations)} 组完全相同的序列化 API 请求出现不同回答（相同 model/messages/temperature/seed/max_tokens/thinking 参数、同一 endpoint；以 request SHA 验证）。摘要见 `identical_request_variation.json`，不上传原始文本。原因尚未定位，不把同动作的质量或成本差异解释为 router 适配收益。服务共享负载是已记录的未控制因素，但不能仅凭这些记录断言它就是原因。

## TRAIN-modal 对照：检验逐题选择价值

{tab(['Benchmark','策略','固定动作','TRAIN题数','每题预测数','TRAIN动作计数'],actions)}

k0 每个 TRAIN 任务预测一次；k1 对该任务三份历史合法 probe 各预测一次，每题等权。计数最多的动作成为固定对照，平票按冻结候选顺序。只使用 TRAIN 文本/合法 probe，不读取质量标签、DEV 预测或 DEV 得分。两个控制都直接执行固定配置，不付 probe，不训练新模型。它们可能与强固定重合，仍按定义保留并独立执行。

## 完整 baseline 与资源

{full}

![quality-tokens](quality_tokens.svg)

![quality-wall](quality_wall.svg)

{cost_table}

总 token 差不能全部归因为 probe：Hotpot 的 k1 final 本轮也比 k0 final 消耗更多，尽管选中动作相同；相同请求的长输出差异影响了这部分。700秒是每次请求超时，不是完整 k1 策略总时限。

实心为学得策略，固定/随机/cascade 为不同颜色空心。逐策略动作计数、probe 占比、restart/keep 次数、失败、router 毫秒及 P95 存于 `summary.json`。本轮 k1 总是 probe 后从头执行；直接配置不付 probe。固定 cascade 仅依据答案接口有效性转移，不读取正确性；two_attempt_fixed 始终执行两次固定配置、按预声明有效接口规则取答案，**它匹配执行次数上限，不匹配实际 tokens 或美元成本**。

GPU0 服务与预算 sweep 共用，并发1；GPU1 sweep 不调整，GPU2及以上不使用。客户端 wall 包含共享服务等待，无法分离队列、独占 GPU 秒数或纯推理时间。图中的 token 是资源代理，不是美元费用；无实际/估算美元、独立 reasoning token 计费数据，不宣称本地免费或同成本 Pareto 优势。

基础设施失败 {totals['failed_requests']} 次，最终运行错误 {totals['final_errors']}，超每请求 completion cap {totals['budget_violations']}，length finish {totals['length_finishes']}。SDK/infra 重试0；H2 最多3次接口恢复。最终错误按零分保留，未报告 token 记 unknown，不填零。所有请求独立记账，重合策略也不复用答案。

## 达到 token 上限的执行

{long_table}

达到每请求 completion 上限不是违反预算；截断后是否有有效答案按原生规则计分，H2 可做冻结的接口恢复，额外请求全部计费/记账。长输出后仍答错也是实际失败，不能删除。P95 可能漏掉少数极慢样本，因此同时报告最大值，summary 另存 P99。

## 改善、退化和失败审计

{examples_table}

表中列出所有 k1/random/强固定/TRAIN-modal 存在逐题 EM 差异的任务，不只挑改善。完整非满分记录见 `failure_audit.json`；按运行错误、空接口、非空错误检查。非空错误的根因不能仅凭这个分类断言。原答案与请求日志只保存在本地 outputs。

## 配置与冻结协议

| 字段 | SQuAD | Hotpot Context |
| --- | --- | --- |
| 原 Router TRAIN tasks / groups | 168 / 27 | 181 / 181 |
| 本轮 DEV tasks / groups | 40 / {groups['SQuAD']} | 43 / {groups['Hotpot Context']} |
| 首轮已执行 DEV | 12 | 12 |
| Router final TEST 本轮使用 | 0 | 0 |
| 模型 / 温度 / seed | Qwen3.5-9B / 0 / 42 | Qwen3.5-9B / 0 / 42 |
| 每请求 max tokens / timeout | 16384 / 700秒 | 16384 / 700秒 |
| H1 / H2 最大请求数 | 1 / 4 | 1 / 4 |
| Skill | 各自冻结 NoSkill/Direct/SkillOpt/Trace2Skill | 同定义，各自包 |
| 动作集合 | 同 E06 no-H3 七 restart 动作 | 同 E06 no-H3 七 restart 动作 |
| 执行偏差 | 共享 GPU0 时段负载 | 共享 GPU0 时段负载 |

有效配置复制来源为 `paper_router/resuslts/E07/expanded_v1/protocol.json`，含命令、当前 base/benchmark protocol、skill/model/selection/probe-bank/执行代码 SHA。两个 benchmark 没有 `configs/<benchmark>/default.yaml`，从已检入的 benchmark protocol 和 root base 核对 Qwen 默认值。默认 thinking=false、top_p1；Qwen reasoning_effort 不作为 thinking 设置。Default 不等同 sweep Medium。

仅覆盖任务范围、两种 TRAIN-modal 控制、调度顺序、endpoint8100、并发1、SDK/infra retries0；模型、skill、harness、预算和 E06 fit 不改变。optimizer 不调用，无新 epoch/batch/reflection/gate/slow-update/meta-skill/checkpoint selection；历史训练配置保持历史记录。冲突环境项由原执行器移除并记录变量名，不存凭证。

DEV 是之前用于 E06 开发分析的同一 E01 validation 分区；这83题是本轮新增真实执行，**不是全新未见开发数据或最终测试**。任务组可与首轮重叠，不把二者视为独立 group。最终 router test 继续锁定；源文件名字中的 benchmark test 不改变 E01 router split 角色。

### Qwen Runtime Configuration

{tab(['字段','实际值'],[[k,str(v)] for k,v in runtime.items() if k!='serve_command'])}

完整实际 serve command、模型 snapshot、vLLM版本和本地资源限制见同目录 `qwen_runtime_config.json`。

## 可用性与完成边界

{coverage}

{avtable}

E07 的这次完善完成了可审计两项的全 DEV 执行以及“是否只是固定好动作”的对照，**不能标记九 benchmark、四模型、H3 和完整同成本 E07 已全部完成**。其余 native adapter 需分别核对 grader、工具/代码环境隔离、合法 probe 与逐次资源日志；不是用现有 QA 提示词替代它们。

下一步优先根据本表保留超过 random 的 k0/简单固定参照，并定向复核已发现的相同请求输出差异；在原因和重复波动未厘清前，不把相同动作策略之间的小幅质量排序或单轮费用排序当成稳定的方法优势。若 modal 对照已解释 router 的收益，应先明确缺少逐题选择价值，再开展 E08 跨家族验证；不能以本结果证明复杂 probe 方法有优势。完整同成本 E07 需要预留独立校准分区确定预算/混合比例，再到未参与校准的开发分区评估，不在这83题事后挑比例。

## 复现与产物

```bash
{cfg['command']}
MPLCONFIGDIR=/tmp/paper-router-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e07_expand
```

新增测试覆盖 modal 平票、输入无关性、全剩余 DEV 无 pilot task 重叠、14项 roster 保留。独立审计逐个重放 {len(rows)} 个选择、重新计算原生 EM/F1、核对逐请求配置和资源，验证源哈希、全 DEV 覆盖；见 `validation_manifest.json`。失败不得从分母删除。

- 执行代码：`paper_router/code/e07_expand.py`；使用不改动的 E07 executor。
- 结果：`paper_router/resuslts/E07/expanded_v1/`；报告/三张SVG和PNG：`paper_router/report/E07/expanded_v1/`。
- 原始执行：`outputs/paper_router/E07_expanded_v1/`；本地任务/hash清单：结果目录 `private/`。不上传它们。
- 首轮 E07 的代码、任务、结果与报告原样保留，所有扩展文件另存。
'''
    (REPORT/'analysis.md').write_text(body)
    notes=ROOT/'paper_router/report/dated/20260909';notes.mkdir(parents=True,exist_ok=True)
    (notes/'paper_router_e07_expanded_analysis.md').write_text(body.replace('(accuracy.svg)','(../../../report/E07/expanded_v1/accuracy.svg)').replace('(quality_tokens.svg)','(../../../report/E07/expanded_v1/quality_tokens.svg)').replace('(quality_wall.svg)','(../../../report/E07/expanded_v1/quality_wall.svg)').replace('同目录 `qwen_runtime_config.json`','同 notes 目录 `e07_expanded_qwen_runtime_config.json`'))
    save(notes/'e07_expanded_qwen_runtime_config.json',runtime)
    print(json.dumps(dict(totals=totals,core=[r for r in summaries if r['policy'] in CORE]),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
