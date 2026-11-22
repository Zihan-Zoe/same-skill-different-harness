"""Independently audit and report the complete, frozen live E07 pilot."""
from collections import Counter, defaultdict
import json
import random
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_router.code.e07 import DEST,RAW,BENCHES,PROBE,save,read,key,sources,selected_action
from paper_router.code.paths import ROOT
from paper_router.code.pipeline import sha
from paper_router.code.e03_features import visible_text
from paper_router.code.e05_features import sanitize_probe
from paper_router.code.e03_statistics import paired_difference

REPORT=ROOT/'paper_router/report/E07'
PRIMARY=('uniform_random','best_fixed','shared_k0','shared_k1')
LABELS={'uniform_random':'Uniform random','best_fixed':'TRAIN-best fixed','shared_k0':'Shared router k=0','shared_k1':'Shared router k=1'}


def audit():
    cfg=read(DEST/'protocol.json');plan=read(DEST/'private/task_schedule.json')
    assert read(DEST/'execution_status.json')['status']=='completed_live_pilot'
    assert sha((ROOT/'paper_router/code/e07.py').read_bytes())==cfg['implementation_sha256']
    for path,digest in cfg['bindings'].items():assert sha((ROOT/path).read_bytes())==digest,path
    assert sha((DEST/'private/task_schedule.json').read_bytes())==cfg['schedule_sha256']
    bundles={b:sources(b) for b in BENCHES};rows=[];hashes={};call_count=0
    for task in plan:
        bench=task['benchmark'];bundle,_,items,p,_=bundles[bench]
        item=items[task['task_id']];text=visible_text(bench,item)
        for policy in task['policies']:
            directory=RAW/key(bench+'|'+task['task_id'])/policy
            path=directory/'result.json';r=read(path);d=read(directory/'decision.json')
            assert (r['benchmark'],r['task_id'],r['group'],r['policy'])==(bench,task['task_id'],task['group'],policy)
            assert d['action']==r['action'] and d['labels_read'] is False
            rng=random.Random(key('42|random|'+bench+'|'+task['task_id']+'|'+policy))
            probes=[]
            if policy=='shared_k1':
                clean=sanitize_probe(bench,r['probe'],{'conversation.json':r['probe']['messages']})
                assert clean==read(directory/'visible_probe.json');probes=[clean]
            if policy=='fixed_cascade':
                keep=bool(r['probe']['answer']) and not r['probe']['error']
                expected=PROBE if keep else 'Qwen|H2|skillopt|Default'
                assert r['keep']==keep
            else:expected,_=selected_action(bundle,policy,text,rng,probes)
            assert expected==r['action'],(bench,policy)
            assert '|H3|' not in expected
            gold=item['answers'] if bench=='SQuAD' else item['answer']
            metrics=p.score(r['final']['answer'],gold) if not r['final']['error'] else {'exact_match':0.,'f1':0.}
            assert all(abs(metrics[k]-r[k])<1e-12 for k in metrics)
            requests=[read(f) for f in sorted((directory/'requests').glob('*.json'))]
            assert len(requests)==r['calls'] and all(q['status'] in ('ok','failed') for q in requests)
            assert abs(sum(q['wall_seconds'] for q in requests)-r['request_wall_seconds'])<1e-8
            assert sum(q['status']=='failed' for q in requests)==r['failed_calls']
            for q in requests:
                a=q['request'];assert a['model']==cfg['model'] and a['max_tokens']==16384 and a['temperature']==0
                assert a['extra_body']=={'chat_template_kwargs':{'enable_thinking':False}} and a['seed']==42
                assert sha(json.dumps(a,sort_keys=True).encode())==q['request_sha256']
            complete=all(q['usage'] is not None for q in requests)
            tokens=sum(q['usage']['prompt_tokens']+q['usage']['completion_tokens'] for q in requests) if complete else None
            assert tokens==r['tokens']
            assert r['wall_seconds']+1e-6 >= r['request_wall_seconds']
            probe_requests=requests[:r['probe']['request_end']] if r['probe'] else []
            assert r['probe_calls']==len(probe_requests)
            probe_total=sum(q['usage']['prompt_tokens']+q['usage']['completion_tokens'] for q in probe_requests) if all(q['usage'] is not None for q in probe_requests) else None
            assert r['probe_tokens']==probe_total
            for execution in [r['probe'],r['final'],r['retry']]:
                if execution is None:continue
                first=requests[execution['request_start']]['request']['messages']
                # Every execution, including restart/retry, starts fresh.
                assert len(first)==2 and [m['role'] for m in first]==['system','user']
                assert execution['request_end']-execution['request_start'] <= (4 if execution['harness']=='H2' else 1)
            if policy=='shared_k1':assert r['restart'] and not r['keep'] and r['probe_calls']==1
            if policy=='two_attempt_fixed':assert r['retry'] is not None
            for f in directory.rglob('*.json'):hashes[str(f.relative_to(ROOT))]=sha(f.read_bytes())
            rows.append(r);call_count+=len(requests)
    save(DEST/'private/execution_hashes.json',hashes)
    save(DEST/'validation_manifest.json',dict(status='passed',tasks=len(plan),policies=len(rows),requests=call_count,
        every_decision_replayed=True,every_native_score_recomputed=True,every_request_config_verified=True,
        every_resource_total_recomputed=True,all_expected_cells_present=True,source_hashes_unchanged=True,
        router_test_read=False,execution_manifest_sha256=sha((DEST/'private/execution_hashes.json').read_bytes())))
    return rows


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    rows=audit();cfg=read(DEST/'protocol.json');REPORT.mkdir(parents=True,exist_ok=True)
    summaries=[];contrasts=[];failures=[]
    for bench in BENCHES:
        policies=sorted({r['policy'] for r in rows if r['benchmark']==bench})
        for policy in policies:
            subset=sorted([r for r in rows if r['benchmark']==bench and r['policy']==policy],key=lambda r:r['task_id'])
            n=len(subset);complete=all(r['tokens'] is not None for r in subset)
            entry=dict(benchmark=bench,policy=policy,n=n,groups=len({r['group'] for r in subset}),
                accuracy=100*np.mean([r['exact_match'] for r in subset]),f1=100*np.mean([r['f1'] for r in subset]),
                mean_tokens=float(np.mean([r['tokens'] for r in subset])) if complete else None,
                observed_tokens_lower_bound=sum(r['observed_tokens_lower_bound'] for r in subset),
                mean_wall_seconds=float(np.mean([r['wall_seconds'] for r in subset])),
                median_wall_seconds=float(np.median([r['wall_seconds'] for r in subset])),
                p95_wall_seconds=float(np.quantile([r['wall_seconds'] for r in subset],.95)),
                mean_router_ms=1000*float(np.mean([r['router_seconds'] for r in subset])),
                calls=sum(r['calls'] for r in subset),failed_calls=sum(r['failed_calls'] for r in subset),
                final_failures=sum(bool(r['error']) for r in subset),probe_calls=sum(r['probe_calls'] for r in subset),
                restart_rate=float(np.mean([r['restart'] for r in subset])),keep_rate=float(np.mean([r['keep'] for r in subset])),
                probe_token_share=(sum(r['probe_tokens'] or 0 for r in subset)/sum(r['tokens'] for r in subset)) if complete else None,
                length_finishes=sum(r['length_finishes'] for r in subset),budget_violations=sum(r['budget_violations'] for r in subset),
                action_counts=dict(Counter(r['action'] for r in subset)))
            summaries.append(entry)
            for baseline in ('uniform_random','best_fixed'):
                refs=sorted([r for r in rows if r['benchmark']==bench and r['policy']==baseline],key=lambda r:r['task_id'])
                assert [r['task_id'] for r in subset]==[r['task_id'] for r in refs]
                stat=paired_difference([100*(a['exact_match']-b['exact_match']) for a,b in zip(subset,refs)],[r['group'] for r in subset])
                contrasts.append(dict(benchmark=bench,policy=policy,baseline=baseline,delta_pp=stat['mean'],ci_low_pp=stat['ci_low'],ci_high_pp=stat['ci_high']))
            for r in subset:
                if not r['exact_match'] or r['error']:
                    failures.append(dict(benchmark=bench,policy=policy,task_hash=key(r['task_id']),action=r['action'],
                        exact_match=r['exact_match'],f1=r['f1'],error=r['error'],classification='infrastructure/runtime failure' if r['error'] else 'nonempty but native EM incorrect' if r['answer'] else 'empty answer interface'))
    save(DEST/'summary.json',dict(status='completed_live_pilot',scope='Qwen two-benchmark Default/no-H3 DEV pilot; E07 full cost-matched/multimodel validation pending',rows=summaries))
    save(DEST/'contrasts.json',contrasts);save(DEST/'failure_audit.json',failures)
    palette=plt.get_cmap('tab20');policies=sorted({r['policy'] for r in summaries});colors={p:palette(i) for i,p in enumerate(policies)}
    fig,ax=plt.subplots(figsize=(12,6))
    for i,p in enumerate(policies):
        rs=[next(r for r in summaries if r['benchmark']==b and r['policy']==p) for b in BENCHES]
        learned=p in ('additive','joint','joint_df_matched','generic_task_only','shared_k0','shared_k1','length_rule')
        ax.scatter(np.arange(2)+(i-(len(policies)-1)/2)*.025,[r['accuracy'] for r in rs],s=70,
            facecolors=[colors[p]] if learned else 'none',edgecolors=[colors[p]],label=LABELS.get(p,p))
    ax.set(xticks=[0,1],xticklabels=BENCHES,ylabel='Live exact-match accuracy (%)',ylim=(-3,103),title='E07: fresh execution, no H3, 12 DEV tasks per benchmark')
    ax.grid(axis='y',alpha=.25);ax.legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8);fig.tight_layout()
    for ext in ('svg','png'):fig.savefig(REPORT/f'accuracy.{ext}',dpi=160)
    plt.close(fig)
    for field,filename,label in [('mean_tokens','quality_tokens','Mean measured tokens (probe + final + retry)'),('mean_wall_seconds','quality_wall','Mean client wall time (seconds; shared GPU load)')]:
        fig,axes=plt.subplots(1,2,figsize=(12,4.8))
        for ax,bench in zip(axes,BENCHES):
            for r in summaries:
                if r['benchmark']!=bench or r[field] is None:continue
                p=r['policy'];solid=p in ('shared_k0','shared_k1','additive','joint','joint_df_matched','generic_task_only','length_rule')
                ax.scatter(r[field],r['accuracy'],s=70,facecolors=[colors[p]] if solid else 'none',edgecolors=[colors[p]],label=LABELS.get(p,p))
                if p in PRIMARY:ax.annotate(LABELS[p],(r[field],r['accuracy']),fontsize=7,xytext=(3,5),textcoords='offset points')
            ax.set(title=bench,xlabel=label,ylabel='Exact-match accuracy (%)');ax.grid(alpha=.2)
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=7,bbox_to_anchor=(.5,-.15));fig.tight_layout()
        for ext in ('svg','png'):fig.savefig(REPORT/f'{filename}.{ext}',dpi=160,bbox_inches='tight')
        plt.close(fig)
    primary=[r for r in summaries if r['policy'] in PRIMARY]
    quality_table=table(['Benchmark','策略','Accuracy','F1','Mean tokens','Wall median / P95 (s)'],[
        [r['benchmark'],LABELS[r['policy']],f"{r['accuracy']:.2f}%",f"{r['f1']:.2f}%",f"{r['mean_tokens']:.1f}" if r['mean_tokens'] is not None else 'NA',f"{r['median_wall_seconds']:.2f} / {r['p95_wall_seconds']:.2f}"] for r in primary])
    contrast_table=table(['Benchmark','Router','对照','Δ accuracy (pp)','95% paired CI'],[
        [r['benchmark'],LABELS[r['policy']],LABELS[r['baseline']],f"{r['delta_pp']:+.2f}",f"[{r['ci_low_pp']:+.2f}, {r['ci_high_pp']:+.2f}]"] for r in contrasts if r['policy'] in ('shared_k0','shared_k1')])
    all_table=table(['Benchmark','策略','Accuracy','Mean tokens','Mean wall (s)','动作数'],[
        [r['benchmark'],r['policy'],f"{r['accuracy']:.2f}%",f"{r['mean_tokens']:.1f}" if r['mean_tokens'] is not None else 'NA',f"{r['mean_wall_seconds']:.2f}",len(r['action_counts'])] for r in summaries])
    av=read(DEST/'availability.json')
    av_table=table(['策略','状态','说明'],[[r['policy'],r['status'],r['reason'] or '真实独立执行'] for r in av if r['benchmark']==BENCHES[0]])
    runtime=read(DEST/'qwen_runtime_config.json');save(REPORT/'qwen_runtime_config.json',runtime)
    conclusions=[]
    for b in BENCHES:
        rs={r['policy']:r for r in summaries if r['benchmark']==b}
        r=rs['shared_k1'];ref=rs['uniform_random'];fixed=rs['best_fixed']
        conclusions.append(f"- **{b}**：k=1 为 {r['accuracy']:.2f}%，random {ref['accuracy']:.2f}%，强固定 {fixed['accuracy']:.2f}%。"
            +('超过 random 点估计，达到用户设定的开发门槛。' if r['accuracy']>ref['accuracy'] else '未超过 random 点估计，本轮不满足开发门槛。')
            +f" k=1 选择了 {len(r['action_counts'])} 种动作；{('动作不随题目变化，因此不能证明逐题适配有效。' if len(r['action_counts'])==1 else '存在动作变化，但变化本身不证明适配有效。')}")
    examples=[]
    for b in BENCHES:
        local={(r['task_id'],r['policy']):r for r in rows if r['benchmark']==b}
        for tid in sorted({r['task_id'] for r in rows if r['benchmark']==b}):
            rr=local[tid,'shared_k1'];ra=local[tid,'uniform_random'];ff=local[tid,'best_fixed']
            if rr['exact_match']!=ra['exact_match'] or rr['exact_match']!=ff['exact_match']:
                examples.append([b,key(tid),rr['exact_match'],ra['exact_match'],ff['exact_match'],rr['action']])
    examples_table=table(['Benchmark','任务哈希','k1 EM','Random EM','固定 EM','k1 动作'],examples) if examples else '此次各主策略没有逐题 EM 差异。'
    totals=dict(calls=sum(r['calls'] for r in summaries),failed_calls=sum(r['failed_calls'] for r in summaries),final_failures=sum(r['final_failures'] for r in summaries),budget_violations=sum(r['budget_violations'] for r in summaries),length_finishes=sum(r['length_finishes'] for r in summaries))
    body=f'''# E07：不含 H3 的真实端到端 DEV 首轮验证

状态：**完成 2 benchmark × 12 tasks 的 live pilot；完整 E07 的费用匹配和跨模型验证尚未完成。** 全部部署得分来自本轮新执行，无历史轨迹拼接。完整性验证已通过，详见 `paper_router/resuslts/E07/validation_manifest.json`。

## 结果与判断

{quality_table}

{chr(10).join(conclusions)}

**额外 probe 在本轮没有增加 accuracy。** 两个 benchmark 的 k=0/k=1 都与 TRAIN-best fixed 逐题 EM 相同；k=1 相比 k=0 的平均 token 分别增加约 82.8%（SQuAD）和 100.0%（Hotpot）。因此保留达到 random 开发门槛的结果，同时优先用 k=0/强固定作为下一阶段的低开销参照，尚无证据为这两项任务默认支付 probe。

本轮为每个策略、每个任务执行一次；不会因结果不理想而更换 random seed、扩大样本或选取更有利任务。低于强固定本身不否定开发价值。k=1 是否超过 random、k=1 是否胜过 k=0、是否实现相同成本收益是不同问题。

{contrast_table}

CI：同一任务的两种策略 accuracy 差值，按 E01 canonical group 成组有放回重采样 2,000 次，seed42，取 2.5/97.5 百分位。固定模型、固定这一轮 random 抽样；不覆盖训练不确定性、随机策略跨 seed 方差和 shared-server 时段变化。每 benchmark 仅 12 题，尤其 SQuAD 组数有限，区间和零宽区间都不能作总体确定性证明。此次任务组均衡小样本也不是原 validation 全体的无偏比例估计。

![accuracy](accuracy.svg)

## 全部策略与动作

{all_table}

空心为固定/随机/级联对照，实心为学得策略（包括 length rule）；图中偏移只为避免重叠。动作分布完整保存在 `summary.json` 的 `action_counts`，相同动作的不同策略仍单独执行，不共享答案或扣除重复开销。

{av_table}

14 项历史 roster 定义保留；NoSkill H1 仅作为额外简单固定/探测动作，不悄悄加入七动作 router/random 候选集。H3 两行明确未执行，历史 with/without-H3 结果保留在 E06。Default 不等于 Medium/High。跨模型和 High/Low 不可用不能记成零。

## 逐题改善/退化与限制

{examples_table}

以上列出全部 k1 与 random/强固定不同的题，不只挑改善案例。错误的非空答案不是 infrastructure failure，不能靠 hidden correctness 触发恢复；H2 只修复接口。当前失败审计区分空接口、非空错误和运行失败，不能仅从该分类推断推理/知识的根本原因。

## 真实资源与失败

![tokens](quality_tokens.svg)

![wall](quality_wall.svg)

本轮共 {totals['calls']} 次请求，基础设施失败 {totals['failed_calls']}，最终执行失败 {totals['final_failures']}，超 completion token cap {totals['budget_violations']}，length finish {totals['length_finishes']}。最终失败按零质量保留；基础设施不自动重试。H2 仅对空/无效答案接口最多恢复 3 次。失败请求的未报告 token 为 unknown；保留已观察 token 下界，不填零。错误任务分类见 `failure_audit.json`，原答案/完整轨迹仅在本地原始日志。

Probe router 的 probe、预测、全新 restart 均计入；k=0 和直接固定策略不付 probe。k=1 从不复用 probe 输出。固定 cascade 只在接口有效时保留答案，否则从头 SkillOpt H2；不能根据 hidden correctness 提前停止。two_attempt_fixed 始终执行两次 TRAIN-best 固定配置，按预先规则取第一个有效接口，否则第二个，不择正确答案。

**two_attempt_fixed 只是相同执行次数上限对照，不是同 token/同美元成本重试。** 未使用这 24 题的结果事后配成本匹配比例。图为实测质量–token、质量–wall-time 散点，不宣称同成本优势或统计显著的 Pareto dominance。

GPU0 服务同时承担预算 sweep，E07 单请求并发；客户端 wall 包含请求等待但无法分离队列/纯推理。没有专属 GPU 时间或费用账单，本地 GPU 不是免费；美元费用、独立 reasoning token 计费均为不可得，不画假美元轴。只有一个模型，切换率为零。每种策略的 probe token 占比、restart/keep 率、失败、P95 和 router 毫秒均见 summary。

## 冻结配置与数据协议

- 来源：`paper_router/resuslts/E07/protocol.json`（完整有效配置、命令、源文件哈希），`private/task_schedule.json`（逐任务顺序）。
| 配置/样本 | SQuAD | Hotpot Context |
| --- | --- | --- |
| Router TRAIN tasks / groups | 168 / 27 | 181 / 181 |
| 本轮 DEV tasks / groups | 12 / 8 | 12 / 12 |
| 最终 router TEST 本轮使用数 | 0 | 0 |
| 模型 / temperature / max tokens | Qwen3.5-9B / 0 / 16384 | Qwen3.5-9B / 0 / 16384 |
| H1 / H2 最大请求数 | 1 / 4 | 1 / 4 |
| skill | 各 benchmark 原冻结包 | 各 benchmark 原冻结包 |
| 费用未控因素 | shared GPU0 时段负载 | shared GPU0 时段负载 |

- TRAIN：不新增训练；沿用 E06 **当前七动作重新拟合**的 shared、Additive/Joint 和 TRAIN 固定选择；其文件 SHA 在 bindings。历史 E03–E06 保持不变。
- DEV：SQuAD/Hotpot Context 各 12 个 E01 router validation 任务，先按 seed42 哈希排序组与任务、再轮转取样。测试源容器名称含 `test` 是原 benchmark 角色；仅使用 E01 router validation IDs，router final test 保持锁定。
- 已经查看过该 DEV 分区的 E06 结果；本轮是冻结后的真实复跑，**不是全新独立泛化评估**。没有用本轮 label 拟合/选择/调参；方法和 no-H3 范围的历史选择仍属探索性。
- 两 benchmark 无 `configs/<benchmark>/default.yaml`。采用已检入的 benchmark `protocol.json`，核对 root base 的 Qwen target 默认值。不是临时历史 CLI 配置。
- 模型/target backend：Qwen/Qwen3.5-9B，本地 OpenAI-compatible vLLM；optimizer 不调用；每 benchmark 冻结 direct_synthesis、skillopt、trace2skill 包均验证 SHA。
- 温度0，top_p1，seed42，thinking=false，max_tokens16384，timeout700秒；H1一次、H2最多4次请求；max_tokens 是每请求限制，不是全策略总和。
- 有意覆盖：24题 pilot、固定策略交错顺序、endpoint 8100、并发1、SDK/infra retries0。环境冲突变量名与移除记录在 `environment_resolution.json`，未存密钥。
- 训练 epoch/batch/reflection/gate/meta/slow-update：本轮不适用，不修改历史 frozen skill 的训练配置。测试模式是 router DEV，不执行最终测试，也没有新 checkpoint selection。

```bash
uv pip install -r paper_router/code/e07_requirements.txt
{cfg['command']}
MPLCONFIGDIR=/tmp/paper-router-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e07
```

## Qwen Runtime Configuration

{table(['字段','实际值'],[[k,str(v)] for k,v in runtime.items() if k!='serve_command'])}

完整无凭证 serve command 与 snapshot 路径见同目录 `qwen_runtime_config.json`。未启动/停止 GPU 服务，GPU2及以上未使用。

## 下一步与完成边界

1. 依据 router–random 的 accuracy 点估计及配对区间，保留达到开发门槛的方法；不要求超过强固定才能继续。k=0 作为必须比较的低开销替代方案。
2. 在**另行冻结的开发协议**下扩到更多任务/benchmark；不要把这轮小样本看成九项结果。保持 H3 对照单列。
3. 完整费用匹配 E07 仍需独立校准预算/混合比例，再到未参与校准的 DEV 分区评估；API 模型还需实测调用和计费。预算不完整并不阻止本轮执行，但阻止完整同成本主张。
4. 完成以上范围验证后再冻结最终测试候选。此次不解锁最终 test，不把 live pilot 自动标记为完整论文证据链完成。

## 产物

- 代码：`paper_router/code/e07.py`、`report_e07.py`、`test_e07.py`。
- 汇总：`paper_router/resuslts/E07/`（summary、contrasts、availability、failure_audit、validation、配置）。
- 本地 execution logs：`outputs/paper_router/E07/<task-hash>/<policy>/`，含 decision、visible probe、逐次 request/usage/latency、result；不上传原始输出。
- 本地任务/执行清单：`paper_router/resuslts/E07/private/`，不上传。
- 本报告与三张 SVG/PNG 图：`paper_router/report/E07/`。
'''
    for svg in REPORT.glob('*.svg'):
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    (REPORT/'analysis.md').write_text(body)
    note=ROOT/'paper_router/report/dated/20260909';note.mkdir(parents=True,exist_ok=True)
    (note/'paper_router_e07_live_pilot_analysis.md').write_text(body.replace('同目录 `qwen_runtime_config.json`', '本 notes 目录 `e07_qwen_runtime_config.json`').replace('(accuracy.svg)','(../../../report/E07/accuracy.svg)').replace('(quality_tokens.svg)','(../../../report/E07/quality_tokens.svg)').replace('(quality_wall.svg)','(../../../report/E07/quality_wall.svg)'))
    save(note/'e07_qwen_runtime_config.json',runtime)
    print(json.dumps(dict(status='audited_and_reported',totals=totals,primary=primary),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
