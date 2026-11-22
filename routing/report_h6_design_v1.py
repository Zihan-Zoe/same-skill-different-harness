"""Publish H6's implemented protocol and explicit unmeasured rollout matrix."""
from dataclasses import asdict
import json

from paper_router.code.paths import ROOT, RESULTS_DIR, REPORT_DIR
from paper_router.code.routing_study_inputs import BENCHMARKS, MODELS, save
from paper_router.code.h6_evolving_harness import HarnessSpec, PRIMITIVES, REPAIR_PROMPTS, SCHEMA

OUT=RESULTS_DIR/'H6/self_evolving_v1'
REPORT=REPORT_DIR/'H6/self_evolving_v1'


def main():
    protocol=dict(schema=SCHEMA,status='implementation_tested_needs_new_rollout',
        models=list(MODELS),benchmarks=list(BENCHMARKS),
        initial_spec=asdict(HarnessSpec()),primitives=list(PRIMITIVES),
        repair_templates=REPAIR_PROMPTS,
        rl='online linear action-value estimates; selected episode decisions updated from externally supplied completed episode return',
        credit='same undiscounted episode return for selected decisions; not causal per-step gain attribution',
        evolution='bounded source-runtime-triggered spec mutations, real source train/validation calls, strict net-reward promotion',
        reward='native quality - fixed token_penalty * total_tokens/max_total_tokens',
        first_stage_token_penalty=0.,seed=42,split_seed=42,
        config='resolve checked-in benchmark defaults/inheritance and explicit whole-run token/call caps before any live call',
        budget='Default/native benchmark setting; independent from SkillRetrievalHigh',
        global_caps='required; not supplied implicitly by max_completion_tokens',
        online_feedback='source_train only; source validation, DEV and TEST policy frozen',
        test='E01 TEST remains locked; no new TEST or DEV model calls have occurred',
        source_adapter='actual single-target-call adapter required; multi-call native tools must expose each call',
        no_matrix_substitution=True,new_benchmark_rollouts=0,
        comparisons=['H0','H1','H2','H3','H4 diagnostic','H5','H6'],
        required_measurements=['native_quality','all_call_input_output_tokens','call_count','latency',
            'failed_calls','visible_trajectory','policy_spec_hash','resolved_config_hash','canonical_group'])
    save(OUT/'protocol.json',protocol)
    save(OUT/'availability.json',[dict(model=m,benchmark=b,performance=None,mean_tokens=None,
        status='needs_new_rollout',reason='new harness primitive/spec graph not represented by historical H0-H4 outputs')
        for m in MODELS for b in BENCHMARKS])
    REPORT.mkdir(parents=True,exist_ok=True)
    text='''# H6：RL + self-evolving harness

**H6 执行器、在线更新、source-only 演化/回退、快照冻结及约束测试已实现；真实 benchmark rollout 尚未执行。四模型九 benchmark 的 H6 performance/token 均为 NA。**

## H5 与 H6 的区别

| 方法 | 每题动态决策 | 训练阶段改变什么 | 当前结果 |
|---|---|---|---|
| H5 | keep H1 或 restart H0/H2/H3 | 已有 harness 的选择策略 | 已完成四模型九 benchmark 的历史回放 |
| H6 | keep / repair / reflect / restart | 决策策略，以及修复指令、恢复次数、反思开关、额外调用上限 | 实现完成，真实新流程分数待 rollout |

`HarnessSpec` 的变化会传到 primitive adapter：例如将 general repair 改成面向可见 runtime error 的修复指令，或者允许一次 outcome-blind critique，再执行后续修复。每个新 spec 是不同的执行流程，质量需要通过实际模型调用评估。

```mermaid
flowchart LR
    T[Task] --> C[Metered initial generation]
    C --> O[Visible runtime state]
    O --> P[RL policy]
    P --> K[Keep]
    P --> R[Repair / Reflect / Restart]
    R --> O
    K --> A[Final answer]
    A --> F[External source-training feedback]
    F --> U[Policy update]
    U --> M[Bounded harness mutations]
    M --> V[Disjoint source validation]
    V --> S[Promote or roll back]
    S --> Z[Freeze version for DEV]
```

## 已实现的学习和演化

1. RL policy 使用当前可见的 task/output 长度、运行错误、格式标志、步骤、剩余资源和历史操作等 12 个结构特征，选择 `keep / repair / reflect / restart`。任务文本同时传给实际执行模型；当前 RL 特征不是语义 embedding。
2. `update_from_feedback` 只接受完成后的 `source_train` episode。每个已选决策用该 episode 的终局回报更新线性 action-value estimate；这是 episodic contextual-bandit / Monte Carlo credit assignment，不是 PPO 或 LLM 权重微调，也不声称估计了每一步的因果贡献。
3. `propose_mutations` 仅使用 allowlisted source runtime summaries。规则可以提出 general/runtime/format 修复模板切换、0–3 次恢复、反思开关、额外调用上限变更；始终受已冻结的整体资源上限约束。
4. `evolve_source_round` 对 incumbent 和候选分别执行真实 source TRAIN 与 source validation rollout；canonical groups 必须互斥。相同 quality–token utility 严格提高才晋升，否则回退。模型、skill、dataset、预算硬上限不能随 spec 偷换。
5. 每轮输出冻结的 policy/spec/config/version SHA；DEV/TEST 阶段既不更新权重，也不产生或挑选新 spec。未经真实独立评估，快照中的 performance 始终是 null。

拒绝晋升指拒绝候选 spec：沿用原 spec，但本轮 source TRAIN 更新后的 policy 仍会保存为新版本。输入快照不被改写；这不表示未通过 spec 晋升时整个 policy 自动恢复到训练前权重。

当前 reward 定义为 `native quality − token_penalty × full_run_tokens / max_total_tokens`。第一阶段使用预先固定的 `token_penalty=0` 先检验 performance；成本敏感阶段需在 source 协议内固定系数后独立评价。不能根据已看到的 DEV 选择最有利的系数。

## 执行与计费边界

- Adapter 每次只执行一个可计量 target call。调用前提供保守 input-token 上界，执行器据剩余总预算裁剪 completion cap。每次调用的真实 input/output token、时间、状态和固定身份写入 receipt。
- 修复、反思、失败调用和被丢弃的重启全部计费。反思得到的 critique 不直接冒充最终答案。
- 已知用量的失败调用记录真实成本；发送后未返回用量的失败采用预留上限作为显式估计，并将 cost_complete 标成 false，不能冒充实测成本或用于 source 晋升。
- `initial_h1` 是计量后的首个 H1-style generation primitive，**不是已经适配完九个原生 H1 runner**。工具型 benchmark 必须把后续模型调用和公开工具反馈逐次暴露给 adapter；不能用一个隐藏多调用 callback 绕过计量和 policy。
- 新流程需要重新资格核对任务、skill、工具权限、评分器、终止规则以及恢复语义。H4 的隐藏评分反馈不进入执行器观察。

## 配置与运行

代码：[h6_evolving_harness.py](../../../code/h6_evolving_harness.py)。测试：[test_h6_evolving_harness.py](../../../code/test_h6_evolving_harness.py)。

```python
resolved = resolve_config(resolved_benchmark_defaults, explicit_overrides)
policy = LinUCB()
snapshot = freeze_snapshot(policy, HarnessSpec(), resolved)
trained = evolve_source_round(
    snapshot, source_train_tasks, source_validation_tasks,
    actual_metered_adapter, independent_source_grader, resolved,
    token_penalty=0.0,
)
dump(trained, "frozen_h6.json")
dev_episode = execute_frozen(trained, dev_task, actual_metered_adapter)
```

以上为 Python API 接入方式，`actual_metered_adapter` 必须实现真实运行，不能传入旧 H0–H4 得分表。未提供模型 API、benchmark adapter、source reward 或完整配置时，不会产生新分数。

| 配置 | 要求 |
|---|---|
| model_id / benchmark / dataset_id / skill_sha256 | 调用前冻结；receipt 与 task 均逐次核验 |
| max_completion_tokens | 从 checked-in default YAML/原生协议及继承配置解析 |
| max_total_tokens / max_total_calls | 明确的全流程上限；不能从单次 max_tokens 推断 |
| 初始 spec | general repair；1 recovery；reflection=false；最多 2 次额外调用，且不超过整体 cap |
| source split / seed | E01 TRAIN 内部分组；seed42；E01 DEV/TEST 不参与晋升 |
| online RL 更新 | source_train 完成后的外部反馈 |
| 版本晋升 | source validation 上相同固定 utility 严格提高 |

### Qwen Runtime Configuration

| 参数 | 当前状态 |
|---|---|
| 新 target runtime | 未启动 |
| model / revision / serve command | 等真实 adapter 从 resolved benchmark configuration 记录 |
| 温度 / thinking / token caps | 新调用前按 checked-in 默认解析并保存；本轮未执行 |
| optimizer LLM / GPU | 未调用 / 未启动新 GPU 任务 |

当前只有实现与测试，没有可以从运行 config 复制的实测模型配置。机器协议明确记录 `new_benchmark_rollouts=0`，不给未执行的过程填入虚构配置。

## 实现验证

联合测试共 41 项通过，其中 H6 有 15 项，覆盖预算预留、失败计费、可见输入边界、source 分区、冻结版本、spec 晋升、反馈防重复和修改后记录拒绝。反馈更新前会核验 episode 哈希、逐调用账本和派生特征；非有限 reward 或 penalty 会被拒绝，策略参数只在全部检查通过后一次性更新。独立复核确认这些约束成立。

这些测试使用确定性 adapter，验证执行与训练协议，不能替代真实模型的质量比较。验证记录见 [implementation_validation.json](../../../resuslts/H6/self_evolving_v1/implementation_validation.json)。

## 四模型九 benchmark 的结果状态

| Benchmark | Qwen H6 | Sonnet 4.6 H6 | Sonnet 5 H6 | GPT-5.6 H6 |
|---|---|---|---|---|
'''
    text+='\n'.join(f'| {b} | NA | NA | NA | NA |' for b in BENCHMARKS)
    text+='''

NA = needs_new_rollout。H0–H5 的历史 DEV 表见 [H5 报告](../../H5/online_bandit_v1/analysis.md)，只能提供背景参照；H6 的正式比较应在统一新执行条件下配对跑基线。不得把 H5 分数复制进 H6。

下一步是完成首个 benchmark 的真实 metered adapter，固定整体调用/token cap、source reward 和 source train/validation 分区，进行 qualification，再运行一个冻结 H6 版本的 source 训练和独立 DEV 比较。先验证适配与成本账本，再扩展到四模型九 benchmark。

协议与状态：[protocol.json](../../../resuslts/H6/self_evolving_v1/protocol.json)、[36-cell availability](../../../resuslts/H6/self_evolving_v1/availability.json)。
'''
    (REPORT/'analysis.md').write_text(text)
    save(REPORT/'qwen_runtime_config.json',dict(mode='not_launched',new_target_calls=0,
        effective_runtime=None,reason='requires real benchmark adapter and explicit resolved configuration'))
    print('H6 implementation protocol saved; all 36 benchmark measurements remain unavailable.')


if __name__=='__main__':main()
