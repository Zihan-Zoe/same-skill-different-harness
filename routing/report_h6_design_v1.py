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
    text='''# H6: RL + self-evolving harness

**The H6 executor, online updates, source-only evolution/rollback, snapshot freezing and constraint tests are implemented; real benchmark rollouts have not been run yet. H6 performance/tokens for all four models x nine benchmarks are NA.**

## Difference between H5 and H6

| Method | Per-task dynamic decision | What training changes | Current result |
|---|---|---|---|
| H5 | keep H1 or restart H0/H2/H3 | Selection policy over existing harnesses | Historical replay done for four models x nine benchmarks |
| H6 | keep / repair / reflect / restart | Decision policy, plus repair instruction, recovery count, reflection switch, extra-call cap | Implemented; real scores for the new pipeline await rollout |

Changes to `HarnessSpec` propagate to the primitive adapter: for example, switching general repair to a repair instruction targeting visible runtime errors, or allowing one outcome-blind critique before the subsequent repair. Each new spec is a different execution pipeline, and its quality must be evaluated with actual model calls.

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

## Implemented learning and evolution

1. The RL policy uses 12 structural features currently visible, such as task/output length, runtime errors, format flags, step, remaining resources and past operations, to choose `keep / repair / reflect / restart`. The task text is also passed to the actual executor model; the current RL features are not semantic embeddings.
2. `update_from_feedback` only accepts completed `source_train` episodes. Each chosen decision updates a linear action-value estimate with the episode's terminal return; this is episodic contextual-bandit / Monte Carlo credit assignment, not PPO or LLM weight fine-tuning, and it does not claim to estimate the causal contribution of each step.
3. `propose_mutations` uses only allowlisted source runtime summaries. Rules may propose switching among general/runtime/format repair templates, 0-3 recoveries, toggling reflection, and changing the extra-call cap; all remain bound by the frozen overall resource cap.
4. `evolve_source_round` runs real source TRAIN and source validation rollouts for both the incumbent and the candidate; canonical groups must be disjoint. A candidate is promoted only if the same quality-token utility strictly improves; otherwise it rolls back. Model, skill, dataset and hard budget caps cannot be swapped via the spec.
5. Each round outputs frozen policy/spec/config/version SHAs; the DEV/TEST stages neither update weights nor produce or select new specs. Without a real independent evaluation, performance in the snapshot is always null.

Rejecting promotion means rejecting the candidate spec: the original spec is kept, but the policy updated on this round's source TRAIN is still saved as a new version. The input snapshot is not rewritten; this does not mean the whole policy automatically reverts to pre-training weights when the spec is not promoted.

The current reward is defined as `native quality − token_penalty × full_run_tokens / max_total_tokens`. The first stage uses a pre-fixed `token_penalty=0` to test performance first; the cost-sensitive stage must fix the coefficient within the source protocol and then evaluate independently. The most favorable coefficient must not be chosen based on already-seen DEV.

## Execution and billing boundaries

- The adapter executes only one meterable target call at a time. Before the call it provides a conservative input-token upper bound, and the executor clips the completion cap according to the remaining total budget. Each call's actual input/output tokens, time, status and fixed identity are written to a receipt.
- Repairs, reflections, failed calls and discarded restarts are all billed. A critique produced by reflection is never passed off as the final answer.
- Failed calls with known usage record their real cost; failures that return no usage after sending use the reserved cap as an explicit estimate and mark cost_complete as false, which cannot pass as measured cost or be used for source promotion.
- `initial_h1` is the first metered H1-style generation primitive, **not an adaptation of all nine native H1 runners**. Tool-based benchmarks must expose each subsequent model call and public tool feedback to the adapter one at a time; a hidden multi-call callback must not bypass metering and the policy.
- The new pipeline needs re-qualification of tasks, skills, tool permissions, graders, termination rules and recovery semantics. H4's hidden grading feedback does not enter executor observations.

## Configuration and running

Code: [h6_evolving_harness.py](../../../code/h6_evolving_harness.py). Tests: [test_h6_evolving_harness.py](../../../code/test_h6_evolving_harness.py).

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

The above is the Python API integration; `actual_metered_adapter` must implement real execution and cannot be given old H0-H4 score tables. Without a model API, benchmark adapter, source reward or complete configuration, no new scores are produced.

| Config | Requirement |
|---|---|
| model_id / benchmark / dataset_id / skill_sha256 | Frozen before calls; receipt and task verified on every call |
| max_completion_tokens | Resolved from the checked-in default YAML/native protocol and inherited config |
| max_total_tokens / max_total_calls | Explicit whole-pipeline caps; cannot be inferred from per-call max_tokens |
| Initial spec | general repair; 1 recovery; reflection=false; at most 2 extra calls, never exceeding the overall cap |
| source split / seed | Groups within E01 TRAIN; seed42; E01 DEV/TEST not used for promotion |
| online RL update | External feedback after source_train completes |
| Version promotion | Strict improvement of the same fixed utility on source validation |

### Qwen Runtime Configuration

| Parameter | Current status |
|---|---|
| New target runtime | Not started |
| model / revision / serve command | To be recorded by the real adapter from the resolved benchmark configuration |
| Temperature / thinking / token caps | Resolved from checked-in defaults and saved before new calls; not run this round |
| optimizer LLM / GPU | Not called / no new GPU job started |

Currently there are only implementation and tests, with no measured model configuration to copy from a run config. The machine protocol explicitly records `new_benchmark_rollouts=0`, and no fictitious configuration is filled in for processes that were not run.

## Implementation validation

All 41 joint tests pass, 15 of them for H6, covering budget reservation, failure billing, visible-input boundaries, source partitions, frozen versions, spec promotion, duplicate-feedback prevention and rejection of modified records. Before a feedback update, the episode hash, per-call ledger and derived features are verified; non-finite rewards or penalties are rejected, and policy parameters are updated in one step only after all checks pass. An independent review confirmed these constraints hold.

These tests use a deterministic adapter to verify the execution and training protocol and cannot replace quality comparisons with real models. Validation records are in [implementation_validation.json](../../../resuslts/H6/self_evolving_v1/implementation_validation.json).

## Result status for four models x nine benchmarks

| Benchmark | Qwen H6 | Sonnet 4.6 H6 | Sonnet 5 H6 | GPT-5.6 H6 |
|---|---|---|---|---|
'''
    text+='\n'.join(f'| {b} | NA | NA | NA | NA |' for b in BENCHMARKS)
    text+='''

NA = needs_new_rollout. Historical H0-H5 DEV tables are in the [H5 report](../../H5/online_bandit_v1/analysis.md) and provide background reference only; a formal H6 comparison should run paired baselines under uniform new execution conditions. H5 scores must not be copied into H6.

The next step is to complete a real metered adapter for the first benchmark, fix the overall call/token cap, source reward and source train/validation partition, run qualification, and then run source training of a frozen H6 version and an independent DEV comparison. Validate the adaptation and cost ledger first, then expand to four models x nine benchmarks.

Protocol and status: [protocol.json](../../../resuslts/H6/self_evolving_v1/protocol.json), [36-cell availability](../../../resuslts/H6/self_evolving_v1/availability.json).
'''
    (REPORT/'analysis.md').write_text(text)
    save(REPORT/'qwen_runtime_config.json',dict(mode='not_launched',new_target_calls=0,
        effective_runtime=None,reason='requires real benchmark adapter and explicit resolved configuration'))
    print('H6 implementation protocol saved; all 36 benchmark measurements remain unavailable.')


if __name__=='__main__':main()
