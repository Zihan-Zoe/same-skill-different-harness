# UCSB SOPBench Common Harness

This protocol evaluates four fixed arms—No Skill, Direct-Synthesis, SkillOpt,
and Trace2Skill—through one shared SOPBench runtime. A skill arm injects one
frozen domain package on every task. There is no task-conditioned retrieval or
routing, and method-specific code cannot alter execution or evaluation.

## Harnesses

| Harness | Intervention | Tier |
|---|---|---|
| H0 Minimal | Direct fixed-package injection; one native full-tool attempt | Primary |
| H1 Interface | H0 plus a standardized skill-package/invocation contract | Primary |
| H2 Execution | H1 plus native runtime-error feedback and up to three bounded recoveries | Primary |
| H3 Reflection | Branch from H2; one outcome-blind trajectory reflection and clean-state replay, with H2 fallback | Primary |
| H4 Oracle | Branch from H2; one redacted official-evaluator diagnostic and clean-state replay; no H3 reflection | Diagnostic |

Telemetry is collected in every harness as backend-only measurement, not a
causal treatment. It is never converted into a model-visible `Completed` /
`Remaining` state summary. H2 changes model-visible execution only through
native runtime/tool errors and bounded recovery; it does not instruct the model
to track actions. H3 never receives official evaluator outcomes. H4 may
reveal only failed criterion names/booleans, never oracle graphs, expected tool
arguments, expected database states, or gold values.

## Frozen Runtime

- Data: `data/ucsb_sop280_split` (70 train / 35 method-val / 175 locked test).
- Runtime: `data/ucsb_sop_official_runtime`.
- Official settings: full tools, prompt environment, full constraints,
  structured descriptions, no tool shuffling, 20 tool turns.
- Every attempt starts from a deep copy of `initial_database`. Reflection/oracle
  replay must reset again; it cannot continue from the first attempt's state.
- The official directed-graph evaluator is authoritative. Primary success is
  the conjunction of valid tool calls, no constraint violation, final database
  match, correct target-action outcome, and directed-graph satisfaction.

## Qualification and Freeze

Use a held-out subset of the 35 method-val tasks for H0–H4 code/interface
qualification only. Do not tune from performance. Freeze prompts, feedback
redaction, reset behavior, evaluator hash, budgets, and telemetry schema before
opening the 175-task test split. H4 remains diagnostic and is never included in
the primary H0–H3 estimate.

The machine-readable contract is in `protocol.json`; `contract.py` validates
the H2 branching and no-retrieval invariants at import time.
