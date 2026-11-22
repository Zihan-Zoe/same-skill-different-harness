# Paper 1 root-cause localization

This code is the **internal** Paper 1 adapter. The separate, unmodified AgentRx source is pinned at `external/agent_diagnostics/AgentRx` by [`upstream_manifest.json`](upstream_manifest.json). It is an upstream reference and provides the `validate_ir` schema check. To restore that ignored external checkout, run `bash paper1_final_implenment/root_cause/fetch_external.sh` from the repository root. No Azure credentials, AgentRx package installation, or model calls are required.

Run:

```bash
uv run --no-project python -m unittest discover -s paper1_final_implenment/root_cause -p 'test_*.py' -v
uv run --no-project python paper1_final_implenment/root_cause/pilot.py
uv run --no-project python paper1_final_implenment/root_cause/batch.py
```

The pipeline follows the AgentRx separation of **trajectory IR → guarded checks → evidence-indexed violation log → critical-failure attribution**. It creates upstream-compatible `trajectory_id`, `instruction`, and `steps/substeps` IR for all nine Paper 1 benchmarks, then validates the IR with the pinned upstream `validate_ir` function. Local checks are deterministic and benchmark-specific. All output roots use the frozen Paper 1 eight-category taxonomy; the upstream 10-category taxonomy is never imported.

`pilot.py` deterministically selects eight failed executions spanning format errors, a failed `open`, a turn cap, a semantic unknown, UCSB procedure/state evaluator flags, and Spreadsheet execution/unknown cases. It writes full IR and violation evidence to `iclr_paper/eval/20260919/agentrx_pilot/results/pilot_records.json` (local only), plus a compact committed `pilot_summary.json` and an analysis report. Source paths and hashes are retained.

`batch.py` streams the frozen 718,848-execution ledger. It reads each failed execution from its expanded source file, validates its normalized IR, writes a compact compressed annotation row, and aggregates by benchmark and model. Successes are counted but never assigned a failure cause. The full row ledger is local-only at `iclr_paper/eval/20260919/agentrx_full/results/root_cause_annotations.jsonl.gz`; the JSON summary and Markdown report are reviewable. GPT-5.6 and Sonnet 5 source archives must first be expanded at the repository root, preserving their top-level directory names.

An observed violation is **not automatically a root cause**. Direct terminal caps, malformed required final answers, and failed executable artifacts can be localized; other logged violations remain candidates unless the prior v3 audit already provides an evidence-backed root. The batch retains v3 evidence labels separately from newly localized direct roots, and flags conflicts. SimpleQA answer-only hypotheses remain provisional. Search quality, reasoning, and many wrong answers cannot be causally diagnosed from the saved trace alone. Without human-adjudicated gold, the batch provides **no localization accuracy estimate**.

`agentrx_local_pilot.py` is a separate, exploratory **upstream AgentRx judge-stage** pilot using a local Qwen vLLM endpoint. It adapts the judge prompt to Paper 1's eight roots and supplies the deterministic Paper 1 violation log as context. It has **not** run AgentRx static/dynamic invariant generation or the full checker pipeline, so its predictions must not replace the v3 evidence labels. The eight-case comparison and local JSON paths are recorded in `iclr_paper/eval/20260919/agentrx_local_pilot/analysis.md`.

## Stratified unresolved-failure study

`agentrx_stratified.py` extends only the pinned upstream **judge stage** to a
weighted sample of the formerly unresolved population. It does not overwrite
the v3 evidence-backed labels. The frozen 8,000-row design covers benchmark ×
model × skill × harness × budget × failure-signature strata for Hotpot
FullWiki, Hotpot Context, LiveMath, and SQuAD.

The judge receives the saved trajectory, deterministic violations, and the
benchmark's checked-in reference/evaluator evidence. The reference establishes
the expected outcome; a semantic mismatch alone is explicitly ineligible for
`Evaluation/answer contract`. Per-row admissibility guards also enforce the
taxonomy definitions: factual recall is available only for open-retrieval
FullWiki, execution requires logged execution evidence, explicit abstention is
required for the abstention root, and `Undetermined` is always available. This
is still a model-assisted hypothesis, not human gold.

```bash
uv run --no-project python paper1_final_implenment/root_cause/agentrx_stratified.py sample
uv run --no-project python paper1_final_implenment/root_cause/agentrx_stratified.py run \
  --endpoints http://127.0.0.1:8100/v1,http://127.0.0.1:8101/v1
uv run --no-project python paper1_final_implenment/root_cause/agentrx_stratified.py retry-errors \
  --endpoints http://127.0.0.1:8100/v1,http://127.0.0.1:8101/v1
uv run --no-project python paper1_final_implenment/root_cause/agentrx_stratified_report.py
```

The run is resumable by `execution_id`. Terminal schema/context errors are
retried with a compact two-field output; pathological contexts are trimmed only
in that fallback and are flagged row by row. The report combines exact v3
counts with sampling-weighted AgentRx estimates, keeps privileged H4 separate,
uses task-cluster bootstrap intervals, and emits a 400-case queue whose status
remains `pending_human_review` until a researcher supplies adjudications.

`compile_all_benchmark_composition.py` joins the four weighted estimates to the
five frozen V3 inventories. It emits separate H0–H3, H4, and H0–H4 scopes, so
the paper-facing figure does not silently mix privileged H4 feedback into the
deployable inventory:

```bash
uv run --no-project python paper1_final_implenment/root_cause/compile_all_benchmark_composition.py \
  --weighted-summary iclr_paper/eval/20260920/agentrx_stratified/results/weighted_summary.json \
  --legacy-ledger iclr_paper/eval/20260919/agentrx_full/results/root_cause_annotations.jsonl.gz \
  --output-dir iclr_paper/eval/20260920/agentrx_stratified
```

## LiveMath exhaustive three-root audit

`livemath_three_root_audit.py` implements the benchmark-specific audit requested
for LiveMath. Because LiveMath is a mathematics multiple-choice benchmark, this
protocol admits only `Procedural`, `Reasoning`, and `State/grounding` as
mathematical roots. Saved runtime/request errors remain explicit exclusions.

The judge receives the problem and choices, reference choice, predicted label,
common answer contract, and saved assistant/tool trajectory. It does not receive
model, Skill, Harness, or Budget identity, and it excludes Skill/system prompt
text so that the label describes the task-level failure rather than compliance
with one particular Skill package. Exact duplicate evidence shares one
deterministic call and is expanded back to every execution afterward.

```bash
uv run --no-project python paper1_final_implenment/root_cause/livemath_three_root_audit.py prepare
uv run --no-project python paper1_final_implenment/root_cause/livemath_three_root_audit.py run \
  --endpoints http://127.0.0.1:8100/v1,http://127.0.0.1:8101/v1 \
  --concurrency 16
uv run --no-project python paper1_final_implenment/root_cause/livemath_three_root_audit.py retry-errors \
  --endpoints http://127.0.0.1:8100/v1,http://127.0.0.1:8101/v1
uv run --no-project python paper1_final_implenment/root_cause/livemath_three_root_audit.py expand
uv run --no-project python paper1_final_implenment/root_cause/livemath_three_root_audit.py report
```

The full run used eight local endpoints and assigned 27,113 execution rows from
18,018 unique evidence payloads. `trace_supported` means the saved trajectory
contains positive evidence for the label; `answer_only_hypothesis` remains a
forced model-assisted hypothesis and is not human gold. The committed report is
`iclr_paper/eval/20260920/livemath_three_root_audit/analysis.md`; full ledgers
stay local in the same result directory.

## Senior-researcher all-sample JSON export

`export_senior_root_cause_json.py` creates one standard JSON file with all
718,848 execution/sample rows. Each row keeps four root-cause layers separate:
strict evidence, V4 probable inference, the 8,000-row stratified AgentRx-style
judgment, and the exhaustive LiveMath three-root audit. Success rows remain in
the file with a `not_applicable` strict tier. Later model-assisted labels never
replace strict evidence.

```bash
uv run --no-project python paper1_final_implenment/root_cause/export_senior_root_cause_json.py
```

The local output is
`iclr_paper/paper1_senior_researcher_20260912/report/data/all_sample_root_cause_data.json`.
It is ignored by Git because it is a generated, large per-execution data file.

## Root-conditioned intervention replay

`randomized_intervention_replay.py` implements the small existing-result
experiment that replaces another full five-dimensional rerun. It fixes the
source at `Qwen3.5-9B + NoSkill + H1 + Medium + repeat 1`, freezes each source
failure's root and a metadata-only arm assignment, and only then joins one of
five existing targets: same-configuration repeat 2, Trace2Skill, H2, High, or
GPT-5.6. BigCode and H4 are excluded. A separate source-success cohort estimates
regression because a failure-only cohort cannot contain `1→0` transitions.

The primary interaction test asks whether root changes the assigned
intervention's rescue effect after controlling `benchmark × intervention`.
Pairwise links require positive HC3 lower bounds, BH `q<.05`, and support from
at least two benchmarks before they can be called solid. The complete matched
response surface is retained only as a sensitivity analysis. This is a
retrospective randomized replay with zero new model calls, not a prospective
randomized trial.

```bash
UV_CACHE_DIR=/tmp/paper1-root-replay-uv \
MPLCONFIGDIR=/tmp/paper1-root-replay-mpl \
uv run --no-sync python -m paper1_final_implenment.root_cause.randomized_intervention_replay

UV_CACHE_DIR=/tmp/paper1-root-replay-uv \
uv run --no-sync python -m paper1_final_implenment.root_cause.validate_randomized_intervention_replay
```

The report, plots, summary tables, and validation manifest are under
`iclr_paper/eval/20260922/root_cause_randomized_intervention_replay/`. The
per-task frozen assignment ledger is generated in that directory but stays
local and is excluded from Git; the committed aggregates contain no task text.

## Root-aligned intervention contrast

`root_aligned_intervention_contrast.py` freezes an eight-root semantic mapping
to four intervention axes before loading existing target outcomes. It produces
the paired `source → non-aligned mean → root-aligned action` bar plot and an
expanded all-action figure. Results are averaged within benchmark and then
benchmark-equal averaged; the compact paired signal cannot override the stricter
randomized replay gate. The task-level ledger stays local and ignored, while
aggregate tables, figures, protocol, results, and validation are stored under
`iclr_paper/eval/20260922/root_aligned_intervention_contrast/`.

```bash
UV_CACHE_DIR=/tmp/paper1-root-aligned-uv \
MPLCONFIGDIR=/tmp/paper1-root-aligned-mpl \
uv run --no-sync python -m paper1_final_implenment.root_cause.root_aligned_intervention_contrast

UV_CACHE_DIR=/tmp/paper1-root-aligned-uv \
uv run --no-sync python -m paper1_final_implenment.root_cause.validate_root_aligned_intervention_contrast
```
