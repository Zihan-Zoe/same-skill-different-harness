# The Bitter Lessons of Agent Engineering: Intervention, Self-Evolution, and What Actually Transfers Across Agent Stacks

Anonymous code release, benchmark protocols, split manifests, and frozen skill artifacts for our matched factorial study of language-agent interventions across **718,848 unique trajectories** (898,560 nominal runs).

## Overview

Agent interventions—skills, execution harnesses, outcome-blind reflection, extra compute budgets, and self-evolving prompts—are routinely credited with a single average score gain under one fixed stack. We vary **one intervention axis at a time** on identical task instances and repeats across a matched five-axis factorial matrix (`T × M × S × H × B`):

- **Tasks (`T`, 9 benchmarks / 1,872 test instances):**
  - *Primary cross-model matrix (8 benchmarks, 1,829 instances):* SpreadsheetBench (280), LiveMathematicianBench (124), UCSB SOPBench (175), Amazon SOP (50), SimpleQA (300), SQuAD v1.1 (300), HotpotQA Context (300), and HotpotQA FullWiki (300).
  - *Single-model recovery diagnostics (1 benchmark, 43 instances):* BigCodeBench-Hard (excluded from primary cross-model tables to preserve strict evaluator comparability across models, and used only in single-model Qwen3.5-9B recovery diagnostics).
- **Models (`M`, 4 backbones):** Qwen3.5-9B (served locally via vLLM; also the main-matrix skill constructor) and three frontier API targets—Claude Sonnet 4.6, Claude Sonnet 5, and GPT-5.6-sol.
- **Skills (`S`, 4 conditions):** `NoSkill`, one-shot `Direct` synthesis, rollout-optimized `SkillOpt`, and trajectory-distilled `Trace2Skill` (behind a validation gate against a 17–85 word human seed). All main-matrix skills are frozen by SHA-256 hash before evaluation and transferred unchanged across models.
- **Harnesses (`H`, 4 progressive outcome-blind levels):**
  | Level | Added outcome-blind mechanism |
  |---|---|
  | **H0 (Minimal)** | Benchmark prompt (+ skill when present) |
  | **H1 (Interface)** | + Standardized answer/tool interface & legal-action rules |
  | **H2 (Execution)** | + Execution errors/observations fed back (up to 3 retries) |
  | **H3 (Reflection)** | + One outcome-blind revision of the response/trajectory |
- **Budgets (`B`, 3 ceilings):** Low (4,096 tokens / 3 turns / 120 s), Medium (16,384 / 30 / 360 s), and High (32,768 / 60 / 720 s), crossed with H1 and H2 across three repeats at temperature 0.

## Four Bitter Lessons

| Lesson | Key Empirical Anchor | Engineering Principle |
|---|---|---|
| **L1. The Portability Illusion** | Qwen-built `SkillOpt` drops GPT-5.6-sol `62.0% → 13.6%` on Hotpot Context (`12.2%` at H2/H3); harnesses absorb skill gains in `18/96` cells; pairwise interactions lift LOO-R² `0.729 → 0.812` (`p = 0.0078`). | Validate every skill per `(model, harness)` pair; re-test against `NoSkill` on upgrades and drop regressions. |
| **L2. The Prompt-Wrapper Tax** | `H0 → H1` and `H1 → H2` are near-free in median tokens (`+2%`, `+0%`, zero drops ≥ 5 pts), whereas `Direct`, `SkillOpt`, and `H3` reflection roughly double tokens (`+94%–106%`) and hurt about as often as helping. | Put schemas, answer contracts, and retries in code (harness); reserve skills for silent semantic preconditions. |
| **L3. The Silent-Failure Wall** | H2 rescues signaled vs. silent failures at `76.9%/63.5%` vs. `1.3%/1.8%` (SQuAD / Hotpot Context); `89%` of post-H2 failures emit no error signal; `59.7%` of single-axis comparisons remain unsolved. | Do not equate retries with reliability; verify failures emit actionable signals before adding retry loops. |
| **L4. The Closed-Loop Ceiling** | `Trace2Skill` fails to beat its 17–85 word human seed on `5/7` benchmarks, learns shortcuts (LiveMath `+60.3 / -9.0`, `+195%` tokens), and cannot invent missing facts (SimpleQA `6.3%` own-data vs. `60.0%–72.0%` with retrieval). | Judge self-evolved artifacts by gain-per-token against a short human baseline, check generalization, and add external retrieval for missing facts. |

**Positive deployment case (Appendix C):** Under the 89% silent-failure wall, per-task routers and signal cascades underperform fixed stacks, whereas a **20-task benchmark-level labeled pilot** achieves Pareto gains across all three frontier API models (e.g., `57.4` vs. `53.5` for GPT-5.6-sol at `36%` lower cost).

## Repository Layout

This repository contains code, protocol configurations, split identifiers, and frozen skill artifacts. It does **not** redistribute copyrighted benchmark payloads, gold answers, or raw model trajectories; the full instance-level execution ledger (scores, tokens, cost) and frozen root-cause labels are released via the companion dataset archive.

```text
.
├── README.md
├── LICENSE
├── pyproject.toml
├── .env.example
├── benchmarks/           # Per-benchmark protocols: loaders, harnesses H0–H3, budgets, evaluators
├── benchmark_selection/  # Shared environment adapters, model backends, evaluator utilities
├── skills/
│   ├── construction/     # Direct, SkillOpt, Trace2Skill construction, gates, configs, human seeds
│   └── frozen/           # Frozen SHA-256 skill artifacts evaluated in the paper + SHA256SUMS
├── root_cause/           # Trajectory IR normalization, 8-category root-cause labeling, validation & contrasts
├── routing/              # Offline direct/recovery routing replays, signal cascades, and 20-task pilot analysis
├── launch/               # Qwen3.5-9B vLLM serving & scheduling; launch/api/ for frontier API models
├── data/                 # splits/ (frozen UIDs & manifests), scripts/ (split builders), DATA.md (upstream sources)
└── external/             # Third-party reference code with upstream licenses (see external/README.md)
```

| Path | Paper Section | Contents |
|---|---|---|
| `benchmarks/` | Sec. 2–3, App. E | One package per benchmark (`SpreadsheetBench`, `LiveMathematicianBench`, `SOPBench`, `AmazonSOPBench`, `SimpleQA`, `SQuAD`, `HotpotQA`, `BigCodeBench`). Each protocol runs phases `S0` (materialize), `S1` (import/hash skills), `S2/S3` (qualification & freeze), `S4` (locked test), and `S9` (budget sweep). |
| `benchmark_selection/` | Sec. 2, App. E | Shared environment adapters, model backends, and evaluator utilities imported by the benchmark protocols. |
| `skills/construction/` | Sec. 2, Sec. 5, App. E.3 | Construction of `Direct`, `SkillOpt`, and `Trace2Skill` skills on training splits, method-validation gates, freezing scripts, configs, and 17–85 word human initial skills. |
| `skills/frozen/` | Sec. 2–5, App. A, App. E.3 | Exact byte-frozen skill artifacts evaluated across all models, with `SHA256SUMS` (see `skills/frozen/README.md`). |
| `root_cause/` | Sec. 4, App. F.3–F.4 | Eight-category root-cause taxonomy (AgentRx-inspired), judge prompts, independent-judge/author validation, and frozen root-aligned contrasts. |
| `routing/` | Sec. 6, App. C, App. F.5 | Direct and H1-probe recovery routers (Stage A predictors, Stage B full-chain replays, oracles), per-task signal cascades, and 20-task benchmark-pilot replays. |
| `launch/` | Sec. 2, App. E | Local vLLM serving and matrix/budget schedulers for Qwen3.5-9B; `launch/api/` contains API provider bridges and scripts for Claude Sonnet 4.6, Claude Sonnet 5, and GPT-5.6-sol (`launch/api/RUN_PIPELINE.md`). |
| `data/` | Sec. 2, App. A, App. E.1 | Frozen split UIDs/manifests (`data/splits/`), deterministic seed-42 split builders (`data/scripts/`), and upstream benchmark versions (`data/DATA.md`). |
| `external/` | App. E | Pinned third-party dependencies with original licenses (`external/README.md`). |

## Setup

```bash
uv venv .venv --python python3.10
uv pip install -e .
cp .env.example .env    # configure provider endpoints and API keys; never commit .env
set -a; source .env; set +a
```

Run commands from the repository root with both the repository root and `benchmarks/` on `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD:$PWD/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
```

For local Qwen3.5-9B serving with vLLM, configure `MODEL_DIR` and `VLLM_BIN` and see `launch/serve_paper1_qwen35_9b*.sh`. For frontier API bundle scripts under `launch/api/*/run_scripts/`, set `CROSS_MODEL_BUNDLE_DIR`, `SPREADSHEET_BUNDLE_DIR`, and (optionally) `REPORT_OUT_DIR` to your local workspace directories.

## Reproducing the Study

1. **Benchmark splits (`data/`).** Download each benchmark from the exact upstream version listed in `data/DATA.md` and rebuild the deterministic seed-42 splits with `data/scripts/`. Verify exact UID membership against the manifests in `data/splits/`.
2. **Frozen skill artifacts (`skills/`).** Verify the exact evaluated skill packages with:
   ```bash
   (cd skills/frozen && sha256sum -c SHA256SUMS)
   ```
   Or reconstruct skills from scratch on training/method-validation splits using `skills/construction/` (seed 42).
3. **Main factorial matrix & budget sweep — Qwen3.5-9B (`launch/`).**
   - Default-budget matrix (`4 skills × H0–H3 × 3 repeats`): `launch/schedule_paper1_s4_extension_matrix.py`
   - Low/Medium/High budget sweep (`H1/H2 × 3 budgets × 3 repeats`): `launch/schedule_paper1_budget_sweep.py`
4. **Frontier API targets (`launch/api/`).** Follow `launch/api/RUN_PIPELINE.md` to evaluate Claude Sonnet 4.6, Claude Sonnet 5, and GPT-5.6-sol using the identical frozen skills, harness prompts, budget caps, and native evaluators.
5. **Root-cause diagnosis & recovery analyses (`root_cause/`).** Run trajectory IR normalization, frozen pre-outcome root labeling on `NoSkill + H1 + Medium` failures, validation audits, and root-aligned contrasts (see `root_cause/README.md`).
6. **Routing & benchmark-pilot replays (`routing/`).** Reproduce offline probe-free text routers, H1-probe recovery routers, per-task signal cascades, and the 20-task labeled benchmark pilot.

**Decoding defaults:** `seed = 42`, `temperature = 0`, thinking disabled for Qwen3.5-9B, default max output tokens `16,384`.

## License

Code authored for this study is released under the MIT License (`LICENSE`). Third-party code under `external/` retains its respective upstream license (see `external/README.md`).
