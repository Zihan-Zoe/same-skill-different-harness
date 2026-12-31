# Which Failure Does an Intervention Repair? When Agent Interventions Help, and Where Self-Evolving Skills Stall

[![Project Page](https://img.shields.io/badge/Project%20Page-Live-5A3FE0?style=for-the-badge)](https://zihan-zoe.github.io/same-skill-different-harness/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.29290-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.29290)
[![Dataset](https://img.shields.io/badge/Hugging%20Face-718K%20Ledger-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/Zihan-Zoe/same-skill-different-harness)
[![IAB 2026 Video](https://img.shields.io/badge/NeurIPS%202026%20IAB-Video-0F766E?style=for-the-badge)](https://zihan-zoe.github.io/v/iab2026/)
[![IAB 2026 Poster](https://img.shields.io/badge/NeurIPS%202026%20IAB-Poster%20PDF-1F5AA6?style=for-the-badge)](https://zihan-zoe.github.io/p/iab2026/poster.pdf)
[![License](https://img.shields.io/badge/License-MIT-4B5563?style=for-the-badge)](LICENSE)

**Zihan Jin**, **Gaoyuan Du**, **Jiate Li**, **Dongze Ye**, **Shawn Li**, **Yue Zhao**, and **Defu Cao**  
*University of Southern California & Amazon*

A shorter version, *The Same Skill, a Different Harness: Tracing Where Agent Recovery Breaks*, was presented at the **NeurIPS 2026 Workshop on Interpreting Agent Behavior (IAB)** ([Project Page](https://zihan-zoe.github.io/same-skill-different-harness/#iab-workshop) · [Video](https://zihan-zoe.github.io/v/iab2026/) · [Poster (PDF)](https://zihan-zoe.github.io/p/iab2026/poster.pdf)).

<p align="center">
  <a href="https://zihan-zoe.github.io/same-skill-different-harness/">
    <img src="docs/assets/overview_three_findings.png" alt="Overview of Core Findings" width="100%">
  </a>
</p>

**Data:** the instance-level execution ledger (scores, tokens, and cost), root-cause labels, frozen skills, and split manifests are on Hugging Face at <https://huggingface.co/datasets/Zihan-Zoe/same-skill-different-harness>.

Code for a matched factorial study of agent interventions: the base **model** (M), the **skill** (S), the execution **harness** (H0–H3), and the inference **budget** (B), evaluated on the same task instances so that each intervention is changed one axis at a time.

The study covers 8 main benchmarks (SpreadsheetBench, LiveMathematicianBench, UCSB SOPBench, Amazon SOP, SimpleQA, SQuAD, HotpotQA Context, HotpotQA FullWiki) plus BigCodeBench-Hard, 4 models (Qwen3.5-9B served locally with vLLM; Claude Sonnet 4.6, Claude Sonnet 5, and GPT-5.6-sol through their APIs), 4 skill conditions (NoSkill, a one-shot self-generated Direct skill, SkillOpt, Trace2Skill), 4 harness levels at the default budget, and 3 budgets, with 3 repeats per cell.

This repository contains code, configurations, split identifiers, and the frozen skill artifacts. It does **not** contain benchmark payloads, gold answers, model outputs, or trajectories. The per-execution results and root-cause labels are in the Hugging Face dataset linked above.

## Layout

```
same-skill-different-harness/
├── README.md
├── LICENSE
├── benchmarks/           # per-benchmark protocols: task loading, harness H0–H3, budgets, rollout, evaluator
├── benchmark_selection/  # shared environment adapters, model backends, evaluator utilities
├── skills/
│   ├── construction/     # Direct, SkillOpt, Trace2Skill construction, gates, freezing, configs, initial skills
│   └── frozen/           # frozen skill artifacts evaluated in the paper + SHA256SUMS
├── root_cause/           # trajectory normalization, evidence extraction, root-cause labeling, judge prompts
├── routing/              # direct and recovery routing (Stage A predictors, Stage B replay, oracles)
├── launch/               # Qwen3.5-9B main matrix and budget sweep; launch/api/ for the API models
├── data/                 # splits/ (identifiers only), scripts/ (split rebuilding), DATA.md (sources)
└── external/             # third-party code with its original license (external/README.md)
```

| Path | Contents |
|---|---|
| `benchmarks/` | One package per benchmark (`SpreadsheetBench`, `LiveMathematicianBench`, `SOPBench`, `AmazonSOPBench`, `SimpleQA`, `SQuAD`, `HotpotQA` with its Context and FullWiki views, `BigCodeBench`). Each `paper1_final/<protocol>/__main__` runs the protocol phases: S0 materialize, S1 import and hash skills, S2/S3 qualification, S4 locked test, S9 budget sweep. |
| `benchmark_selection/` | Shared environment adapters, model backends, and evaluator utilities imported by the protocols. |
| `skills/construction/` | Construction of the Direct, SkillOpt, and Trace2Skill skills by Qwen3.5-9B on the training split, method-validation gates, freezing, configs, and initial skills. |
| `skills/frozen/` | The frozen skill artifacts, with `SHA256SUMS`; see `skills/frozen/README.md`. |
| `root_cause/` | The eight-category root-cause labeling (AgentRx-inspired), judge prompts and schemas, and the root-aligned intervention contrast. |
| `routing/` | Routing experiments. |
| `launch/` | vLLM serving and cell scheduling for the Qwen3.5-9B main matrix and budget sweep; `launch/api/` holds the provider bridges, run scripts, and budget sweep for the API models (`launch/api/RUN_PIPELINE.md`). |
| `data/` | Split identifiers (`data/splits/`), split-rebuilding scripts (`data/scripts/`), and benchmark sources and versions (`data/DATA.md`). |
| `external/` | Third-party code used by the study; see `external/README.md`. |

## Setup

```bash
uv venv .venv --python python3.10
uv pip install -e .
cp .env.example .env    # fill in your own provider endpoints and keys; never commit .env
set -a; source .env; set +a
```

Serve Qwen3.5-9B with vLLM (see `launch/serve_paper1_qwen35_9b*.sh`; set `MODEL_DIR` and `VLLM_BIN`). Run commands from the repository root with both the root and `benchmarks/` on `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD:$PWD/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
```

Paths in the scripts are relative to the repository root.

## Reproducing the study

1. **Data.** Download each benchmark from the source listed in `data/DATA.md` and rebuild the frozen splits with the scripts in `data/scripts/`. The split identifiers in `data/splits/` let you verify that the rebuilt splits match ours.
2. **Skills.** Use the frozen skills in `skills/frozen/` (verify with `cd skills/frozen && sha256sum -c SHA256SUMS`), or rebuild them with `skills/construction/` (seed 42, Qwen3.5-9B, training and method-validation splits only).
3. **Main matrix (Qwen3.5-9B).** `launch/schedule_paper1_s4_extension_matrix.py` schedules the Default-budget cells (4 skills × H0–H3 × 3 repeats) per benchmark; `launch/schedule_paper1_budget_sweep.py` runs the Low/Medium/High sweep.
4. **API models.** Follow `launch/api/RUN_PIPELINE.md`; the same frozen skills, harness prompts, budgets, and evaluators are used without modification.
5. **Root causes and routing.** `root_cause/` labels the failed NoSkill+H1+Medium source executions and computes the root-aligned contrasts; `routing/` contains the routing experiments.

Decoding defaults: seed 42, temperature 0, thinking disabled for Qwen3.5-9B, maximum 16,384 output tokens.

## License

Code written for this project is released under the MIT License (`LICENSE`). Third-party code under `external/` keeps its own license.

## Citation

```bibtex
@misc{jin2026whichfailure,
  title         = {Which Failure Does an Intervention Repair? When Agent Interventions Help, and Where Self-Evolving Skills Stall},
  author        = {Jin, Zihan and Du, Gaoyuan and Li, Jiate and Ye, Dongze and Li, Shawn and Zhao, Yue and Cao, Defu},
  year          = {2026},
  eprint        = {2611.29290},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.29290}
}

@inproceedings{jin2026sameskill,
  title     = {The Same Skill, a Different Harness: Tracing Where Agent Recovery Breaks},
  author    = {Jin, Zihan and Du, Gaoyuan and Li, Jiate and Ye, Dongze and Cao, Defu},
  booktitle = {NeurIPS 2026 Workshop on Interpreting Agent Behavior (IAB)},
  year      = {2026},
  url       = {https://zihan-zoe.github.io/same-skill-different-harness/}
}
```
