#!/usr/bin/env python3
"""Compute directly comparable root-cause sensitivities and appendix Shapley values."""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
LEDGER = REPO / "iclr_paper/eval/20260919/agentrx_full/results/root_cause_annotations.jsonl.gz"
LIVEMATH = REPO / "iclr_paper/eval/20260920/livemath_three_root_audit/results/execution_judgments.jsonl.gz"
OUT = REPO / "iclr_paper/eval/20260920/root_cause_standardized_sensitivity"

MODELS = ("Qwen3.5-9B", "Sonnet 4.6", "Sonnet 5", "GPT-5.6")
ALT_SKILLS = ("Direct", "SkillOpt", "Trace2Skill")
PLAYERS = ("skill", "harness", "budget", "model")
ROOTS = (
    "procedural",
    "reasoning_planning",
    "execution_tool",
    "state_grounding",
    "horizon_termination",
    "factual_knowledge_recall",
    "unjustified_abstention_calibration",
    "evaluation_answer_contract",
    "undetermined",
)
ROOT_LABELS = {
    "procedural": "Procedural",
    "reasoning_planning": "Reasoning",
    "execution_tool": "Execution/tool",
    "state_grounding": "State/grounding",
    "horizon_termination": "Horizon/termination",
    "factual_knowledge_recall": "Factual knowledge/recall",
    "unjustified_abstention_calibration": "Abstention/calibration",
    "evaluation_answer_contract": "Evaluation/answer contract",
    "undetermined": "Undetermined",
}
PLAYER_LABELS = {
    "skill": "Skill",
    "harness": "Harness",
    "budget": "Budget",
    "model": "Model",
}
BOOTSTRAPS = 2_000
BOOTSTRAP_SEED = 42
EXCLUDED_BENCHMARKS = {"Amazon", "BigCode"}
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-paper1-sensitivity")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def load_livemath_roots() -> dict[str, dict]:
    result = {}
    for row in read_jsonl_gz(LIVEMATH):
        if row["evidence_status"] == "runtime_excluded":
            root = "execution_tool"
        else:
            root = row["best_root"]
            if root == "reasoning":
                root = "reasoning_planning"
        result[row["execution_id"]] = {
            "root": root,
            "evidence_status": row["evidence_status"],
        }
    return result


def root_for_source(row: dict, livemath: dict[str, dict]) -> tuple[str, str]:
    if row["benchmark"] == "LiveMath":
        item = livemath[row["execution_id"]]
        return item["root"], f"livemath:{item['evidence_status']}"
    if row.get("primary_root"):
        return row["primary_root"], f"agentrx_full:{row['root_tier']}"
    if row.get("provisional_root"):
        return row["provisional_root"], "v3:provisional_answer"
    return "undetermined", "agentrx_full:undetermined"


def score_key(row: dict) -> tuple:
    return (
        row["benchmark"],
        str(row["task_id"]),
        row["model"],
        row["skill"],
        row["harness"],
        row["budget"],
        int(row["repeat"]),
    )


def action_choices(source_model: str, coalition: int) -> tuple[tuple[str, ...], ...]:
    active = {PLAYERS[index] for index in range(len(PLAYERS)) if coalition & (1 << index)}
    return (
        ALT_SKILLS if "skill" in active else ("NoSkill",),
        ("H2",) if "harness" in active else ("H1",),
        ("High",) if "budget" in active else ("Medium",),
        tuple(model for model in MODELS if model != source_model) if "model" in active else (source_model,),
    )


def coalition_value(scores: dict[tuple, float], source: dict, coalition: int) -> float:
    skills, harnesses, budgets, models = action_choices(source["model"], coalition)
    values = []
    for skill, harness, budget, model in itertools.product(skills, harnesses, budgets, models):
        key = (
            source["benchmark"], str(source["task_id"]), model,
            skill, harness, budget, 1,
        )
        if key not in scores:
            raise KeyError(f"missing factorial cell: {key}")
        values.append(scores[key])
    return float(np.mean(values))


def shapley_values(values: dict[int, float]) -> dict[str, float]:
    n = len(PLAYERS)
    denom = math.factorial(n)
    result = {}
    for index, player in enumerate(PLAYERS):
        bit = 1 << index
        value = 0.0
        for coalition in range(1 << n):
            if coalition & bit:
                continue
            size = coalition.bit_count()
            weight = math.factorial(size) * math.factorial(n - size - 1) / denom
            value += weight * (values[coalition | bit] - values[coalition])
        result[player] = 100.0 * value
    return result


def build_records() -> tuple[list[dict], dict]:
    livemath = load_livemath_roots()
    scores: dict[tuple, float] = {}
    sources = []
    for row in read_jsonl_gz(LEDGER):
        if row["benchmark"] in EXCLUDED_BENCHMARKS or int(row["repeat"]) != 1:
            continue
        scores[score_key(row)] = float(row["score"])
        if (
            row["skill"] == "NoSkill"
            and row["harness"] == "H1"
            and row["budget"] == "Medium"
            and float(row["score"]) < 1.0
        ):
            sources.append(row)
    if len(sources) != 3_826:
        raise RuntimeError(f"unexpected source failures: {len(sources)}")

    records = []
    evidence = Counter()
    missing = 0
    max_efficiency_error = 0.0
    for source in sources:
        root, root_basis = root_for_source(source, livemath)
        if root not in ROOTS:
            raise RuntimeError(f"unknown root: {root}")
        evidence[root_basis] += 1
        try:
            values = {mask: coalition_value(scores, source, mask) for mask in range(1 << len(PLAYERS))}
        except KeyError:
            missing += 1
            raise
        base = values[0]
        sensitivity = {
            player: 100.0 * (values[1 << index] - base)
            for index, player in enumerate(PLAYERS)
        }
        shapley = shapley_values(values)
        full_gain = 100.0 * (values[(1 << len(PLAYERS)) - 1] - base)
        efficiency_error = abs(sum(shapley.values()) - full_gain)
        max_efficiency_error = max(max_efficiency_error, efficiency_error)
        records.append({
            "execution_id": source["execution_id"],
            "benchmark": source["benchmark"],
            "task_id": str(source["task_id"]),
            "source_model": source["model"],
            "root": root,
            "root_basis": root_basis,
            "source_score": base,
            "sensitivity_pp": sensitivity,
            "shapley_pp": shapley,
            "full_policy_gain_pp": full_gain,
            "coalition_values": {str(mask): values[mask] for mask in values},
        })
    audit = {
        "source_failures": len(records),
        "missing_factorial_source_rows": missing,
        "required_factorial_cells_per_source": 4 * 4 * 2 * 2,
        "max_shapley_efficiency_error_pp": max_efficiency_error,
        "root_basis_counts": dict(evidence),
        "root_counts": dict(Counter(row["root"] for row in records)),
        "benchmark_counts": dict(Counter(row["benchmark"] for row in records)),
        "source_model_counts": dict(Counter(row["source_model"] for row in records)),
    }
    return records, audit


def standardized_value(records: list[dict], metric: str, player: str) -> float:
    by_benchmark_model: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in records:
        by_benchmark_model[row["benchmark"]][row["source_model"]].append(row[metric][player])
    benchmark_means = []
    for models in by_benchmark_model.values():
        model_means = [float(np.mean(values)) for values in models.values() if values]
        if model_means:
            benchmark_means.append(float(np.mean(model_means)))
    return float(np.mean(benchmark_means)) if benchmark_means else float("nan")


def bootstrap_root(records: list[dict], metric: str, seed: int) -> np.ndarray:
    """Benchmark-stratified task-cluster bootstrap, paired across interventions."""
    rng = random.Random(seed)
    clusters: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in records:
        clusters[row["benchmark"]][row["task_id"]].append(row)
    samples = np.full((BOOTSTRAPS, len(PLAYERS)), np.nan, dtype=float)
    for bootstrap in range(BOOTSTRAPS):
        benchmark_vectors = []
        for benchmark, task_clusters in clusters.items():
            task_ids = list(task_clusters)
            draws = [rng.choice(task_ids) for _ in task_ids]
            model_values: dict[str, list[list[float]]] = defaultdict(list)
            for task_id in draws:
                for row in task_clusters[task_id]:
                    model_values[row["source_model"]].append([row[metric][player] for player in PLAYERS])
            per_model = [np.mean(np.asarray(values, dtype=float), axis=0) for values in model_values.values() if values]
            if per_model:
                benchmark_vectors.append(np.mean(np.stack(per_model), axis=0))
        if benchmark_vectors:
            samples[bootstrap] = np.mean(np.stack(benchmark_vectors), axis=0)
    return samples


def summarize(records: list[dict], metric: str, seed_offset: int) -> tuple[list[dict], dict]:
    rows = []
    bootstrap_cache = {}
    contrasts = {}
    for root_index, root in enumerate(ROOTS):
        subset = [row for row in records if row["root"] == root]
        point = np.asarray([standardized_value(subset, metric, player) for player in PLAYERS])
        if subset:
            samples = bootstrap_root(subset, metric, BOOTSTRAP_SEED + seed_offset + root_index)
            bootstrap_cache[root] = samples
        else:
            samples = np.full((BOOTSTRAPS, len(PLAYERS)), np.nan)
        unique_tasks = len({(row["benchmark"], row["task_id"]) for row in subset})
        supported = len(subset) >= 20 and unique_tasks >= 20
        cells = {}
        for index, player in enumerate(PLAYERS):
            valid = samples[:, index][np.isfinite(samples[:, index])]
            lo, hi = (float(np.quantile(valid, 0.025)), float(np.quantile(valid, 0.975))) if valid.size else (None, None)
            cells[player] = {
                "value_pp": float(point[index]) if np.isfinite(point[index]) else None,
                "ci95_low_pp": lo,
                "ci95_high_pp": hi,
                "ci_interpretable": supported,
            }
        summary_row = {
            "root": root,
            "label": ROOT_LABELS[root],
            "source_failures": len(subset),
            "unique_tasks": unique_tasks,
            "benchmark_support": sorted({row["benchmark"] for row in subset}),
            "benchmark_model_cells": len({(row["benchmark"], row["source_model"]) for row in subset}),
            "values": cells,
        }
        if metric == "shapley_pp":
            total_samples = np.sum(samples, axis=1)
            valid_total = total_samples[np.isfinite(total_samples)]
            total_lo, total_hi = (
                float(np.quantile(valid_total, 0.025)),
                float(np.quantile(valid_total, 0.975)),
            ) if valid_total.size else (None, None)
            summary_row["full_ensemble_gain"] = {
                "value_pp": float(np.sum(point)),
                "ci95_low_pp": total_lo,
                "ci95_high_pp": total_hi,
                "ci_interpretable": supported,
            }
        rows.append(summary_row)

        root_contrasts = {}
        for left_index, left in enumerate(PLAYERS):
            for right_index in range(left_index + 1, len(PLAYERS)):
                right = PLAYERS[right_index]
                diff = samples[:, left_index] - samples[:, right_index]
                valid = diff[np.isfinite(diff)]
                lo, hi = (float(np.quantile(valid, 0.025)), float(np.quantile(valid, 0.975))) if valid.size else (None, None)
                root_contrasts[f"{left}_minus_{right}"] = {
                    "value_pp": float(point[left_index] - point[right_index]),
                    "ci95_low_pp": lo,
                    "ci95_high_pp": hi,
                    "ci_interpretable": supported,
                }
        contrasts[root] = root_contrasts
    return rows, contrasts


def fmt_cell(cell: dict, supported: bool) -> str:
    if cell["value_pp"] is None:
        return "—"
    marker = "†" if not supported else ""
    return f"{cell['value_pp']:+.2f}{marker} [{cell['ci95_low_pp']:+.2f}, {cell['ci95_high_pp']:+.2f}]"


def render_table(rows: list[dict], *, include_full_gain: bool = False) -> list[str]:
    extra_header = " | Full ensemble gain" if include_full_gain else ""
    extra_align = " | ---:" if include_full_gain else ""
    lines = [
        f"| Root cause | Failures | Skill | Harness | Budget | Model{extra_header} |",
        f"| --- | ---: | ---: | ---: | ---: | ---:{extra_align} |",
    ]
    for row in rows:
        supported = row["values"]["skill"]["ci_interpretable"]
        values = [fmt_cell(row["values"][player], supported) for player in PLAYERS]
        numeric = [row["values"][player]["value_pp"] for player in PLAYERS]
        if supported and any(value is not None for value in numeric):
            best = max(value for value in numeric if value is not None)
            for index, value in enumerate(numeric):
                if value == best:
                    values[index] = f"**{values[index]}**"
        extra = ""
        if include_full_gain:
            extra = " | " + fmt_cell(row["full_ensemble_gain"], supported)
        lines.append(f"| {row['label']} | {row['source_failures']:,} | " + " | ".join(values) + extra + " |")
    return lines


def strongest_contrast_lines(rows: list[dict], contrasts: dict) -> list[str]:
    lines = ["### Direct within-root comparison: strongest versus second strongest", ""]
    for row in rows:
        ordered = sorted(
            PLAYERS,
            key=lambda player: row["values"][player]["value_pp"],
            reverse=True,
        )
        best, second = ordered[:2]
        forward = f"{best}_minus_{second}"
        if forward in contrasts[row["root"]]:
            item = contrasts[row["root"]][forward]
            value, lo, hi = item["value_pp"], item["ci95_low_pp"], item["ci95_high_pp"]
        else:
            item = contrasts[row["root"]][f"{second}_minus_{best}"]
            value, lo, hi = -item["value_pp"], -item["ci95_high_pp"], -item["ci95_low_pp"]
        status = "descriptive only" if not item["ci_interpretable"] else (
            "paired CI excludes zero" if lo > 0 else "paired CI includes zero"
        )
        lines.append(
            f"- {row['label']}: {PLAYER_LABELS[best]} exceeds {PLAYER_LABELS[second]} by "
            f"{value:+.2f} pp [{lo:+.2f}, {hi:+.2f}]; {status}."
        )
    lines.append("")
    return lines


def write_task_records(records: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / "task_level_values.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def plot_heatmap(rows: list[dict], path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    matrix = np.asarray([
        [row["values"][player]["value_pp"] for player in PLAYERS]
        for row in rows
    ], dtype=float)
    finite = np.abs(matrix[np.isfinite(matrix)])
    limit = max(float(np.quantile(finite, 0.95)) if finite.size else 1.0, 1.0)
    fig, ax = plt.subplots(figsize=(9.0, 6.2))
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(PLAYERS)), [PLAYER_LABELS[player] for player in PLAYERS])
    ax.set_yticks(
        range(len(rows)),
        ["Undetermined" if row["root"] == "undetermined" else row["label"] for row in rows],
    )
    for y, row in enumerate(rows):
        for x, player in enumerate(PLAYERS):
            value = row["values"][player]["value_pp"]
            marker = "†" if not row["values"][player]["ci_interpretable"] else ""
            ax.text(x, y, f"{value:+.1f}{marker}", ha="center", va="center", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("Intervention dimension")
    ax.set_ylabel("Source root cause")
    colorbar = fig.colorbar(image, ax=ax, shrink=0.84)
    colorbar.set_label("Performance-point contribution")
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )


def write_report(
    main_rows: list[dict],
    main_contrasts: dict,
    shapley_rows: list[dict],
    audit: dict,
) -> None:
    lines = [
        "# Root-cause intervention sensitivity and Shapley appendix",
        "",
        "## Frozen analysis protocol",
        "",
        f"The common source cohort is all failed executions from the four models at `NoSkill + H1 + Medium + repeat 1`; Amazon, BigCode, and H4 are excluded. There are {audit['source_failures']:,} source failures. Every source task has the complete 64-cell factorial subset required here: four models × four skills × H1/H2 × Medium/High.",
        "",
        "The four intervention policies are fixed before looking at outcomes:",
        "",
        "- Skill: uniform over Direct, SkillOpt, and Trace2Skill; model/H1/Medium fixed.",
        "- Harness: H2; source model/NoSkill/Medium fixed.",
        "- Budget: High; source model/NoSkill/H1/Medium fixed, so the estimand is strictly Medium→High.",
        "- Model: uniform over the other three models; NoSkill/H1/Medium fixed.",
        "",
        "These are stochastic policy estimands, not per-task observed maxima.",
        "",
        "## Main table — standardized intervention sensitivity",
        "",
        "For source execution $i$, intervention dimension $J$, and its fixed non-baseline action set $\\mathcal A_{iJ}$:",
        "",
        "$$",
        "\\bar Y_{iJ}=\\frac{1}{|\\mathcal A_{iJ}|}\\sum_{a\\in\\mathcal A_{iJ}}Y_i(a),",
        "\\qquad",
        "d_{iJ}=100\\left(\\bar Y_{iJ}-Y_i(a_0)\\right).",
        "$$",
        "",
        "For root cause $k$, first average $d_{iJ}$ within each source-model cell of a benchmark, then average models within that benchmark, and finally average benchmarks:",
        "",
        "$$",
        "\\operatorname{Sens}^{\\mathrm{std}}_{kJ}",
        "=\\frac{1}{|\\mathcal B_k|}\\sum_{b\\in\\mathcal B_k}",
        "\\frac{1}{|\\mathcal M_{kb}|}\\sum_{m\\in\\mathcal M_{kb}}",
        "\\frac{1}{n_{kbm}}\\sum_{i:C_i=k,b_i=b,m_i=m}d_{iJ}.",
        "$$",
        "",
        "All cells are performance-point changes on the same source executions. Within a Root Cause row, every intervention uses the same tasks, source score, benchmark/model weights, and averaging operator. Uniform averaging prevents dimensions with more candidate actions from receiving an automatic observed-maximum advantage. Therefore Skill, Harness, Budget, and Model values in the same row are directly comparable as expected quality gains under the four stated policies. This comparison does not include token, latency, or monetary cost.",
        "",
        "Values are standardized performance-point gain with 95% benchmark-stratified task-cluster bootstrap intervals (2,000 replicates). `†` marks fewer than 20 source failures or unique tasks; its interval is descriptive only.",
        "",
    ]
    lines += render_table(main_rows)
    lines += [
        "",
        "![Standardized sensitivity heatmap](standardized_sensitivity.svg)",
        "",
        "Pairwise intervention contrasts use the same paired bootstrap draws and are saved in `results.json`; they should be used when testing whether two columns differ, rather than comparing marginal CI overlap.",
        "",
    ]
    lines += strongest_contrast_lines(main_rows, main_contrasts)
    lines += [
        "## Appendix table — Shapley allocation of the full intervention ensemble",
        "",
        "Let $N=\\{S,H,B,M\\}$ and let $v_i(C)$ be the uniform mean performance when dimensions in coalition $C$ use their non-baseline action policies and the remaining dimensions stay at the source configuration. For player $J$:",
        "",
        "$$",
        "\\phi_{iJ}=\\sum_{C\\subseteq N\\setminus\\{J\\}}",
        "\\frac{|C|!(|N|-|C|-1)!}{|N|!}",
        "\\left[v_i(C\\cup\\{J\\})-v_i(C)\\right].",
        "$$",
        "",
        "The table applies the same benchmark/model standardization to $100\\phi_{iJ}$. The four Shapley entries sum to the standardized gain of the full uniform intervention ensemble over the source policy, up to numerical precision.",
        "",
    ]
    lines += render_table(shapley_rows, include_full_gain=True)
    lines += [
        "",
        "![Shapley allocation heatmap](shapley_allocation.svg)",
        "",
        "Shapley is appendix-only because it answers how the full joint gain is allocated across dimensions after averaging all coalition orders. It is not the isolated response to one intervention, and its allocation depends on the declared action distributions. Here it is identifiable without response-surface imputation only because the restricted H1/H2 factorial subset is complete.",
        "",
        "## Evidence and interpretation limits",
        "",
        "- Root cause is diagnosed on the source failure before target outcomes are read.",
        "- Factual knowledge/recall and Abstention/calibration include provisional answer-level labels; LiveMath includes trace-supported and answer-only three-root judgments.",
        "- Standardization is over each root cause's observed benchmark/model support. It enables direct within-row intervention comparison, but does not create root-cause support in benchmarks where that root is absent.",
        "- Model is a categorical family switch, not an ordered capability dose.",
        "- These are paired empirical response-surface estimands, not randomized causal effects.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "UV_CACHE_DIR=/tmp/uv-cache-sensitivity uv run --no-project python paper1_final_implenment/root_cause/compute_standardized_sensitivity_shapley.py",
        "```",
        "",
        f"Maximum per-execution Shapley efficiency error: `{audit['max_shapley_efficiency_error_pp']:.3e}` performance points.",
        "",
    ]
    (OUT / "analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records, audit = build_records()
    main_rows, main_contrasts = summarize(records, "sensitivity_pp", seed_offset=0)
    shapley_rows, shapley_contrasts = summarize(records, "shapley_pp", seed_offset=10_000)
    payload = {
        "schema_version": "1.0",
        "title": "Root-cause standardized intervention sensitivity and Shapley appendix",
        "source_protocol": "four models; NoSkill + H1 + Medium + repeat 1; source score < 1; Amazon, BigCode, and H4 excluded",
        "excluded_benchmarks": sorted(EXCLUDED_BENCHMARKS),
        "performance_unit": "percentage points on benchmark-native [0,1] score",
        "action_policies": {
            "skill": {"distribution": "uniform", "actions": list(ALT_SKILLS)},
            "harness": {"distribution": "deterministic", "actions": ["H2"]},
            "budget": {"distribution": "deterministic", "source": "Medium", "actions": ["High"], "estimand": "Medium to High"},
            "model": {"distribution": "uniform", "actions": "the other three named models for each source model"},
        },
        "standardization": "equal benchmark weight; within benchmark equal observed source-model-cell weight; within cell equal execution weight",
        "uncertainty": {
            "method": "benchmark-stratified task-cluster bootstrap, paired across intervention columns",
            "replicates": BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
            "small_support_rule": "CI descriptive when source failures or unique tasks < 20",
        },
        "equations": {
            "per_execution_sensitivity": "d_iJ = 100 * (mean_{a in A_iJ} Y_i(a) - Y_i(a0))",
            "standardized_sensitivity": "mean over benchmarks of mean over observed source-model cells of mean d_iJ within root cause",
            "shapley": "phi_iJ = sum_{C subset N\\{J}} |C|!(|N|-|C|-1)!/|N|! * [v_i(C union {J}) - v_i(C)]",
        },
        "sources": {
            str(LEDGER.relative_to(REPO)): sha256(LEDGER),
            str(LIVEMATH.relative_to(REPO)): sha256(LIVEMATH),
        },
        "audit": audit,
        "main_standardized_sensitivity": main_rows,
        "main_pairwise_contrasts": main_contrasts,
        "appendix_standardized_shapley": shapley_rows,
        "appendix_pairwise_contrasts": shapley_contrasts,
    }
    (OUT / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_task_records(records)
    plot_heatmap(main_rows, OUT / "standardized_sensitivity.svg", "Root-cause standardized intervention sensitivity")
    plot_heatmap(shapley_rows, OUT / "shapley_allocation.svg", "Shapley allocation of full intervention-ensemble gain")
    write_report(main_rows, main_contrasts, shapley_rows, audit)
    print(json.dumps({
        "output": str(OUT),
        "source_failures": audit["source_failures"],
        "factorial_missing": audit["missing_factorial_source_rows"],
        "max_shapley_efficiency_error_pp": audit["max_shapley_efficiency_error_pp"],
    }, indent=2))


if __name__ == "__main__":
    main()
