#!/usr/bin/env python3
"""Compute the 64-cell H0-H3 Default-budget sensitivity extension."""

from __future__ import annotations

import gzip
import itertools
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import compute_standardized_sensitivity_shapley as common


REPO = common.REPO
LEDGER = common.LEDGER
LIVEMATH = common.LIVEMATH
OUT = REPO / "iclr_paper/eval/20260920/root_cause_harness_extension_64"
MODELS = common.MODELS
ALT_SKILLS = common.ALT_SKILLS
ROOTS = common.ROOTS
ROOT_LABELS = common.ROOT_LABELS
PLAYERS = ("skill", "harness", "model")
PLAYER_LABELS = {"skill": "Skill", "harness": "Harness", "model": "Model"}
EXCLUDED_BENCHMARKS = {"Amazon", "BigCode"}
BOOTSTRAPS = 2_000
BOOTSTRAP_SEED = 142
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-paper1-harness64")


def action_choices(source_model: str, coalition: int) -> tuple[tuple[str, ...], ...]:
    active = {PLAYERS[index] for index in range(len(PLAYERS)) if coalition & (1 << index)}
    return (
        ALT_SKILLS if "skill" in active else ("NoSkill",),
        ("H1", "H2", "H3") if "harness" in active else ("H0",),
        tuple(model for model in MODELS if model != source_model) if "model" in active else (source_model,),
    )


def coalition_value(scores: dict[tuple, float], source: dict, coalition: int) -> float:
    skills, harnesses, models = action_choices(source["model"], coalition)
    values = []
    for skill, harness, model in itertools.product(skills, harnesses, models):
        key = (
            source["benchmark"], str(source["task_id"]), model,
            skill, harness, "Default", 1,
        )
        if key not in scores:
            raise KeyError(f"missing 64-cell factorial cell: {key}")
        values.append(scores[key])
    return float(np.mean(values))


def shapley_values(values: dict[int, float]) -> dict[str, float]:
    n = len(PLAYERS)
    denominator = math.factorial(n)
    result = {}
    for index, player in enumerate(PLAYERS):
        bit = 1 << index
        total = 0.0
        for coalition in range(1 << n):
            if coalition & bit:
                continue
            size = coalition.bit_count()
            weight = math.factorial(size) * math.factorial(n - size - 1) / denominator
            total += weight * (values[coalition | bit] - values[coalition])
        result[player] = 100.0 * total
    return result


def build_records() -> tuple[list[dict], dict]:
    livemath = common.load_livemath_roots()
    scores = {}
    sources = []
    for row in common.read_jsonl_gz(LEDGER):
        if row["benchmark"] in EXCLUDED_BENCHMARKS or int(row["repeat"]) != 1:
            continue
        scores[common.score_key(row)] = float(row["score"])
        if (
            row["skill"] == "NoSkill"
            and row["harness"] == "H0"
            and row["budget"] == "Default"
            and float(row["score"]) < 1.0
        ):
            sources.append(row)
    if len(sources) != 5_132:
        raise RuntimeError(f"unexpected H0-Default source failures: {len(sources)}")

    records = []
    evidence = Counter()
    max_efficiency_error = 0.0
    for source in sources:
        root, root_basis = common.root_for_source(source, livemath)
        evidence[root_basis] += 1
        values = {mask: coalition_value(scores, source, mask) for mask in range(1 << len(PLAYERS))}
        base = values[0]
        sensitivity = {
            player: 100.0 * (values[1 << index] - base)
            for index, player in enumerate(PLAYERS)
        }
        shapley = shapley_values(values)
        full_gain = 100.0 * (values[(1 << len(PLAYERS)) - 1] - base)
        max_efficiency_error = max(max_efficiency_error, abs(sum(shapley.values()) - full_gain))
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
            "coalition_values": {str(mask): value for mask, value in values.items()},
        })
    audit = {
        "source_failures": len(records),
        "required_factorial_cells_per_source": 4 * 4 * 4,
        "missing_factorial_source_rows": 0,
        "max_shapley_efficiency_error_pp": max_efficiency_error,
        "root_basis_counts": dict(evidence),
        "root_counts": dict(Counter(row["root"] for row in records)),
        "benchmark_counts": dict(Counter(row["benchmark"] for row in records)),
        "source_model_counts": dict(Counter(row["source_model"] for row in records)),
    }
    return records, audit


def standardized_value(records: list[dict], metric: str, player: str) -> float:
    cells: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in records:
        cells[row["benchmark"]][row["source_model"]].append(row[metric][player])
    benchmark_means = []
    for models in cells.values():
        benchmark_means.append(float(np.mean([np.mean(values) for values in models.values()])))
    return float(np.mean(benchmark_means)) if benchmark_means else float("nan")


def bootstrap_root(records: list[dict], metric: str, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    clusters: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in records:
        clusters[row["benchmark"]][row["task_id"]].append(row)
    samples = np.full((BOOTSTRAPS, len(PLAYERS)), np.nan)
    for bootstrap in range(BOOTSTRAPS):
        benchmark_vectors = []
        for task_clusters in clusters.values():
            task_ids = list(task_clusters)
            draws = [rng.choice(task_ids) for _ in task_ids]
            model_values: dict[str, list[list[float]]] = defaultdict(list)
            for task_id in draws:
                for row in task_clusters[task_id]:
                    model_values[row["source_model"]].append([row[metric][player] for player in PLAYERS])
            model_vectors = [np.mean(np.asarray(values), axis=0) for values in model_values.values()]
            if model_vectors:
                benchmark_vectors.append(np.mean(np.stack(model_vectors), axis=0))
        if benchmark_vectors:
            samples[bootstrap] = np.mean(np.stack(benchmark_vectors), axis=0)
    return samples


def summarize(records: list[dict], metric: str, seed_offset: int) -> tuple[list[dict], dict]:
    rows = []
    contrasts = {}
    for root_index, root in enumerate(ROOTS):
        subset = [row for row in records if row["root"] == root]
        point = np.asarray([standardized_value(subset, metric, player) for player in PLAYERS])
        samples = bootstrap_root(subset, metric, BOOTSTRAP_SEED + seed_offset + root_index) if subset else np.full((BOOTSTRAPS, len(PLAYERS)), np.nan)
        unique_tasks = len({(row["benchmark"], row["task_id"]) for row in subset})
        supported = len(subset) >= 20 and unique_tasks >= 20
        values = {}
        for index, player in enumerate(PLAYERS):
            valid = samples[:, index][np.isfinite(samples[:, index])]
            lo, hi = (np.quantile(valid, 0.025), np.quantile(valid, 0.975)) if valid.size else (None, None)
            values[player] = {
                "value_pp": float(point[index]) if np.isfinite(point[index]) else None,
                "ci95_low_pp": float(lo) if lo is not None else None,
                "ci95_high_pp": float(hi) if hi is not None else None,
                "ci_interpretable": supported,
            }
        row = {
            "root": root,
            "label": ROOT_LABELS[root],
            "source_failures": len(subset),
            "unique_tasks": unique_tasks,
            "benchmark_support": sorted({item["benchmark"] for item in subset}),
            "benchmark_model_cells": len({(item["benchmark"], item["source_model"]) for item in subset}),
            "values": values,
        }
        if metric == "shapley_pp":
            totals = np.sum(samples, axis=1)
            valid = totals[np.isfinite(totals)]
            row["full_ensemble_gain"] = {
                "value_pp": float(np.sum(point)),
                "ci95_low_pp": float(np.quantile(valid, 0.025)) if valid.size else None,
                "ci95_high_pp": float(np.quantile(valid, 0.975)) if valid.size else None,
                "ci_interpretable": supported,
            }
        rows.append(row)
        root_contrasts = {}
        for left_index, left in enumerate(PLAYERS):
            for right_index in range(left_index + 1, len(PLAYERS)):
                right = PLAYERS[right_index]
                diff = samples[:, left_index] - samples[:, right_index]
                valid = diff[np.isfinite(diff)]
                root_contrasts[f"{left}_minus_{right}"] = {
                    "value_pp": float(point[left_index] - point[right_index]),
                    "ci95_low_pp": float(np.quantile(valid, 0.025)) if valid.size else None,
                    "ci95_high_pp": float(np.quantile(valid, 0.975)) if valid.size else None,
                    "ci_interpretable": supported,
                }
        contrasts[root] = root_contrasts
    return rows, contrasts


def fmt(cell: dict, supported: bool) -> str:
    if cell["value_pp"] is None:
        return "—"
    marker = "†" if not supported else ""
    return f"{cell['value_pp']:+.2f}{marker} [{cell['ci95_low_pp']:+.2f}, {cell['ci95_high_pp']:+.2f}]"


def render_table(rows: list[dict], include_total: bool = False) -> list[str]:
    total_head = " | Full ensemble gain" if include_total else ""
    total_align = " | ---:" if include_total else ""
    lines = [
        f"| Root cause | Failures | Skill | Harness | Model{total_head} |",
        f"| --- | ---: | ---: | ---: | ---:{total_align} |",
    ]
    for row in rows:
        supported = row["values"]["skill"]["ci_interpretable"]
        cells = [fmt(row["values"][player], supported) for player in PLAYERS]
        if supported:
            best = max(row["values"][player]["value_pp"] for player in PLAYERS)
            for index, player in enumerate(PLAYERS):
                if row["values"][player]["value_pp"] == best:
                    cells[index] = f"**{cells[index]}**"
        extra = " | " + fmt(row["full_ensemble_gain"], supported) if include_total else ""
        lines.append(f"| {row['label']} | {row['source_failures']:,} | " + " | ".join(cells) + extra + " |")
    return lines


def plot(rows: list[dict], path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    matrix = np.asarray([[row["values"][player]["value_pp"] for player in PLAYERS] for row in rows])
    finite = np.abs(matrix[np.isfinite(matrix)])
    limit = max(float(np.quantile(finite, 0.95)) if finite.size else 1.0, 1.0)
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(PLAYERS)), [PLAYER_LABELS[player] for player in PLAYERS])
    ax.set_yticks(range(len(rows)), ["Undetermined" if row["root"] == "undetermined" else row["label"] for row in rows])
    for y, row in enumerate(rows):
        for x, player in enumerate(PLAYERS):
            marker = "†" if not row["values"][player]["ci_interpretable"] else ""
            ax.text(x, y, f"{row['values'][player]['value_pp']:+.1f}{marker}", ha="center", va="center", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("Intervention dimension")
    ax.set_ylabel("Source root cause")
    fig.colorbar(image, ax=ax, shrink=0.84, label="Performance-point contribution")
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )


def write_outputs(records: list[dict], audit: dict, main_rows: list[dict], main_contrasts: dict, shapley_rows: list[dict], shapley_contrasts: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "title": "64-cell H0-H3 Default-budget harness extension",
        "source_protocol": "four models; NoSkill + H0 + Default + repeat 1; source score < 1; Amazon, BigCode, and H4 excluded",
        "performance_unit": "percentage points on benchmark-native [0,1] score",
        "action_policies": {
            "skill": {"distribution": "uniform", "actions": list(ALT_SKILLS)},
            "harness": {"distribution": "uniform", "actions": ["H1", "H2", "H3"]},
            "model": {"distribution": "uniform", "actions": "the other three named models for each source model"},
        },
        "budget": "Default fixed; no budget sensitivity is estimated",
        "standardization": "equal benchmark weight; within benchmark equal observed source-model-cell weight; within cell equal execution weight",
        "uncertainty": {"method": "benchmark-stratified task-cluster bootstrap paired across columns", "replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED},
        "sources": {str(LEDGER.relative_to(REPO)): common.sha256(LEDGER), str(LIVEMATH.relative_to(REPO)): common.sha256(LIVEMATH)},
        "audit": audit,
        "main_standardized_sensitivity": main_rows,
        "main_pairwise_contrasts": main_contrasts,
        "appendix_standardized_shapley": shapley_rows,
        "appendix_pairwise_contrasts": shapley_contrasts,
    }
    (OUT / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with gzip.open(OUT / "task_level_values.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    plot(
        main_rows,
        OUT / "standardized_sensitivity.svg",
        "Root-cause standardized intervention sensitivity",
    )
    plot(shapley_rows, OUT / "shapley_allocation.svg", "64-cell H0-H3 Shapley allocation")

    lines = [
        "# 64-cell H0–H3 Default-budget harness extension",
        "",
        "## Protocol",
        "",
        f"Source: four models at `NoSkill + H0 + Default + repeat 1`, failed executions only; Amazon, BigCode, and H4 are excluded. Source failures: {audit['source_failures']:,}. Every source task has all $4\\times4\\times4=64$ Model × Skill × Harness cells. Budget remains Default and is not analyzed.",
        "",
        "Policies: Skill is uniform over Direct/SkillOpt/Trace2Skill; Harness is uniform over H1/H2/H3; Model is uniform over the other three models.",
        "",
        "## Standardized sensitivity",
        "",
        "For $J\\in\\{S,H,M\\}$:",
        "",
        "$$",
        "d_{iJ}=100\\left(\\frac{1}{|\\mathcal A_{iJ}|}\\sum_{a\\in\\mathcal A_{iJ}}Y_i(a)-Y_i(a_0)\\right),",
        "$$",
        "",
        "$$",
        "\\operatorname{Sens}^{\\mathrm{std}}_{kJ}=\\frac{1}{|\\mathcal B_k|}\\sum_b\\frac{1}{|\\mathcal M_{kb}|}\\sum_m\\frac{1}{n_{kbm}}\\sum_{i:C_i=k,b_i=b,m_i=m}d_{iJ}.",
        "$$",
        "",
        "Within a row, all columns use the same tasks, H0 source score, performance-point unit, action-average operator, and benchmark/model weights, so Skill, Harness, and Model are directly comparable.",
        "",
        "Values are performance-point gains with 95% benchmark-stratified task-cluster bootstrap intervals (2,000 replicates). `†` marks fewer than 20 source failures or unique tasks; those intervals are descriptive only.",
        "",
    ]
    lines += render_table(main_rows)
    lines += [
        "",
        "![64-cell standardized sensitivity](standardized_sensitivity.svg)",
        "",
        "## Shapley appendix",
        "",
        "For $N=\\{S,H,M\\}$:",
        "",
        "$$",
        "\\phi_{iJ}=\\sum_{C\\subseteq N\\setminus\\{J\\}}\\frac{|C|!(|N|-|C|-1)!}{|N|!}[v_i(C\\cup\\{J\\})-v_i(C)].",
        "$$",
        "",
    ]
    lines += render_table(shapley_rows, include_total=True)
    lines += [
        "",
        "![64-cell Shapley allocation](shapley_allocation.svg)",
        "",
        "The Shapley table allocates the full Skill × Harness × Model ensemble gain. It does not estimate Budget and is appendix-only.",
        "",
        "## Explicit-root Shapley mechanism map",
        "",
        "![Explicit Root Cause–Intervention Shapley Map](figures/mechanism_map_shapley_64_v3.svg)",
        "",
        "This V3-style mechanism map uses the same standardized Shapley rows as the appendix table. The eight explicit Root Cause sectors use the corresponding 64-cell source-failure counts; `Undetermined` is excluded. Inner links connect each explicit root to Skill, Harness, and Model. Link width is proportional to the square root of the absolute Shapley allocation; blue/red encode positive/negative allocation, while gray dashed links and hatched heat cells mark fewer than 20 failures or unique tasks. The three outer heat rings show Skill, Harness, and Model Shapley values. Budget is absent because the Harness extension fixes `Default`.",
        "",
        "The map visualizes allocation of the full Skill × Harness × Model ensemble gain. It must not be interpreted as an isolated intervention effect or causal root-cause attribution.",
        "",
        "## Limits",
        "",
        "- Standardization is over observed root-cause support; within-row comparisons are primary.",
        "- Factual/abstention labels include provisional answer-level evidence; LiveMath includes answer-only hypotheses.",
        "- Model is a categorical family switch. Values are empirical paired response-surface estimands, not randomized causal effects.",
        "",
        f"Maximum Shapley efficiency error: `{audit['max_shapley_efficiency_error_pp']:.3e}` pp.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "UV_CACHE_DIR=/tmp/uv-cache-sensitivity uv run --no-project python paper1_final_implenment/root_cause/compute_harness_extension_64.py",
        "UV_CACHE_DIR=/tmp/uv-cache-shapley-map MPLCONFIGDIR=/tmp/mpl-shapley-map uv run --no-project python paper1_final_implenment/root_cause/plot_harness_extension_shapley_map.py",
        "```",
        "",
    ]
    (OUT / "analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    records, audit = build_records()
    main_rows, main_contrasts = summarize(records, "sensitivity_pp", 0)
    shapley_rows, shapley_contrasts = summarize(records, "shapley_pp", 10_000)
    write_outputs(records, audit, main_rows, main_contrasts, shapley_rows, shapley_contrasts)
    print(json.dumps({
        "output": str(OUT),
        "source_failures": audit["source_failures"],
        "factorial_missing": audit["missing_factorial_source_rows"],
        "max_shapley_efficiency_error_pp": audit["max_shapley_efficiency_error_pp"],
    }, indent=2))


if __name__ == "__main__":
    main()
