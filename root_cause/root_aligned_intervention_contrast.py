#!/usr/bin/env python3
"""Outcome-blind root-to-intervention contrast from the existing response surface.

The root-to-axis mapping is a theory-defined constant. Source executions and
roots are frozen first; target outcomes are loaded only afterward. This is a
retrospective reconstruction, not a prospective preregistration.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/paper1-root-aligned-mpl")

import matplotlib.pyplot as plt
import numpy as np

from paper1_final_implenment.root_cause.randomized_intervention_replay import (
    BENCHMARKS,
    LEDGER,
    LIVEMATH,
    REPO,
    ROOT_LABELS,
    SOURCE_MODEL,
    TARGET_MODEL,
    frozen_root,
    key,
    load_livemath_roots,
    provider_gpt_cell_costs,
    raw_measurement,
    serial,
    sha256,
)


OUT = REPO / "iclr_paper/eval/20260922/root_aligned_intervention_contrast"
RANDOMIZED_REPLAY = REPO / "iclr_paper/eval/20260922/root_cause_randomized_intervention_replay/results.json"
SEED = 42
BOOTSTRAPS = 5_000
EPS = 1e-9

ACTIONS = ("rerun", "skill", "harness", "budget", "model")
DISPLAY_ACTIONS = ("source",) + ACTIONS
ACTION_LABELS = {
    "source": "Source failure",
    "rerun": "Same-config rerun",
    "skill": "Trace2Skill",
    "harness": "H2",
    "budget": "High",
    "model": "GPT-5.6",
}

# Frozen from the eight-class taxonomy semantics. No target outcome is used.
ROOT_TO_AXIS = {
    "procedural": "skill",
    "reasoning_planning": "model",
    "execution_tool": "harness",
    "state_grounding": "harness",
    "factual_knowledge_recall": "model",
    "unjustified_abstention_calibration": "model",
    "evaluation_answer_contract": "harness",
}
AXIS_ROOTS = {
    axis: tuple(root for root, mapped in ROOT_TO_AXIS.items() if mapped == axis)
    for axis in ("skill", "harness", "model")
}
AXIS_LABELS = {
    "skill": "Procedural → Skill",
    "harness": "Execution/interface → H2",
    "model": "Capability → Model",
}
AXIS_COLORS = {
    "skill": "#2ca02c",
    "harness": "#ff7f0e",
    "budget": "#d62728",
    "model": "#9467bd",
}


def target_key(source: dict, action: str) -> tuple:
    base = (source["benchmark"], str(source["task_id"]))
    if action == "rerun":
        return base + (SOURCE_MODEL, "NoSkill", "H1", "Medium", 2)
    if action == "skill":
        return base + (SOURCE_MODEL, "Trace2Skill", "H1", "Medium", 1)
    if action == "harness":
        return base + (SOURCE_MODEL, "NoSkill", "H2", "Medium", 1)
    if action == "budget":
        return base + (SOURCE_MODEL, "NoSkill", "H1", "High", 1)
    if action == "model":
        return base + (TARGET_MODEL, "NoSkill", "H1", "Medium", 1)
    raise KeyError(action)


def source_fingerprint(rows: list[dict]) -> str:
    stable = [
        {
            "execution_id": row["execution_id"],
            "benchmark": row["benchmark"],
            "task_id": row["task_id"],
            "source_score": row["source_score"],
            "root": row["root"],
            "root_basis": row["root_basis"],
        }
        for row in rows
    ]
    payload = json.dumps(stable, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_source_failures() -> list[dict]:
    """Read only the source cell; target configurations are not admitted here."""
    livemath = load_livemath_roots()
    sources = []
    with gzip.open(LEDGER, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["benchmark"] not in BENCHMARKS:
                continue
            if (
                row["model"], row["skill"], row["harness"], row["budget"], int(row["repeat"])
            ) != (SOURCE_MODEL, "NoSkill", "H1", "Medium", 1):
                continue
            score = float(row["score"])
            if score >= 1.0 - EPS:
                continue
            root, basis = frozen_root(row, livemath)
            if root not in ROOT_TO_AXIS:
                continue
            sources.append({
                "execution_id": row["execution_id"],
                "benchmark": row["benchmark"],
                "task_id": str(row["task_id"]),
                "source_key": key(row),
                "source_path": row["source"],
                "source_score": score,
                "root": root,
                "root_basis": basis,
                "aligned_axis": ROOT_TO_AXIS[root],
            })
    sources.sort(key=lambda row: (row["benchmark"], row["task_id"]))
    return sources


def write_protocol(sources: list[dict]) -> dict:
    protocol = {
        "schema_version": 1,
        "status": "retrospective outcome-blind reconstruction; not prospective preregistration",
        "source": f"{SOURCE_MODEL} + NoSkill + H1 + Medium + repeat 1 failures",
        "benchmarks": list(BENCHMARKS),
        "excluded": ["BigCode", "H4", "Undetermined roots"],
        "root_to_axis": ROOT_TO_AXIS,
        "actions": ACTION_LABELS,
        "mismatched_definition": "within-task arithmetic mean of the three non-aligned active axes; rerun is separate",
        "aggregation": "mean within benchmark, then equal mean over supported benchmarks",
        "paired_alignment_gate": "paired bootstrap CI lower > 0; BH q < .05; >=2 benchmark support",
        "source_rows": len(sources),
        "source_fingerprint_sha256": source_fingerprint(sources),
        "root_counts": dict(Counter(row["root"] for row in sources)),
        "axis_counts": dict(Counter(row["aligned_axis"] for row in sources)),
        "ledger": str(LEDGER.relative_to(REPO)),
        "ledger_sha256": sha256(LEDGER),
        "livemath_root_override": str(LIVEMATH.relative_to(REPO)),
        "livemath_root_override_sha256": sha256(LIVEMATH),
        "new_model_calls": 0,
    }
    (OUT / "frozen_protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return protocol


def load_target_surface(sources: list[dict]) -> dict[tuple, dict]:
    """Join only after the protocol and source fingerprint have been written."""
    needed = {source["source_key"] for source in sources}
    for source in sources:
        needed.update(target_key(source, action) for action in ACTIONS)
    targets = {}
    with gzip.open(LEDGER, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["benchmark"] not in BENCHMARKS:
                continue
            row_key = key(row)
            if row_key in needed:
                targets[row_key] = row
    missing = needed - targets.keys()
    if missing:
        raise RuntimeError(f"missing {len(missing)} response-surface cells")
    return targets


def build_task_rows(sources: list[dict], surface: dict[tuple, dict]) -> tuple[list[dict], dict]:
    gpt_cells = provider_gpt_cell_costs()
    measurement_cache = {}
    rows = []
    for source in sources:
        source_row = surface[source["source_key"]]
        source_measure = raw_measurement(source_row, measurement_cache)
        scores = {"source": source["source_score"]}
        tokens = {"source": source_measure["tokens"] if source_measure["token_complete"] else None}
        normalized_usd = {
            "source": tokens["source"] / 1_000_000 if tokens["source"] is not None else None
        }
        provider_usd = {action: None for action in DISPLAY_ACTIONS}
        provider_latency = {action: None for action in DISPLAY_ACTIONS}
        target_ids = {}
        target_paths = {}
        for action in ACTIONS:
            target = surface[target_key(source, action)]
            target_measure = raw_measurement(target, measurement_cache)
            scores[action] = float(target["score"])
            target_ids[action] = target["execution_id"]
            target_paths[action] = target["source"]
            if action == "model":
                provider = gpt_cells[source["benchmark"]]["per_execution"]
                tokens[action] = (
                    source_measure["tokens"] + provider["billed_tokens"]
                    if source_measure["token_complete"] else None
                )
                provider_usd[action] = provider["estimated_usd"]
                provider_latency[action] = provider["provider_call_seconds"]
            elif source_measure["token_complete"] and target_measure["token_complete"]:
                tokens[action] = source_measure["tokens"] + target_measure["tokens"]
            else:
                tokens[action] = None
            normalized_usd[action] = tokens[action] / 1_000_000 if tokens[action] is not None else None

        aligned = source["aligned_axis"]
        mismatched = tuple(action for action in ("skill", "harness", "budget", "model") if action != aligned)
        rows.append({
            **source,
            "scores": scores,
            "tokens": tokens,
            "normalized_usd": normalized_usd,
            "provider_target_usd": provider_usd,
            "provider_target_latency_seconds": provider_latency,
            "target_execution_ids": target_ids,
            "target_paths": target_paths,
            "mismatched_axes": mismatched,
            "mismatched_score_mean": float(np.mean([scores[action] for action in mismatched])),
            "mismatched_tokens_mean": (
                float(np.mean([tokens[action] for action in mismatched]))
                if all(tokens[action] is not None for action in mismatched) else None
            ),
            "aligned_minus_mismatched": scores[aligned] - float(np.mean([scores[action] for action in mismatched])),
            "aligned_minus_rerun": scores[aligned] - scores["rerun"],
        })
    return rows, {
        "measurement_files_read": len(measurement_cache),
        "gpt_provider_cells": gpt_cells,
    }


def equal_benchmark_mean(rows: list[dict], getter) -> float | None:
    values = []
    for benchmark in BENCHMARKS:
        subset = [getter(row) for row in rows if row["benchmark"] == benchmark]
        subset = [value for value in subset if value is not None]
        if subset:
            values.append(float(np.mean(subset)))
    return float(np.mean(values)) if values else None


def bootstrap_group(rows: list[dict], aligned: str) -> dict:
    by_benchmark = {
        benchmark: [row for row in rows if row["benchmark"] == benchmark]
        for benchmark in BENCHMARKS
        if any(row["benchmark"] == benchmark for row in rows)
    }
    rng = np.random.default_rng(SEED + sum(ord(char) for char in aligned))
    draws = defaultdict(list)
    for _ in range(BOOTSTRAPS):
        sampled = []
        for subset in by_benchmark.values():
            indices = rng.integers(0, len(subset), size=len(subset))
            sampled.extend(subset[index] for index in indices)
        for action in DISPLAY_ACTIONS:
            draws[action].append(equal_benchmark_mean(sampled, lambda row, a=action: row["scores"][a]))
        draws["mismatched"].append(equal_benchmark_mean(sampled, lambda row: row["mismatched_score_mean"]))
        draws["aligned_minus_mismatched"].append(
            equal_benchmark_mean(sampled, lambda row: row["aligned_minus_mismatched"])
        )
        draws["aligned_minus_rerun"].append(
            equal_benchmark_mean(sampled, lambda row: row["aligned_minus_rerun"])
        )

    def interval(name: str) -> list[float]:
        return [float(value) for value in np.percentile(draws[name], [2.5, 97.5])]

    delta_draws = np.asarray(draws["aligned_minus_mismatched"])
    p_value = min(1.0, 2 * min(float(np.mean(delta_draws <= 0)), float(np.mean(delta_draws >= 0))))
    return {
        "ci95": {name: interval(name) for name in draws},
        "aligned_vs_mismatched_bootstrap_p": p_value,
    }


def bh_adjust(groups: list[dict]) -> None:
    order = sorted(range(len(groups)), key=lambda index: groups[index]["aligned_vs_mismatched_bootstrap_p"])
    running = 1.0
    adjusted = [1.0] * len(groups)
    for position in range(len(order) - 1, -1, -1):
        index = order[position]
        rank = position + 1
        running = min(running, groups[index]["aligned_vs_mismatched_bootstrap_p"] * len(groups) / rank)
        adjusted[index] = running
    for index, group in enumerate(groups):
        group["bh_q"] = adjusted[index]
        group["confirmed"] = bool(
            group["benchmark_support"] >= 2
            and group["aligned_minus_mismatched_ci95"][0] > 0
            and group["bh_q"] < 0.05
        )


def summarize_group(rows: list[dict], axis: str) -> dict:
    bootstrap = bootstrap_group(rows, axis)
    scores = {
        action: equal_benchmark_mean(rows, lambda row, a=action: row["scores"][a])
        for action in DISPLAY_ACTIONS
    }
    mismatched = equal_benchmark_mean(rows, lambda row: row["mismatched_score_mean"])
    aligned_minus_mismatched = equal_benchmark_mean(rows, lambda row: row["aligned_minus_mismatched"])
    aligned_minus_rerun = equal_benchmark_mean(rows, lambda row: row["aligned_minus_rerun"])
    token_means = {
        action: equal_benchmark_mean(rows, lambda row, a=action: row["tokens"][a])
        for action in ACTIONS
    }
    return {
        "axis": axis,
        "label": AXIS_LABELS[axis],
        "mapped_roots": list(AXIS_ROOTS[axis]),
        "mapped_root_labels": [ROOT_LABELS[root] for root in AXIS_ROOTS[axis]],
        "n": len(rows),
        "benchmarks": sorted({row["benchmark"] for row in rows}),
        "benchmark_support": len({row["benchmark"] for row in rows}),
        "performance": scores,
        "performance_ci95": {action: bootstrap["ci95"][action] for action in DISPLAY_ACTIONS},
        "mismatched_performance": mismatched,
        "mismatched_ci95": bootstrap["ci95"]["mismatched"],
        "aligned_minus_mismatched": aligned_minus_mismatched,
        "aligned_minus_mismatched_ci95": bootstrap["ci95"]["aligned_minus_mismatched"],
        "aligned_minus_rerun": aligned_minus_rerun,
        "aligned_minus_rerun_ci95": bootstrap["ci95"]["aligned_minus_rerun"],
        "aligned_vs_mismatched_bootstrap_p": bootstrap["aligned_vs_mismatched_bootstrap_p"],
        "accounted_tokens": token_means,
        "aligned_tokens": token_means[axis],
        "mismatched_tokens": equal_benchmark_mean(rows, lambda row: row["mismatched_tokens_mean"]),
        "aligned_normalized_usd_1_per_m": equal_benchmark_mean(
            rows, lambda row: row["normalized_usd"][axis]
        ),
        "provider_target_usd_when_aligned": equal_benchmark_mean(
            rows, lambda row: row["provider_target_usd"][axis]
        ),
        "provider_target_latency_when_aligned_seconds": equal_benchmark_mean(
            rows, lambda row: row["provider_target_latency_seconds"][axis]
        ),
    }


def summarize_root(rows: list[dict], root: str) -> dict:
    axis = ROOT_TO_AXIS[root]
    subset = [row for row in rows if row["root"] == root]
    result = summarize_group(subset, axis)
    result.update(root=root, root_label=ROOT_LABELS[root])
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "axis", "label", "n", "benchmark_support", "benchmarks", "mapped_root_labels",
        "source", "rerun", "skill", "harness", "budget", "model", "mismatched",
        "aligned_minus_mismatched", "aligned_ci_low", "aligned_ci_high",
        "aligned_minus_rerun", "rerun_ci_low", "rerun_ci_high", "bootstrap_p", "bh_q",
        "confirmed", "aligned_tokens", "mismatched_tokens", "aligned_normalized_usd_1_per_m",
        "provider_target_usd_when_aligned", "provider_target_latency_when_aligned_seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "axis": row["axis"], "label": row["label"], "n": row["n"],
                "benchmark_support": row["benchmark_support"],
                "benchmarks": ";".join(row["benchmarks"]),
                "mapped_root_labels": ";".join(row["mapped_root_labels"]),
                **{action: row["performance"][action] for action in DISPLAY_ACTIONS},
                "mismatched": row["mismatched_performance"],
                "aligned_minus_mismatched": row["aligned_minus_mismatched"],
                "aligned_ci_low": row["aligned_minus_mismatched_ci95"][0],
                "aligned_ci_high": row["aligned_minus_mismatched_ci95"][1],
                "aligned_minus_rerun": row["aligned_minus_rerun"],
                "rerun_ci_low": row["aligned_minus_rerun_ci95"][0],
                "rerun_ci_high": row["aligned_minus_rerun_ci95"][1],
                "bootstrap_p": row["aligned_vs_mismatched_bootstrap_p"],
                "bh_q": row["bh_q"], "confirmed": row["confirmed"],
                "aligned_tokens": row["aligned_tokens"],
                "mismatched_tokens": row["mismatched_tokens"],
                "aligned_normalized_usd_1_per_m": row["aligned_normalized_usd_1_per_m"],
                "provider_target_usd_when_aligned": row["provider_target_usd_when_aligned"],
                "provider_target_latency_when_aligned_seconds": row["provider_target_latency_when_aligned_seconds"],
            })


def plot_aligned(groups: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 1.85), sharey=True, constrained_layout=True)
    for ax, group in zip(axes, groups):
        axis = group["axis"]
        names = ("source", "mismatched", axis)
        values = [
            group["performance"]["source"], group["mismatched_performance"],
            group["performance"][axis],
        ]
        intervals = [
            group["performance_ci95"]["source"], group["mismatched_ci95"],
            group["performance_ci95"][axis],
        ]
        yerr = np.asarray([
            [value - interval[0] for value, interval in zip(values, intervals)],
            [interval[1] - value for value, interval in zip(values, intervals)],
        ]) * 100
        colors = ["#303030", "#bdbdbd", AXIS_COLORS[axis]]
        bars = ax.bar(range(3), np.asarray(values) * 100, color=colors, edgecolor="black", yerr=yerr, capsize=4)
        if group["benchmark_support"] < 2:
            bars[-1].set_hatch("///")
        ax.set_xticks(range(3), ["Source", "Non-\naligned", "Root-\naligned"], fontsize=10.5)
        bench = "benchmark" if group["benchmark_support"] == 1 else "benchmarks"
        ax.set_title(group["label"], fontsize=12.5, pad=3)
        delta = 100 * group["aligned_minus_mismatched"]
        decision = "paired signal" if group["confirmed"] else "not supported"
        ax.text(
            0.04, 0.97, f"{delta:+.1f} pp, {decision}",
            ha="left", va="top", transform=ax.transAxes, fontsize=10.5,
        )
        ax.grid(axis="y", alpha=0.25)
    top = max(interval[1] for group in groups
              for interval in list(group["performance_ci95"].values()) + [group["mismatched_ci95"]])
    for ax in axes:
        ax.tick_params(axis="y", labelsize=10.5)
        ax.set_ylim(0, 100 * top * 1.22)
    axes[0].set_ylabel("Performance among\nsource failures (%)", fontsize=11)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"root_aligned_vs_mismatched.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_all_actions(groups: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.8), sharey=True)
    for ax, group in zip(axes, groups):
        axis = group["axis"]
        values = [group["performance"][action] for action in DISPLAY_ACTIONS]
        intervals = [group["performance_ci95"][action] for action in DISPLAY_ACTIONS]
        yerr = np.asarray([
            [value - interval[0] for value, interval in zip(values, intervals)],
            [interval[1] - value for value, interval in zip(values, intervals)],
        ]) * 100
        colors = []
        for action in DISPLAY_ACTIONS:
            if action == "source":
                colors.append("#303030")
            elif action == "rerun":
                colors.append("#8c8c8c")
            elif action == axis:
                colors.append(AXIS_COLORS[axis])
            else:
                colors.append("white")
        bars = ax.bar(
            range(len(DISPLAY_ACTIONS)), np.asarray(values) * 100, color=colors,
            edgecolor=["black"] * len(DISPLAY_ACTIONS), yerr=yerr, capsize=3,
        )
        for index, action in enumerate(DISPLAY_ACTIONS):
            if action not in ("source", "rerun", axis):
                bars[index].set_hatch("..")
        ax.set_xticks(
            range(len(DISPLAY_ACTIONS)),
            ["Source", "Rerun", "Skill", "H2", "High", "Model"],
            rotation=20, ha="right", fontsize=8,
        )
        ax.set_title(f"{group['label']} (aligned bar filled)", fontsize=11)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Performance among source failures (%)")
    fig.suptitle("Complete existing-response profile for each failure regime", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"root_regime_all_actions.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def pct(value: float | None) -> str:
    return "NA" if value is None else f"{100*value:.2f}%"


def write_report(protocol: dict, groups: list[dict], roots: list[dict], audit: dict) -> None:
    supported = [group for group in groups if group["confirmed"]]
    lines = [
        "# Root-aligned intervention contrast",
        "",
        "## Design",
        "",
        "This analysis uses no new model call. The root label and the semantic root→axis mapping are frozen from the source execution before the script loads any target outcome. Because all target runs already existed historically, this is an **outcome-blind retrospective reconstruction**, not a prospective preregistration or randomized trial.",
        "",
        "The source is `Qwen3.5-9B + NoSkill + H1 + Medium + repeat 1`. For every eligible mapped source failure, the existing response surface supplies: same-configuration repeat 2, Trace2Skill, H2, High, and GPT-5.6. BigCode, H4, Undetermined roots, and Horizon/termination are excluded; Horizon has only one source case and cannot support a regime-level preset.",
        "",
        "The semantic mapping is fixed as follows:",
        "",
        "| Root | Root-aligned axis | Rationale fixed without target outcomes |",
        "| --- | --- | --- |",
        "| Procedural | Trace2Skill | Supplies an explicit procedure or strategy |",
        "| Execution/tool | H2 | Adds execution feedback and local repair |",
        "| State/grounding | H2 | Uses observable state feedback to correct grounding |",
        "| Evaluation/answer contract | H2 | Allows feedback-guided output repair |",
        "| Reasoning | GPT-5.6 | Tests a capability change after guidance is fixed |",
        "| Factual knowledge/recall | GPT-5.6 | Tests whether stronger model knowledge crosses the boundary |",
        "| Abstention/calibration | GPT-5.6 | Tests whether model capability/calibration changes the answer decision |",
        "",
        "For each task, `Non-aligned mean` is the arithmetic mean of the other three active axes. Same-config rerun remains separate as the stochastic baseline. Scores are paired within task, averaged within benchmark, and then benchmark-equal averaged. The aligned bar has a descriptive paired-alignment signal only if its advantage over the non-aligned mean has a positive 95% bootstrap lower bound, BH `q<.05`, and support from at least two benchmarks. This does not by itself upgrade a causal arrow.",
        "",
        "## Main result",
        "",
        f"The cohort contains **{protocol['source_rows']:,}** eligible source failures with explicit roots. **{len(supported)} of {len(groups)} regimes pass the descriptive paired-alignment gate; zero arrows are upgraded because the frozen randomized replay did not confirm any root-specific pairwise link.**",
        "",
        "| Failure regime | n | Benchmarks | Source | Rerun | Skill | H2 | High | Model | Non-aligned mean | Aligned − mean [95% CI] | Strongest non-aligned | Aligned − strongest | BH q | Decision |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for group in groups:
        p = group["performance"]
        lo, hi = group["aligned_minus_mismatched_ci95"]
        non_aligned = [action for action in ("skill", "harness", "budget", "model") if action != group["axis"]]
        strongest = max(non_aligned, key=lambda action: p[action])
        aligned_minus_strongest = p[group["axis"]] - p[strongest]
        lines.append(
            f"| {group['label']} | {group['n']} | {group['benchmark_support']} | {pct(p['source'])} | "
            f"{pct(p['rerun'])} | {pct(p['skill'])} | {pct(p['harness'])} | {pct(p['budget'])} | "
            f"{pct(p['model'])} | {pct(group['mismatched_performance'])} | "
            f"{100*group['aligned_minus_mismatched']:+.2f} pp [{100*lo:+.2f}, {100*hi:+.2f}] | "
            f"{ACTION_LABELS[strongest]} ({pct(p[strongest])}) | {100*aligned_minus_strongest:+.2f} pp | "
            f"{group['bh_q']:.4f} | {'paired signal' if group['confirmed'] else 'not supported'} |"
        )
    lines += [
        "",
        "![Root-aligned versus mismatched interventions](root_aligned_vs_mismatched.svg)",
        "",
        "The compact figure gives the requested `failed score → non-aligned intervention → root-aligned intervention` view. The expanded profile below shows every action so that a high non-aligned mean cannot hide which non-aligned intervention was strong.",
        "",
        "![All actions by failure regime](root_regime_all_actions.svg)",
        "",
        "## Cost view",
        "",
        "| Failure regime | Aligned accounted tokens | Non-aligned mean tokens | Normalized aligned USD† | Provider target USD / latency‡ |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for group in groups:
        provider = (
            f"${group['provider_target_usd_when_aligned']:.6f} / {group['provider_target_latency_when_aligned_seconds']:.2f} s"
            if group["provider_target_usd_when_aligned"] is not None else "NA"
        )
        aligned_tokens = "NA" if group["aligned_tokens"] is None else "{:,.2f}".format(group["aligned_tokens"])
        wrong_tokens = "NA" if group["mismatched_tokens"] is None else "{:,.2f}".format(group["mismatched_tokens"])
        normalized = (
            "NA" if group["aligned_normalized_usd_1_per_m"] is None
            else "${:.6f}".format(group["aligned_normalized_usd_1_per_m"])
        )
        lines.append(
            "| {} | {} | {} | {} | {} |".format(
                group["label"], aligned_tokens, wrong_tokens, normalized, provider
            )
        )
    lines += [
        "",
        "† Reproducible `$1/M accounted tokens` scenario, not an invoice. ‡ Actual provider attribution exists only when GPT-5.6 is the aligned target and excludes the local-Qwen source cost. Qwen latency and actual dollar cost were not logged comparably.",
        "",
        "## Interpretation",
        "",
        "- This figure tests a fixed mechanistic hypothesis; it does not choose the highest bar and rename it correct. `Root-aligned` means taxonomy-aligned, not empirically optimal.",
        "- H2 exceeds the non-aligned mean for execution/interface roots, but GPT-5.6 is still the strongest individual action; therefore this is an alignment signal, not proof that H2 is the optimal intervention.",
        "- Horizon/termination is excluded from the preset analysis because only one explicit source case is available.",
        "- Root labels remain benchmark-concentrated. Benchmark-equal aggregation prevents large benchmarks from dominating, but it cannot create cross-benchmark support where none exists.",
        "- The prior frozen randomized replay remains the main guard against stochastic fluctuation and confirmed zero root-specific pairwise links. Therefore all paper arrows remain dashed; this complete-panel view is a mechanistic sensitivity analysis.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "UV_CACHE_DIR=/tmp/paper1-root-aligned-uv MPLCONFIGDIR=/tmp/paper1-root-aligned-mpl \\",
        "uv run --no-sync python -m paper1_final_implenment.root_cause.root_aligned_intervention_contrast",
        "```",
        "",
        f"Source fingerprint: `{protocol['source_fingerprint_sha256']}`. Measurement files read: {audit['measurement_files_read']:,}. New model calls: 0.",
    ]
    (OUT / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sources = load_source_failures()
    protocol = write_protocol(sources)
    surface = load_target_surface(sources)
    task_rows, audit = build_task_rows(sources, surface)

    groups = [
        summarize_group([row for row in task_rows if row["aligned_axis"] == axis], axis)
        for axis in ("skill", "harness", "model")
    ]
    bh_adjust(groups)
    roots = [summarize_root(task_rows, root) for root in ROOT_TO_AXIS]

    randomized = json.loads(RANDOMIZED_REPLAY.read_text(encoding="utf-8"))
    randomized_solid = [
        row for row in randomized["pairwise_interactions"] if row["solid_arrow"]
    ]
    if randomized_solid:
        raise RuntimeError("randomized guard changed: a solid root-specific link now exists")
    payload = {
        "schema_version": 1,
        "protocol": protocol,
        "group_results": groups,
        "root_results": roots,
        "randomized_replay_guard": {
            "path": str(RANDOMIZED_REPLAY.relative_to(REPO)),
            "sha256": sha256(RANDOMIZED_REPLAY),
            "solid_root_specific_links": len(randomized_solid),
            "arrow_upgrades_from_this_analysis": 0,
        },
        "audit": audit,
    }
    (OUT / "results.json").write_text(
        json.dumps(serial(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_csv(OUT / "result_table.csv", groups)
    plot_aligned(groups)
    plot_all_actions(groups)
    write_report(protocol, groups, roots, audit)

    with gzip.GzipFile(filename=str(OUT / "task_level_contrasts.jsonl.gz"), mode="wb", mtime=0) as raw:
        with io.TextIOWrapper(raw, encoding="utf-8") as stream:
            for row in task_rows:
                stream.write(json.dumps(serial(row), ensure_ascii=False) + "\n")

    print(json.dumps({
        "output": str(OUT),
        "source_failures": len(sources),
        "source_fingerprint": protocol["source_fingerprint_sha256"],
        "paired_alignment_supported": [group["axis"] for group in groups if group["confirmed"]],
        "groups": [
            {
                "axis": group["axis"], "n": group["n"],
                "benchmarks": group["benchmark_support"],
                "aligned_minus_non_aligned_pp": 100 * group["aligned_minus_mismatched"],
                "ci95_pp": [100 * value for value in group["aligned_minus_mismatched_ci95"]],
                "bh_q": group["bh_q"], "paired_alignment_supported": group["confirmed"],
            }
            for group in groups
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
