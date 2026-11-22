"""Plot six-policy quality and cost with task/benchmark bootstrap intervals."""
from __future__ import annotations

from collections import defaultdict
import json

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e17_stage_b_historical_replay import D, LABELS, POLICIES, R


def task_rows(ledger, metric, policy):
    values = np.asarray(ledger["policies"][policy][metric], float)
    tasks = np.asarray(ledger["tasks"])
    benchmarks = np.asarray(ledger["benchmarks"])
    rows = []
    for task in sorted(set(tasks)):
        ix = np.flatnonzero(tasks == task)
        if np.isfinite(values[ix]).all():
            rows.append((str(benchmarks[ix[0]]), task, float(np.mean(values[ix]))))
    return rows


def hierarchical_ci(rows, rng, n=2000):
    by = defaultdict(list)
    for benchmark, _, value in rows:
        by[benchmark].append(value)
    benches = sorted(by)
    observed = float(np.mean([np.mean(by[b]) for b in benches]))
    draws = []
    for _ in range(n):
        picked = rng.choice(benches, len(benches), replace=True)
        means = []
        for benchmark in picked:
            values = by[benchmark]
            sample = rng.choice(values, len(values), replace=True)
            means.append(float(np.mean(sample)))
        draws.append(float(np.mean(means)))
    return {"mean": observed, "ci_low": float(np.quantile(draws, .025)),
            "ci_high": float(np.quantile(draws, .975)), "benchmarks": benches,
            "tasks": len(rows), "draws": n}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ledger = e.io.read(D / "private/replay_ledger.json")
    rng = np.random.default_rng(43)
    result = {p: {} for p in POLICIES}
    for policy in POLICIES:
        for metric in ("quality", "tokens", "latency"):
            result[policy][metric] = hierarchical_ci(task_rows(ledger, metric, policy), rng)
        result[policy]["normalized_usd_1_per_m_each"] = {
            **result[policy]["tokens"],
            "mean": result[policy]["tokens"]["mean"] / 1e6,
            "ci_low": result[policy]["tokens"]["ci_low"] / 1e6,
            "ci_high": result[policy]["tokens"]["ci_high"] / 1e6,
        }
    e.io.save(D / "policy_bootstrap_ci.json", result)

    metrics = [
        ("quality", "Performance (%)", 100.0),
        ("tokens", "Complete-chain tokens\n(7-benchmark support)", 1.0),
        ("normalized_usd_1_per_m_each", "Normalized USD per observation†", 1.0),
        ("latency", "Measured latency (s)‡", 1.0),
    ]
    colors = ["#9e9e9e", "#4c78a8", "#72b7b2", "#f2cf5b", "#e45756", "#7a5195"]
    labels = [LABELS[p] for p in POLICIES]
    y = np.arange(len(POLICIES))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    for ax, (metric, xlabel, scale) in zip(axes.flat, metrics):
        means = np.asarray([result[p][metric]["mean"] * scale for p in POLICIES])
        lows = np.asarray([result[p][metric]["ci_low"] * scale for p in POLICIES])
        highs = np.asarray([result[p][metric]["ci_high"] * scale for p in POLICIES])
        for i, (mean, low, high, color) in enumerate(zip(means, lows, highs, colors)):
            ax.errorbar(mean, i, xerr=[[mean-low], [high-mean]], fmt="o", color=color,
                        ecolor=color, capsize=3, markersize=7)
        ax.axvline(means[1], color="#4c78a8", linestyle="--", alpha=.5, linewidth=1)
        ax.set_yticks(y, labels if ax in axes[:, 0] else [""] * len(labels))
        ax.invert_yaxis(); ax.set_xlabel(xlabel); ax.grid(axis="x", alpha=.2)
    axes[1, 0].ticklabel_format(axis="x", style="plain")
    fig.suptitle("E17 Stage B historical replay: six-policy quality and complete cost", fontsize=15)
    fig.text(.5, .01, "† $1/M input + $1/M output; not an actual local-Qwen bill.  ‡ UCSB SOP only.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .96))
    for suffix in ("svg", "png"):
        path = R / f"stage_b_policy_quality_cost_ci.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight", metadata={"Date": None})
        if suffix == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
