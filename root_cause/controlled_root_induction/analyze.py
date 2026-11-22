"""Analyze the matched controlled root-induction pilot."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "outputs/controlled_root_induction/execution_tool_pilot_v2"
DEFAULT_REPORT = ROOT / "iclr_paper/eval/20260922/controlled_root_induction_execution_tool_v2"
CONDITIONS = (
    "unperturbed_aa_1", "unperturbed_aa_2", "injected_generic_retry", "injected_targeted_h2"
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    index = (len(ordered) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - index) + ordered[hi] * (index - lo)


def bootstrap_macro(rows: dict[str, list[dict[str, float]]], fn: Callable[[list[dict[str, float]]], float],
                    replicates: int, seed: int) -> tuple[float, float]:
    rng = random.Random(seed)
    samples = []
    benchmarks = sorted(rows)
    for _ in range(replicates):
        per_benchmark = []
        for benchmark in benchmarks:
            pool = rows[benchmark]
            draw = [pool[rng.randrange(len(pool))] for _ in pool]
            per_benchmark.append(fn(draw))
        samples.append(sum(per_benchmark) / len(per_benchmark))
    return percentile(samples, 0.025), percentile(samples, 0.975)


def load_matched(root: Path) -> tuple[dict[str, list[dict[str, float]]], list[dict[str, Any]]]:
    raw: dict[tuple[str, str], dict[str, Any]] = defaultdict(dict)
    all_records = []
    for path in sorted((root / "records").glob("*/*/*.json")):
        record = read_json(path)
        all_records.append(record)
        raw[(record["benchmark"], str(record["task_id"]))][record["condition"]] = record
    matched: dict[str, list[dict[str, float]]] = defaultdict(list)
    for (benchmark, task_id), cells in raw.items():
        if not all(name in cells for name in CONDITIONS):
            continue
        row = {name: float(cells[name]["primary_metric"]) for name in CONDITIONS}
        row["task_id"] = task_id  # type: ignore[assignment]
        row["aa_discordant"] = float(row["unperturbed_aa_1"] != row["unperturbed_aa_2"])
        row["injection_generic"] = float(bool(cells["injected_generic_retry"].get("injection", {}).get("triggered")))
        row["injection_targeted"] = float(bool(cells["injected_targeted_h2"].get("injection", {}).get("triggered")))
        row["earlier_competing_generic"] = float(bool(cells["injected_generic_retry"].get("injection", {}).get("earlier_competing_error")))
        row["earlier_competing_targeted"] = float(bool(cells["injected_targeted_h2"].get("injection", {}).get("earlier_competing_error")))
        row["eligible"] = float(row["unperturbed_aa_1"] == 1.0)
        matched[benchmark].append(row)
    return matched, all_records


def mean(rows: list[dict[str, float]], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows) if rows else math.nan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    config = read_json(args.input / "resolved_effective_config.json")
    matched, all_records = load_matched(args.input)
    errors = [row for row in all_records if row.get("error")]
    if errors:
        raise SystemExit(f"fail closed: {len(errors)} infrastructure-error records")
    eligible = {benchmark: [row for row in rows if row["eligible"]] for benchmark, rows in matched.items()}
    eligible = {benchmark: rows for benchmark, rows in eligible.items() if rows}
    summaries = {}
    for benchmark, rows in matched.items():
        erows = [row for row in rows if row["eligible"]]
        summaries[benchmark] = {
            "matched_tasks": len(rows), "eligible_baseline_successes": len(erows),
            "condition_performance_all": {name: mean(rows, name) for name in CONDITIONS},
            "condition_performance_eligible": {name: mean(erows, name) for name in CONDITIONS} if erows else {},
            "aa_discordance": mean(rows, "aa_discordant"),
            "injection_fidelity_eligible": min(mean(erows, "injection_generic"), mean(erows, "injection_targeted")) if erows else math.nan,
            "earlier_competing_root_eligible": max(mean(erows, "earlier_competing_generic"), mean(erows, "earlier_competing_targeted")) if erows else math.nan,
            "targeted_minus_generic": mean(erows, "injected_targeted_h2") - mean(erows, "injected_generic_retry") if erows else math.nan,
            "generic_minus_baseline": mean(erows, "injected_generic_retry") - mean(erows, "unperturbed_aa_1") if erows else math.nan,
        }
    effect = lambda rows: mean(rows, "injected_targeted_h2") - mean(rows, "injected_generic_retry")
    noise = lambda rows: mean(rows, "unperturbed_aa_2") - mean(rows, "unperturbed_aa_1")
    pooled_effect = sum(effect(rows) for rows in eligible.values()) / len(eligible) if eligible else math.nan
    pooled_noise = sum(noise(rows) for rows in eligible.values()) / len(eligible) if eligible else math.nan
    effect_ci = bootstrap_macro(eligible, effect, config["bootstrap_replicates"], config["bootstrap_seed"]) if eligible else (math.nan, math.nan)
    noise_ci = bootstrap_macro(eligible, noise, config["bootstrap_replicates"], config["bootstrap_seed"] + 1) if eligible else (math.nan, math.nan)
    result = {
        "schema_version": 1,
        "experiment": config["experiment"],
        "status": "pilot_complete",
        "scope": "source-side pilot; locked TEST untouched",
        "records": len(all_records),
        "matched_tasks": sum(len(rows) for rows in matched.values()),
        "eligible_tasks": sum(len(rows) for rows in eligible.values()),
        "per_benchmark": summaries,
        "macro_targeted_minus_generic": pooled_effect,
        "macro_targeted_minus_generic_ci95": effect_ci,
        "macro_aa_noise": pooled_noise,
        "macro_aa_noise_ci95": noise_ci,
        "gates": {
            "induction_fidelity": all(value["injection_fidelity_eligible"] >= config["induction_fidelity_gate"] for value in summaries.values() if value["eligible_baseline_successes"]),
            "earlier_competing_root": all(value["earlier_competing_root_eligible"] <= config["earlier_competing_root_ceiling"] for value in summaries.values() if value["eligible_baseline_successes"]),
            "root_selectivity_positive_point_estimate": pooled_effect > 0,
            "root_selectivity_ci_above_zero": effect_ci[0] > 0,
            "full_sample_size_gate": all(value["eligible_baseline_successes"] >= config["locked_full_experiment_min_tasks_per_benchmark_root"] for value in summaries.values()),
        },
        "claim_boundary": "This pilot can validate the manipulation and adapter, but cannot establish multi-root portability or replace the preregistered >=50-task locked experiment.",
    }
    args.report.mkdir(parents=True, exist_ok=True)
    write_json(args.report / "results.json", result)
    lines = [
        "# Controlled Execution/tool root-induction pilot", "",
        "This source-side pilot crosses every task with two unperturbed A/A runs, an injected transient tool failure with generic retry feedback, and the same injected failure with actionable H2 feedback. Locked TEST data are not used.", "",
        "## Results", "",
        "| Benchmark | Matched | Eligible baseline successes | A/A discordance | Generic performance | Targeted H2 performance | Targeted − generic | Injection fidelity | Earlier competing root |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for benchmark, row in summaries.items():
        perf = row["condition_performance_eligible"]
        lines.append(
            f"| {benchmark} | {row['matched_tasks']} | {row['eligible_baseline_successes']} | {row['aa_discordance']:.1%} | "
            f"{perf.get('injected_generic_retry', math.nan):.1%} | {perf.get('injected_targeted_h2', math.nan):.1%} | "
            f"{row['targeted_minus_generic'] * 100:+.1f} pp | {row['injection_fidelity_eligible']:.1%} | {row['earlier_competing_root_eligible']:.1%} |"
        )
    lines += [
        "", f"Macro targeted effect: **{pooled_effect * 100:+.2f} pp**, task-cluster bootstrap 95% CI **[{effect_ci[0] * 100:+.2f}, {effect_ci[1] * 100:+.2f}] pp**.",
        "", f"Macro A/A noise: **{pooled_noise * 100:+.2f} pp**, 95% CI **[{noise_ci[0] * 100:+.2f}, {noise_ci[1] * 100:+.2f}] pp**.",
        "", "## Interpretation boundary", "",
        result["claim_boundary"], "",
        "The full cross-benchmark claim still requires at least two induced roots, at least 50 eligible tasks per benchmark × root cell, a crossed action set, and locked leave-one-benchmark-out evaluation.", "",
        "## Reproducibility", "",
        f"- Raw output: `{args.input}`", f"- Resolved config: `{args.input / 'resolved_effective_config.json'}`",
        f"- Machine-readable results: `{args.report / 'results.json'}`", "",
    ]
    (args.report / "analysis.md").write_text("\n".join(lines))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
