"""Summarize the weighted stratified AgentRx judge sample.

The report keeps exact v3 evidence-backed counts separate from AgentRx's
weighted estimates for the formerly unresolved population.  H4 is reported as
a privileged sensitivity slice and is excluded from the primary H0--H3 table.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from pipeline import REPO, ROOTS


SOURCE = REPO / "iclr_paper/eval/20260919/agentrx_full/results/root_cause_annotations.jsonl.gz"
RUN = REPO / "iclr_paper/eval/20260920/agentrx_stratified"
BENCHMARKS = ("Hotpot FullWiki", "Hotpot Context", "LiveMath", "SQuAD")
LABELS = {
    "procedural": "Procedural",
    "reasoning_planning": "Reasoning/planning",
    "execution_tool": "Execution/tool",
    "state_grounding": "State/grounding",
    "horizon_termination": "Horizon/termination",
    "factual_knowledge_recall": "Factual knowledge/recall",
    "unjustified_abstention_calibration": "Abstention/calibration",
    "evaluation_answer_contract": "Evaluation/answer contract",
    "undetermined": "Undetermined",
}
CATEGORIES = ROOTS + ("undetermined",)
COLORS = {
    "procedural": "#4c78a8", "reasoning_planning": "#f58518",
    "execution_tool": "#e45756", "state_grounding": "#72b7b2",
    "horizon_termination": "#54a24b", "factual_knowledge_recall": "#eeca3b",
    "unjustified_abstention_calibration": "#b279a2",
    "evaluation_answer_contract": "#ff9da6", "undetermined": "#bab0ac",
}


def load_results(path: Path) -> list[dict]:
    rows = []
    seen = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["execution_id"] in seen:
                continue
            seen.add(row["execution_id"])
            if row.get("error"):
                row["paper1_root"] = "undetermined"
            rows.append(row)
    return rows


def exact_ledger() -> tuple[dict, dict]:
    known = defaultdict(Counter)
    population = defaultdict(Counter)
    with gzip.open(SOURCE, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            benchmark = row.get("benchmark")
            if benchmark not in BENCHMARKS or row.get("root_tier") == "not_applicable":
                continue
            scope = "H4" if row.get("harness") == "H4" else "H0-H3"
            population[(benchmark, scope)]["failures"] += 1
            if row.get("root_tier") in {"candidate_only", "undetermined"}:
                population[(benchmark, scope)]["unresolved"] += 1
            elif row.get("v3_confirmed_root") in ROOTS:
                known[(benchmark, scope)][row["v3_confirmed_root"]] += 1
            else:
                known[(benchmark, scope)]["undetermined"] += 1
    return known, population


def weighted_counts(rows: list[dict], scope: str) -> dict[str, Counter]:
    out = defaultdict(Counter)
    for row in rows:
        row_scope = "H4" if row.get("harness") == "H4" else "H0-H3"
        if row_scope != scope:
            continue
        root = row.get("paper1_root")
        if root not in CATEGORIES:
            root = "undetermined"
        out[row["benchmark"]][root] += float(row["sampling_weight"])
    return out


def quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    if not values:
        return float("nan")
    pos = q * (len(values) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def bootstrap(rows: list[dict], known: dict, population: dict, scope: str,
              replicates: int, seed: int) -> dict:
    """Task-cluster bootstrap with design weights, conditional on sampled strata."""
    rng = random.Random(seed)
    output = {}
    for benchmark in BENCHMARKS:
        clusters = defaultdict(Counter)
        for row in rows:
            row_scope = "H4" if row.get("harness") == "H4" else "H0-H3"
            if row["benchmark"] != benchmark or row_scope != scope:
                continue
            root = row.get("paper1_root")
            if root not in CATEGORIES:
                root = "undetermined"
            clusters[str(row["task_id"])][root] += float(row["sampling_weight"])
        values = list(clusters.values())
        unresolved_n = population[(benchmark, scope)]["unresolved"]
        failures_n = population[(benchmark, scope)]["failures"]
        draws = {root: [] for root in CATEGORIES}
        if values and replicates:
            for _ in range(replicates):
                summed = Counter()
                for _ in values:
                    summed.update(rng.choice(values))
                denominator = sum(summed.values()) or 1
                for root in CATEGORIES:
                    estimated_unknown = unresolved_n * summed[root] / denominator
                    total = known[(benchmark, scope)][root] + estimated_unknown
                    draws[root].append(100 * total / failures_n if failures_n else 0)
        output[benchmark] = {
            root: {"low": quantile(draws[root], .025), "high": quantile(draws[root], .975)}
            for root in CATEGORIES
        }
    return output


def stable_uniform(text: str) -> float:
    value = int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)
    return (value + 1) / (16 ** 16 + 1)


def audit_queue(rows: list[dict], path: Path) -> None:
    selected = []
    for benchmark in BENCHMARKS:
        pool = [row for row in rows if row["benchmark"] == benchmark and not row.get("error")]
        representative = sorted(
            pool,
            key=lambda row: -math.log(stable_uniform("rep:" + row["execution_id"]))
            / max(float(row["sampling_weight"]), 1e-9),
        )[:50]
        used = {row["execution_id"] for row in representative}
        remaining = [row for row in pool if row["execution_id"] not in used]
        by_root = defaultdict(list)
        for row in remaining:
            by_root[row.get("paper1_root", "undetermined")].append(row)
        for values in by_root.values():
            values.sort(key=lambda row: (-int(row.get("ir_steps") or 0),
                                         stable_uniform("diag:" + row["execution_id"])))
        diagnostic = []
        roots = sorted(by_root, key=lambda root: (len(by_root[root]), root))
        while roots and len(diagnostic) < 50:
            next_roots = []
            for root in roots:
                if by_root[root] and len(diagnostic) < 50:
                    diagnostic.append(by_root[root].pop(0))
                if by_root[root]:
                    next_roots.append(root)
            roots = next_roots
        for tier, values in (("weighted_representative", representative),
                             ("diagnostic_balanced", diagnostic)):
            for row in values:
                selected.append({
                    **row, "audit_tier": tier, "audit_status": "pending_human_review",
                    "human_root": None, "human_critical_step": None,
                    "human_agrees_with_agentrx": None, "human_notes": None,
                })
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as target:
        for row in selected:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_summary(rows: list[dict], known: dict, population: dict, scope: str,
                  ci: dict) -> dict:
    estimated = weighted_counts(rows, scope)
    benches = {}
    for benchmark in BENCHMARKS:
        failures = population[(benchmark, scope)]["failures"]
        unresolved = population[(benchmark, scope)]["unresolved"]
        sampled_weight = sum(estimated[benchmark].values())
        scale = unresolved / sampled_weight if sampled_weight else 0
        roots = {}
        for root in CATEGORIES:
            unresolved_count = estimated[benchmark][root] * scale
            count = known[(benchmark, scope)][root] + unresolved_count
            roots[root] = {
                "estimated_count": count,
                "percent": 100 * count / failures if failures else 0,
                "ci95_low": ci[benchmark][root]["low"],
                "ci95_high": ci[benchmark][root]["high"],
                "exact_v3_count": known[(benchmark, scope)][root],
                "estimated_unresolved_count": unresolved_count,
            }
        benches[benchmark] = {"failures": failures, "unresolved": unresolved,
                              "sample_n": sum(1 for row in rows if row["benchmark"] == benchmark
                                              and ("H4" if row.get("harness") == "H4" else "H0-H3") == scope),
                              "roots": roots}
    return {"scope": scope, "benchmarks": benches}


def write_csv(summary: dict, path: Path) -> None:
    with path.open("w", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(["scope", "benchmark", "failures", "unresolved", "sample_n", "root",
                         "estimated_count", "percent", "ci95_low", "ci95_high",
                         "exact_v3_count", "estimated_unresolved_count"])
        for benchmark, data in summary["benchmarks"].items():
            for root, value in data["roots"].items():
                writer.writerow([summary["scope"], benchmark, data["failures"], data["unresolved"],
                                 data["sample_n"], root, value["estimated_count"], value["percent"],
                                 value["ci95_low"], value["ci95_high"], value["exact_v3_count"],
                                 value["estimated_unresolved_count"]])


def write_svg(summary: dict, path: Path) -> None:
    width, height = 1180, 420
    left, top, bar_w, bar_h, gap = 190, 95, 860, 42, 28
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#222}.title{font-size:22px;font-weight:700}.label{font-size:15px}.legend{font-size:12px}</style>',
             '<text x="30" y="38" class="title">Estimated failure composition (H0–H3)</text>',
             '<text x="30" y="64" class="label">Exact v3 evidence counts + weighted AgentRx estimate for the formerly unresolved population</text>']
    for i, benchmark in enumerate(BENCHMARKS):
        y = top + i * (bar_h + gap)
        parts.append(f'<text x="{left-12}" y="{y+27}" text-anchor="end" class="label">{html.escape(benchmark)}</text>')
        x = left
        for root in CATEGORIES:
            pct = summary["benchmarks"][benchmark]["roots"][root]["percent"]
            w = bar_w * pct / 100
            parts.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{bar_h}" fill="{COLORS[root]}"/>')
            x += w
        parts.append(f'<rect x="{left}" y="{y}" width="{bar_w}" height="{bar_h}" fill="none" stroke="#333" stroke-width="0.7"/>')
    lx, ly = 32, 350
    for i, root in enumerate(CATEGORIES):
        col, row = i % 5, i // 5
        x, y = lx + col * 225, ly + row * 28
        parts.append(f'<rect x="{x}" y="{y-12}" width="14" height="14" fill="{COLORS[root]}"/>')
        parts.append(f'<text x="{x+20}" y="{y}" class="legend">{html.escape(LABELS[root])}</text>')
    parts.append('</svg>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n")


def calibration_summary(path: Path) -> dict | None:
    if not path.is_file():
        return None
    rows = load_results(path)
    output = {"status": "agreement with automated v3 evidence labels; not human accuracy",
              "sample_n": len(rows), "by_benchmark": {}, "confusion_weighted": {}}
    confusion = defaultdict(Counter)
    for benchmark in BENCHMARKS:
        subset = [row for row in rows if row["benchmark"] == benchmark]
        total = sum(float(row["sampling_weight"]) for row in subset)
        agree = sum(float(row["sampling_weight"]) for row in subset
                    if row.get("paper1_root") == row.get("v3_root"))
        output["by_benchmark"][benchmark] = {
            "sample_n": len(subset), "weighted_agreement_percent": 100 * agree / total if total else 0,
            "unweighted_agreement_percent": (100 * sum(row.get("paper1_root") == row.get("v3_root")
                                                        for row in subset) / len(subset)) if subset else 0,
        }
        for row in subset:
            confusion[str(row.get("v3_root"))][str(row.get("paper1_root"))] += float(row["sampling_weight"])
    output["confusion_weighted"] = {truth: dict(values) for truth, values in confusion.items()}
    return output


def pct_cell(value: dict) -> str:
    return f'{value["percent"]:.2f}% [{value["ci95_low"]:.2f}, {value["ci95_high"]:.2f}]'


def usage_summary(rows: list[dict]) -> dict:
    elapsed = [float(row.get("elapsed_seconds") or 0) for row in rows]
    ordered = sorted(elapsed)
    p95 = ordered[int(.95 * (len(ordered) - 1))] if ordered else 0
    totals = Counter()
    endpoints = Counter()
    for row in rows:
        totals.update({key: int((row.get("judge_usage") or {}).get(key) or 0)
                       for key in ("prompt_tokens", "completion_tokens", "total_tokens")})
        endpoints[row.get("endpoint") or "unknown"] += 1
    return {
        "token_totals": dict(totals),
        "token_accounting": "retained successful request only; discarded parse-retry attempts are not recoverable from the saved row and totals are a lower bound",
        "mean_total_tokens_per_judgment": totals["total_tokens"] / len(rows) if rows else 0,
        "elapsed_seconds_median_per_judgment": statistics.median(elapsed) if elapsed else 0,
        "elapsed_seconds_p95_per_judgment": p95,
        "elapsed_seconds_max_per_judgment": max(elapsed, default=0),
        "endpoint_counts": dict(sorted(endpoints.items())),
        "compact_fallback_rows": sum(row.get("judge_mode") == "compact_fallback" for row in rows),
        "trajectory_truncated_fallback_rows": sum(bool(row.get("trajectory_truncated_for_fallback")) for row in rows),
    }


def write_report(primary: dict, h4: dict, rows: list[dict], path: Path, replicates: int,
                 calibration: dict | None, usage: dict) -> None:
    errors = sum(bool(row.get("error")) for row in rows)
    lines = [
        "# Stratified AgentRx judge-stage failure study",
        "",
        f"This run judged **{len(rows):,}** stratified unresolved executions from four benchmarks. "
        f"It produced **{errors} inference errors**. The primary table excludes H4; H4 remains a "
        "separate privileged-feedback sensitivity slice.",
        "",
        "> Status: AgentRx judge-stage labels are model-assisted causal hypotheses, not human gold labels. "
        "The 400-case queue is `pending_human_review`; no human agreement estimate is reported yet.",
        "",
        "## Resolved configuration",
        "",
        "| Field | Effective value |",
        "|---|---|",
        "| Source population | 175,948 formerly unresolved failed executions from four frozen benchmark test ledgers |",
        "| Sample | 8,000; seed 42; 1,156 strata; one per stratum then capped proportional allocation |",
        "| Strata | benchmark × model × skill × harness × budget × failure signature |",
        "| Benchmark quotas | FullWiki 3,000; Hotpot Context 1,700; LiveMath 1,650; SQuAD 1,650 |",
        "| Existing labels | v3 evidence-backed labels retained unchanged |",
        "| Primary scope | H0–H3; H4 reported separately |",
        "| Judge | Qwen/Qwen3.5-9B, pinned revision, local vLLM 0.23.0 |",
        "| Sampling | temperature 0; thinking false; 1,024 output tokens; strict JSON schema |",
        "| Fallback | 128-token two-field schema; trajectory trimming flagged when required |",
        "| Parallelism | 8 single-GPU endpoints; 32 concurrent requests |",
        "| Reference data | Checked-in benchmark test items; post-hoc and unavailable to the evaluated agent |",
        "| Uncertainty | 2,000 task-ID cluster bootstrap replicates |",
        "| Human audit | 400-row queue generated; pending |",
        "",
        "Full sanitized runtime details are in `qwen_runtime_config.json`; the analysis protocol is in `resolved_config.json`.",
        "",
        "### Preflight validity gate",
        "",
        "An initial no-reference diagnostic was stopped after 3,450 rows and excluded. The upstream single-pass judge did not actually interpolate its `ground_truth` argument, so semantic mismatches were over-assigned to `Evaluation/answer contract`. The final frozen run supplies checked-in reference/evaluator evidence and enforces taxonomy-based admissible categories per row.",
        "",
        "![Weighted H0–H3 failure composition](figures/weighted_failure_composition_h0_h3.svg)",
        "",
        "## Primary H0–H3 estimate",
        "",
        f"Intervals are 95% task-cluster bootstrap intervals ({replicates:,} replicates) with sampling "
        "weights. They condition on the sampled strata and do not include judge-model calibration error.",
        "",
        "| Benchmark | Failed n | Unresolved n | Sample n | " + " | ".join(LABELS[root] for root in CATEGORIES) + " |",
        "|---|---:|---:|---:|" + "---:|" * len(CATEGORIES),
    ]
    for benchmark in BENCHMARKS:
        data = primary["benchmarks"][benchmark]
        lines.append("| " + " | ".join([
            benchmark, f'{data["failures"]:,}', f'{data["unresolved"]:,}', f'{data["sample_n"]:,}',
            *[pct_cell(data["roots"][root]) for root in CATEGORIES],
        ]) + " |")
    lines += ["", "## Weighted result synopsis", ""]
    for benchmark in BENCHMARKS:
        data = primary["benchmarks"][benchmark]
        dominant = max(CATEGORIES, key=lambda root: data["roots"][root]["percent"])
        undetermined = data["roots"]["undetermined"]["percent"]
        value = data["roots"][dominant]
        lines.append(f'- **{benchmark}:** dominant estimate `{LABELS[dominant]}` '
                     f'{value["percent"]:.2f}% (95% CI {value["ci95_low"]:.2f}–{value["ci95_high"]:.2f}); '
                     f'`Undetermined` {undetermined:.2f}%.')
    lines += ["", "These percentages describe the judge-stage hypotheses after design weighting. "
              "They become mechanistic evidence only to the extent supported by the automated calibration anchor and subsequent human audit.",
              "", "### Paper-use decision", "",
              "- **SQuAD:** the answer-contract mechanism is the strongest candidate and is consistent with the perfect automated calibration anchor; use it only with an explicit extraction/interface definition and human examples.",
              "- **Hotpot Context:** answer-contract failures are substantial, but the large Undetermined share prevents a single-cause story; present it as interface-sensitive with unresolved semantic failures.",
              "- **LiveMath:** the saved trajectory usually establishes only that the selected option is wrong. The defensible finding is non-identifiability from current logs, not a dominant latent cause.",
              "- **Hotpot FullWiki:** the judge assigns most unresolved cases to factual recall, but the calibration anchor contains no factual-recall gold. Do not promote this prevalence until human review separates recall from failed search, grounding, and synthesis.",
              "", "## H4 privileged sensitivity slice", "",
              "H4 can read privileged outcome feedback and is excluded from the deployable primary estimate.", "",
              "| Benchmark | Failed n | Unresolved n | Sample n | Dominant estimated roots |",
              "|---|---:|---:|---:|---|"]
    for benchmark in BENCHMARKS:
        data = h4["benchmarks"][benchmark]
        ordered = sorted(CATEGORIES, key=lambda root: data["roots"][root]["percent"], reverse=True)[:3]
        dominant = "; ".join(f'{LABELS[root]} {data["roots"][root]["percent"]:.1f}%'
                             for root in ordered if data["roots"][root]["percent"] > 0)
        lines.append(f'| {benchmark} | {data["failures"]:,} | {data["unresolved"]:,} | '
                     f'{data["sample_n"]:,} | {dominant or "NA"} |')
    if calibration:
        lines += ["", "## Automated calibration anchor", "",
                  "Agreement below is against existing v3 evidence-backed automated labels. It is a pipeline consistency check, not human-label accuracy.", "",
                  "| Benchmark | Sample n | Weighted agreement | Unweighted agreement |", "|---|---:|---:|---:|"]
        for benchmark in BENCHMARKS:
            data = calibration["by_benchmark"][benchmark]
            lines.append(f'| {benchmark} | {data["sample_n"]:,} | '
                         f'{data["weighted_agreement_percent"]:.2f}% | '
                         f'{data["unweighted_agreement_percent"]:.2f}% |')
    lines += ["", "## Judge resource use", "",
              "| Quantity | Observed |", "|---|---:|",
              f'| Retained prompt tokens (lower bound) | {usage["token_totals"].get("prompt_tokens", 0):,} |',
              f'| Retained completion tokens (lower bound) | {usage["token_totals"].get("completion_tokens", 0):,} |',
              f'| Retained total tokens (lower bound) | {usage["token_totals"].get("total_tokens", 0):,} |',
              f'| Mean retained tokens / judgment | {usage["mean_total_tokens_per_judgment"]:,.1f} |',
              f'| Median request latency | {usage["elapsed_seconds_median_per_judgment"]:.2f} s |',
              f'| P95 request latency | {usage["elapsed_seconds_p95_per_judgment"]:.2f} s |',
              f'| Main-run wall clock | {usage.get("main_wall_clock_seconds", "not captured")} s |',
              f'| Compact fallback rows | {usage["compact_fallback_rows"]:,} |',
              f'| Fallback rows with trajectory truncation | {usage["trajectory_truncated_fallback_rows"]:,} |']
    lines += ["", "Token totals count the retained successful request for each final row. Discarded parse-retry attempts were not accumulated by the upstream AgentRx interface, so monetary/token accounting is a lower bound; wall-clock latency is measured."]
    lines += [
        "", "## What is and is not identified", "",
        "- Exact v3 evidence-backed labels remain unchanged. AgentRx is used only to estimate the composition of the formerly unresolved population.",
        "- Sampling covers benchmark × model × skill × harness × budget × failure-signature strata; weights recover each stratum's population size.",
        "- Per-row admissible roots follow the written taxonomy and observable evidence requirements; they are not selected from aggregate prevalence.",
        "- The confidence intervals measure finite sampled-task variation. They do not measure taxonomy validity, prompt sensitivity, or Qwen judge bias.",
        "- A causal label should be promoted to a paper claim only after evidence review establishes the earliest decisive, unrecovered failure step.",
        "", "## Artifacts", "",
        "- Weighted machine-readable summary: `results/weighted_summary.json`",
        "- Tidy table: `results/weighted_composition.csv`",
        "- Pending 400-case human audit queue: `results/manual_audit_queue.jsonl`",
        "- Human adjudication instructions: `human_audit_protocol.md`",
        "- Automated v3 calibration judgments: `results/calibration_judgments.jsonl`",
        "- Raw sampled judgments: `results/judgments.jsonl`",
        "- Sampling design: `sampling_summary.json` and `sample_manifest.jsonl.gz`",
        "- Effective runtime config: `runtime/run_config.json`",
        "", "## Reproduction", "",
        "```bash",
        "UV_CACHE_DIR=/tmp/uv_cache_paper1 uv run --no-project python paper1_final_implenment/root_cause/agentrx_stratified.py sample",
        "UV_CACHE_DIR=/tmp/uv_cache_paper1 uv run --no-project python paper1_final_implenment/root_cause/agentrx_stratified.py run --endpoints <eight-local-vllm-endpoints> --concurrency 32",
        "UV_CACHE_DIR=/tmp/uv_cache_paper1 uv run --no-project python paper1_final_implenment/root_cause/agentrx_stratified.py retry-errors --endpoints <eight-local-vllm-endpoints>",
        "UV_CACHE_DIR=/tmp/uv_cache_paper1 uv run --no-project python paper1_final_implenment/root_cause/agentrx_stratified_report.py",
        "```",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--expected", type=int, default=8000)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    rows = load_results(run / "results/judgments.jsonl")
    if len(rows) != args.expected and not args.allow_partial:
        raise RuntimeError(f"expected {args.expected} unique results, found {len(rows)}")
    known, population = exact_ledger()
    calibration = calibration_summary(run / "results/calibration_judgments.jsonl")
    usage = usage_summary(rows)
    completion_path = run / "runtime/run_completion.json"
    if completion_path.is_file():
        usage["main_wall_clock_seconds"] = json.loads(completion_path.read_text()).get("wall_clock_seconds")
    summaries = {}
    for scope in ("H0-H3", "H4"):
        ci = bootstrap(rows, known, population, scope, args.bootstrap_replicates, args.seed)
        summaries[scope] = build_summary(rows, known, population, scope, ci)
    payload = {
        "schema_version": "1.0", "status": "model-assisted estimate; human audit pending",
        "sample_results": len(rows), "inference_errors": sum(bool(row.get("error")) for row in rows),
        "judge_resource_use": usage,
        "bootstrap": {"unit": "task_id", "replicates": args.bootstrap_replicates, "seed": args.seed,
                      "limitation": "conditional on sampled strata; excludes judge calibration error"},
        "automated_calibration": calibration,
        "primary": summaries["H0-H3"], "privileged_h4": summaries["H4"],
    }
    results = run / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "weighted_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    write_csv(summaries["H0-H3"], results / "weighted_composition.csv")
    audit_queue(rows, results / "manual_audit_queue.jsonl")
    write_svg(summaries["H0-H3"], run / "figures/weighted_failure_composition_h0_h3.svg")
    write_report(summaries["H0-H3"], summaries["H4"], rows, run / "analysis.md",
                 args.bootstrap_replicates, calibration, usage)
    report_path = run / "analysis.md"
    try:
        report_label = str(report_path.relative_to(REPO))
    except ValueError:
        report_label = str(report_path)
    print(json.dumps({"rows": len(rows), "errors": payload["inference_errors"],
                      "report": report_label}, indent=2))


if __name__ == "__main__":
    main()
