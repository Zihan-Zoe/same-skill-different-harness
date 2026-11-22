#!/usr/bin/env python3
"""Retrospective randomized replay of root-cause-conditioned interventions.

The script makes no model calls.  It freezes a Qwen NoSkill+H1+Medium repeat-1
source, assigns one predeclared arm using metadata only, and only then joins the
already-recorded matched outcome.  The design is a replay diagnostic, not a
prospective randomized trial.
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

os.environ.setdefault("MPLCONFIGDIR", "/tmp/paper1-root-replay-mpl")

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from paper_router.code.cost_audit import extract_measurements
from paper_router.code.ingest_api_token_usage import PRICING


REPO = Path(__file__).resolve().parents[2]
LEDGER = REPO / "iclr_paper/eval/20260919/agentrx_full/results/root_cause_annotations.jsonl.gz"
LIVEMATH = REPO / "iclr_paper/eval/20260920/livemath_three_root_audit/results/execution_judgments.jsonl.gz"
API_AUDIT = REPO / "outputs/cross_model/paper1_api_budget_repeat1_outputs_20260911/runs/gpt56/provider_audit.jsonl"
API_RUN = REPO / "outputs/cross_model/paper1_api_budget_repeat1_outputs_20260911/runs/gpt56/test"
OUT = REPO / "iclr_paper/eval/20260922/root_cause_randomized_intervention_replay"

SOURCE_MODEL = "Qwen3.5-9B"
TARGET_MODEL = "GPT-5.6"
SEED = 42
PERMUTATIONS = 2_000
EPS = 1e-9

BENCHMARKS = (
    "Spreadsheet", "LiveMath", "UCSB SOP", "Amazon", "SimpleQA", "SQuAD",
    "Hotpot Context", "Hotpot FullWiki",
)
BENCH_DIR = {
    "Spreadsheet": "spreadsheet",
    "LiveMath": "livemath",
    "UCSB SOP": "ucsb",
    "Amazon": "amazon",
    "SimpleQA": "simpleqa",
    "SQuAD": "squad",
    "Hotpot Context": "hotpot_context",
    "Hotpot FullWiki": "hotpot_fullwiki",
}
ROOTS = (
    "procedural", "reasoning_planning", "execution_tool", "state_grounding",
    "horizon_termination", "factual_knowledge_recall",
    "unjustified_abstention_calibration", "evaluation_answer_contract",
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
ARMS = ("rerun", "skill", "harness", "budget", "model")
ACTIVE_ARMS = ARMS[1:]
ARM_LABELS = {
    "rerun": "Same-config rerun",
    "skill": "Trace2Skill",
    "harness": "H2",
    "budget": "High",
    "model": "GPT-5.6",
}
OLD_TO_NEW = {"reasoning": "reasoning_planning", "ambiguous": "undetermined", None: "undetermined"}

def serial(value):
    if isinstance(value, dict):
        return {str(key): serial(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(item) for item in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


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


def key(row: dict) -> tuple:
    return (
        row["benchmark"], str(row["task_id"]), row["model"], row["skill"],
        row["harness"], row["budget"], int(row["repeat"]),
    )


def target_key(source: dict, arm: str) -> tuple:
    base = (source["benchmark"], str(source["task_id"]))
    if arm == "rerun":
        return base + (SOURCE_MODEL, "NoSkill", "H1", "Medium", 2)
    if arm == "skill":
        return base + (SOURCE_MODEL, "Trace2Skill", "H1", "Medium", 1)
    if arm == "harness":
        return base + (SOURCE_MODEL, "NoSkill", "H2", "Medium", 1)
    if arm == "budget":
        return base + (SOURCE_MODEL, "NoSkill", "H1", "High", 1)
    if arm == "model":
        return base + (TARGET_MODEL, "NoSkill", "H1", "Medium", 1)
    raise KeyError(arm)


def load_livemath_roots() -> dict[str, tuple[str, str]]:
    result = {}
    for row in read_jsonl_gz(LIVEMATH):
        if row["evidence_status"] == "runtime_excluded":
            root = "execution_tool"
        else:
            root = OLD_TO_NEW.get(row["best_root"], row["best_root"])
        result[row["execution_id"]] = (root, f"livemath:{row['evidence_status']}")
    return result


def frozen_root(row: dict, livemath: dict[str, tuple[str, str]]) -> tuple[str, str]:
    if row["benchmark"] == "LiveMath":
        return livemath[row["execution_id"]]
    root = row.get("primary_root") or row.get("provisional_root") or "undetermined"
    root = OLD_TO_NEW.get(root, root)
    if row.get("primary_root"):
        basis = f"agentrx_full:{row.get('root_tier', 'primary')}"
    elif row.get("provisional_root"):
        basis = "v3:provisional_answer"
    else:
        basis = "agentrx_full:undetermined"
    return root, basis


def load_response_surface() -> tuple[list[dict], dict[tuple, dict], dict]:
    """Load source metadata and required targets without consulting target outcomes."""
    livemath = load_livemath_roots()
    rows: dict[tuple, dict] = {}
    for row in read_jsonl_gz(LEDGER):
        if row["benchmark"] not in BENCHMARKS:
            continue
        model, repeat = row["model"], int(row["repeat"])
        needed = False
        if model == SOURCE_MODEL:
            needed = (
                (row["skill"], row["harness"], row["budget"], repeat)
                in {
                    ("NoSkill", "H1", "Medium", 1),
                    ("NoSkill", "H1", "Medium", 2),
                    ("Trace2Skill", "H1", "Medium", 1),
                    ("NoSkill", "H2", "Medium", 1),
                    ("NoSkill", "H1", "High", 1),
                }
            )
        elif model == TARGET_MODEL:
            needed = (
                row["skill"] == "NoSkill" and row["harness"] == "H1"
                and row["budget"] == "Medium" and repeat == 1
            )
        if needed:
            rows[key(row)] = row

    sources = []
    for item in rows.values():
        if key(item)[2:] != (SOURCE_MODEL, "NoSkill", "H1", "Medium", 1):
            continue
        source = {
            "execution_id": item["execution_id"],
            "benchmark": item["benchmark"],
            "task_id": str(item["task_id"]),
            "source_key": key(item),
            "source_score": float(item["score"]),
            "source_path": item["source"],
        }
        source["source_success"] = source["source_score"] >= 1.0 - EPS
        if source["source_success"]:
            source.update(root=None, root_basis=None)
        else:
            root, basis = frozen_root(item, livemath)
            source.update(root=root, root_basis=basis)
        sources.append(source)

    sources.sort(key=lambda row: (row["benchmark"], row["task_id"]))
    missing = Counter()
    for source in sources:
        for arm in ARMS:
            if target_key(source, arm) not in rows:
                missing[arm] += 1
    if missing:
        raise RuntimeError(f"missing target cells: {dict(missing)}")
    expected = sum(1 for row in rows.values() if key(row)[2:] == (SOURCE_MODEL, "NoSkill", "H1", "Medium", 1))
    if len(sources) != expected:
        raise RuntimeError("source extraction changed")
    audit = {
        "ledger": str(LEDGER.relative_to(REPO)),
        "ledger_sha256": sha256(LEDGER),
        "livemath": str(LIVEMATH.relative_to(REPO)),
        "livemath_sha256": sha256(LIVEMATH),
        "source_executions": len(sources),
        "source_failures": sum(not row["source_success"] for row in sources),
        "source_successes": sum(row["source_success"] for row in sources),
        "assigned_root_failures": sum(row.get("root") in ROOTS for row in sources),
        "undetermined_failures": sum(row.get("root") == "undetermined" for row in sources),
        "source_by_benchmark": dict(Counter(row["benchmark"] for row in sources)),
        "root_counts": dict(Counter(row.get("root") for row in sources if not row["source_success"])),
        "missing_targets": dict(missing),
    }
    return sources, rows, audit


def stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def freeze_assignments(sources: list[dict]) -> list[dict]:
    """Assign arms using source-visible metadata only; never read a target score."""
    strata = defaultdict(list)
    for source in sources:
        state = "success" if source["source_success"] else source["root"]
        strata[(source["benchmark"], state)].append(source)
    assigned = []
    for stratum, group in sorted(strata.items()):
        ordered = sorted(
            group,
            key=lambda row: stable_int(f"{SEED}|{row['benchmark']}|{row['task_id']}|{row['execution_id']}"),
        )
        offset = stable_int(f"{SEED}|stratum|{stratum}") % len(ARMS)
        for index, source in enumerate(ordered):
            arm = ARMS[(index + offset) % len(ARMS)]
            assigned.append({**source, "assigned_arm": arm, "target_key": target_key(source, arm)})
    assigned.sort(key=lambda row: (row["benchmark"], row["task_id"]))
    return assigned


def provider_gpt_cell_costs() -> dict[str, dict]:
    pricing = PRICING["gpt56"]
    windows = {}
    for benchmark in BENCHMARKS:
        summary_path = API_RUN / BENCH_DIR[benchmark] / "H1/Medium/no_skill/summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        end = summary_path.stat().st_mtime
        start = end - float(summary["elapsed_seconds"])
        windows[benchmark] = {
            "start": start, "end": end, "records": int(summary["records"]),
            "summary": str(summary_path.relative_to(REPO)), "calls": 0,
            "input": 0, "output": 0, "cache_read": 0, "cache_write": 0,
            "billed_tokens": 0, "elapsed": 0.0,
        }
    with API_AUDIT.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if not record.get("ok"):
                continue
            timestamp = float(record["time"])
            matches = [name for name, cell in windows.items() if cell["start"] <= timestamp <= cell["end"]]
            if len(matches) > 1:
                raise RuntimeError(f"overlapping provider windows: {matches}")
            if not matches:
                continue
            cell = windows[matches[0]]
            usage = record.get("usage") or {}
            values = {
                "input": int(usage.get("inputTokens") or 0),
                "output": int(usage.get("outputTokens") or 0),
                "cache_read": int(usage.get("cacheReadInputTokens") or 0),
                "cache_write": int(usage.get("cacheWriteInputTokens") or 0),
            }
            cell["calls"] += 1
            for component, value in values.items():
                cell[component] += value
            cell["billed_tokens"] += sum(values.values())
            cell["elapsed"] += float(record.get("elapsed_seconds") or 0.0)
    for benchmark, cell in windows.items():
        cell["estimated_usd"] = sum(
            cell[component] * float(pricing[component]) / 1_000_000
            for component in ("input", "output", "cache_read", "cache_write")
        )
        n = cell["records"]
        cell["per_execution"] = {
            "billed_tokens": cell["billed_tokens"] / n,
            "provider_call_seconds": cell["elapsed"] / n,
            "estimated_usd": cell["estimated_usd"] / n,
            "calls": cell["calls"] / n,
        }
    return windows


def raw_measurement(row: dict, cache: dict[str, dict]) -> dict:
    source = row["source"]
    if source in cache:
        return cache[source]
    path = REPO / source
    raw = json.loads(path.read_text(encoding="utf-8"))
    measurement = extract_measurements(row["benchmark"], raw)
    complete = bool(measurement["returned_response_tokens_count_consistent"])
    prompt = measurement["observed_input_tokens"] if complete else None
    completion = measurement["observed_output_tokens"] if complete else None
    value = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "tokens": prompt + completion if prompt is not None and completion is not None else None,
        "calls": measurement["observed_returned_calls"],
        "latency_seconds": measurement["observed_attempt_wall_seconds"],
        "token_complete": complete,
        "latency_scope": measurement["latency_scope"],
    }
    cache[source] = value
    return value


def attach_outcomes(assignments: list[dict], rows: dict[tuple, dict]) -> tuple[list[dict], dict]:
    """Join target outcomes only after assignment has been frozen."""
    gpt_cells = provider_gpt_cell_costs()
    measurements = {}
    output = []
    for item in assignments:
        source_row = rows[item["source_key"]]
        target_row = rows[item["target_key"]]
        source_measure = raw_measurement(source_row, measurements)
        target_measure = raw_measurement(target_row, measurements)
        source_score = float(source_row["score"])
        target_score = float(target_row["score"])
        source_success = source_score >= 1.0 - EPS
        target_success = target_score >= 1.0 - EPS
        full_tokens = None
        full_prompt = None
        full_completion = None
        if source_measure["token_complete"] and target_measure["token_complete"]:
            full_prompt = source_measure["prompt_tokens"] + target_measure["prompt_tokens"]
            full_completion = source_measure["completion_tokens"] + target_measure["completion_tokens"]
            full_tokens = full_prompt + full_completion
        full_latency = None
        if source_measure["latency_seconds"] is not None and target_measure["latency_seconds"] is not None:
            full_latency = source_measure["latency_seconds"] + target_measure["latency_seconds"]
        provider = gpt_cells[item["benchmark"]]["per_execution"] if item["assigned_arm"] == "model" else None
        accounted_tokens = full_tokens
        if provider is not None and source_measure["token_complete"]:
            accounted_tokens = source_measure["tokens"] + provider["billed_tokens"]
        output.append({
            **item,
            "target_execution_id": target_row["execution_id"],
            "target_path": target_row["source"],
            "target_score": target_score,
            "target_success": target_success,
            "rescued": bool(not source_success and target_success),
            "regressed": bool(source_success and not target_success),
            "improved": bool(target_score > source_score + EPS),
            "degraded": bool(target_score < source_score - EPS),
            "native_score_delta": target_score - source_score,
            "source_measurement": source_measure,
            "target_measurement": target_measure,
            "full_chain_prompt_tokens": full_prompt,
            "full_chain_completion_tokens": full_completion,
            "full_chain_observed_tokens": full_tokens,
            "full_chain_accounted_tokens": accounted_tokens,
            "normalized_usd_1_per_m_prompt_output": accounted_tokens / 1_000_000 if accounted_tokens is not None else None,
            "full_chain_measured_latency_seconds": full_latency,
            "provider_target_billed_tokens": provider["billed_tokens"] if provider else None,
            "provider_target_call_seconds": provider["provider_call_seconds"] if provider else None,
            "provider_target_estimated_usd": provider["estimated_usd"] if provider else None,
        })
    audit = {
        "measurement_files_read": len(measurements),
        "gpt_provider_audit": str(API_AUDIT.relative_to(REPO)),
        "gpt_provider_audit_sha256": sha256(API_AUDIT),
        "gpt_target_cells": gpt_cells,
    }
    return output, audit


def wilson(successes: int, total: int) -> tuple[float | None, float | None]:
    if not total:
        return None, None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return center - radius, center + radius


def mean_known(rows: list[dict], field: str) -> tuple[float | None, int]:
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return (float(np.mean(values)) if values else None), len(values)


def arm_summaries(rows: list[dict]) -> list[dict]:
    source_failure_rate = np.mean([not row["source_success"] for row in rows])
    result = []
    for arm in ARMS:
        subset = [row for row in rows if row["assigned_arm"] == arm]
        failures = [row for row in subset if not row["source_success"]]
        successes = [row for row in subset if row["source_success"]]
        rescued = sum(row["rescued"] for row in failures)
        regressed = sum(row["regressed"] for row in successes)
        rescue_ci = wilson(rescued, len(failures))
        regression_ci = wilson(regressed, len(successes))
        token_mean, token_n = mean_known(subset, "full_chain_observed_tokens")
        accounted_token_mean, accounted_token_n = mean_known(subset, "full_chain_accounted_tokens")
        latency_mean, latency_n = mean_known(subset, "full_chain_measured_latency_seconds")
        normalized_usd, normalized_usd_n = mean_known(subset, "normalized_usd_1_per_m_prompt_output")
        provider_usd, provider_usd_n = mean_known(subset, "provider_target_estimated_usd")
        provider_latency, provider_latency_n = mean_known(subset, "provider_target_call_seconds")
        native_delta = float(np.mean([row["native_score_delta"] for row in subset]))
        benchmark_delta = {
            benchmark: float(np.mean([
                row["native_score_delta"] for row in subset if row["benchmark"] == benchmark
            ]))
            for benchmark in BENCHMARKS
            if any(row["benchmark"] == benchmark for row in subset)
        }
        benchmark_rescue = {
            benchmark: float(np.mean([
                row["rescued"] for row in failures if row["benchmark"] == benchmark
            ]))
            for benchmark in BENCHMARKS
            if any(row["benchmark"] == benchmark for row in failures)
        }
        benchmark_regression = {
            benchmark: float(np.mean([
                row["regressed"] for row in successes if row["benchmark"] == benchmark
            ]))
            for benchmark in BENCHMARKS
            if any(row["benchmark"] == benchmark for row in successes)
        }
        rescue_rate = rescued / len(failures) if failures else None
        regression_rate = regressed / len(successes) if successes else None
        weighted_net = (
            source_failure_rate * rescue_rate - (1 - source_failure_rate) * regression_rate
            if rescue_rate is not None and regression_rate is not None else None
        )
        result.append({
            "arm": arm,
            "label": ARM_LABELS[arm],
            "assigned": len(subset),
            "source_failures": len(failures),
            "rescued": rescued,
            "rescue_rate": rescue_rate,
            "rescue_ci95": rescue_ci,
            "source_successes": len(successes),
            "regressed": regressed,
            "regression_rate": regression_rate,
            "regression_ci95": regression_ci,
            "prevalence_weighted_net_success_change": weighted_net,
            "mean_native_score_delta": native_delta,
            "benchmark_macro_native_score_delta": float(np.mean(list(benchmark_delta.values()))),
            "benchmark_macro_rescue_rate": float(np.mean(list(benchmark_rescue.values()))),
            "benchmark_macro_regression_rate": float(np.mean(list(benchmark_regression.values()))),
            "benchmark_native_score_delta": benchmark_delta,
            "mean_full_chain_observed_tokens": token_mean,
            "token_coverage": token_n,
            "mean_full_chain_accounted_tokens": accounted_token_mean,
            "accounted_token_coverage": accounted_token_n,
            "mean_normalized_usd_1_per_m": normalized_usd,
            "normalized_usd_coverage": normalized_usd_n,
            "mean_full_chain_measured_latency_seconds": latency_mean,
            "latency_coverage": latency_n,
            "mean_provider_target_usd": provider_usd,
            "provider_usd_coverage": provider_usd_n,
            "mean_provider_target_call_seconds": provider_latency,
            "provider_latency_coverage": provider_latency_n,
        })
    control = next(row for row in result if row["arm"] == "rerun")
    for row in result:
        row["excess_prevalence_weighted_net_vs_rerun"] = (
            row["prevalence_weighted_net_success_change"]
            - control["prevalence_weighted_net_success_change"]
        )
        row["excess_benchmark_macro_score_delta_vs_rerun"] = (
            row["benchmark_macro_native_score_delta"]
            - control["benchmark_macro_native_score_delta"]
        )
    return result


def root_arm_rows(rows: list[dict], *, assigned_only: bool = True, response_surface: dict | None = None) -> list[dict]:
    failures = [row for row in rows if not row["source_success"] and row.get("root") in ROOTS]
    output = []
    for root in ROOTS:
        for arm in ARMS:
            if assigned_only:
                subset = [row for row in failures if row["root"] == root and row["assigned_arm"] == arm]
                successes = sum(row["rescued"] for row in subset)
            else:
                subset = [row for row in failures if row["root"] == root]
                successes = 0
                for row in subset:
                    target = response_surface[target_key(row, arm)]
                    successes += float(target["score"]) >= 1.0 - EPS
            lo, hi = wilson(successes, len(subset))
            output.append({
                "root": root, "root_label": ROOT_LABELS[root], "arm": arm,
                "arm_label": ARM_LABELS[arm], "n": len(subset), "rescued": int(successes),
                "rescue_rate": successes / len(subset) if subset else None,
                "ci95_low": lo, "ci95_high": hi,
                "analysis": "frozen randomized replay" if assigned_only else "complete matched response-surface sensitivity",
            })
    return output


def ols_hc3(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    rank = int(np.linalg.matrix_rank(X))
    if rank < X.shape[1]:
        raise np.linalg.LinAlgError(f"rank deficient: {rank}/{X.shape[1]}")
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    residual = y - X @ beta
    leverage = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    adjusted = residual / np.clip(1.0 - leverage, 1e-8, None)
    meat = (X * adjusted[:, None]).T @ (X * adjusted[:, None])
    covariance = xtx_inv @ meat @ xtx_inv
    return beta, covariance, rank


def pair_interaction(rows: list[dict], root: str, arm: str) -> dict:
    candidate = [
        row for row in rows
        if not row["source_success"] and row.get("root") in ROOTS
        and row["assigned_arm"] in ("rerun", arm)
    ]
    eligible_benchmarks = []
    for benchmark in BENCHMARKS:
        cell = [row for row in candidate if row["benchmark"] == benchmark]
        counts = Counter((row["root"] == root, row["assigned_arm"] == arm) for row in cell)
        if all(counts[flag, treated] >= 2 for flag in (False, True) for treated in (False, True)):
            eligible_benchmarks.append(benchmark)
    subset = [row for row in candidate if row["benchmark"] in eligible_benchmarks]
    result = {
        "root": root, "root_label": ROOT_LABELS[root], "arm": arm,
        "arm_label": ARM_LABELS[arm], "n": len(subset),
        "benchmark_support": eligible_benchmarks,
        "benchmark_support_n": len(eligible_benchmarks),
        "estimable": False,
    }
    if not subset:
        result["reason"] = "no benchmark has all root/non-root by rerun/intervention cells with n>=2"
        return result
    benchmarks = sorted(eligible_benchmarks)
    matrix = []
    outcome = []
    for row in subset:
        treated = float(row["assigned_arm"] == arm)
        is_root = float(row["root"] == root)
        values = [1.0]
        values += [float(row["benchmark"] == benchmark) for benchmark in benchmarks[1:]]
        values += [treated, is_root]
        values += [treated * float(row["benchmark"] == benchmark) for benchmark in benchmarks[1:]]
        values += [treated * is_root]
        matrix.append(values)
        outcome.append(float(row["target_success"]))
    X = np.asarray(matrix, dtype=float)
    y = np.asarray(outcome, dtype=float)
    try:
        beta, covariance, _ = ols_hc3(X, y)
    except np.linalg.LinAlgError as error:
        result["reason"] = str(error)
        return result
    estimate = float(beta[-1])
    se = float(math.sqrt(max(covariance[-1, -1], 0.0)))
    z = estimate / se if se > 0 else float("nan")
    p = float(2 * stats.norm.sf(abs(z))) if math.isfinite(z) else None
    result.update(
        estimable=True, interaction=estimate, se_hc3=se,
        ci95_low=estimate - 1.959963984540054 * se,
        ci95_high=estimate + 1.959963984540054 * se,
        p_value=p,
        cell_counts={
            f"root={flag},treated={treated}": sum(
                (row["root"] == root) == flag and (row["assigned_arm"] == arm) == treated
                for row in subset
            )
            for flag in (False, True) for treated in (False, True)
        },
    )
    return result


def bh_adjust(rows: list[dict]) -> None:
    valid = [(index, row["p_value"]) for index, row in enumerate(rows) if row.get("p_value") is not None]
    valid.sort(key=lambda item: item[1])
    m = len(valid)
    adjusted = [1.0] * m
    running = 1.0
    for reverse_index in range(m - 1, -1, -1):
        _, p = valid[reverse_index]
        rank = reverse_index + 1
        running = min(running, p * m / rank)
        adjusted[reverse_index] = running
    for (item, _), q in zip(valid, adjusted):
        rows[item]["q_value_bh"] = float(min(q, 1.0))
    for row in rows:
        row.setdefault("q_value_bh", None)
        row["solid_arrow"] = bool(
            row.get("estimable") and row.get("benchmark_support_n", 0) >= 2
            and row.get("ci95_low", -1) > 0 and row.get("q_value_bh") is not None
            and row["q_value_bh"] < 0.05
        )


def omnibus_interaction(rows: list[dict]) -> dict:
    subset = [
        row for row in rows if not row["source_success"] and row.get("root") in ROOTS
        and Counter(item.get("root") for item in rows if not item["source_success"])[row.get("root")] >= 30
    ]
    benchmarks = sorted({row["benchmark"] for row in subset})
    roots = sorted({row["root"] for row in subset})
    arms = list(ARMS)

    def design(include_root_interaction: bool) -> np.ndarray:
        matrix = []
        for row in subset:
            values = [1.0]
            values += [float(row["benchmark"] == value) for value in benchmarks[1:]]
            values += [float(row["root"] == value) for value in roots[1:]]
            values += [float(row["assigned_arm"] == value) for value in arms[1:]]
            values += [
                float(row["benchmark"] == benchmark and row["assigned_arm"] == arm)
                for benchmark in benchmarks[1:] for arm in arms[1:]
            ]
            if include_root_interaction:
                values += [
                    float(row["root"] == root and row["assigned_arm"] == arm)
                    for root in roots[1:] for arm in arms[1:]
                ]
            matrix.append(values)
        return np.asarray(matrix, dtype=float)

    y = np.asarray([float(row["target_success"]) for row in subset])
    X0, X1 = design(False), design(True)
    rank0, rank1 = int(np.linalg.matrix_rank(X0)), int(np.linalg.matrix_rank(X1))
    pinv0, pinv1 = np.linalg.pinv(X0), np.linalg.pinv(X1)

    def f_stat(values: np.ndarray) -> float:
        rss0 = float(np.sum((values - X0 @ (pinv0 @ values)) ** 2))
        rss1 = float(np.sum((values - X1 @ (pinv1 @ values)) ** 2))
        df_num, df_den = rank1 - rank0, len(values) - rank1
        return max(0.0, (rss0 - rss1) / df_num) / (rss1 / df_den) if df_num > 0 and rss1 > 0 else 0.0

    observed = f_stat(y)
    fitted = X0 @ (pinv0 @ y)
    residual = y - fitted
    indices = {benchmark: np.where(np.asarray([row["benchmark"] == benchmark for row in subset]))[0] for benchmark in benchmarks}
    rng = np.random.default_rng(SEED + 911)
    exceed = 0
    for _ in range(PERMUTATIONS):
        permuted = residual.copy()
        for idx in indices.values():
            permuted[idx] = rng.permutation(permuted[idx])
        if f_stat(fitted + permuted) >= observed - 1e-12:
            exceed += 1
    return {
        "method": "Freedman-Lane residual permutation for root x intervention after benchmark x intervention fixed effects",
        "n": len(subset), "roots": roots, "benchmarks": benchmarks,
        "base_rank": rank0, "full_rank": rank1, "interaction_df": rank1 - rank0,
        "f_statistic": observed, "permutations": PERMUTATIONS,
        "p_value": (exceed + 1) / (PERMUTATIONS + 1),
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_heatmap(rows: list[dict]) -> None:
    lookup = {(row["root"], row["arm"]): row for row in rows}
    matrix = np.full((len(ROOTS), len(ARMS)), np.nan)
    annotations = []
    for i, root in enumerate(ROOTS):
        line = []
        for j, arm in enumerate(ARMS):
            row = lookup[root, arm]
            matrix[i, j] = row["rescue_rate"] if row["rescue_rate"] is not None else np.nan
            line.append("NA" if row["n"] == 0 else f"{100*row['rescue_rate']:.0f}%\nn={row['n']}")
        annotations.append(line)
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    image = ax.imshow(matrix, vmin=0, vmax=max(0.5, float(np.nanmax(matrix))), cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(ARMS)), [ARM_LABELS[arm] for arm in ARMS], rotation=25, ha="right")
    ax.set_yticks(range(len(ROOTS)), [ROOT_LABELS[root] for root in ROOTS])
    for i in range(len(ROOTS)):
        for j in range(len(ARMS)):
            color = "white" if np.isfinite(matrix[i, j]) and matrix[i, j] > 0.32 else "black"
            ax.text(j, i, annotations[i][j], ha="center", va="center", fontsize=8, color=color)
    ax.set_title("Frozen randomized replay: rescue rate by source root and assigned intervention")
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Rescue rate")
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"root_intervention_rescue.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_cost(arms: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    offsets = {
        "rerun": (6, 5), "skill": (6, -1), "harness": (6, 10),
        "budget": (6, 5), "model": (6, 5),
    }
    for row in arms:
        x, y = row["mean_full_chain_accounted_tokens"], row["rescue_rate"]
        if x is None or y is None:
            continue
        ax.scatter(x, 100 * y, s=85, label=row["label"])
        ax.annotate(
            row["label"], (x, 100 * y), xytext=offsets[row["arm"]],
            textcoords="offset points", fontsize=8,
        )
    ax.set_xlabel("Mean accounted source + target tokens\n(GPT target includes provider cache billing)")
    ax.set_ylabel("Rescue rate among assigned source failures (%)")
    ax.set_title("Retrospective replay quality–accounted-token view")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"quality_recorded_token_replay.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def percent(value: float | None) -> str:
    return "NA" if value is None else f"{100*value:.2f}%"


def number(value: float | None, digits: int = 2) -> str:
    return "NA" if value is None else f"{value:,.{digits}f}"


def write_report(payload: dict) -> None:
    arm_rows = payload["arm_summary"]
    root_rows = payload["randomized_root_arm"]
    interactions = payload["pairwise_interactions"]
    solid = [row for row in interactions if row["solid_arrow"]]
    lines = [
        "# Root-cause-conditioned randomized intervention replay",
        "",
        "## Result",
        "",
        "This is a **retrospective randomized replay with zero new model calls**. It freezes the source root label and a metadata-only arm assignment before joining existing matched target outcomes. It is not a prospective randomized execution.",
        "",
        f"The source is `{SOURCE_MODEL} + NoSkill + H1 + Medium + repeat 1` on eight primary benchmarks (BigCode excluded). There are **{payload['audit']['source_failures']:,} source failures**, of which **{payload['audit']['assigned_root_failures']:,}** have one of the eight paper roots, plus **{payload['audit']['source_successes']:,} source successes** used only for regression/safety estimation.",
        "",
        f"The benchmark-controlled omnibus Root cause × Intervention test has $F={payload['omnibus_interaction']['f_statistic']:.3f}$ with permutation $p={payload['omnibus_interaction']['p_value']:.4f}$ (effective interaction df={payload['omnibus_interaction']['interaction_df']}). **{len(solid)} root–intervention links satisfy the preregistered solid-arrow rule**: positive interaction, 95% lower bound above zero, BH $q<0.05$, and support from at least two benchmarks.",
        "",
        "## Frozen arms",
        "",
        "| Arm | Existing matched target |",
        "| --- | --- |",
        "| Same-config rerun | Qwen NoSkill + H1 + Medium, repeat 2 |",
        "| Trace2Skill | Qwen Trace2Skill + H1 + Medium, repeat 1 |",
        "| H2 | Qwen NoSkill + H2 + Medium, repeat 1 |",
        "| High | Qwen NoSkill + H1 + High, repeat 1 |",
        "| GPT-5.6 | GPT-5.6 NoSkill + H1 + Medium, repeat 1 |",
        "",
        "Assignments are hash-frozen with seed 42 and balanced within `benchmark × source root` for failures and within benchmark for source successes. Assignment code reads no target score or target cost.",
        "",
        "## Performance and recorded cost",
        "",
        "| Arm | Rescue [95% CI] | Regression [95% CI] | Net success Δ | Excess net vs rerun | Benchmark-macro score Δ | Full-chain accounted tokens (coverage) | Normalized USD† | Measured latency (coverage) | Provider target USD / latency‡ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in arm_rows:
        lines.append(
            f"| {row['label']} | {percent(row['rescue_rate'])} [{percent(row['rescue_ci95'][0])}, {percent(row['rescue_ci95'][1])}] ({row['rescued']}/{row['source_failures']}) | "
            f"{percent(row['regression_rate'])} [{percent(row['regression_ci95'][0])}, {percent(row['regression_ci95'][1])}] ({row['regressed']}/{row['source_successes']}) | "
            f"{percent(row['prevalence_weighted_net_success_change'])} | {percent(row['excess_prevalence_weighted_net_vs_rerun'])} | {100*row['benchmark_macro_native_score_delta']:+.2f} pp | "
            f"{number(row['mean_full_chain_accounted_tokens'])} ({row['accounted_token_coverage']}/{row['assigned']}) | "
            f"{('$'+format(row['mean_normalized_usd_1_per_m'], '.6f')) if row['mean_normalized_usd_1_per_m'] is not None else 'NA'} | "
            f"{number(row['mean_full_chain_measured_latency_seconds'])} s ({row['latency_coverage']}/{row['assigned']}) | "
            f"{('$'+format(row['mean_provider_target_usd'], '.6f')+' / '+format(row['mean_provider_target_call_seconds'], '.2f')+' s') if row['mean_provider_target_usd'] is not None else 'NA'} |"
        )
    lines += [
        "",
        "† Normalized USD is the reproducible scenario `$1/M observed prompt + $1/M observed completion`; it is not an invoice. ‡ Provider target USD and API-call latency are available only for the GPT-5.6 target and include input, output, cache-read, and cache-write usage attributed from the provider audit. They exclude the preceding local-Qwen source call. Qwen was locally served, so complete actual dollar cost is not observed.",
        "",
        "Rescue, regression, and the prevalence-weighted net are pooled over the frozen task cohort. Score Δ is first averaged within each benchmark and then averaged equally across the eight benchmarks, so benchmark size does not determine the reported quality change.",
        "",
        "For Qwen arms, accounted tokens are the complete recorded source-plus-target returned-response subtotal when both files have count-consistent usage. For GPT-5.6, the target uses benchmark-cell provider billed tokens (including cache read/write) added to the recorded Qwen source tokens, avoiding cached-prompt undercount in the task JSON. It remains a cell-average attribution and can omit transport retries. Latency is unavailable for local Qwen and provider-only for the GPT target, so no cross-arm latency ordering is claimed.",
        "",
        "![Quality and recorded token replay](quality_recorded_token_replay.svg)",
        "",
        "## Root × assigned intervention rescue",
        "",
        "![Root intervention rescue](root_intervention_rescue.svg)",
        "",
        "| Root | Same-config rerun | Trace2Skill | H2 | High | GPT-5.6 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    lookup = {(row["root"], row["arm"]): row for row in root_rows}
    for root in ROOTS:
        cells = []
        for arm in ARMS:
            row = lookup[root, arm]
            cells.append("NA" if not row["n"] else f"{100*row['rescue_rate']:.1f}% ({row['rescued']}/{row['n']})")
        lines.append(f"| {ROOT_LABELS[root]} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "These cells are the single frozen randomized replay and are intentionally smaller than the complete matched response surface. The latter is saved in `complete_matched_root_arm.csv` as a sensitivity analysis, not presented as randomized evidence.",
        "",
        "## Benchmark-controlled interaction tests",
        "",
        "Each pairwise coefficient is an excess treatment effect for one root relative to the other assigned roots, estimated from the intervention arm versus same-config rerun. The linear probability model includes benchmark fixed effects and benchmark × intervention effects; HC3 intervals are used. A link can become solid only with at least two-benchmark support, positive CI lower bound, and BH-adjusted $q<0.05$.",
        "",
        "| Root | Intervention | Benchmarks | n | Interaction | 95% CI | p | BH q | Decision |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in interactions:
        if not row["estimable"]:
            lines.append(f"| {row['root_label']} | {row['arm_label']} | {row['benchmark_support_n']} | {row['n']} | NA | NA | NA | NA | dashed / not estimable |")
            continue
        decision = "**solid**" if row["solid_arrow"] else "dashed"
        p_text = "NA" if row["p_value"] is None else f"{row['p_value']:.4f}"
        q_text = "NA" if row["q_value_bh"] is None else f"{row['q_value_bh']:.4f}"
        lines.append(
            f"| {row['root_label']} | {row['arm_label']} | {row['benchmark_support_n']} | {row['n']} | "
            f"{100*row['interaction']:+.2f} pp | [{100*row['ci95_low']:+.2f}, {100*row['ci95_high']:+.2f}] | "
            f"{p_text} | {q_text} | {decision} |"
        )
    lines += [
        "",
        "## Interpretation boundary",
        "",
        "- The replay directly controls source Model, Skill, Harness, Budget, and task identity, and includes an independent same-configuration repeat as the stochastic baseline.",
        "- The model switch is the predeclared categorical contrast `Qwen3.5-9B → GPT-5.6`; it is not an ordered scaling dose.",
        "- Amazon uses fractional field accuracy. `Rescue` requires reaching score 1; native score delta retains partial improvement.",
        "- Regression is estimated on a separate source-success safety cohort because a failure-only cohort cannot contain `1→0` transitions. Source successes have no root label and do not enter Root × Intervention tests.",
        "- Historical target calls were not launched under the frozen assignment. The result supports only a randomized-replay diagnostic; a causal or prospective claim still requires new execution after assignment.",
        "- Root categories remain concentrated by benchmark. The benchmark × intervention adjustment and two-benchmark solid-arrow gate prevent benchmark-specific response from being relabeled as a general root mechanism.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "UV_CACHE_DIR=/tmp/paper1-root-replay-uv MPLCONFIGDIR=/tmp/paper1-root-replay-mpl uv run --no-sync python -m paper1_final_implenment.root_cause.randomized_intervention_replay",
        "```",
        "",
        f"New model calls: 0. GPU use: 0. Assignment seed: {SEED}. Confidence-interval/permutation settings and all source hashes are saved in `results.json`.",
    ]
    (OUT / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sources, surface, source_audit = load_response_surface()
    frozen = freeze_assignments(sources)
    rows, measurement_audit = attach_outcomes(frozen, surface)
    arm_rows = arm_summaries(rows)
    randomized_root = root_arm_rows(rows)
    complete_root = root_arm_rows(rows, assigned_only=False, response_surface=surface)
    interactions = [pair_interaction(rows, root, arm) for root in ROOTS for arm in ACTIVE_ARMS]
    bh_adjust(interactions)
    omnibus = omnibus_interaction(rows)

    payload = {
        "schema_version": 1,
        "status": "retrospective randomized replay; no new model calls; not prospective causal evidence",
        "protocol": {
            "source": f"{SOURCE_MODEL} + NoSkill + H1 + Medium + repeat 1",
            "benchmarks": list(BENCHMARKS),
            "excluded": ["BigCode", "H4"],
            "arms": {arm: ARM_LABELS[arm] for arm in ARMS},
            "assignment_seed": SEED,
            "assignment": "hash-frozen balanced round-robin within benchmark x frozen source root; target outcomes joined afterward",
            "root_label": "frozen source execution label; LiveMath exhaustive audit overrides; no target outcome used",
            "rescue": "source score < 1 and target score == 1",
            "regression": "source score == 1 and target score < 1; separate source-success safety cohort",
            "interaction": "root x assigned intervention after benchmark x intervention adjustment",
            "solid_arrow": "interaction > 0; HC3 CI lower > 0; BH q < .05; >=2 benchmark support",
            "permutations": PERMUTATIONS,
            "new_model_calls": 0,
            "gpu_count": 0,
        },
        "audit": {**source_audit, **measurement_audit},
        "arm_summary": arm_rows,
        "randomized_root_arm": randomized_root,
        "complete_matched_root_arm": complete_root,
        "omnibus_interaction": omnibus,
        "pairwise_interactions": interactions,
    }
    (OUT / "results.json").write_text(json.dumps(serial(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with gzip.GzipFile(filename=str(OUT / "frozen_assignments.jsonl.gz"), mode="wb", mtime=0) as raw:
        with io.TextIOWrapper(raw, encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(serial(row), ensure_ascii=False) + "\n")

    write_csv(
        OUT / "arm_summary.csv", arm_rows,
        ["arm", "label", "assigned", "source_failures", "rescued", "rescue_rate", "source_successes", "regressed", "regression_rate", "prevalence_weighted_net_success_change", "excess_prevalence_weighted_net_vs_rerun", "mean_native_score_delta", "benchmark_macro_native_score_delta", "excess_benchmark_macro_score_delta_vs_rerun", "benchmark_macro_rescue_rate", "benchmark_macro_regression_rate", "mean_full_chain_observed_tokens", "token_coverage", "mean_full_chain_accounted_tokens", "accounted_token_coverage", "mean_normalized_usd_1_per_m", "normalized_usd_coverage", "mean_full_chain_measured_latency_seconds", "latency_coverage", "mean_provider_target_usd", "provider_usd_coverage", "mean_provider_target_call_seconds", "provider_latency_coverage"],
    )
    root_fields = ["root", "root_label", "arm", "arm_label", "n", "rescued", "rescue_rate", "ci95_low", "ci95_high", "analysis"]
    write_csv(OUT / "randomized_root_arm.csv", randomized_root, root_fields)
    write_csv(OUT / "complete_matched_root_arm.csv", complete_root, root_fields)
    write_csv(
        OUT / "interaction_tests.csv", interactions,
        ["root", "root_label", "arm", "arm_label", "n", "benchmark_support_n", "interaction", "se_hc3", "ci95_low", "ci95_high", "p_value", "q_value_bh", "solid_arrow", "estimable", "reason"],
    )
    plot_heatmap(randomized_root)
    plot_cost(arm_rows)
    write_report(payload)
    print(json.dumps({
        "output": str(OUT),
        "source_failures": source_audit["source_failures"],
        "assigned_roots": source_audit["assigned_root_failures"],
        "omnibus": omnibus,
        "solid_arrows": [f"{row['root']}->{row['arm']}" for row in interactions if row["solid_arrow"]],
    }, indent=2))


if __name__ == "__main__":
    main()
