"""Diagnostic H2 budget sensitivity with a mandatory VAL16 qualification gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .val16_protocol import harness as clean
from .common import ARMS, DEFAULT_ROOT, PROTOCOL, REPO, read_json, require_s0, require_s1, sha256, write_json

BUDGETS = PROTOCOL["s9_budget_sensitivity"]["budgets"]
VAL16 = REPO / "SkillBench/datasets/spreadsheetbench/splits/common_eval_val/items.json"


def _budget_exhausted(result: dict[str, Any]) -> bool:
    """Classify a request deadline as an experimental budget outcome.

    S9 deliberately changes the per-request wall-clock allowance. Reaching
    that allowance is therefore part of the treatment, not infrastructure
    failure. Other exceptions remain fail-closed infrastructure errors.
    """
    error = str(result.get("error") or "")
    return "Request timed out" in error or "request timeout" in error.lower()


def _model_failure(result: dict[str, Any]) -> bool:
    """A valid hard-zero model outcome, not an infrastructure failure."""
    return "model produced no executable code" in str(result.get("error") or "").lower()


def _install_budget(budget: dict[str, int]) -> None:
    original = clean._external_functions
    run_single, run_multi, run_code, evaluate = original()

    def single(*args, **kwargs):
        kwargs["max_output_tokens"] = budget["max_tokens"]
        kwargs["llm_timeout"] = budget["timeout_seconds"]
        kwargs["task_timeout"] = budget["timeout_seconds"]
        return run_single(*args, **kwargs)

    def multi(*args, **kwargs):
        kwargs["max_turns"] = budget["max_turns"]
        kwargs["max_output_tokens"] = budget["max_tokens"]
        kwargs["llm_timeout"] = budget["timeout_seconds"]
        kwargs["task_timeout"] = budget["timeout_seconds"]
        return run_multi(*args, **kwargs)

    def code(*args, **kwargs):
        kwargs["timeout"] = budget["timeout_seconds"]
        return run_code(*args, **kwargs)

    clean._external_functions = lambda: (single, multi, code, evaluate)


def _items(root: Path, split: str) -> list[dict[str, Any]]:
    if split == "val16":
        rows = read_json(VAL16)
        if len(rows) != 16:
            raise RuntimeError("S9 qualification requires VAL16")
        return rows
    gate = root / "S9/qualification_freeze.json"
    if not gate.is_file() or read_json(gate).get("status") != "qualified_code_and_interface_only":
        raise RuntimeError("S9 TEST280 requires its completed VAL16 qualification freeze")
    rows = read_json(Path(require_s0(root)["locked_test"]["path"]))
    if len(rows) != 280:
        raise RuntimeError("S9 full requires TEST280")
    return rows


def _cell_paths(root: Path, split: str, budget_name: str, arm: str, repeat: int) -> tuple[Path, Path]:
    """Keep the frozen repeat-1 layout and isolate added repeats."""
    if repeat == 1:
        return (
            root / f"S9/{split}/H2/{budget_name}/{arm}",
            root / f"S9/summaries/{split}_{budget_name}_{arm}.json",
        )
    return (
        root / f"S9/{split}/H2/{budget_name}/repeat_{repeat}/{arm}",
        root / f"S9/summaries/{split}_{budget_name}_{arm}_repeat{repeat}.json",
    )


def run_cell(root: Path, split: str, budget_name: str, arm: str, repeat: int, base_url: str, workers: int) -> dict[str, Any]:
    if repeat not in (1, 2, 3):
        raise ValueError("repeat must be 1, 2, or 3")
    if split == "val16" and repeat != 1:
        raise ValueError("S9 VAL16 qualification is intentionally single-repeat")
    require_s0(root); s1 = require_s1(root)
    budget = BUDGETS[budget_name]
    rows = _items(root, split)
    _install_budget(budget)
    runtime = clean.configure_external_target(base_url)
    arm_record = s1["arms"][arm]
    package = Path(arm_record.get("package") or Path(arm_record["entrypoint"]).parent)
    out_root, summary_path = _cell_paths(root, split, budget_name, arm, repeat)
    work = [(item, out_root / str(item["id"])) for item in rows]
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(clean.run_task, item=item, harness="H2", package=package, out_dir=out): str(item["id"]) for item, out in work}
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 10 == 0 or index == len(work):
                print(f"S9 {split} {budget_name}/{arm}: {index}/{len(work)}", flush=True)
    budget_exhausted = sum(_budget_exhausted(x) for x in results)
    model_failures = sum(_model_failure(x) for x in results)
    infrastructure_errors = sum(
        bool(x.get("error")) and not _budget_exhausted(x) and not _model_failure(x)
        for x in results
    )
    summary = {
        "schema_version": 1, "status": "complete", "reporting_tier": "diagnostic",
        "split": split, "harness": "H2", "budget_name": budget_name, "budget": budget,
        "arm": arm, "generation_seed": None if arm == "no_skill" else 42,
        "evaluation_seed": 42, "repeat": repeat, "task_executions": len(results),
        "hard_mean": sum(x["hard"] for x in results) / len(results),
        "errors": infrastructure_errors,
        "infrastructure_errors": infrastructure_errors,
        "budget_exhausted": budget_exhausted,
        "model_failures": model_failures,
        "raw_error_artifacts": sum(bool(x.get("error")) for x in results),
        "runtime": runtime,
        "effective_runtime": {
            "max_tokens": budget["max_tokens"],
            "max_turns": budget["max_turns"],
            "request_timeout_seconds": budget["timeout_seconds"],
            "generated_code_timeout_seconds": budget["timeout_seconds"],
        },
        "performance_tuning_permitted": False, "included_in_primary_s4": False,
    }
    # Summaries are derived from immutable task results and are atomically
    # replaceable when a quarantined failed task is repaired.
    write_json(summary_path, summary, immutable=False)
    return summary


def freeze(root: Path) -> dict[str, Any]:
    summaries = {}
    for budget in BUDGETS:
        for arm in ARMS:
            path = root / f"S9/summaries/val16_{budget}_{arm}.json"
            if not path.is_file(): raise RuntimeError(f"missing S9 qualification cell: {budget}/{arm}")
            value = read_json(path)
            if value.get("status") != "complete" or value.get("task_executions") != 16:
                raise RuntimeError(f"incomplete S9 cell: {budget}/{arm}")
            summaries[f"{budget}/{arm}"] = {"path": str(path), "sha256": sha256(path), "errors": value["errors"]}
    result = {
        "schema_version": 1, "status": "qualified_code_and_interface_only",
        "reporting_tier": "diagnostic", "harness": "H2", "budgets": BUDGETS,
        "arms": list(ARMS), "conditions": 12, "task_executions": 192,
        "evaluation_seed": 42, "repeat": 1, "summaries": summaries,
        "performance_used_for_tuning": False, "included_in_primary_s4": False,
        "test_access": False,
    }
    write_json(root / "S9/qualification_freeze.json", result)
    return result


def finalize_test(root: Path) -> dict[str, Any]:
    """Freeze the complete TEST280 diagnostic without changing S4."""
    summaries = {}
    total_budget_exhausted = 0
    for budget in BUDGETS:
        for arm in ARMS:
            for repeat in (1, 2, 3):
                _, path = _cell_paths(root, "test280", budget, arm, repeat)
                if not path.is_file():
                    raise RuntimeError(f"missing S9 TEST280 cell: {budget}/{arm}/repeat{repeat}")
                value = read_json(path)
                if value.get("status") != "complete" or value.get("task_executions") != 280:
                    raise RuntimeError(f"incomplete S9 TEST280 cell: {budget}/{arm}/repeat{repeat}")
                if value.get("repeat", 1) != repeat:
                    raise RuntimeError(f"repeat mismatch: {path}")
                if value.get("infrastructure_errors", value.get("errors", 0)):
                    raise RuntimeError(f"infrastructure errors remain: {budget}/{arm}/repeat{repeat}")
                exhausted = int(value.get("budget_exhausted", 0))
                total_budget_exhausted += exhausted
                summaries[f"{budget}/{arm}/repeat{repeat}"] = {
                    "path": str(path), "sha256": sha256(path),
                    "hard_mean": value["hard_mean"],
                    "budget_exhausted": exhausted,
                    "infrastructure_errors": 0,
                }
    result = {
        "schema_version": 1, "status": "complete_and_frozen",
        "reporting_tier": "diagnostic", "split": "test280", "harness": "H2",
        "budgets": BUDGETS, "arms": list(ARMS), "conditions": 36,
        "task_executions": 10080, "evaluation_seed": 42, "repeats": [1, 2, 3],
        "budget_exhausted": total_budget_exhausted, "infrastructure_errors": 0,
        "summaries": summaries, "included_in_primary_s4": False,
        "performance_used_for_tuning": False,
    }
    # Preserve the already-published single-repeat diagnostic freeze.
    write_json(root / "S9/test280_repeat3_diagnostic_freeze.json", result, immutable=False)
    return result


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--root", type=Path, default=DEFAULT_ROOT); run.add_argument("--split", choices=("val16", "test280"), default="val16")
    run.add_argument("--budget", choices=tuple(BUDGETS), required=True); run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    run.add_argument("--base-url", required=True); run.add_argument("--workers", type=int, default=16)
    fr = sub.add_parser("freeze"); fr.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ft = sub.add_parser("finalize-test"); ft.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = p.parse_args(argv)
    if args.action == "freeze": value = freeze(args.root)
    elif args.action == "finalize-test": value = finalize_test(args.root)
    else: value = run_cell(args.root, args.split, args.budget, args.arm, args.repeat, args.base_url, args.workers)
    print(json.dumps(value, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
