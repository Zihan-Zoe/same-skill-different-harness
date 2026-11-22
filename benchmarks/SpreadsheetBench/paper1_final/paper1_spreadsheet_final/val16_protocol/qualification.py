"""Run and freeze the disjoint VAL16 H0-H4 qualification."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .harness import HARNESSES, configure_external_target, run_task
from .io_utils import read_json, sha256_file, tree_hash, write_json
from .paths import PACKAGE

ARMS = ("no_skill", "direct_synthesis", "trace2skill_35b", "skillopt")


def _selected_arms(arms: tuple[str, ...]) -> tuple[str, ...]:
    selected = tuple(dict.fromkeys(arms))
    if not selected or any(arm not in ARMS for arm in selected):
        raise ValueError(f"qualification arms must be a non-empty subset of {ARMS}")
    return selected


def _summary_path(root: Path, arms: tuple[str, ...]) -> Path:
    if arms == ARMS:
        return root / "S2/qualification_summary.json"
    return root / f"S2/qualification_summary_{'_'.join(arms)}.json"


def _recalculation_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    records = [
        recalculation
        for result in results
        for recalculation in result.get("telemetry", {}).get("recalculation", [])
        if isinstance(recalculation, dict)
    ]
    formula_records = [record for record in records if record.get("required")]
    return_codes: dict[str, int] = {}
    for record in formula_records:
        key = str(record.get("recalculation_return_code"))
        return_codes[key] = return_codes.get(key, 0) + 1
    return {
        "evaluated_workbooks": len(records),
        "formula_workbooks": len(formula_records),
        "formula_cells": sum(int(record.get("formula_count") or 0) for record in records),
        "recalculation_failures": sum(not bool(record.get("ok")) for record in formula_records),
        "recalculation_return_codes": return_codes,
        "missing_cache_cells_after": sum(
            int(record.get("missing_cache_count_after") or 0) for record in records
        ),
        "profile_isolation": "per-invocation UserInstallation",
    }


def _preflight(
    root: Path, arms: tuple[str, ...]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root = root.resolve()
    s0_path = root / "S0/freeze_manifest.json"
    if not s0_path.is_file():
        raise RuntimeError("missing S0 freeze")
    s0 = read_json(s0_path)
    current_code_hash, _ = tree_hash(PACKAGE)
    if current_code_hash != s0["code"]["tree_sha256"]:
        raise RuntimeError("clean protocol code drift after S0 freeze")
    val_record = s0["dataset"]["partitions"]["harness_val16"]
    val_path = Path(val_record["path"])
    if sha256_file(val_path) != val_record["sha256"]:
        raise RuntimeError("harness VAL16 drift")
    rows = read_json(val_path)
    if len(rows) != 16:
        raise RuntimeError("qualification requires exactly 16 tasks")
    for arm in arms:
        package = root / "frozen_packages" / arm / "package"
        manifest = root / "frozen_packages" / arm / "manifest.json"
        if not package.is_dir() or not manifest.is_file():
            raise RuntimeError(f"missing frozen package: {arm}")
        if read_json(manifest).get("test_split_used") is not False:
            raise RuntimeError(f"invalid test lineage: {arm}")
    return s0, rows


def run_qualification(
    root: Path,
    *,
    base_url: str,
    workers: int = 24,
    arms: tuple[str, ...] = ARMS,
) -> dict[str, Any]:
    root = root.resolve()
    arms = _selected_arms(arms)
    s0, rows = _preflight(root, arms)
    runtime = configure_external_target(base_url)
    work = []
    for harness in HARNESSES:
        for arm in arms:
            package = root / "frozen_packages" / arm / "package"
            for item in rows:
                out_dir = root / "S2/runs" / harness / arm / "repeat1" / str(item["id"])
                work.append((harness, arm, package, item, out_dir))

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                run_task,
                item=item,
                harness=harness,
                package=package,
                out_dir=out_dir,
            ): (harness, arm, str(item["id"]))
            for harness, arm, package, item, out_dir in work
        }
        completed = 0
        for future in as_completed(futures):
            harness, arm, task_id = futures[future]
            result = future.result()
            results.append({"arm": arm, **result})
            completed += 1
            if completed % 20 == 0 or completed == len(work):
                print(f"qualification progress: {completed}/{len(work)}")

    summary_cells = {}
    for harness in HARNESSES:
        for arm in arms:
            selected = [result for result in results if result["harness"] == harness and result["arm"] == arm]
            summary_cells[f"{harness}/{arm}"] = {
                "count": len(selected),
                "hard_mean": sum(result["hard"] for result in selected) / len(selected),
                "errors": sum(bool(result.get("error")) for result in selected),
                "recalculation": _recalculation_summary(selected),
            }
    expected_executions = len(HARNESSES) * len(arms) * len(rows)
    summary = {
        "schema_version": 1,
        "status": "complete" if len(results) == expected_executions else "incomplete",
        "split": s0["dataset"]["partitions"]["harness_val16"],
        "runtime": runtime,
        "arms": list(arms),
        "harnesses": list(HARNESSES),
        "conditions": len(HARNESSES) * len(arms),
        "expected_task_executions": expected_executions,
        "task_executions": len(results),
        "cells": summary_cells,
        "recalculation": _recalculation_summary(results),
        "performance_tuning_permitted": False,
    }
    write_json(_summary_path(root, arms), summary, immutable=True)
    return summary


def freeze_qualification(root: Path) -> dict[str, Any]:
    root = root.resolve()
    summary_path = root / "S2/qualification_summary.json"
    if not summary_path.is_file():
        raise RuntimeError("qualification has not completed")
    summary = read_json(summary_path)
    if summary.get("status") != "complete" or summary.get("task_executions") != 320:
        raise RuntimeError("qualification is incomplete")
    if set(summary.get("cells", {})) != {f"{harness}/{arm}" for harness in HARNESSES for arm in ARMS}:
        raise RuntimeError("qualification condition list mismatch")
    freeze = {
        "schema_version": 1,
        "status": "qualified_code_and_interface_only",
        "summary_path": str(summary_path),
        "summary_sha256": sha256_file(summary_path),
        "harnesses": list(HARNESSES),
        "arms": list(ARMS),
        "performance_used_for_tuning": False,
        "full_protocol_may_reuse_harness_code": True,
        "full_protocol_may_reuse_nonfull_skills": False,
        "test_access": False,
    }
    write_json(root / "S3/qualification_freeze.json", freeze, immutable=True)
    return freeze
