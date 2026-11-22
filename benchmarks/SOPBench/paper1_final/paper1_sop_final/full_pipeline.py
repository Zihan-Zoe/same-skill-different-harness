"""Fail-closed VAL15 freeze and TEST175 execution for Paper 1 SOPBench."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .contract import HARNESS_CONTRACT
from .run_val15 import ARMS, ARM_PATHS, HARNESSES, atomic_json, make_handler, run_attempt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
VAL_ROOT = REPO / "outputs/paper1_final/ucsb_sop_bench/val15_common_harness_eval42_v2"
TEST_SOURCE = REPO / "data/ucsb_sop280_split/test/items.json"
DEFAULT_ROOT = REPO / "outputs/paper1_final/ucsb_sop_bench/qwen35_9b_seed42_eval42_repeat3_full_v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def code_hash() -> tuple[str, dict[str, str]]:
    files = {
        str(path.relative_to(HERE)): sha256(path)
        for path in sorted(HERE.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return digest, files


def aggregate_val(val_root: Path = VAL_ROOT) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for arm in ARMS:
        manifest_path = val_root / arm / "run_manifest.json"
        manifest = read_json(manifest_path)
        if manifest.get("status") != "complete" or manifest.get("task_count") != 15:
            raise RuntimeError(f"incomplete VAL15 manifest: {manifest_path}")
        cells = {}
        for harness in HARNESSES:
            paths = sorted((val_root / arm / harness).glob("*.json"))
            if len(paths) != 15:
                raise RuntimeError(f"VAL15 count mismatch: {arm}/{harness}: {len(paths)}")
            rows = [read_json(path) for path in paths]
            if any(row.get("arm") != arm or row.get("harness") != harness for row in rows):
                raise RuntimeError(f"VAL15 identity mismatch: {arm}/{harness}")
            success = [bool(row["selected"]["evaluation"]["success"]) for row in rows]
            cells[harness] = {"count": 15, "success_mean": sum(success) / 15, "errors": 0}
            hashes.update({str(path.relative_to(val_root)): sha256(path) for path in paths})
        arms[arm] = {"manifest_sha256": sha256(manifest_path), "cells": cells}
    summary = {
        "schema_version": 1, "status": "complete", "benchmark": "ucsb_sop_bench",
        "split": "harness_val15", "evaluation_seed": 42,
        "task_executions": 4 * 5 * 15, "arms": arms, "result_file_sha256": hashes,
        "performance_used_for_tuning": False, "test_access": False,
    }
    atomic_json(val_root / "S2/qualification_summary.json", summary)
    return summary


def freeze_val(val_root: Path = VAL_ROOT) -> dict[str, Any]:
    summary_path = val_root / "S2/qualification_summary.json"
    summary = read_json(summary_path) if summary_path.exists() else aggregate_val(val_root)
    if summary.get("task_executions") != 300 or summary.get("test_access") is not False:
        raise RuntimeError("VAL15 S2 is not freeze-eligible")
    tree, files = code_hash()
    frozen = {
        "schema_version": 1, "status": "qualified_code_and_interface_only",
        "benchmark": "ucsb_sop_bench", "task_executions": 300,
        "summary_path": str(summary_path), "summary_sha256": sha256(summary_path),
        "protocol_sha256": sha256(HERE / "protocol.json"),
        "code_tree_sha256": tree, "code_files": files,
        "evaluation_seed": 42, "performance_used_for_tuning": False, "test_access": False,
    }
    atomic_json(val_root / "S3/qualification_freeze.json", frozen)
    return frozen


def freeze_full(root: Path = DEFAULT_ROOT, val_root: Path = VAL_ROOT) -> dict[str, Any]:
    gate_path = val_root / "S3/qualification_freeze.json"
    gate = read_json(gate_path)
    if gate.get("status") != "qualified_code_and_interface_only" or gate.get("task_executions") != 300:
        raise RuntimeError("valid VAL15 S3 freeze required")
    rows = read_json(TEST_SOURCE)
    if len(rows) != 175 or len({str(row["id"]) for row in rows}) != 175:
        raise RuntimeError("locked TEST175 membership invalid")
    snapshot = root / "S0/locked_test/items.json"
    atomic_json(snapshot, rows)
    skills = {"no_skill": {"path": None, "sha256": hashlib.sha256(b"").hexdigest()}}
    for arm, path in ARM_PATHS.items():
        if not path.is_file():
            raise RuntimeError(f"missing frozen skill: {path}")
        skills[arm] = {"path": str(path), "sha256": sha256(path), "generation_seed": 42}
    value = {
        "schema_version": 1, "status": "frozen", "benchmark": "ucsb_sop_bench",
        "qualification": {"path": str(gate_path), "sha256": sha256(gate_path)},
        "protocol": HARNESS_CONTRACT, "protocol_sha256": sha256(HERE / "protocol.json"),
        "locked_test": {"path": str(snapshot), "sha256": sha256(snapshot), "count": 175},
        "arms": skills, "generation_seed": 42, "evaluation_seed": 42,
        "repeats": [1, 2, 3], "test_used_for_selection": False,
    }
    atomic_json(root / "S0/freeze_manifest.json", value)
    atomic_json(root / "S1/freeze_manifest.json", {"schema_version": 1, "status": "frozen_import_only", "arms": skills})
    return value


def _run_one(task: dict[str, Any], handler: Any, arm: str, skill: str, repeat: int, root: Path) -> dict[str, Any]:
    task_id = str(task["id"]).replace(":", "__")
    result = {"schema_version": 1, "task_id": task["id"], "arm": arm, "repeat": repeat,
              "generation_seed": None if arm == "no_skill" else 42, "evaluation_seed": 42,
              "harnesses": {}, "error": ""}
    try:
        for harness in HARNESSES:
            path = root / f"S4/eval_seed_42/{harness}/repeat_{repeat}/{arm}/{task_id}.json"
            if path.exists():
                record = read_json(path)
            else:
                first = run_attempt(task, handler, harness, skill)
                record = {"schema_version": 1, "task_id": task["id"], "arm": arm,
                          "harness": harness, "generation_seed": None if arm == "no_skill" else 42,
                          "evaluation_seed": 42, "repeat": repeat, "attempts": [first],
                          "telemetry_policy": "measurement_only_not_model_visible"}
                selected = first
                if harness == "H3":
                    from .run_val15 import reflection_text
                    reflection = reflection_text(handler, first)
                    selected = run_attempt(task, handler, harness, skill, "\n\nOne outcome-blind reflection for replay:\n" + reflection)
                    record.update({"reflection": reflection, "attempts": [first, selected]})
                elif harness == "H4":
                    from .run_val15 import oracle_feedback
                    feedback = oracle_feedback(first["evaluation"])
                    selected = run_attempt(task, handler, harness, skill, "\n\n" + feedback)
                    record.update({"oracle_feedback": feedback, "attempts": [first, selected]})
                record["selected"] = selected
                atomic_json(path, record)
            result["harnesses"][harness] = record["selected"]["evaluation"]
    except Exception as error:  # keep the shard alive; finalize remains fail-closed
        result["error"] = f"{type(error).__name__}: {error}"
        result["traceback"] = traceback.format_exc()
    return result


def run_cell(root: Path, arm: str, repeat: int, endpoint: str, workers: int) -> dict[str, Any]:
    if arm not in ARMS or repeat not in (1, 2, 3):
        raise ValueError("invalid arm/repeat")
    freeze = read_json(root / "S0/freeze_manifest.json")
    rows = read_json(Path(freeze["locked_test"]["path"]))
    skill_path = ARM_PATHS.get(arm)
    skill = "" if skill_path is None else skill_path.read_text()
    expected_hash = freeze["arms"][arm]["sha256"]
    if hashlib.sha256(skill.encode()).hexdigest() != expected_hash:
        raise RuntimeError(f"frozen skill hash mismatch: {arm}")
    handler = make_handler(endpoint, 42)
    cell = root / f"S4/cells/{arm}_repeat{repeat}"
    manifest = {"schema_version": 1, "status": "running", "arm": arm, "repeat": repeat,
                "generation_seed": None if arm == "no_skill" else 42, "evaluation_seed": 42,
                "endpoint": endpoint, "workers": workers, "harnesses": list(HARNESSES),
                "task_count": 175, "expected_executions": 875, "started_at": time.time()}
    atomic_json(cell / "run_manifest.json", manifest)
    results = []
    with ThreadPoolExecutor(max_workers=min(workers, len(rows))) as pool:
        futures = [pool.submit(_run_one, task, handler, arm, skill, repeat, root) for task in rows]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 10 == 0 or index == len(rows):
                print(f"{arm}/repeat{repeat}: {index}/{len(rows)}", flush=True)
    errors = [row for row in results if row["error"]]
    cells = {h: {"count": sum(h in row["harnesses"] for row in results),
                 "success_mean": sum(bool(row["harnesses"].get(h, {}).get("success")) for row in results) / len(rows)}
             for h in HARNESSES}
    manifest.update({"status": "complete" if not errors else "complete_with_errors",
                     "finished_at": time.time(), "task_executions": sum(x["count"] for x in cells.values()),
                     "error_count": len(errors), "error_tasks": [x["task_id"] for x in errors], "cells": cells})
    atomic_json(cell / "run_manifest.json", manifest)
    return manifest


def finalize(root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    freeze = read_json(root / "S0/freeze_manifest.json")
    if sha256(Path(freeze["locked_test"]["path"])) != freeze["locked_test"]["sha256"]:
        raise RuntimeError("locked TEST175 hash mismatch")
    cells = []
    for arm in ARMS:
        for repeat in (1, 2, 3):
            path = root / f"S4/cells/{arm}_repeat{repeat}/run_manifest.json"
            value = read_json(path)
            if value.get("status") != "complete" or value.get("task_executions") != 875 or value.get("error_count"):
                raise RuntimeError(f"incomplete S4 cell: {path}")
            cells.append({"path": str(path), "sha256": sha256(path)})
    value = {"schema_version": 1, "status": "complete", "benchmark": "ucsb_sop_bench",
             "task_executions": 10500, "cells": cells, "evaluation_seed": 42,
             "repeats": [1, 2, 3], "test_used_for_tuning": False}
    atomic_json(root / "S4/finalize_manifest.json", value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("aggregate-val"); sub.add_parser("freeze-val"); sub.add_parser("freeze-full")
    run = sub.add_parser("run-cell")
    run.add_argument("--root", type=Path, default=DEFAULT_ROOT); run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--repeat", type=int, choices=(1, 2, 3), required=True); run.add_argument("--endpoint", required=True)
    run.add_argument("--workers", type=int, default=15)
    final = sub.add_parser("finalize"); final.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    if args.command == "aggregate-val": value = aggregate_val()
    elif args.command == "freeze-val": value = freeze_val()
    elif args.command == "freeze-full": value = freeze_full()
    elif args.command == "run-cell": value = run_cell(args.root, args.arm, args.repeat, args.endpoint, args.workers)
    else: value = finalize(args.root)
    print(json.dumps(value, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
