"""Run UCSB H2 corrected Low: lower tokens only, preserve the normal runtime.

This is a new endpoint rather than a rewrite of historical S9 Low.  It keeps
the Medium endpoint's 30-turn/360-second execution protocol and changes only
``max_tokens`` from 16,384 to 4,096.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from SOPBench.paper1_final.paper1_sop_final.run_val15 import ARMS
from SOPBench.paper1_final.paper1_sop_s9 import pipeline as s9

REPO = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = REPO / "outputs/paper1_final/ucsb_sop_bench/corrected_low_h2_eval42_repeat3_v1"
HISTORICAL_ROOT = REPO / "outputs/paper1_final/ucsb_sop_bench/s9_h2_budget_eval42_repeat3_v1"
PROFILE = {"max_tokens": 4096, "max_turns": 30, "timeout_seconds": 360}
BUDGETS = {"CorrectedLow": PROFILE}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    s9.atomic_json(path, value)


def run_cell(root: Path, split: str, arm: str, repeat: int, endpoint: str, workers: int) -> dict[str, Any]:
    # The audited S9 runner accepts its budget set through this module constant.
    # Keep the shared execution/evaluation implementation byte-for-byte common.
    original = s9.BUDGETS
    try:
        s9.BUDGETS = BUDGETS
        result = s9.run_cell(root, split, arm, repeat, endpoint, workers)
    finally:
        s9.BUDGETS = original
    result.update({
        "intervention": "protocol_preserving_corrected_low",
        "changed_from_medium": {"max_tokens": {"from": 16384, "to": 4096}},
        "preserved_from_medium": {"max_turns": 30, "timeout_seconds": 360,
                                  "tools": "official full tool list", "harness": "H2"},
        "historical_low_preserved": str(HISTORICAL_ROOT),
    })
    write_json(root / f"S9/cells/{split}_{arm}_repeat{repeat}/run_manifest.json", result)
    return result


def freeze_val(root: Path) -> dict[str, Any]:
    cells = []
    for arm in ARMS:
        path = root / f"S9/cells/val15_{arm}_repeat1/run_manifest.json"
        value = read_json(path)
        if value.get("status") != "complete" or value.get("task_executions") != 15:
            raise RuntimeError(f"incomplete corrected-Low qualification cell: {path}")
        cells.append({"path": str(path), "sha256": s9.sha256(path)})
    value = {
        "schema_version": 1,
        "status": "qualified_code_and_interface_only",
        "benchmark": "UCSB SOPBench",
        "harness": "H2",
        "budget": "CorrectedLow",
        "effective_budget": PROFILE,
        "task_executions": 60,
        "cells": cells,
        "performance_used_for_tuning": False,
        "test_access": False,
        "causal_change": "max_tokens only: 16384 -> 4096",
        "preserved": ["max_turns=30", "timeout_seconds=360", "official tools", "task split",
                      "skill packages", "temperature=0", "thinking=false", "H2 mechanism"],
        "historical_low_overwritten": False,
    }
    write_json(root / "S9/qualification_freeze.json", value)
    return value


def finalize(root: Path) -> dict[str, Any]:
    gate = read_json(root / "S9/qualification_freeze.json")
    if gate.get("status") != "qualified_code_and_interface_only":
        raise RuntimeError("invalid corrected-Low qualification freeze")
    cells = []
    for arm in ARMS:
        for repeat in (1, 2, 3):
            path = root / f"S9/cells/test175_{arm}_repeat{repeat}/run_manifest.json"
            value = read_json(path)
            if value.get("status") != "complete" or value.get("task_executions") != 175:
                raise RuntimeError(f"incomplete corrected-Low TEST cell: {path}")
            cells.append({"path": str(path), "sha256": s9.sha256(path)})
    value = {
        "schema_version": 1,
        "status": "complete",
        "benchmark": "UCSB SOPBench",
        "harness": "H2",
        "budget": "CorrectedLow",
        "effective_budget": PROFILE,
        "task_executions": 2100,
        "cells": cells,
        "evaluation_seed": 42,
        "repeats": [1, 2, 3],
        "test_used_for_tuning": False,
        "historical_low_overwritten": False,
    }
    write_json(root / "S9/finalize_manifest.json", value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run-cell")
    run.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    run.add_argument("--split", choices=("val15", "test175"), required=True)
    run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    run.add_argument("--endpoint", required=True)
    run.add_argument("--workers", type=int, default=15)
    freeze = sub.add_parser("freeze-val")
    freeze.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    final = sub.add_parser("finalize")
    final.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    if args.command == "run-cell":
        value = run_cell(args.root, args.split, args.arm, args.repeat, args.endpoint, args.workers)
    elif args.command == "freeze-val":
        value = freeze_val(args.root)
    else:
        value = finalize(args.root)
    print(json.dumps(value, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

