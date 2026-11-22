#!/usr/bin/env python3
"""Validate aggregate and local task-level root-aligned contrast artifacts."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "iclr_paper/eval/20260922/root_aligned_intervention_contrast"
MAPPING = {
    "procedural": "skill",
    "reasoning_planning": "model",
    "execution_tool": "harness",
    "state_grounding": "harness",
    "factual_knowledge_recall": "model",
    "unjustified_abstention_calibration": "model",
    "evaluation_answer_contract": "harness",
}
ACTIONS = ("skill", "harness", "budget", "model")
REPORTED_AXES = ("skill", "harness", "model")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    protocol_path = OUT / "frozen_protocol.json"
    results_path = OUT / "results.json"
    task_path = OUT / "task_level_contrasts.jsonl.gz"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))
    with gzip.open(task_path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]

    checks = {}
    checks["protocol_mapping_exact"] = protocol["root_to_axis"] == MAPPING
    checks["unique_source_execution"] = len(rows) == len({row["execution_id"] for row in rows})
    checks["unique_benchmark_task"] = len(rows) == len({(row["benchmark"], row["task_id"]) for row in rows})
    checks["source_count_matches_protocol"] = len(rows) == protocol["source_rows"]
    checks["every_root_is_explicit"] = all(row["root"] in MAPPING for row in rows)
    checks["every_axis_is_semantically_frozen"] = all(row["aligned_axis"] == MAPPING[row["root"]] for row in rows)
    checks["every_action_present"] = all(all(action in row["scores"] for action in ACTIONS) for row in rows)
    checks["mismatched_excludes_aligned"] = all(
        row["aligned_axis"] not in row["mismatched_axes"] and len(row["mismatched_axes"]) == 3
        for row in rows
    )
    checks["mismatched_mean_recomputes"] = all(
        abs(row["mismatched_score_mean"] - sum(row["scores"][a] for a in row["mismatched_axes"]) / 3) < 1e-12
        for row in rows
    )
    checks["group_counts_sum_to_tasks"] = sum(group["n"] for group in results["group_results"]) == len(rows)
    checks["all_supported_axes_reported"] = (
        {group["axis"] for group in results["group_results"]} == set(REPORTED_AXES)
    )
    checks["randomized_guard_has_zero_solid_links"] = (
        results["randomized_replay_guard"]["solid_root_specific_links"] == 0
        and results["randomized_replay_guard"]["arrow_upgrades_from_this_analysis"] == 0
    )

    payload = {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "tasks": len(rows),
        "root_counts": dict(Counter(row["root"] for row in rows)),
        "axis_counts": dict(Counter(row["aligned_axis"] for row in rows)),
        "protocol_sha256": digest(protocol_path),
        "results_sha256": digest(results_path),
        "local_task_ledger_sha256": digest(task_path),
        "local_task_ledger_committed": False,
    }
    (OUT / "validation.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
