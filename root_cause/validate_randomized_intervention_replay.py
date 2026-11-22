#!/usr/bin/env python3
"""Validate the frozen randomized intervention replay artifacts."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "iclr_paper/eval/20260922/root_cause_randomized_intervention_replay"
ARMS = ("rerun", "skill", "harness", "budget", "model")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    results_path = OUT / "results.json"
    assignments_path = OUT / "frozen_assignments.jsonl.gz"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    with gzip.open(assignments_path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]

    checks: dict[str, bool] = {}
    checks["one_row_per_source_execution"] = len(rows) == len({row["execution_id"] for row in rows})
    checks["one_row_per_benchmark_task"] = len(rows) == len({(row["benchmark"], row["task_id"]) for row in rows})
    checks["every_row_has_one_declared_arm"] = all(row["assigned_arm"] in ARMS for row in rows)
    checks["all_target_outcomes_joined"] = all(row.get("target_score") is not None for row in rows)
    checks["source_and_target_files_are_distinct"] = all(row["source_path"] != row["target_path"] for row in rows)
    checks["source_count_matches_results"] = len(rows) == results["audit"]["source_executions"]
    checks["failure_count_matches_results"] = sum(not row["source_success"] for row in rows) == results["audit"]["source_failures"]
    checks["success_count_matches_results"] = sum(row["source_success"] for row in rows) == results["audit"]["source_successes"]

    strata: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for row in rows:
        state = "success" if row["source_success"] else row["root"]
        strata[(row["benchmark"], state)][row["assigned_arm"]] += 1
    imbalance = {
        "|".join(str(key)): max(counts.get(arm, 0) for arm in ARMS) - min(counts.get(arm, 0) for arm in ARMS)
        for key, counts in strata.items()
    }
    checks["arm_balance_within_every_stratum_at_most_one"] = max(imbalance.values(), default=0) <= 1

    arm_rows = {row["arm"]: row for row in results["arm_summary"]}
    checks["arm_counts_match_results"] = all(
        sum(row["assigned_arm"] == arm for row in rows) == arm_rows[arm]["assigned"] for arm in ARMS
    )
    checks["rescue_counts_match_results"] = all(
        sum(row["assigned_arm"] == arm and row["rescued"] for row in rows) == arm_rows[arm]["rescued"]
        for arm in ARMS
    )
    checks["regression_counts_match_results"] = all(
        sum(row["assigned_arm"] == arm and row["regressed"] for row in rows) == arm_rows[arm]["regressed"]
        for arm in ARMS
    )
    checks["no_solid_link_without_full_gate"] = all(
        not row["solid_arrow"] or (
            row["benchmark_support_n"] >= 2
            and row["ci95_low"] > 0
            and row["q_value_bh"] < 0.05
        )
        for row in results["pairwise_interactions"]
    )

    payload = {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "rows": len(rows),
        "arm_counts": dict(Counter(row["assigned_arm"] for row in rows)),
        "strata": len(strata),
        "maximum_arm_count_imbalance_within_stratum": max(imbalance.values(), default=0),
        "results_sha256": digest(results_path),
        "assignments_sha256": digest(assignments_path),
    }
    (OUT / "validation.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
