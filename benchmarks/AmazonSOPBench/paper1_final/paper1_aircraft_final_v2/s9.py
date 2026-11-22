"""Amazon SOP Aircraft v2 H2 budget-sensitivity diagnostic.

This module deliberately lives beside, rather than inside, the frozen S4
runner.  Importing the strict-action implementation preserves the S4 S0 hash,
while this file and ``s9_protocol.json`` receive their own qualification hash.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import protocol as base

HERE = Path(__file__).resolve().parent
S9_CONFIG = base.read_json(HERE / "s9_protocol.json")
BUDGETS: dict[str, dict[str, int]] = S9_CONFIG["budgets"]


class TaskBudgetExceeded(RuntimeError):
    """The bundled S9 per-task wall-clock allowance was exhausted."""


def _implementation_hashes() -> dict[str, Any]:
    return {
        "base": base._implementation_hashes(),
        "s9_runner_sha256": base.sha256(HERE / "s9.py"),
        "s9_protocol_sha256": base.sha256(HERE / "s9_protocol.json"),
    }


def _require_base_freezes(root: Path, *, require_s4: bool) -> dict[str, Any]:
    runtime = base._load_runtime(root)
    base._validate_s1(root)
    s3_path = root / "S3/qualification_freeze.json"
    if not s3_path.is_file() or base.read_json(s3_path).get("status") != "qualified_code_and_interface_only":
        raise RuntimeError("S9 requires the accepted Amazon v2 S3 qualification freeze")
    if require_s4:
        s4_path = root / "S4/finalize_manifest.json"
        if not s4_path.is_file() or base.read_json(s4_path).get("status") != "finalized":
            raise RuntimeError("S9 TEST50 requires the finalized Amazon v2 S4")
    return runtime


def _require_s9_freeze(root: Path) -> dict[str, Any]:
    path = root / "S9/qualification_freeze.json"
    if not path.is_file():
        raise RuntimeError("S9 TEST50 requires its VAL10 qualification freeze")
    value = base.read_json(path)
    if value.get("status") != "qualified_code_and_interface_only":
        raise RuntimeError("Amazon v2 S9 qualification is not accepted")
    if value.get("implementation") != _implementation_hashes():
        raise RuntimeError("current Amazon v2 S9 implementation differs from its qualification freeze")
    return value


@contextmanager
def _installed_budget(runtime: dict[str, Any], budget: dict[str, int]) -> Iterator[dict[str, Any]]:
    """Install one process-local bundled budget and restore globals afterward."""
    previous_turns = base.CONFIG["max_turns"]
    previous_timeout = base.CONFIG["timeout_seconds"]
    effective = dict(runtime)
    effective["max_tokens"] = budget["max_tokens"]
    effective["s9_max_turns"] = budget["max_turns"]
    effective["s9_timeout_seconds"] = budget["timeout_seconds"]
    base.CONFIG["max_turns"] = budget["max_turns"]
    base.CONFIG["timeout_seconds"] = budget["timeout_seconds"]
    try:
        yield effective
    finally:
        base.CONFIG["max_turns"] = previous_turns
        base.CONFIG["timeout_seconds"] = previous_timeout


def _timeout_exhausted(result: dict[str, Any]) -> bool:
    error = str(result.get("error") or "").lower()
    return bool(error) and any(
        token in error
        for token in ("timed out", "timeout", "deadline exceeded", "task budget exhausted")
    )


def _turn_exhausted(result: dict[str, Any], max_turns: int) -> bool:
    return any(
        not attempt.get("valid") and len(attempt.get("raw_turns") or []) >= max_turns
        for attempt in result.get("attempts") or []
    )


def _token_exhausted(result: dict[str, Any]) -> bool:
    return any(
        str(turn.get("finish_reason") or "").lower() == "length"
        for attempt in result.get("attempts") or []
        for turn in attempt.get("raw_turns") or []
    )


def _paths(root: Path, split: str, budget: str, arm: str, repeat: int) -> tuple[Path, Path]:
    if split == "VAL10":
        return (
            root / f"S9/VAL10/H2/{budget}/{arm}",
            root / f"S9/summaries/VAL10_{budget}_{arm}.json",
        )
    return (
        root / f"S9/TEST50/H2/{budget}/repeat_{repeat}/{arm}",
        root / f"S9/summaries/TEST50_{budget}_{arm}_repeat{repeat}.json",
    )


def _items(split: str) -> list[dict[str, Any]]:
    role = "harness_val" if split == "VAL10" else "test"
    expected = 10 if split == "VAL10" else 50
    rows = base.read_json(base.SPLIT / role / "items.json")
    if len(rows) != expected:
        raise RuntimeError(f"S9 {split} expected {expected} items, found {len(rows)}")
    return rows


def _deadline_caller(deadline: float):
    """Return a model caller whose retries all share one task deadline."""

    def caller(client: Any, messages: list[dict[str, Any]], runtime: dict[str, Any]) -> base.ModelTurn:
        last: Exception | None = None
        for attempt in range(1, 4):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TaskBudgetExceeded("task budget exhausted before the next model turn")
            try:
                response = client.with_options(timeout=remaining).chat.completions.create(
                    messages=messages,
                    **base._base_request(runtime),
                )
                choice = response.choices[0]
                message = choice.message
                calls = tuple(
                    base._call_dict(call, index)
                    for index, call in enumerate(message.tool_calls or [])
                )
                usage = response.usage.model_dump() if response.usage else {}
                return base.ModelTurn(message.content or "", calls, usage, choice.finish_reason or "")
            except TaskBudgetExceeded:
                raise
            except Exception as error:  # noqa: BLE001
                last = error
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TaskBudgetExceeded(f"task budget exhausted after request error: {error}") from error
                if attempt < 3:
                    time.sleep(min(5 * attempt, remaining))
        raise RuntimeError(f"request failed after 3 attempts: {last}")

    return caller


def _run_task_unlocked(
    item: dict[str, Any],
    arm: str,
    endpoint: str,
    out: Path,
    runtime: dict[str, Any],
    budget: dict[str, int],
) -> dict[str, Any]:
    result_path = out / "result.json"
    if result_path.is_file():
        return base.read_json(result_path)
    out.mkdir(parents=True, exist_ok=True)
    telemetry = {
        "measurement_only": True,
        "model_visible_structured_state_summary": False,
        "raw_rejected_actions_model_visible": False,
        "fixed_package": True,
        "retrieval": False,
        "harness": "H2",
        "protocol": base.CONFIG["protocol"],
        "s9_protocol": S9_CONFIG["protocol"],
        "action_transport": base.CONFIG["action_transport"],
        "budget": dict(budget),
    }
    started = time.monotonic()
    try:
        client = base.OpenAI(
            base_url=endpoint,
            api_key=base._api_key(),
            timeout=budget["timeout_seconds"],
        )
        attempt = base.run_attempt(
            client,
            item,
            arm,
            "H2",
            runtime,
            caller=_deadline_caller(started + budget["timeout_seconds"]),
        )
        result = {
            "schema_version": 2,
            "task_id": item["id"],
            "arm": arm,
            "harness": "H2",
            "hard": int(attempt["evaluation"]["success"]),
            "soft": attempt["evaluation"]["field_accuracy"],
            "evaluation": attempt["evaluation"],
            "attempts": [attempt],
            "selected_attempt": 0,
            "reflection_usage": None,
            "telemetry": telemetry,
            "runtime": runtime,
            "wall_time_seconds": time.monotonic() - started,
            "error": "",
        }
    except Exception as error:  # noqa: BLE001
        result = {
            "schema_version": 2,
            "task_id": item["id"],
            "arm": arm,
            "harness": "H2",
            "hard": 0,
            "soft": 0.0,
            "evaluation": {},
            "attempts": [],
            "selected_attempt": None,
            "reflection_usage": None,
            "telemetry": telemetry,
            "runtime": runtime,
            "wall_time_seconds": time.monotonic() - started,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
    base.write_json(result_path, result, immutable=True)
    return result


def _run_task(
    item: dict[str, Any],
    arm: str,
    endpoint: str,
    out: Path,
    runtime: dict[str, Any],
    budget: dict[str, int],
) -> dict[str, Any]:
    """Run or resume one S9 task while preventing duplicate writers."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".cell.lock").open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        result_path = out / "result.json"
        if result_path.is_file():
            return base.read_json(result_path)
        return _run_task_unlocked(item, arm, endpoint, out, runtime, budget)


def run_cell(
    root: Path,
    split: str,
    budget_name: str,
    arm: str,
    repeat: int,
    endpoint: str,
    workers: int,
) -> dict[str, Any]:
    if split == "VAL10" and repeat != 1:
        raise ValueError("S9 VAL10 qualification is intentionally single-repeat")
    runtime = _require_base_freezes(root, require_s4=split == "TEST50")
    if split == "TEST50":
        _require_s9_freeze(root)
    budget = BUDGETS[budget_name]
    rows = _items(split)
    out_root, summary_path = _paths(root, split, budget_name, arm, repeat)
    cell_runtime = {
        "schema_version": 1,
        "protocol": S9_CONFIG["protocol"],
        "reporting_tier": "diagnostic",
        "split": split,
        "harness": "H2",
        "budget_name": budget_name,
        "budget": budget,
        "server_runtime": S9_CONFIG["server_runtime"],
        "arm": arm,
        "evaluation_seed": runtime["evaluation_seed_effective"],
        "repeat": repeat,
        "endpoint": base._safe_endpoint(endpoint),
        "implementation": _implementation_hashes(),
    }
    base.write_json(out_root / "cell_runtime.json", cell_runtime, immutable=True)
    work = [
        (item, out_root / item["id"].replace(":", "__"))
        for item in rows
    ]
    results: list[dict[str, Any]] = []
    with _installed_budget(runtime, budget) as effective_runtime:
        with ThreadPoolExecutor(max_workers=min(workers, len(work))) as pool:
            futures = [
                pool.submit(_run_task, item, arm, endpoint, out, effective_runtime, budget)
                for item, out in work
            ]
            for index, future in enumerate(as_completed(futures), 1):
                results.append(future.result())
                if index % 10 == 0 or index == len(work):
                    print(
                        f"S9 {split} {budget_name}/{arm} repeat {repeat}: {index}/{len(work)}",
                        flush=True,
                    )

    timeout_exhausted = sum(_timeout_exhausted(result) for result in results)
    turn_exhausted = sum(_turn_exhausted(result, budget["max_turns"]) for result in results)
    token_exhausted = sum(_token_exhausted(result) for result in results)
    infrastructure_errors = sum(
        bool(result.get("error")) and not _timeout_exhausted(result)
        for result in results
    )
    protocol_counts = base._protocol_counts(results)
    summary = {
        "schema_version": 1,
        "status": "complete" if not infrastructure_errors else "complete_with_errors",
        "protocol": S9_CONFIG["protocol"],
        "reporting_tier": "diagnostic",
        "split": split,
        "harness": "H2",
        "budget_name": budget_name,
        "budget": budget,
        "effective_runtime": {
            "max_tokens": budget["max_tokens"],
            "max_turns": budget["max_turns"],
            "task_timeout_seconds": budget["timeout_seconds"],
            "request_timeout_seconds_at_most": budget["timeout_seconds"],
            "server_max_model_len": S9_CONFIG["server_runtime"]["max_model_len"],
        },
        "arm": arm,
        "generation_seed": None if arm == "no_skill" else 42,
        "evaluation_seed": runtime["evaluation_seed_effective"],
        "repeat": repeat,
        "task_executions": len(results),
        "hard_mean": sum(result["hard"] for result in results) / len(results),
        "field_accuracy_mean": sum(result["soft"] for result in results) / len(results),
        "infrastructure_errors": infrastructure_errors,
        "budget_exhausted": {
            "request_timeout": timeout_exhausted,
            "turn_cap": turn_exhausted,
            "token_cap": token_exhausted,
            "any": sum(
                _timeout_exhausted(result)
                or _turn_exhausted(result, budget["max_turns"])
                or _token_exhausted(result)
                for result in results
            ),
        },
        "protocol_qualification": protocol_counts,
        "performance_tuning_permitted": False,
        "included_in_primary_s4": False,
        "test_access": split == "TEST50",
    }
    base.write_json(summary_path, summary, immutable=False)
    return summary


def freeze_qualification(root: Path) -> dict[str, Any]:
    _require_base_freezes(root, require_s4=False)
    summaries: dict[str, Any] = {}
    for budget_name, budget in BUDGETS.items():
        for arm in base.ARMS:
            path = root / f"S9/summaries/VAL10_{budget_name}_{arm}.json"
            if not path.is_file():
                raise RuntimeError(f"missing S9 VAL10 cell: {budget_name}/{arm}")
            value = base.read_json(path)
            if value.get("status") != "complete" or value.get("task_executions") != 10:
                raise RuntimeError(f"incomplete S9 VAL10 cell: {budget_name}/{arm}")
            if value.get("effective_runtime", {}).get("max_tokens") != budget["max_tokens"]:
                raise RuntimeError(f"max_tokens override did not qualify: {budget_name}/{arm}")
            if value.get("effective_runtime", {}).get("max_turns") != budget["max_turns"]:
                raise RuntimeError(f"max_turns override did not qualify: {budget_name}/{arm}")
            if value.get("effective_runtime", {}).get("task_timeout_seconds") != budget["timeout_seconds"]:
                raise RuntimeError(f"timeout override did not qualify: {budget_name}/{arm}")
            if value.get("infrastructure_errors"):
                raise RuntimeError(f"infrastructure errors remain in S9 VAL10: {budget_name}/{arm}")
            if value.get("protocol_qualification", {}).get("accepted_mixed_or_multiple_actions") != 0:
                raise RuntimeError(f"strict action contract failed in S9 VAL10: {budget_name}/{arm}")
            summaries[f"{budget_name}/{arm}"] = {
                "path": str(path),
                "sha256": base.sha256(path),
                "budget_exhausted": value["budget_exhausted"],
            }
    result = {
        "schema_version": 1,
        "status": "qualified_code_and_interface_only",
        "protocol": S9_CONFIG["protocol"],
        "reporting_tier": "diagnostic",
        "harness": "H2",
        "budgets": BUDGETS,
        "server_runtime": S9_CONFIG["server_runtime"],
        "arms": list(base.ARMS),
        "conditions": 12,
        "task_executions": 120,
        "evaluation_seed": 42,
        "repeat": 1,
        "implementation": _implementation_hashes(),
        "base_freezes": {
            phase: {
                "path": str(root / path),
                "sha256": base.sha256(root / path),
            }
            for phase, path in (
                ("S0", "S0/freeze_manifest.json"),
                ("S1", "S1/freeze_manifest.json"),
                ("S3", "S3/qualification_freeze.json"),
            )
        },
        "summaries": summaries,
        "performance_used_for_tuning": False,
        "performance_failures_gate_qualification": False,
        "included_in_primary_s4": False,
        "test_access": False,
        "interpretation": S9_CONFIG["interpretation"],
    }
    base.write_json(root / "S9/qualification_freeze.json", result, immutable=True)
    return result


def finalize_test(root: Path) -> dict[str, Any]:
    _require_base_freezes(root, require_s4=True)
    qualification = _require_s9_freeze(root)
    summaries: dict[str, Any] = {}
    totals = {"request_timeout": 0, "turn_cap": 0, "token_cap": 0, "any": 0}
    for budget_name in BUDGETS:
        for arm in base.ARMS:
            for repeat in (1, 2, 3):
                path = root / f"S9/summaries/TEST50_{budget_name}_{arm}_repeat{repeat}.json"
                if not path.is_file():
                    raise RuntimeError(f"missing S9 TEST50 cell: {budget_name}/{arm}/repeat{repeat}")
                value = base.read_json(path)
                if value.get("status") != "complete" or value.get("task_executions") != 50:
                    raise RuntimeError(f"incomplete S9 TEST50 cell: {budget_name}/{arm}/repeat{repeat}")
                if value.get("infrastructure_errors"):
                    raise RuntimeError(f"infrastructure errors remain: {budget_name}/{arm}/repeat{repeat}")
                if value.get("repeat") != repeat:
                    raise RuntimeError(f"repeat mismatch: {path}")
                for key in totals:
                    totals[key] += int(value["budget_exhausted"].get(key, 0))
                summaries[f"{budget_name}/{arm}/repeat{repeat}"] = {
                    "path": str(path),
                    "sha256": base.sha256(path),
                    "hard_mean": value["hard_mean"],
                    "field_accuracy_mean": value["field_accuracy_mean"],
                    "budget_exhausted": value["budget_exhausted"],
                }
    result = {
        "schema_version": 1,
        "status": "complete_and_frozen",
        "protocol": S9_CONFIG["protocol"],
        "reporting_tier": "diagnostic",
        "split": "TEST50",
        "harness": "H2",
        "budgets": BUDGETS,
        "server_runtime": S9_CONFIG["server_runtime"],
        "arms": list(base.ARMS),
        "conditions": 36,
        "task_executions": 1800,
        "evaluation_seed": 42,
        "repeats": [1, 2, 3],
        "implementation": _implementation_hashes(),
        "qualification_freeze": {
            "path": str(root / "S9/qualification_freeze.json"),
            "sha256": base.sha256(root / "S9/qualification_freeze.json"),
            "status": qualification["status"],
        },
        "s4_freeze": {
            "path": str(root / "S4/finalize_manifest.json"),
            "sha256": base.sha256(root / "S4/finalize_manifest.json"),
        },
        "budget_exhausted": totals,
        "infrastructure_errors": 0,
        "summaries": summaries,
        "included_in_primary_s4": False,
        "performance_used_for_tuning": False,
        "interpretation": S9_CONFIG["interpretation"],
    }
    base.write_json(root / "S9/TEST50_repeat3_diagnostic_freeze.json", result, immutable=True)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--root", type=Path, default=base.DEFAULT_ROOT)
    run.add_argument("--split", choices=("VAL10", "TEST50"), required=True)
    run.add_argument("--budget", choices=tuple(BUDGETS), required=True)
    run.add_argument("--arm", choices=base.ARMS, required=True)
    run.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    run.add_argument("--endpoint", required=True)
    run.add_argument("--workers", type=int, default=24)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--root", type=Path, default=base.DEFAULT_ROOT)
    finalize = sub.add_parser("finalize-test")
    finalize.add_argument("--root", type=Path, default=base.DEFAULT_ROOT)
    args = parser.parse_args(argv)
    if args.action == "run":
        value = run_cell(args.root, args.split, args.budget, args.arm, args.repeat, args.endpoint, args.workers)
    elif args.action == "freeze":
        value = freeze_qualification(args.root)
    else:
        value = finalize_test(args.root)
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
