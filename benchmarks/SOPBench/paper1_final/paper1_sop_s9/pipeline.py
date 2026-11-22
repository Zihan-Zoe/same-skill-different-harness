"""H2-only Low/Medium/High budget qualification and TEST175 diagnostic."""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI

from SOPBench.paper1_final.paper1_sop_final.run_val15 import (
    ARMS, ARM_PATHS, OFFICIAL, _SeededClient, atomic_json, exit_conversation,
    extract_evaluation, measurement_telemetry, package_prompt, runtime_prompt,
)

sys.path.insert(0, str(OFFICIAL))
from env.task import task_default_dep_full, task_initializer  # noqa: E402
from swarm.core import Swarm  # noqa: E402
from swarm.llm_handler import OpenAIHandler  # noqa: E402
from swarm.types import Agent  # noqa: E402
from swarm.util import function_to_json  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
VAL_TASKS = REPO / "data/ucsb_sop280_methodval20_harnessval15_split/harness_val/items.json"
FULL_ROOT = REPO / "outputs/paper1_final/ucsb_sop_bench/qwen35_9b_seed42_eval42_repeat3_full_v1"
DEFAULT_ROOT = REPO / "outputs/paper1_final/ucsb_sop_bench/s9_h2_budget_eval42_repeat3_v1"
BUDGETS = {
    "Low": {"max_tokens": 4096, "max_turns": 3, "timeout_seconds": 120},
    "Medium": {"max_tokens": 16384, "max_turns": 30, "timeout_seconds": 360},
    "High": {"max_tokens": 32768, "max_turns": 60, "timeout_seconds": 720},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def make_handler(endpoint: str, budget: dict[str, int]) -> OpenAIHandler:
    handler = OpenAIHandler.__new__(OpenAIHandler)
    handler.model_name = "qwen2.5-7b-instruct"
    handler.model_name_huggingface = "Qwen/Qwen3.5-9B"
    handler.temperature = 0.0; handler.top_p = 1.0
    handler.max_tokens = budget["max_tokens"]
    handler.tool_calling = True; handler.backend = "vllm"; handler.process = None
    client = OpenAI(base_url=f"{endpoint}/v1", api_key="EMPTY", timeout=budget["timeout_seconds"])
    handler.client = _SeededClient(client, 42)
    return handler


def run_attempt(task: dict[str, Any], handler: OpenAIHandler, skill: str, budget: dict[str, int]) -> dict[str, Any]:
    domain = task["domain"]
    dep_innate, dep_default, dep_descr = task_default_dep_full(
        domain, "full", "structured", dependency_verb_dep_orig=True
    )
    system, user_info, assistant_info, _ = task_initializer(
        domain, copy.deepcopy(task), dep_innate, dep_default, dep_descr,
        None, "prompt", False, "structured",
    )
    assistant = Agent(
        name=f"{domain} assistant", client=handler, temperature=0.0, top_p=1.0,
        max_tokens=budget["max_tokens"], tool_call_mode="fc",
        instructions=assistant_info["instructions"] + package_prompt(skill, "H2") + runtime_prompt("H2"),
        functions=assistant_info["tools"] + [function_to_json(exit_conversation)],
    )
    user = Agent(
        name="user", client=None, response_repeat=True,
        default_response="Here is all the information I can provide:\n"
        + json.dumps(user_info["known"], indent=2)
        + "\nIf complete or unable to assist, call exit_conversation.",
    )
    started = time.monotonic()
    response = Swarm(
        system=system, max_turns=budget["max_turns"], max_actions=budget["max_turns"], execute_tools=True
    ).run_user_assistant_interaction(
        user_agent=user, assistant_agent=assistant,
        messages=[{"role": "user", "content": task["user_prompt"], "sender": "user"}],
        debug=False, execute_tools=True, start_agent="assistant", finished_action=exit_conversation,
    )
    raw = {"prompt": assistant.instructions, "interaction": response.messages, "database": system.data,
           "latency_seconds": time.monotonic() - started, "token_usage": None,
           "effective_budget": budget}
    raw["evaluation"] = extract_evaluation(domain, task, raw)
    raw["telemetry"] = measurement_telemetry(raw)
    return raw


def run_one(task: dict[str, Any], handler: OpenAIHandler, arm: str, skill: str,
            budget_name: str, budget: dict[str, int], repeat: int, out: Path) -> dict[str, Any]:
    task_id = str(task["id"]).replace(":", "__")
    path = out / budget_name / f"repeat_{repeat}" / arm / f"{task_id}.json"
    if path.exists():
        return read_json(path)
    record = {"schema_version": 1, "task_id": task["id"], "arm": arm, "harness": "H2",
              "budget": budget_name, "effective_budget": budget, "generation_seed": None if arm == "no_skill" else 42,
              "evaluation_seed": 42, "repeat": repeat, "error": ""}
    try:
        selected = run_attempt(task, handler, skill, budget)
        record["selected"] = selected
        record["success"] = bool(selected["evaluation"]["success"])
    except Exception as error:
        record.update({"success": False, "error": f"{type(error).__name__}: {error}",
                       "traceback": traceback.format_exc()})
    atomic_json(path, record)
    return record


def run_cell(root: Path, split: str, arm: str, repeat: int, endpoint: str, workers: int) -> dict[str, Any]:
    if split == "val15":
        tasks = read_json(VAL_TASKS); repeats = (1,)
    elif split == "test175":
        gate = root / "S9/qualification_freeze.json"
        if not gate.is_file(): raise RuntimeError("S9 VAL15 qualification freeze required")
        full_freeze = read_json(FULL_ROOT / "S0/freeze_manifest.json")
        tasks = read_json(Path(full_freeze["locked_test"]["path"])); repeats = (1, 2, 3)
    else: raise ValueError(split)
    if arm not in ARMS or repeat not in repeats: raise ValueError("invalid arm/repeat")
    skill_path = ARM_PATHS.get(arm); skill = "" if skill_path is None else skill_path.read_text()
    cell = root / f"S9/cells/{split}_{arm}_repeat{repeat}"
    manifest = {"schema_version": 1, "status": "running", "split": split, "arm": arm, "repeat": repeat,
                "generation_seed": None if arm == "no_skill" else 42, "evaluation_seed": 42,
                "harness": "H2", "budgets": BUDGETS, "task_count": len(tasks),
                "expected_executions": len(BUDGETS) * len(tasks), "endpoint": endpoint, "workers": workers,
                "skill_sha256": hashlib.sha256(skill.encode()).hexdigest(), "started_at": time.time()}
    atomic_json(cell / "run_manifest.json", manifest)
    rows = []
    for budget_name, budget in BUDGETS.items():
        handler = make_handler(endpoint, budget)
        with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = [pool.submit(run_one, task, handler, arm, skill, budget_name, budget, repeat,
                                   root / f"S9/{split}/H2") for task in tasks]
            for index, future in enumerate(as_completed(futures), 1):
                rows.append(future.result())
                if index % 10 == 0 or index == len(tasks):
                    print(f"{split}/{arm}/repeat{repeat}/{budget_name}: {index}/{len(tasks)}", flush=True)
    errors = [row for row in rows if row.get("error")]
    summaries = {name: {"count": sum(row["budget"] == name for row in rows),
                        "success_mean": sum(row["success"] for row in rows if row["budget"] == name) / len(tasks),
                        "errors": sum(bool(row.get("error")) for row in rows if row["budget"] == name)}
                 for name in BUDGETS}
    manifest.update({"status": "complete" if not errors else "complete_with_errors", "finished_at": time.time(),
                     "task_executions": len(rows), "error_count": len(errors),
                     "error_tasks": [row["task_id"] for row in errors], "summaries": summaries})
    atomic_json(cell / "run_manifest.json", manifest)
    return manifest


def freeze_val(root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    cells = []
    for arm in ARMS:
        path = root / f"S9/cells/val15_{arm}_repeat1/run_manifest.json"; value = read_json(path)
        if value.get("status") != "complete" or value.get("task_executions") != 45:
            raise RuntimeError(f"incomplete S9 VAL cell: {path}")
        cells.append({"path": str(path), "sha256": sha256(path)})
    value = {"schema_version": 1, "status": "qualified_code_and_interface_only", "harness": "H2",
             "budgets": BUDGETS, "task_executions": 180, "cells": cells,
             "performance_used_for_tuning": False, "test_access": False}
    atomic_json(root / "S9/qualification_freeze.json", value); return value


def finalize(root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    if read_json(root / "S9/qualification_freeze.json").get("status") != "qualified_code_and_interface_only":
        raise RuntimeError("invalid S9 qualification")
    cells = []
    for arm in ARMS:
        for repeat in (1, 2, 3):
            path = root / f"S9/cells/test175_{arm}_repeat{repeat}/run_manifest.json"; value = read_json(path)
            if value.get("status") != "complete" or value.get("task_executions") != 525:
                raise RuntimeError(f"incomplete S9 TEST cell: {path}")
            cells.append({"path": str(path), "sha256": sha256(path)})
    value = {"schema_version": 1, "status": "complete", "harness": "H2", "budgets": BUDGETS,
             "task_executions": 6300, "cells": cells, "evaluation_seed": 42, "repeats": [1, 2, 3],
             "diagnostic_only": True, "test_used_for_tuning": False}
    atomic_json(root / "S9/finalize_manifest.json", value); return value


def main() -> int:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run-cell"); run.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    run.add_argument("--split", choices=("val15", "test175"), required=True); run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1); run.add_argument("--endpoint", required=True)
    run.add_argument("--workers", type=int, default=15)
    freeze = sub.add_parser("freeze-val"); freeze.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    final = sub.add_parser("finalize"); final.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    value = run_cell(args.root, args.split, args.arm, args.repeat, args.endpoint, args.workers) if args.command == "run-cell" else (freeze_val(args.root) if args.command == "freeze-val" else finalize(args.root))
    print(json.dumps(value, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
