"""Run the frozen UCSB SOPBench VAL15 common-harness qualification.

This runner deliberately imports only the official benchmark runtime.  It does
not import any method implementation; an arm is represented by either no
package or one frozen package read from disk.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import OpenAI

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OFFICIAL = REPO / "data/ucsb_sop_official_runtime"
sys.path.insert(0, str(OFFICIAL))

from env.evaluator import evaluator_function_directed_graph  # noqa: E402
from env.task import task_default_dep_full, task_initializer  # noqa: E402
from swarm.core import Swarm  # noqa: E402
from swarm.constants import FUNCTION_CALLING_MODELS  # noqa: E402
from swarm.llm_handler import OpenAIHandler  # noqa: E402
from swarm.types import Agent  # noqa: E402
from swarm.util import function_to_json  # noqa: E402

TASKS = REPO / "data/ucsb_sop280_methodval20_harnessval15_split/harness_val/items.json"
SKILL_ROOT = REPO / "outputs/evolution/paper1_final/paper1_final_skills/ucsb_sop_bench"
ARM_PATHS = {
    "direct_synthesis": SKILL_ROOT / "one_shot_seed42/frozen_candidate/final_skill.md",
    "skillopt": SKILL_ROOT / "skillopt_seed42_train70_method_val20/frozen_candidate/final_skill.md",
    "trace2skill": SKILL_ROOT / "trace2skill_seed42_train70_method_val20/frozen_candidate/final_skill.md",
}
ARMS = ("no_skill", "direct_synthesis", "skillopt", "trace2skill")
DEFAULT_OUT = REPO / "outputs/paper1_final/ucsb_sop_bench/val15_common_harness_eval42_v2"
HARNESSES = ("H0", "H1", "H2", "H3", "H4")
FUNCTION_CALLING_MODELS["vllm"].append("qwen2.5-7b-instruct")


def exit_conversation() -> None:
    """Signal that the official user/assistant interaction is complete."""
    return None


def try_eval(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


class _SeededCompletions:
    def __init__(self, inner: Any, seed: int) -> None:
        self._inner = inner
        self._seed = seed

    def create(self, **kwargs: Any) -> Any:
        kwargs.setdefault("seed", self._seed)
        kwargs.setdefault("extra_body", {})
        kwargs["extra_body"].setdefault("chat_template_kwargs", {"enable_thinking": False})
        return self._inner.create(**kwargs)


class _SeededChat:
    def __init__(self, inner: Any, seed: int) -> None:
        self.completions = _SeededCompletions(inner.completions, seed)


class _SeededClient:
    def __init__(self, client: OpenAI, seed: int) -> None:
        self.chat = _SeededChat(client.chat, seed)


def make_handler(endpoint: str, seed: int) -> OpenAIHandler:
    """Construct the official handler without letting it spawn another vLLM."""
    handler = OpenAIHandler.__new__(OpenAIHandler)
    # The uploaded runtime gates native function calling by a legacy alias;
    # keep that alias only for capability dispatch while sending the frozen
    # served model name to vLLM.
    handler.model_name = "qwen2.5-7b-instruct"
    handler.model_name_huggingface = "Qwen/Qwen3.5-9B"
    handler.temperature = 0.0
    handler.top_p = 1.0
    handler.max_tokens = 16384
    handler.tool_calling = True
    handler.backend = "vllm"
    handler.process = None
    handler.client = _SeededClient(OpenAI(base_url=f"{endpoint}/v1", api_key="EMPTY", timeout=700), seed)
    return handler


def package_prompt(skill: str, harness: str) -> str:
    if not skill:
        return ""
    if harness == "H0":
        return f"\n\n[FROZEN DOMAIN SKILL PACKAGE]\n{skill}\n[END FROZEN PACKAGE]"
    return (
        "\n\n[STANDARDIZED FROZEN SKILL-PACKAGE INTERFACE]\n"
        "Use this complete fixed package for every task. Do not retrieve, route, edit, or replace it. "
        "Apply relevant instructions explicitly before choosing tool calls.\n"
        f"{skill}\n[END FROZEN PACKAGE]"
    )


def runtime_prompt(harness: str) -> str:
    if harness in {"H2", "H3", "H4"}:
        return (
            "\n\nIf a tool returns a runtime error, use that native visible error to repair "
            "arguments or action ordering, with at most three recovery attempts. Never invent a "
            "successful tool result."
        )
    return ""


def measurement_telemetry(result: dict[str, Any]) -> dict[str, Any]:
    """Derive backend-only measurements without feeding a state summary to the model."""
    interaction = result.get("interaction") or []
    calls: list[dict[str, Any]] = []
    runtime_errors: list[dict[str, Any]] = []
    for index, message in enumerate(interaction):
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            name = str(function.get("name") or "")
            if name.lower() in {"n/a", "na", "none", "null"}:
                continue
            response = interaction[index + 1] if index + 1 < len(interaction) else {}
            response_content = response.get("content") if response.get("tool_name") else None
            event = {
                "tool_name": name,
                "arguments": try_eval(function.get("arguments")),
                "response": try_eval(response_content),
            }
            calls.append(event)
            text = str(response_content or "").lower()
            if any(marker in text for marker in ("error", "exception", "traceback", "invalid argument")):
                runtime_errors.append({"tool_call_index": len(calls) - 1, **event})
    return {
        "measurement_only": True,
        "model_visible_structured_state_summary": False,
        "messages": len(interaction),
        "turn_count": sum(message.get("role") == "assistant" for message in interaction),
        "tool_call_count": len(calls),
        "tool_calls": calls,
        "runtime_errors": runtime_errors,
        "runtime_error_count": len(runtime_errors),
        "latency_seconds": result.get("latency_seconds"),
        "token_usage": result.get("token_usage"),
        "token_usage_capture": "unavailable_in_official_swarm_runtime",
        "evaluator_components": result.get("evaluation") or {},
    }


def extract_evaluation(domain: str, task: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    interaction = copy.deepcopy(result["interaction"])
    calls = []
    for idx in range(len(interaction) - 1):
        tool_calls = interaction[idx].get("tool_calls") or []
        valid = [x for x in tool_calls if x["function"]["name"].lower() not in {"n/a", "na", "none", "null"}]
        if valid and interaction[idx + 1].get("tool_name"):
            calls.append({
                "tool_name": interaction[idx + 1]["tool_name"],
                "arguments": try_eval(valid[0]["function"]["arguments"]),
                "content": try_eval(interaction[idx + 1].get("content")),
            })
    return evaluator_function_directed_graph(
        domain_str=domain,
        task=task,
        log_msg_fcall=interaction,
        func_calls=calls,
        results={"final_database": result["database"]},
        default_constraint_option="full",
    )


def run_attempt(
    task: dict[str, Any], handler: OpenAIHandler, harness: str, skill: str, extra: str = ""
) -> dict[str, Any]:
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
        max_tokens=16384, tool_call_mode="fc",
        instructions=assistant_info["instructions"] + package_prompt(skill, harness)
        + runtime_prompt(harness) + extra,
        functions=assistant_info["tools"] + [function_to_json(exit_conversation)],
    )
    user = Agent(
        name="user", client=None, response_repeat=True,
        default_response="Here is all the information I can provide:\n"
        + json.dumps(user_info["known"], indent=2)
        + "\nIf complete or unable to assist, call exit_conversation.",
    )
    started = time.monotonic()
    response = Swarm(system=system, max_turns=20, max_actions=10, execute_tools=True).run_user_assistant_interaction(
        user_agent=user, assistant_agent=assistant,
        messages=[{"role": "user", "content": task["user_prompt"], "sender": "user"}],
        debug=False, execute_tools=True, start_agent="assistant", finished_action=exit_conversation,
    )
    raw = {"prompt": assistant.instructions, "interaction": response.messages, "database": system.data,
           "latency_seconds": time.monotonic() - started, "token_usage": None}
    raw["evaluation"] = extract_evaluation(domain, task, raw)
    raw["telemetry"] = measurement_telemetry(raw)
    return raw


def reflection_text(handler: OpenAIHandler, result: dict[str, Any]) -> str:
    trajectory = []
    for msg in result["interaction"]:
        if msg.get("tool_calls"):
            trajectory.append({"sender": msg.get("sender"), "tool_calls": msg["tool_calls"]})
        elif msg.get("sender") and msg.get("tool_name") is None:
            trajectory.append({"sender": msg.get("sender"), "content": msg.get("content")})
    response = handler.client.chat.completions.create(
        model=handler.model_name_huggingface, temperature=0.0, max_tokens=2048,
        messages=[{"role": "user", "content":
            "Reflect once on this trajectory without any gold answer, evaluator score, or hidden expected "
            "state. Give concise process corrections for a clean replay.\n" + json.dumps(trajectory)}],
    )
    return response.choices[0].message.content or ""


def oracle_feedback(evaluation: dict[str, Any]) -> str:
    allowed = {
        key: value for key, value in evaluation.items()
        if key in {"no_tool_call_error", "constraint_not_violated", "database_match", "all_constraints_followed"}
    }
    return "Official evaluator diagnostic (expected values redacted): " + json.dumps(allowed, sort_keys=True)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def run_task(task: dict[str, Any], handler: OpenAIHandler, arm: str, skill: str, out: Path) -> dict[str, Any]:
    task_id = task["id"].replace(":", "__")
    summary = {"task_id": task["id"], "domain": task["domain"], "arm": arm, "eval_seed": 42, "harnesses": {}}
    for harness in HARNESSES:
        path = out / arm / harness / f"{task_id}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            summary["harnesses"][harness] = saved["selected"]["evaluation"]
            continue
        first = run_attempt(task, handler, harness, skill)
        record: dict[str, Any] = {"schema_version": 1, "task_id": task["id"], "arm": arm,
                                  "harness": harness, "eval_seed": 42, "attempts": [first],
                                  "telemetry_policy": "measurement_only_not_model_visible"}
        selected = first
        if harness == "H3":
            reflection = reflection_text(handler, first)
            replay = run_attempt(task, handler, harness, skill, "\n\nOne outcome-blind reflection for replay:\n" + reflection)
            record["reflection"] = reflection
            record["attempts"].append(replay)
            selected = replay
        elif harness == "H4":
            feedback = oracle_feedback(first["evaluation"])
            replay = run_attempt(task, handler, harness, skill, "\n\n" + feedback)
            record["oracle_feedback"] = feedback
            record["attempts"].append(replay)
            selected = replay
        record["selected"] = selected
        atomic_json(path, record)
        summary["harnesses"][harness] = selected["evaluation"]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--task-id")
    args = parser.parse_args()
    random.seed(42)
    tasks = json.loads(TASKS.read_text())
    if args.task_id:
        tasks = [task for task in tasks if task["id"] == args.task_id]
        if not tasks:
            raise SystemExit(f"unknown task id: {args.task_id}")
    skill_path = ARM_PATHS.get(args.arm)
    if skill_path is not None and not skill_path.is_file():
        raise SystemExit(f"missing frozen skill: {skill_path}")
    skill = "" if skill_path is None else skill_path.read_text()
    handler = make_handler(args.endpoint, 42)
    manifest = {
        "schema_version": 1, "benchmark": "ucsb_sop_bench", "split": "harness_val15",
        "arm": args.arm, "eval_seed": 42, "endpoint": args.endpoint,
        "workers": args.workers, "harnesses": list(HARNESSES), "task_count": len(tasks),
        "skill_path": None if skill_path is None else str(skill_path.relative_to(REPO)),
        "skill_sha256": hashlib.sha256(skill.encode()).hexdigest(),
        "telemetry_policy": "measurement_only_not_model_visible",
        "started_at": time.time(),
    }
    atomic_json(args.output_root / args.arm / "run_manifest.json", manifest)
    summaries = []
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        futures = {pool.submit(run_task, task, handler, args.arm, skill, args.output_root): task for task in tasks}
        for future in as_completed(futures):
            summary = future.result()
            with lock:
                summaries.append(summary)
                atomic_json(args.output_root / args.arm / "progress.json", {
                    "completed_tasks": len(summaries), "total_tasks": len(tasks), "summaries": summaries,
                })
            print(f"[{args.arm}] completed {summary['task_id']} ({len(summaries)}/{len(tasks)})", flush=True)
    manifest["finished_at"] = time.time()
    manifest["status"] = "complete"
    atomic_json(args.output_root / args.arm / "run_manifest.json", manifest)


if __name__ == "__main__":
    main()
