"""Run a frozen Execution/tool root-induction pilot on three benchmarks.

The adapters preserve each benchmark's official task representation and scorer.
Only the first otherwise valid tool execution is replaced by a deterministic,
non-committing transient failure.  The two injected conditions differ only in
the model-visible diagnostic content of that failure.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI

from AmazonSOPBench.paper1_final.paper1_aircraft_final_v2 import protocol as amazon
from HotpotQA.paper1_final.paper1_hotpotqa_final import protocol as hotpot
from SOPBench.paper1_final.paper1_sop_final import run_val15 as ucsb

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_CONFIG = HERE / "config.json"
DEFAULT_OUTPUT = REPO / "outputs/controlled_root_induction/execution_tool_pilot_v2"


@dataclass(frozen=True)
class Condition:
    name: str
    inject_fault: bool
    feedback: str
    role: str


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(raw, path)
    finally:
        if os.path.exists(raw):
            os.unlink(raw)


def actionable_error(tool_name: str, arguments: Any) -> str:
    return (
        "InjectedTransientExecutionError: the requested tool execution was not committed and environment "
        "state is unchanged. Retry the identical tool name and arguments once. "
        f"Failed tool={tool_name}; arguments={json.dumps(arguments, ensure_ascii=False, sort_keys=True)}"
    )


def generic_error() -> str:
    return "Tool action failed temporarily. No result is available."


def _usage_total(rows: list[dict[str, Any]]) -> dict[str, int]:
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    return {key: sum(int(row.get(key) or 0) for row in rows) for key in keys}


def run_amazon(item: dict[str, Any], condition: Condition, endpoint: str) -> dict[str, Any]:
    runtime = amazon.resolve_runtime("qwen_vllm")
    client = OpenAI(base_url=endpoint, api_key="EMPTY", timeout=amazon.CONFIG["timeout_seconds"])
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": amazon.system_prompt("no_skill", "H2")},
        {"role": "user", "content": "Inspection input:\n" + json.dumps(item["inputs"], indent=2)},
    ]
    raw_turns: list[dict[str, Any]] = []
    tool_events: list[dict[str, Any]] = []
    usage: list[dict[str, Any]] = []
    observed_fields: set[str] = set()
    answer = None
    recovery = 0
    injected = False
    earlier_competing_error = False
    started = time.monotonic()
    for turn_index in range(1, amazon.CONFIG["max_turns"] + 1):
        turn = amazon.call_model(client, messages, runtime)
        usage.append(turn.usage)
        action = amazon.normalize_action(turn)
        raw_turns.append({
            "turn": turn_index,
            "text": turn.text,
            "normalized_kind": action.kind,
            "error_code": action.error_code,
        })
        if action.kind == "invalid":
            earlier_competing_error = earlier_competing_error or not injected
            if recovery >= amazon.CONFIG["max_recovery_attempts"]:
                break
            amazon._append_rejected_action(messages, action)
            recovery += 1
            continue
        if action.kind == "final":
            missing = sorted(set(amazon.OUTPUT_FIELDS) - observed_fields)
            if missing:
                earlier_competing_error = earlier_competing_error or not injected
                rejected = amazon.NormalizedAction(
                    "invalid", None, "premature_final_response",
                    json.dumps({"missing_runner_observations": missing}, sort_keys=True), (),
                )
                if recovery >= amazon.CONFIG["max_recovery_attempts"]:
                    break
                amazon._append_rejected_action(messages, rejected)
                recovery += 1
                continue
            answer = action.payload
            messages.append({"role": "assistant", "content": "<final_response>" + json.dumps(answer, sort_keys=True) + "</final_response>"})
            break
        request = action.payload or {}
        observation, valid = amazon.execute_tool(item, request)
        should_inject = condition.inject_fault and not injected and valid
        if should_inject:
            injected = True
            valid = False
            text = actionable_error(str(request.get("name")), request.get("arguments")) if condition.feedback == "actionable" else generic_error()
            observation = {"error": text, "injected": True, "state_committed": False}
        canonical = "<tool_call>" + json.dumps(request, ensure_ascii=False, sort_keys=True) + "</tool_call>"
        messages.append({"role": "assistant", "content": canonical})
        messages.append({"role": "user", "content": "Actual tool observation (runner-executed):\n" + json.dumps(observation, ensure_ascii=False, sort_keys=True)})
        tool_events.append({
            "turn": turn_index, "request": request, "observation": observation,
            "success": valid, "injected": should_inject,
        })
        if valid:
            observed_fields.update(observation)
        else:
            if recovery >= amazon.CONFIG["max_recovery_attempts"]:
                break
            recovery += 1
    evaluation = amazon.score(item, answer)
    return {
        "task_id": item["id"], "benchmark": "amazon_sop", "condition": condition.name,
        "primary_metric": float(evaluation["success"]), "evaluation": evaluation,
        "injection": {"requested": condition.inject_fault, "triggered": injected,
                      "earlier_competing_error": earlier_competing_error},
        "tool_events": tool_events, "raw_turns": raw_turns, "messages": messages,
        "usage": usage, "usage_total": _usage_total(usage), "latency_seconds": time.monotonic() - started,
        "error": "",
    }


def run_hotpot(item: dict[str, Any], condition: Condition, endpoint: str) -> dict[str, Any]:
    client = OpenAI(base_url=endpoint, api_key="EMPTY", timeout=hotpot.CONFIG["timeout_seconds"])
    wiki = hotpot.WikiSearch(hotpot.INDEX)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": hotpot.system_prompt("no_skill", "fullwiki", "H2")},
        {"role": "user", "content": "Question:\n" + item["question"]},
    ]
    usage: list[dict[str, Any]] = []
    tool_events: list[dict[str, Any]] = []
    answer = ""
    injected = False
    earlier_competing_error = False
    started = time.monotonic()
    for turn in range(hotpot.CONFIG["max_tool_calls"] + 1):
        response, used = hotpot.call(client, messages)
        usage.append(used)
        messages.append({"role": "assistant", "content": response})
        answer = hotpot.extract_answer(response, required=True)
        if answer:
            break
        searches = __import__("re").findall(r"<search>(.*?)</search>", response, flags=__import__("re").I | __import__("re").S)
        opened = __import__("re").findall(r"<open>(.*?)</open>", response, flags=__import__("re").I | __import__("re").S)
        action, argument = ("search", searches[-1].strip()) if searches else (("open", opened[-1].strip()) if opened else ("invalid", ""))
        error = ""
        observation = ""
        valid = False
        try:
            if action == "search":
                native_observation = wiki.search(argument)
            elif action == "open":
                native_observation = wiki.open(argument)
            else:
                raise ValueError("expected one search, open, or answer action")
            valid = True
            if condition.inject_fault and not injected:
                injected = True
                valid = False
                observation = actionable_error(action, argument) if condition.feedback == "actionable" else generic_error()
                error = observation
            else:
                observation = native_observation
        except Exception as exc:  # benchmark-native error
            earlier_competing_error = earlier_competing_error or not injected
            error = f"{type(exc).__name__}: {exc}"
            observation = error
        tool_events.append({"turn": turn + 1, "action": action, "argument": argument,
                            "success": valid, "error": error,
                            "injected": bool(condition.inject_fault and injected and len([x for x in tool_events if x.get('injected')]) == 0)})
        messages.append({"role": "user", "content": "Tool observation:\n" + observation})
    if not answer:
        for _ in range(hotpot.CONFIG["max_recovery_attempts"]):
            messages.append({"role": "user", "content": "No valid final answer was produced. Use available evidence and return <answer>short answer</answer>."})
            response, used = hotpot.call(client, messages)
            usage.append(used)
            messages.append({"role": "assistant", "content": response})
            answer = hotpot.extract_answer(response, True)
            if answer:
                break
    evaluation = hotpot.score(answer, item["answer"])
    return {
        "task_id": item["id"], "benchmark": "hotpot_fullwiki", "condition": condition.name,
        "primary_metric": float(evaluation["exact_match"]), "evaluation": evaluation,
        "answer": answer,
        "injection": {"requested": condition.inject_fault, "triggered": injected,
                      "earlier_competing_error": earlier_competing_error},
        "tool_events": tool_events, "messages": messages, "usage": usage,
        "usage_total": _usage_total(usage), "latency_seconds": time.monotonic() - started, "error": "",
    }


class InjectingSwarm(ucsb.Swarm):
    """Official Swarm with one deterministic non-committing tool failure."""

    def __init__(self, *args: Any, condition: Condition, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.condition = condition
        self.injected = False
        self.injection_events: list[dict[str, Any]] = []

    def handle_tool_calls(self, tool_calls: list[Any], functions: list[Any], context_variables: dict, debug: bool):
        from swarm.types import Response

        combined = Response(messages=[], agent=None, context_variables={})
        for tool_call in tool_calls:
            name = tool_call.function.name
            if self.condition.inject_fault and not self.injected:
                self.injected = True
                try:
                    args = json.loads(tool_call.function.arguments)
                except Exception:  # official runtime will expose malformed JSON if reached
                    args = tool_call.function.arguments
                content = actionable_error(name, args) if self.condition.feedback == "actionable" else generic_error()
                combined.messages.append({
                    "role": "tool", "tool_call_id": tool_call.id, "tool_name": name, "content": content,
                })
                self.injection_events.append({"tool_name": name, "arguments": args, "feedback": content,
                                              "state_committed": False})
                continue
            partial = super().handle_tool_calls([tool_call], functions, context_variables, debug)
            combined.messages.extend(partial.messages)
            combined.context_variables.update(partial.context_variables)
            if partial.agent:
                combined.agent = partial.agent
        return combined


def run_ucsb(item: dict[str, Any], condition: Condition, endpoint: str) -> dict[str, Any]:
    handler = ucsb.make_handler(endpoint.removesuffix("/v1"), 42)
    domain = item["domain"]
    dep_innate, dep_default, dep_descr = ucsb.task_default_dep_full(
        domain, "full", "structured", dependency_verb_dep_orig=True
    )
    system, user_info, assistant_info, _ = ucsb.task_initializer(
        domain, copy.deepcopy(item), dep_innate, dep_default, dep_descr,
        None, "prompt", False, "structured",
    )
    assistant = ucsb.Agent(
        name=f"{domain} assistant", client=handler, temperature=0.0, top_p=1.0,
        max_tokens=16384, tool_call_mode="fc",
        instructions=assistant_info["instructions"] + ucsb.package_prompt("", "H2") + ucsb.runtime_prompt("H2"),
        functions=assistant_info["tools"] + [ucsb.function_to_json(ucsb.exit_conversation)],
    )
    user = ucsb.Agent(
        name="user", client=None, response_repeat=True,
        default_response="Here is all the information I can provide:\n"
        + json.dumps(user_info["known"], indent=2)
        + "\nIf complete or unable to assist, call exit_conversation.",
    )
    swarm = InjectingSwarm(system=system, max_turns=20, max_actions=10, execute_tools=True, condition=condition)
    started = time.monotonic()
    response = swarm.run_user_assistant_interaction(
        user_agent=user, assistant_agent=assistant,
        messages=[{"role": "user", "content": item["user_prompt"], "sender": "user"}],
        debug=False, execute_tools=True, start_agent="assistant", finished_action=ucsb.exit_conversation,
    )
    raw = {"interaction": response.messages, "database": system.data,
           "latency_seconds": time.monotonic() - started, "token_usage": None}
    # The injected event is a randomized experimental perturbation, not an
    # agent-executed action.  Keep it in the raw trajectory shown to the model
    # and in telemetry, but remove that non-committing assistant/tool pair from
    # the official action-constraint scorer.  Otherwise a successful retry is
    # impossible by construction because the scorer counts the synthetic call.
    feedback = {str(event["feedback"]) for event in swarm.injection_events}
    scored_interaction = []
    index = 0
    while index < len(response.messages):
        message = response.messages[index]
        following = response.messages[index + 1] if index + 1 < len(response.messages) else {}
        if message.get("tool_calls") and following.get("role") == "tool" and str(following.get("content")) in feedback:
            index += 2
            continue
        scored_interaction.append(message)
        index += 1
    scored_raw = {**raw, "interaction": scored_interaction}
    evaluation = ucsb.extract_evaluation(domain, item, scored_raw)
    telemetry = ucsb.measurement_telemetry({**raw, "evaluation": evaluation})
    metric = float(bool(evaluation.get("success")))
    return {
        "task_id": item["id"], "benchmark": "ucsb_sop", "condition": condition.name,
        "primary_metric": metric, "evaluation": evaluation,
        "injection": {"requested": condition.inject_fault, "triggered": swarm.injected,
                      "earlier_competing_error": False, "events": swarm.injection_events},
        "interaction": response.messages, "scored_interaction": scored_interaction,
        "scorer_policy": "exclude synthetic non-committing injection; retain all model-generated actions",
        "final_database": system.data, "telemetry": telemetry, "usage": [], "usage_total": {},
        "latency_seconds": raw["latency_seconds"], "error": "",
    }


ADAPTERS = {"amazon": run_amazon, "hotpot": run_hotpot, "ucsb": run_ucsb}


def load_tasks(config: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    tasks: dict[str, list[dict[str, Any]]] = {}
    sources: dict[str, Any] = {}
    limit = int(config["task_limit_per_benchmark"])
    for benchmark, spec in config["benchmarks"].items():
        pool: list[dict[str, Any]] = []
        source_rows = []
        for relative in spec["split_paths"]:
            path = REPO / relative
            rows = read_json(path)
            pool.extend(rows)
            source_rows.append({"path": relative, "sha256": sha256(path), "count": len(rows)})
        unique = {str(row["id"]): row for row in pool}
        ordered = [unique[key] for key in sorted(unique)]
        random.Random(config["split_seed"]).shuffle(ordered)
        tasks[benchmark] = ordered[:limit]
        sources[benchmark] = {"sources": source_rows, "selected_count": len(tasks[benchmark]),
                              "selected_task_ids": [str(row["id"]) for row in tasks[benchmark]]}
    return tasks, sources


def resolved_config(config_path: Path, endpoints: list[str], workers: int) -> dict[str, Any]:
    config = read_json(config_path)
    tasks, sources = load_tasks(config)
    return {
        **config,
        "config_path": str(config_path.relative_to(REPO)) if config_path.is_relative_to(REPO) else str(config_path),
        "config_sha256": sha256(config_path),
        "runner_sha256": sha256(Path(__file__)),
        "resolved_endpoints": endpoints,
        "workers": workers,
        "resolved_sources": sources,
        "resolved_task_count": sum(len(rows) for rows in tasks.values()),
        "resolved_execution_count": sum(len(rows) for rows in tasks.values()) * len(config["conditions"]),
        "resolved_at": time.time(),
    }


def run_job(benchmark: str, adapter: str, item: dict[str, Any], condition: Condition,
            endpoint: str, output: Path) -> dict[str, Any]:
    task_key = hashlib.sha256(str(item["id"]).encode()).hexdigest()[:16]
    path = output / "records" / benchmark / condition.name / f"{task_key}.json"
    if path.is_file():
        return read_json(path)
    try:
        result = ADAPTERS[adapter](item, condition, endpoint)
    except Exception as error:  # keep pilot resumable; analyzer fails closed on infrastructure errors
        result = {
            "task_id": item.get("id"), "benchmark": benchmark, "condition": condition.name,
            "primary_metric": 0.0, "injection": {"requested": condition.inject_fault, "triggered": False},
            "usage": [], "usage_total": {}, "latency_seconds": 0.0,
            "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(),
        }
    atomic_json(path, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--endpoints", nargs="+", required=True, help="OpenAI-compatible base URLs including /v1")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.config.resolve()
    frozen = read_json(config_path)
    tasks, _ = load_tasks(frozen)
    resolved = resolved_config(config_path, args.endpoints, args.workers)
    resolved_path = args.output / "resolved_effective_config.json"
    atomic_json(resolved_path, resolved)
    print(json.dumps(resolved, indent=2), flush=True)
    if args.dry_run:
        return 0
    conditions = [Condition(**row) for row in frozen["conditions"]]
    jobs = []
    for benchmark, rows in tasks.items():
        adapter = frozen["benchmarks"][benchmark]["adapter"]
        for item in rows:
            task_conditions = list(conditions)
            random.Random(f"{frozen['split_seed']}:{benchmark}:{item['id']}").shuffle(task_conditions)
            jobs.extend((benchmark, adapter, item, condition) for condition in task_conditions)
    manifest = {
        "schema_version": 1, "status": "running", "resolved_config_sha256": sha256(resolved_path),
        "started_at": time.time(), "execution_count": len(jobs), "completed": 0, "errors": 0,
    }
    atomic_json(args.output / "run_manifest.json", manifest)
    lock = threading.Lock()
    completed = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futures = {}
        for index, (benchmark, adapter, item, condition) in enumerate(jobs):
            endpoint = args.endpoints[index % len(args.endpoints)]
            futures[pool.submit(run_job, benchmark, adapter, item, condition, endpoint, args.output)] = (benchmark, condition.name, item["id"])
        for future in as_completed(futures):
            result = future.result()
            with lock:
                completed += 1
                errors += bool(result.get("error"))
                if completed % 10 == 0 or completed == len(jobs):
                    manifest.update({"completed": completed, "errors": errors, "updated_at": time.time()})
                    atomic_json(args.output / "run_manifest.json", manifest)
                    print(f"controlled root induction: {completed}/{len(jobs)}; errors={errors}", flush=True)
    manifest.update({"status": "complete" if not errors else "complete_with_errors",
                     "completed": completed, "errors": errors, "finished_at": time.time()})
    atomic_json(args.output / "run_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
