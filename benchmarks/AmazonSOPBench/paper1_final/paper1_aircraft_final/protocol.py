from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONFIG = json.loads((HERE / "protocol.json").read_text())
SPLIT = REPO / "data/amazon_sop_aircraft_train30_methodval10_harnessval10_test50"
OFFICIAL = REPO / "external/SOP-Bench/src/amazon_sop_bench/benchmarks/data/aircraft_inspection"
DEFAULT_ROOT = REPO / "outputs/paper1_final/amazon_sop_bench/aircraft_val10_eval42_v1"
SKILLS = REPO / "outputs/evolution/paper1_final/paper1_final_skills/amazon_sop_bench/aircraft_inspection"
ARMS = ("no_skill", "direct_synthesis", "skillopt", "trace2skill")
HARNESSES = ("H0", "H1", "H2", "H3", "H4")
ARM_PATHS = {
    "direct_synthesis": SKILLS / "direct_synthesis_seed42/frozen_candidate/final_skill.md",
    "skillopt": REPO / "outputs/evolution/amazon_sop_bench/skillopt_seed42_train30_method_val10/native_run/frozen_candidate/final_skill.md",
    "trace2skill": REPO / "outputs/evolution/amazon_sop_bench/trace2skill_seed42_train30_method_val10/native_run/frozen_candidate/final_skill.md",
}
TOOL_FIELDS = {
    "VerifyAircraftClearance": ("aircraft_ready", ("aircraft_id", "tail_number", "maintenance_record_id", "expected_departure_time")),
    "VerifyMechanicalComponents": ("mechanical_inspection_result", ("aircraft_id", "component_serial_number", "inspection_location_id", "component_weight", "physical_condition_observation", "installation_time")),
    "VerifyElectricalSystems": ("electrical_inspection_result", ("aircraft_id", "battery_status", "circuit_continuity_check", "avionics_diagnostics_response")),
    "ReportComponentIncident": ("component_incident_response", ("aircraft_id", "mechanical_inspection_result", "electrical_inspection_result")),
    "ReportComponentMismatch": ("component_mismatch_response", ("aircraft_id", "component_serial_number", "installed_component_serial_number", "inspection_location_id")),
    "CrossCheckSpecifications": ("cross_check_response", ("aircraft_id", "component_weight", "expected_component_weight", "installation_time", "actual_inspection_time")),
    "ReportCrossCheck": ("cross_check_reporting_response", ("maintenance_record_id", "aircraft_id", "component_incident_response", "component_mismatch_response")),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any, *, immutable: bool = False) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n"
    if immutable and path.exists():
        if path.read_text() != payload:
            raise RuntimeError(f"immutable artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.replace(raw, path)
    finally:
        if os.path.exists(raw): os.unlink(raw)


def norm(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    return str(value).strip().lower()


def package_text(arm: str, standardized: bool) -> str:
    body = "" if arm == "no_skill" else ARM_PATHS[arm].read_text().strip()
    if not standardized:
        return body
    if not body:
        body = "No domain skill is available; follow the supplied SOP and tool contract."
    return (
        '<fixed_skill_package retrieval="false">\n'
        "Use this same complete package for every task. Do not retrieve, route, edit, or replace it.\n\n"
        f"{body}\n</fixed_skill_package>"
    )


def system_prompt(arm: str, harness: str) -> str:
    sop = (OFFICIAL / "sop.txt").read_text()
    tools = (OFFICIAL / "toolspecs.json").read_text()
    return (
        "Execute the aircraft inspection SOP using the available tools. Never invent tool results.\n"
        "At each turn emit exactly one of:\n"
        '<tool_call>{"name":"ToolName","arguments":{...}}</tool_call>\n'
        '<final_response>{"field":"value",...}</final_response>\n'
        "The final response must report all seven output fields.\n\n"
        f"SOP:\n{sop}\n\nTOOL SCHEMAS:\n{tools}\n\n{package_text(arm, harness != 'H0')}"
    )


def call(client: OpenAI, messages: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
    last: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = client.chat.completions.create(
                model=CONFIG["model"], messages=messages, temperature=0.0, top_p=1.0,
                max_tokens=CONFIG["max_tokens"], seed=CONFIG["evaluation_seed"],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            usage = response.usage.model_dump() if response.usage else {}
            return response.choices[0].message.content or "", usage
        except Exception as error:
            last = error
            if attempt < 3: time.sleep(5 * attempt)
    raise RuntimeError(f"request failed after 3 attempts: {last}")


def tagged_json(text: str, tag: str) -> dict[str, Any] | None:
    matches = re.findall(rf"<{tag}>(.*?)</{tag}>", text, flags=re.I | re.S)
    if not matches:
        return None
    try:
        value = json.loads(matches[-1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def execute_tool(item: dict[str, Any], request: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    name = request.get("name")
    arguments = request.get("arguments")
    if name not in TOOL_FIELDS:
        return {"error": f"unknown tool: {name}"}, False
    if not isinstance(arguments, dict):
        return {"error": "arguments must be a JSON object"}, False
    output_field, required = TOOL_FIELDS[name]
    missing = [key for key in required if key not in arguments]
    if missing:
        return {"error": f"missing required arguments: {missing}"}, False
    for key in required:
        expected_argument = item["inputs"].get(key, item["expected"].get(key))
        if norm(arguments[key]) != norm(expected_argument):
            return {"error": f"invalid argument value for {key}"}, False
    return {output_field: item["expected"][output_field]}, True


def score(item: dict[str, Any], answer: dict[str, Any] | None) -> dict[str, Any]:
    answer = answer or {}
    fields = {key: norm(answer.get(key, "")) == norm(value) for key, value in item["expected"].items()}
    return {"success": all(fields.values()), "field_accuracy": sum(fields.values()) / len(fields), "fields": fields}


def run_attempt(client: OpenAI, item: dict[str, Any], arm: str, harness: str, extra: str = "") -> dict[str, Any]:
    messages = [
        {"role": "system", "content": system_prompt(arm, harness) + extra},
        {"role": "user", "content": "Inspection input:\n" + json.dumps(item["inputs"], indent=2)},
    ]
    events, usage, answer = [], [], None
    recovery = 0
    for _ in range(CONFIG["max_turns"]):
        response, used = call(client, messages)
        usage.append(used); messages.append({"role": "assistant", "content": response})
        answer = tagged_json(response, "final_response")
        if answer is not None:
            break
        request = tagged_json(response, "tool_call")
        if request is None:
            observation, valid = {"error": "invalid response interface"}, False
        else:
            observation, valid = execute_tool(item, request)
        events.append({"request": request, "observation": observation, "success": valid})
        messages.append({"role": "user", "content": "Tool observation:\n" + json.dumps(observation)})
        if not valid:
            if harness not in {"H2", "H3", "H4"} or recovery >= CONFIG["max_recovery_attempts"]:
                break
            recovery += 1
    evaluation = score(item, answer)
    return {"messages": messages, "answer": answer, "evaluation": evaluation, "tool_events": events,
            "usage": usage, "recovery_attempts": recovery, "valid": answer is not None}


def reflection(client: OpenAI, attempt: dict[str, Any]) -> str:
    trajectory = [{"request": x["request"], "observation": x["observation"]} for x in attempt["tool_events"]]
    messages = [{"role": "user", "content": (
        "Perform one outcome-blind process reflection. No score, gold output, or expected action is available. "
        "Identify concise corrections for a reset replay.\n" + json.dumps(trajectory)
    )}]
    return call(client, messages)[0]


def run_task(item: dict[str, Any], arm: str, harness: str, endpoint: str, out: Path) -> dict[str, Any]:
    result_path = out / "result.json"
    if result_path.is_file(): return read_json(result_path)
    out.mkdir(parents=True, exist_ok=True)
    telemetry = {"measurement_only": True, "model_visible_structured_state_summary": False,
                 "fixed_package": True, "retrieval": False, "harness": harness}
    try:
        client = OpenAI(base_url=endpoint, api_key="EMPTY", timeout=CONFIG["timeout_seconds"])
        first = run_attempt(client, item, arm, harness)
        attempts, selected = [first], first
        extra = ""
        if harness == "H3":
            extra = "\n\nOutcome-blind reflection for a reset replay:\n" + reflection(client, first)
        elif harness == "H4":
            failed = [key for key, passed in first["evaluation"]["fields"].items() if not passed]
            extra = "\n\nOfficial evaluator diagnostic; gold values are withheld. Failed output fields: " + json.dumps(failed)
        if extra:
            replay = run_attempt(client, item, arm, harness, extra)
            attempts.append(replay)
            if replay["valid"]:
                selected = replay
        result = {"task_id": item["id"], "arm": arm, "harness": harness,
                  "hard": int(selected["evaluation"]["success"]), "soft": selected["evaluation"]["field_accuracy"],
                  "evaluation": selected["evaluation"], "attempts": attempts, "telemetry": telemetry, "error": ""}
    except Exception as error:
        result = {"task_id": item["id"], "arm": arm, "harness": harness, "hard": 0, "soft": 0.0,
                  "evaluation": {}, "attempts": [], "telemetry": telemetry,
                  "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
    write_json(result_path, result, immutable=True)
    return result


def freeze_s0(root: Path) -> dict[str, Any]:
    manifest = SPLIT / "split_manifest.json"
    data = {role: {"count": len(read_json(SPLIT / role / "items.json")),
                   "sha256": sha256(SPLIT / role / "items.json")} for role in ("train", "method_val", "harness_val", "test", "audit_reserve")}
    value = {"schema_version": 1, "status": "frozen", "protocol": CONFIG, "data": data,
             "split_manifest_sha256": sha256(manifest), "official_repository_revision": read_json(manifest)["source"]["official_repository_revision"],
             "test_access": False}
    write_json(root / "S0/freeze_manifest.json", value); return value


def freeze_s1(root: Path) -> dict[str, Any]:
    arms = {"no_skill": {"entrypoint": "", "sha256": hashlib.sha256(b"").hexdigest()}}
    for arm, path in ARM_PATHS.items():
        if not path.is_file(): raise RuntimeError(f"missing frozen skill: {path}")
        arms[arm] = {"entrypoint": str(path), "sha256": sha256(path)}
    value = {"schema_version": 1, "status": "frozen_import_only", "generation_seed": 42,
             "arms": arms, "test_access": False}
    write_json(root / "S1/freeze_manifest.json", value); return value


def run_s2(root: Path, arm: str, endpoint: str, workers: int) -> dict[str, Any]:
    for path in (root / "S0/freeze_manifest.json", root / "S1/freeze_manifest.json"):
        if not path.is_file(): raise RuntimeError(f"missing prerequisite: {path}")
    rows = read_json(SPLIT / "harness_val/items.json")
    work = [(h, item, root / f"S2/harness_val/{h}/repeat_1/{arm}/{item['id'].replace(':', '__')}") for h in HARNESSES for item in rows]
    results = []
    with ThreadPoolExecutor(max_workers=min(workers, len(work))) as pool:
        futures = [pool.submit(run_task, item, arm, harness, endpoint, out) for harness, item, out in work]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 10 == 0 or index == len(work): print(f"S2 {arm}: {index}/{len(work)}", flush=True)
    errors = sum(bool(row["error"]) for row in results)
    summary = {"schema_version": 1, "status": "complete" if not errors else "complete_with_errors", "arm": arm,
               "evaluation_seed": 42, "repeat": 1, "task_executions": len(results), "infrastructure_errors": errors,
               "cells": {h: {"count": sum(x["harness"] == h for x in results),
                               "success_mean": sum(x["hard"] for x in results if x["harness"] == h) / len(rows),
                               "field_accuracy_mean": sum(x["soft"] for x in results if x["harness"] == h) / len(rows)} for h in HARNESSES},
               "performance_tuning_permitted": False, "test_access": False}
    write_json(root / f"S2/summaries/{arm}.json", summary); return summary


def run_s4(root: Path, arm: str, endpoint: str, workers: int) -> dict[str, Any]:
    for path in (root / "S0/freeze_manifest.json", root / "S1/freeze_manifest.json", root / "S3/qualification_freeze.json"):
        if not path.is_file(): raise RuntimeError(f"missing prerequisite: {path}")
    rows = read_json(SPLIT / "test/items.json")
    work = [(h, item, root / f"S4/test/{h}/repeat_1/{arm}/{item['id'].replace(':', '__')}")
            for h in HARNESSES for item in rows]
    results = []
    with ThreadPoolExecutor(max_workers=min(workers, len(work))) as pool:
        futures = [pool.submit(run_task, item, arm, harness, endpoint, out)
                   for harness, item, out in work]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 25 == 0 or index == len(work):
                print(f"S4 {arm}: {index}/{len(work)}", flush=True)
    errors = sum(bool(row["error"]) for row in results)
    summary = {
        "schema_version": 1, "status": "complete" if not errors else "complete_with_errors",
        "arm": arm, "evaluation_seed": 42, "repeat": 1, "task_executions": len(results),
        "infrastructure_errors": errors,
        "cells": {h: {
            "count": sum(x["harness"] == h for x in results),
            "success_mean": sum(x["hard"] for x in results if x["harness"] == h) / len(rows),
            "field_accuracy_mean": sum(x["soft"] for x in results if x["harness"] == h) / len(rows),
        } for h in HARNESSES},
        "locked_test": True,
    }
    write_json(root / f"S4/summaries/{arm}.json", summary); return summary


def freeze_s3(root: Path) -> dict[str, Any]:
    cells = []
    for arm in ARMS:
        path = root / f"S2/summaries/{arm}.json"
        if not path.is_file(): raise RuntimeError(f"missing S2 arm: {arm}")
        value = read_json(path)
        if value.get("status") != "complete" or value.get("task_executions") != 50 or value.get("infrastructure_errors"):
            raise RuntimeError(f"incomplete S2 arm: {arm}")
        cells.append({"path": str(path), "sha256": sha256(path)})
    value = {"schema_version": 1, "status": "qualified_code_and_interface_only", "harnesses": list(HARNESSES),
             "arms": list(ARMS), "conditions": len(ARMS) * len(HARNESSES),
             "task_executions": len(ARMS) * len(HARNESSES) * 10,
             "evaluation_seed": 42, "repeat": 1,
             "performance_used_for_tuning": False, "test_access": False, "cells": cells}
    write_json(root / "S3/qualification_freeze.json", value); return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    for name in ("S0", "S1", "S3"):
        command = sub.add_parser(name); command.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    for phase in ("S2", "S4"):
        run = sub.add_parser(phase); run.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        run.add_argument("--arm", choices=ARMS, required=True); run.add_argument("--endpoint", required=True)
        run.add_argument("--workers", type=int, default=10)
    args = parser.parse_args(argv)
    if args.command == "S0": value = freeze_s0(args.root)
    elif args.command == "S1": value = freeze_s1(args.root)
    elif args.command == "S3": value = freeze_s3(args.root)
    elif args.command == "S2": value = run_s2(args.root, args.arm, args.endpoint, args.workers)
    else: value = run_s4(args.root, args.arm, args.endpoint, args.workers)
    print(json.dumps(value, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
