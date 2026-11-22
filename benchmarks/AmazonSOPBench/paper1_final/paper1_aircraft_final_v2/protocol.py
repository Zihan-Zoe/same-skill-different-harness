from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from openai import OpenAI

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONFIG = json.loads((HERE / "protocol.json").read_text())
SPLIT = REPO / "data/amazon_sop_aircraft_train30_methodval10_harnessval10_test50"
OFFICIAL = REPO / "external/SOP-Bench/src/amazon_sop_bench/benchmarks/data/aircraft_inspection"
DEFAULT_ROOT = REPO / "outputs/paper1_final/amazon_sop_bench/aircraft_strict_actions_v2_qwen_eval42_v1"
MODEL_CONFIG = Path(os.environ.get(
    "PAPER1_MODEL_PROVENANCE",
    "./models/Qwen3.5-9B/config.json",
))
SKILLS = REPO / "outputs/evolution/paper1_final/paper1_final_skills/amazon_sop_bench/aircraft_inspection"
ARMS = ("no_skill", "direct_synthesis", "skillopt", "trace2skill")
HARNESSES = ("H0", "H1", "H2", "H3", "H4")
PRIMARY_HARNESSES = ("H0", "H1", "H2", "H3")
RECOVERY_HARNESSES = {"H2", "H3", "H4"}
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
OUTPUT_FIELDS = tuple(field for field, _ in TOOL_FIELDS.values())
FINAL_RE = re.compile(r"\s*<final_response>\s*(.*?)\s*</final_response>\s*", re.I | re.S)
TOOL_RE = re.compile(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*", re.I | re.S)
ACTION_TAG_RE = re.compile(r"</?(?:tool_call|final_response)>", re.I)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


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
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(raw, path)
    finally:
        if os.path.exists(raw):
            os.unlink(raw)


def norm(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    return str(value).strip().lower()


def _tool_schemas() -> list[dict[str, Any]]:
    tools = []
    for entry in read_json(OFFICIAL / "toolspecs.json"):
        spec = entry["toolSpec"]
        tools.append({
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec.get("description") or " ",
                "parameters": spec["inputSchema"]["json"],
            },
        })
    return tools


TOOL_SCHEMAS = _tool_schemas()


def resolve_runtime(profile: str, model: str | None = None) -> dict[str, Any]:
    profiles = CONFIG["runtime_profiles"]
    if profile not in profiles:
        raise ValueError(f"unknown runtime profile: {profile}")
    value = {
        "profile": profile,
        "model": model or CONFIG["default_model"],
        "temperature": CONFIG["temperature"],
        "top_p": CONFIG["top_p"],
        "max_tokens": CONFIG["max_tokens"],
        "evaluation_seed_requested": CONFIG["evaluation_seed"],
        "enable_thinking": CONFIG["enable_thinking"],
        "action_transport": CONFIG["action_transport"],
        "parallel_tool_calls_requested": CONFIG["parallel_tool_calls"],
        "single_action_client_enforced": True,
        **profiles[profile],
    }
    value["evaluation_seed_effective"] = CONFIG["evaluation_seed"] if value["seed_supported"] else None
    return value


def package_text(arm: str, standardized: bool) -> str:
    body = "" if arm == "no_skill" else ARM_PATHS[arm].read_text().strip()
    if not standardized:
        return body
    if not body:
        body = "No domain skill is available; follow the supplied SOP and strict action contract."
    return (
        '<fixed_skill_package retrieval="false">\n'
        "Use this same complete package for every task. Do not retrieve, route, edit, or replace it.\n\n"
        f"{body}\n</fixed_skill_package>"
    )


def system_prompt(arm: str, harness: str) -> str:
    sop = (OFFICIAL / "sop.txt").read_text()
    fields = ", ".join(OUTPUT_FIELDS)
    schemas = [tool["function"] for tool in TOOL_SCHEMAS]
    return (
        "Execute the aircraft-inspection SOP through the runner's strict single-action interface. Every assistant "
        "turn must contain exactly one complete action and no prose before or after it. To request a tool, emit "
        '<tool_call>{"name":"ToolName","arguments":{...}}</tool_call>. The runner executes one accepted '
        "request and returns the real observation; never simulate, predict, or append an observation. Mixed actions, "
        "multiple actions, surrounding prose, malformed JSON, unknown tools, and invalid argument schemas are rejected.\n"
        "When the inspection is complete, emit exactly one JSON object inside <final_response> tags instead. "
        f"The object must contain exactly these seven public fields: {fields}.\n"
        "The executable action schemas and this final-response contract override inconsistent legacy output "
        "examples embedded in the official SOP.\n\n"
        "ACTION SCHEMAS:\n" + json.dumps(schemas, ensure_ascii=False, indent=2) + "\n\n"
        f"OFFICIAL SOP:\n{sop}\n\n{package_text(arm, harness != 'H0')}"
    )


@dataclass(frozen=True)
class ModelTurn:
    text: str
    tool_calls: tuple[dict[str, Any], ...]
    usage: dict[str, Any]
    finish_reason: str


@dataclass(frozen=True)
class NormalizedAction:
    kind: str
    payload: dict[str, Any] | None
    error_code: str | None
    detail: str | None
    native_calls: tuple[dict[str, Any], ...]
    auxiliary_text_present: bool = False


def _call_dict(call: Any, index: int) -> dict[str, Any]:
    raw = call.model_dump() if hasattr(call, "model_dump") else dict(call)
    function = raw.get("function") or {}
    arguments = function.get("arguments", "{}")
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return {
        "id": raw.get("id") or f"call_{index}",
        "type": "function",
        "function": {"name": str(function.get("name") or ""), "arguments": arguments},
    }


def _base_request(runtime: dict[str, Any]) -> dict[str, Any]:
    value: dict[str, Any] = {
        "model": runtime["model"],
        "temperature": runtime["temperature"],
        "max_tokens": runtime["max_tokens"],
    }
    if runtime["send_top_p"]:
        value["top_p"] = runtime["top_p"]
    if runtime["seed_supported"]:
        value["seed"] = runtime["evaluation_seed_effective"]
    if runtime["send_enable_thinking"]:
        value["extra_body"] = {"chat_template_kwargs": {"enable_thinking": runtime["enable_thinking"]}}
    return value


def call_model(client: OpenAI, messages: list[dict[str, Any]], runtime: dict[str, Any]) -> ModelTurn:
    last: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = client.chat.completions.create(
                messages=messages,
                **_base_request(runtime),
            )
            choice = response.choices[0]
            message = choice.message
            calls = tuple(_call_dict(call, index) for index, call in enumerate(message.tool_calls or []))
            usage = response.usage.model_dump() if response.usage else {}
            return ModelTurn(message.content or "", calls, usage, choice.finish_reason or "")
        except Exception as error:  # noqa: BLE001
            last = error
            if attempt < 3:
                time.sleep(5 * attempt)
    raise RuntimeError(f"request failed after 3 attempts: {last}")


def call_text(client: OpenAI, messages: list[dict[str, Any]], runtime: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    last: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = client.chat.completions.create(messages=messages, **_base_request(runtime))
            usage = response.usage.model_dump() if response.usage else {}
            return response.choices[0].message.content or "", usage
        except Exception as error:  # noqa: BLE001
            last = error
            if attempt < 3:
                time.sleep(5 * attempt)
    raise RuntimeError(f"request failed after 3 attempts: {last}")


def normalize_action(turn: ModelTurn) -> NormalizedAction:
    if turn.tool_calls:
        return NormalizedAction(
            "invalid",
            None,
            "native_tool_call_forbidden",
            "this frozen protocol accepts strict textual actions only",
            turn.tool_calls,
            auxiliary_text_present=bool(turn.text.strip()),
        )

    tool_opens = len(re.findall(r"<tool_call>", turn.text, flags=re.I))
    tool_closes = len(re.findall(r"</tool_call>", turn.text, flags=re.I))
    final_opens = len(re.findall(r"<final_response>", turn.text, flags=re.I))
    final_closes = len(re.findall(r"</final_response>", turn.text, flags=re.I))
    if (tool_opens or tool_closes) and (final_opens or final_closes):
        return NormalizedAction("invalid", None, "mixed_tool_and_final_actions", None, ())
    if tool_opens or tool_closes:
        if tool_opens != 1 or tool_closes != 1:
            return NormalizedAction("invalid", None, "multiple_or_unclosed_tool_call", None, ())
        match = TOOL_RE.fullmatch(turn.text)
        if match is None:
            return NormalizedAction("invalid", None, "tool_call_has_surrounding_content", None, ())
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            return NormalizedAction("invalid", None, "malformed_tool_json", None, ())
        if not isinstance(payload, dict) or set(payload) != {"name", "arguments"}:
            return NormalizedAction("invalid", None, "invalid_tool_envelope", None, ())
        name, arguments = payload.get("name"), payload.get("arguments")
        if name not in TOOL_FIELDS:
            return NormalizedAction("invalid", None, "unknown_tool", str(name), ())
        if not isinstance(arguments, dict):
            return NormalizedAction("invalid", None, "non_object_tool_arguments", None, ())
        required = set(TOOL_FIELDS[name][1])
        if set(arguments) != required:
            detail = json.dumps(
                {
                    "missing_arguments": sorted(required - set(arguments)),
                    "unknown_arguments": sorted(set(arguments) - required),
                },
                sort_keys=True,
            )
            return NormalizedAction("invalid", None, "invalid_tool_argument_schema", detail, ())
        return NormalizedAction("tool", payload, None, None, ())

    if final_opens != 1 or final_closes != 1:
        code = "no_action" if not ACTION_TAG_RE.search(turn.text) else "multiple_or_unclosed_final_response"
        return NormalizedAction("invalid", None, code, None, ())
    match = FINAL_RE.fullmatch(turn.text)
    if match is None:
        return NormalizedAction("invalid", None, "final_response_has_surrounding_content", None, ())
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return NormalizedAction("invalid", None, "malformed_final_json", None, ())
    if not isinstance(payload, dict):
        return NormalizedAction("invalid", None, "non_object_final_response", None, ())
    missing = sorted(set(OUTPUT_FIELDS) - set(payload))
    extra = sorted(set(payload) - set(OUTPUT_FIELDS))
    if missing or extra:
        detail = json.dumps({"missing_public_fields": missing, "unknown_fields": extra}, sort_keys=True)
        return NormalizedAction("invalid", None, "invalid_final_schema", detail, ())
    return NormalizedAction("final", payload, None, None, ())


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


def _protocol_feedback(action: NormalizedAction) -> dict[str, Any]:
    value = {
        "error": "invalid action interface",
        "code": action.error_code,
        "instruction": (
            "No proposed action was executed. On the next turn emit exactly one strict <tool_call> JSON action, "
            "or exactly one <final_response> JSON object with the seven required public fields."
        ),
    }
    if action.detail:
        value["detail"] = action.detail
    return value


def _append_rejected_action(messages: list[dict[str, Any]], action: NormalizedAction) -> None:
    feedback = _protocol_feedback(action)
    messages.append({"role": "assistant", "content": "[Rejected invalid action; no tool executed.]"})
    messages.append({"role": "user", "content": "Protocol observation:\n" + json.dumps(feedback, sort_keys=True)})


def run_attempt(
    client: OpenAI,
    item: dict[str, Any],
    arm: str,
    harness: str,
    runtime: dict[str, Any],
    extra: str = "",
    caller: Callable[[OpenAI, list[dict[str, Any]], dict[str, Any]], ModelTurn] = call_model,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(arm, harness) + extra},
        {"role": "user", "content": "Inspection input:\n" + json.dumps(item["inputs"], indent=2)},
    ]
    tool_events: list[dict[str, Any]] = []
    protocol_events: list[dict[str, Any]] = []
    raw_turns: list[dict[str, Any]] = []
    usage: list[dict[str, Any]] = []
    answer = None
    recovery = 0
    observed_fields: set[str] = set()
    for turn_index in range(1, CONFIG["max_turns"] + 1):
        turn = caller(client, messages, runtime)
        usage.append(turn.usage)
        action = normalize_action(turn)
        raw_turns.append({
            "turn": turn_index,
            "text": turn.text,
            "native_tool_calls": list(turn.tool_calls),
            "finish_reason": turn.finish_reason,
            "normalized_kind": action.kind,
            "error_code": action.error_code,
        })

        if action.kind == "invalid":
            protocol_events.append({
                "turn": turn_index,
                "kind": "rejected_action",
                "error_code": action.error_code,
                "detail": action.detail,
                "native_call_count": len(action.native_calls),
                "executed": False,
            })
            if harness not in RECOVERY_HARNESSES or recovery >= CONFIG["max_recovery_attempts"]:
                break
            _append_rejected_action(messages, action)
            recovery += 1
            continue

        if action.kind == "final":
            missing_observations = sorted(set(OUTPUT_FIELDS) - observed_fields)
            if missing_observations:
                rejected = NormalizedAction(
                    "invalid",
                    None,
                    "premature_final_response",
                    json.dumps({"missing_runner_observations": missing_observations}, sort_keys=True),
                    (),
                )
                protocol_events.append({
                    "turn": turn_index,
                    "kind": "rejected_action",
                    "error_code": rejected.error_code,
                    "detail": rejected.detail,
                    "native_call_count": 0,
                    "executed": False,
                })
                if harness not in RECOVERY_HARNESSES or recovery >= CONFIG["max_recovery_attempts"]:
                    break
                _append_rejected_action(messages, rejected)
                recovery += 1
                continue
            answer = action.payload
            messages.append({
                "role": "assistant",
                "content": "<final_response>" + json.dumps(answer, ensure_ascii=False, sort_keys=True) + "</final_response>",
            })
            protocol_events.append({"turn": turn_index, "kind": "accepted_final", "executed": False})
            break

        request = action.payload or {}
        observation, valid = execute_tool(item, request)
        canonical_request = "<tool_call>" + json.dumps(request, ensure_ascii=False, sort_keys=True) + "</tool_call>"
        messages.append({"role": "assistant", "content": canonical_request})
        messages.append({
            "role": "user",
            "content": "Actual tool observation (runner-executed):\n"
            + json.dumps(observation, ensure_ascii=False, sort_keys=True),
        })
        event = {
            "turn": turn_index,
            "request": request,
            "observation": observation,
            "success": valid,
            "action_transport": CONFIG["action_transport"],
        }
        tool_events.append(event)
        if valid:
            observed_fields.update(observation)
        protocol_events.append({
            "turn": turn_index,
            "kind": "executed_tool",
            "tool_name": request.get("name"),
            "success": valid,
            "executed": True,
        })
        if not valid:
            if harness not in RECOVERY_HARNESSES or recovery >= CONFIG["max_recovery_attempts"]:
                break
            recovery += 1

    evaluation = score(item, answer)
    return {
        "messages": messages,
        "raw_turns": raw_turns,
        "answer": answer,
        "evaluation": evaluation,
        "tool_events": tool_events,
        "protocol_events": protocol_events,
        "usage": usage,
        "recovery_attempts": recovery,
        "successful_tool_calls": sum(event["success"] for event in tool_events),
        "valid": answer is not None,
    }


def reflection(client: OpenAI, attempt: dict[str, Any], runtime: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    trajectory = [{"request": x["request"], "observation": x["observation"]} for x in attempt["tool_events"]]
    messages = [{"role": "user", "content": (
        "Perform one outcome-blind process reflection. No score, gold output, or expected action is available. "
        "Identify concise corrections for a reset replay.\n" + json.dumps(trajectory)
    )}]
    return call_text(client, messages, runtime)


def _api_key() -> str:
    return os.environ.get("OPENAI_API_KEY") or "EMPTY"


def _run_task_unlocked(
    item: dict[str, Any],
    arm: str,
    harness: str,
    endpoint: str,
    out: Path,
    runtime: dict[str, Any],
) -> dict[str, Any]:
    result_path = out / "result.json"
    if result_path.is_file():
        return read_json(result_path)
    out.mkdir(parents=True, exist_ok=True)
    telemetry = {
        "measurement_only": True,
        "model_visible_structured_state_summary": False,
        "raw_rejected_actions_model_visible": False,
        "fixed_package": True,
        "retrieval": False,
        "harness": harness,
        "protocol": CONFIG["protocol"],
        "action_transport": CONFIG["action_transport"],
    }
    try:
        client = OpenAI(base_url=endpoint, api_key=_api_key(), timeout=CONFIG["timeout_seconds"])
        first = run_attempt(client, item, arm, harness, runtime)
        attempts, selected = [first], first
        extra = ""
        reflection_usage: dict[str, Any] | None = None
        if harness == "H3":
            reflected, reflection_usage = reflection(client, first, runtime)
            extra = "\n\nOutcome-blind reflection for a reset replay:\n" + reflected
        elif harness == "H4":
            failed = [key for key, passed in first["evaluation"]["fields"].items() if not passed]
            extra = "\n\nOfficial evaluator diagnostic; gold values are withheld. Failed output fields: " + json.dumps(failed)
        if extra:
            replay = run_attempt(client, item, arm, harness, runtime, extra)
            attempts.append(replay)
            if replay["valid"]:
                selected = replay
        result = {
            "schema_version": 2,
            "task_id": item["id"],
            "arm": arm,
            "harness": harness,
            "hard": int(selected["evaluation"]["success"]),
            "soft": selected["evaluation"]["field_accuracy"],
            "evaluation": selected["evaluation"],
            "attempts": attempts,
            "selected_attempt": attempts.index(selected),
            "reflection_usage": reflection_usage,
            "telemetry": telemetry,
            "runtime": runtime,
            "error": "",
        }
    except Exception as error:  # noqa: BLE001
        result = {
            "schema_version": 2,
            "task_id": item["id"],
            "arm": arm,
            "harness": harness,
            "hard": 0,
            "soft": 0.0,
            "evaluation": {},
            "attempts": [],
            "selected_attempt": None,
            "reflection_usage": None,
            "telemetry": telemetry,
            "runtime": runtime,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
    write_json(result_path, result, immutable=True)
    return result


def run_task(
    item: dict[str, Any],
    arm: str,
    harness: str,
    endpoint: str,
    out: Path,
    runtime: dict[str, Any],
) -> dict[str, Any]:
    """Run or resume one cell while preventing duplicate concurrent writers."""
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "result.json"
    with (out / ".cell.lock").open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if result_path.is_file():
            return read_json(result_path)
        return _run_task_unlocked(item, arm, harness, endpoint, out, runtime)


def _implementation_hashes() -> dict[str, str]:
    return {
        "runner_sha256": sha256(HERE / "protocol.py"),
        "protocol_sha256": sha256(HERE / "protocol.json"),
        "official_sop_sha256": sha256(OFFICIAL / "sop.txt"),
        "official_toolspecs_sha256": sha256(OFFICIAL / "toolspecs.json"),
        "strict_action_schemas_sha256": sha256_json(TOOL_SCHEMAS),
        "model_config_sha256": sha256(MODEL_CONFIG),
    }


def freeze_s0(root: Path, profile: str, model: str | None = None) -> dict[str, Any]:
    manifest = SPLIT / "split_manifest.json"
    data = {
        role: {
            "count": len(read_json(SPLIT / role / "items.json")),
            "sha256": sha256(SPLIT / role / "items.json"),
        }
        for role in ("train", "method_val", "harness_val", "test", "audit_reserve")
    }
    value = {
        "schema_version": 2,
        "status": "frozen",
        "protocol": CONFIG,
        "runtime": resolve_runtime(profile, model),
        "implementation": _implementation_hashes(),
        "data": data,
        "split_manifest_sha256": sha256(manifest),
        "official_repository_revision": read_json(manifest)["source"]["official_repository_revision"],
        "test_access": False,
    }
    write_json(root / "S0/freeze_manifest.json", value, immutable=True)
    return value


def freeze_s1(root: Path) -> dict[str, Any]:
    _load_runtime(root)
    arms = {
        "no_skill": {
            "entrypoint": "",
            "sha256": hashlib.sha256(b"").hexdigest(),
            "source_method": "no_skill",
            "generation_seed": None,
            "artifact_kind": "none",
        }
    }
    for arm, path in ARM_PATHS.items():
        if not path.is_file():
            raise RuntimeError(f"missing frozen skill: {path}")
        arms[arm] = {
            "entrypoint": str(path),
            "sha256": sha256(path),
            "source_method": arm,
            "generation_seed": 42,
            "artifact_kind": "single_frozen_skill_document",
        }
    value = {
        "schema_version": 2,
        "status": "frozen_import_only",
        "generation_seed": 42,
        "arms": arms,
        "test_access": False,
    }
    write_json(root / "S1/freeze_manifest.json", value, immutable=True)
    return value


def _load_runtime(root: Path) -> dict[str, Any]:
    freeze = read_json(root / "S0/freeze_manifest.json")
    if freeze.get("implementation") != _implementation_hashes():
        raise RuntimeError("current Amazon v2 implementation differs from frozen S0 hashes")
    return freeze["runtime"]


def _validate_s1(root: Path) -> dict[str, Any]:
    path = root / "S1/freeze_manifest.json"
    if not path.is_file():
        raise RuntimeError(f"missing prerequisite: {path}")
    frozen = read_json(path)
    expected = {"no_skill": hashlib.sha256(b"").hexdigest()}
    expected.update({arm: sha256(skill_path) for arm, skill_path in ARM_PATHS.items()})
    observed = {
        arm: metadata.get("sha256")
        for arm, metadata in (frozen.get("arms") or {}).items()
    }
    if observed != expected:
        raise RuntimeError("current Amazon v2 frozen skills differ from S1 hashes")
    return frozen


def _safe_endpoint(endpoint: str) -> str:
    parsed = urlsplit(endpoint)
    return f"{parsed.scheme}://{parsed.hostname or ''}" + (f":{parsed.port}" if parsed.port else "") + parsed.path


def _protocol_counts(results: list[dict[str, Any]]) -> dict[str, Any]:
    rejected = Counter()
    real_tools_executed = successful = finals = attempts_with_tools = results_with_tools = 0
    by_harness: dict[str, dict[str, int]] = {}
    for result in results:
        result_has_tools = False
        for attempt in result.get("attempts") or []:
            events = attempt.get("tool_events") or []
            real_tools_executed += len(events)
            successful += sum(bool(event.get("success")) for event in events)
            attempts_with_tools += bool(events)
            result_has_tools = result_has_tools or bool(events)
            finals += bool(attempt.get("valid"))
            for event in attempt.get("protocol_events") or []:
                if event.get("kind") == "rejected_action":
                    rejected[str(event.get("error_code"))] += 1
        results_with_tools += result_has_tools
    for harness in HARNESSES:
        subset = [result for result in results if result["harness"] == harness]
        by_harness[harness] = {
            "results": len(subset),
            "results_with_real_tool_execution": sum(
                any(attempt.get("tool_events") for attempt in result.get("attempts") or []) for result in subset
            ),
            "accepted_final_responses": sum(
                sum(bool(attempt.get("valid")) for attempt in result.get("attempts") or []) for result in subset
            ),
        }
    return {
        "real_tool_calls_executed": real_tools_executed,
        "successful_tool_calls": successful,
        "attempts_with_real_tool_execution": attempts_with_tools,
        "results_with_real_tool_execution": results_with_tools,
        "accepted_final_responses": finals,
        "rejected_action_counts": dict(sorted(rejected.items())),
        "accepted_mixed_or_multiple_actions": 0,
        "by_harness": by_harness,
    }


def _run_phase(
    root: Path,
    phase: str,
    rows: list[dict[str, Any]],
    arm: str,
    endpoint: str,
    workers: int,
    repeat: int,
) -> dict[str, Any]:
    runtime = _load_runtime(root)
    prefix = "S2/harness_val" if phase == "S2" else "S4/test"
    work = [
        (harness, item, root / f"{prefix}/{harness}/repeat_{repeat}/{arm}/{item['id'].replace(':', '__')}")
        for harness in HARNESSES
        for item in rows
    ]
    results = []
    with ThreadPoolExecutor(max_workers=min(workers, len(work))) as pool:
        futures = [
            pool.submit(run_task, item, arm, harness, endpoint, out, runtime)
            for harness, item, out in work
        ]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            every = 10 if phase == "S2" else 25
            if index % every == 0 or index == len(work):
                print(f"{phase} {arm} repeat {repeat}: {index}/{len(work)}", flush=True)
    errors = sum(bool(row["error"]) for row in results)
    protocol_counts = _protocol_counts(results)
    summary = {
        "schema_version": 2,
        "status": "complete" if not errors else "complete_with_errors",
        "phase": phase,
        "arm": arm,
        "runtime": runtime,
        "endpoint": _safe_endpoint(endpoint),
        "evaluation_seed": runtime["evaluation_seed_effective"],
        "repeat": repeat,
        "task_executions": len(results),
        "infrastructure_errors": errors,
        "protocol_qualification": protocol_counts,
        "cells": {
            harness: {
                "count": sum(x["harness"] == harness for x in results),
                "success_mean": sum(x["hard"] for x in results if x["harness"] == harness) / len(rows),
                "field_accuracy_mean": sum(x["soft"] for x in results if x["harness"] == harness) / len(rows),
            }
            for harness in HARNESSES
        },
        "performance_tuning_permitted": False,
        "test_access": phase == "S4",
    }
    summary_path = (
        root / f"S2/summaries/{arm}.json"
        if phase == "S2"
        else root / f"S4/summaries/{arm}_repeat{repeat}.json"
    )
    write_json(summary_path, summary, immutable=True)
    return summary


def run_s2(root: Path, arm: str, endpoint: str, workers: int) -> dict[str, Any]:
    for path in (root / "S0/freeze_manifest.json", root / "S1/freeze_manifest.json"):
        if not path.is_file():
            raise RuntimeError(f"missing prerequisite: {path}")
    _validate_s1(root)
    return _run_phase(root, "S2", read_json(SPLIT / "harness_val/items.json"), arm, endpoint, workers, 1)


def freeze_s3(root: Path) -> dict[str, Any]:
    _load_runtime(root)
    _validate_s1(root)
    cells = []
    accepted_finals_across_matrix = 0
    for arm in ARMS:
        path = root / f"S2/summaries/{arm}.json"
        if not path.is_file():
            raise RuntimeError(f"missing S2 arm: {arm}")
        value = read_json(path)
        if value.get("status") != "complete" or value.get("task_executions") != 50 or value.get("infrastructure_errors"):
            raise RuntimeError(f"incomplete S2 arm: {arm}")
        q = value.get("protocol_qualification") or {}
        h2 = (q.get("by_harness") or {}).get("H2") or {}
        if q.get("accepted_mixed_or_multiple_actions") != 0:
            raise RuntimeError(f"action-contract violation accepted in S2 arm: {arm}")
        if not h2.get("results_with_real_tool_execution"):
            raise RuntimeError(f"H2 strict tool execution did not qualify for S2 arm: {arm}")
        accepted_finals_across_matrix += int(h2.get("accepted_final_responses") or 0)
        cells.append({"path": str(path), "sha256": sha256(path)})
    if not accepted_finals_across_matrix:
        raise RuntimeError("strict final-response interface did not qualify anywhere in the S2 matrix")
    value = {
        "schema_version": 2,
        "status": "qualified_code_and_interface_only",
        "protocol": CONFIG["protocol"],
        "action_transport": CONFIG["action_transport"],
        "implementation": _implementation_hashes(),
        "harnesses": list(HARNESSES),
        "arms": list(ARMS),
        "conditions": len(ARMS) * len(HARNESSES),
        "task_executions": len(ARMS) * len(HARNESSES) * 10,
        "evaluation_seed": _load_runtime(root)["evaluation_seed_effective"],
        "repeat": 1,
        "performance_used_for_tuning": False,
        "performance_failures_gate_qualification": False,
        "accepted_h2_finals_across_matrix": accepted_finals_across_matrix,
        "test_access": False,
        "cells": cells,
    }
    write_json(root / "S3/qualification_freeze.json", value, immutable=True)
    return value


def run_s4(root: Path, arm: str, endpoint: str, workers: int, repeat: int) -> dict[str, Any]:
    for path in (root / "S0/freeze_manifest.json", root / "S1/freeze_manifest.json", root / "S3/qualification_freeze.json"):
        if not path.is_file():
            raise RuntimeError(f"missing prerequisite: {path}")
    _validate_s1(root)
    return _run_phase(root, "S4", read_json(SPLIT / "test/items.json"), arm, endpoint, workers, repeat)


def finalize_s4(root: Path) -> dict[str, Any]:
    summaries = []
    for arm in ARMS:
        for repeat in (1, 2, 3):
            path = root / f"S4/summaries/{arm}_repeat{repeat}.json"
            if not path.is_file():
                raise RuntimeError(f"missing S4 summary: {arm} repeat {repeat}")
            value = read_json(path)
            if value.get("status") != "complete" or value.get("task_executions") != 250 or value.get("infrastructure_errors"):
                raise RuntimeError(f"incomplete S4 summary: {arm} repeat {repeat}")
            summaries.append({"path": str(path), "sha256": sha256(path)})
    value = {
        "schema_version": 2,
        "status": "finalized",
        "protocol": CONFIG["protocol"],
        "action_transport": CONFIG["action_transport"],
        "implementation": _implementation_hashes(),
        "arms": list(ARMS),
        "harnesses": list(HARNESSES),
        "primary_harnesses": list(PRIMARY_HARNESSES),
        "repeats": [1, 2, 3],
        "task_executions": 3000,
        "locked_test_count": 50,
        "summaries": summaries,
    }
    write_json(root / "S4/finalize_manifest.json", value, immutable=True)
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    s0 = sub.add_parser("S0")
    s0.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    s0.add_argument("--profile", choices=tuple(CONFIG["runtime_profiles"]), default="qwen_vllm")
    s0.add_argument("--model", default=None)
    s1 = sub.add_parser("S1")
    s1.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    s3 = sub.add_parser("S3")
    s3.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    for phase in ("S2", "S4"):
        run = sub.add_parser(phase)
        run.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        run.add_argument("--arm", choices=ARMS, required=True)
        run.add_argument("--endpoint", required=True)
        run.add_argument("--workers", type=int, default=10)
        if phase == "S4":
            run.add_argument("--repeat", type=int, choices=(1, 2, 3), required=True)
    finalize = sub.add_parser("S4-finalize")
    finalize.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args(argv)
    if args.command == "S0":
        value = freeze_s0(args.root, args.profile, args.model)
    elif args.command == "S1":
        value = freeze_s1(args.root)
    elif args.command == "S3":
        value = freeze_s3(args.root)
    elif args.command == "S2":
        value = run_s2(args.root, args.arm, args.endpoint, args.workers)
    elif args.command == "S4":
        value = run_s4(args.root, args.arm, args.endpoint, args.workers, args.repeat)
    else:
        value = finalize_s4(args.root)
    print(json.dumps(value, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
