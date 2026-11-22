"""Offline, evidence-first Paper 1 adapter for AgentRx-style diagnosis.

IR uses AgentRx's trajectory_id/instruction/steps/substeps schema. Checks are
deterministic and deliberately weaker than the upstream LLM judge: a logged
violation is not automatically the first unrecovered cause of final failure.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[2]
UPSTREAM = REPO / "external/agent_diagnostics/AgentRx"
MANIFEST = Path(__file__).with_name("upstream_manifest.json")
ROOTS = (
    "procedural", "reasoning_planning", "execution_tool", "state_grounding",
    "horizon_termination", "factual_knowledge_recall",
    "unjustified_abstention_calibration", "evaluation_answer_contract",
)
ACTION = re.compile(r"^<(search|open|answer)>(.*?)</\1>$", re.DOTALL)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def upstream_validator() -> Any:
    """Validate against the pinned upstream IR schema without installing AgentRx."""
    manifest = json.loads(MANIFEST.read_text())
    checkout = REPO / manifest["local_path_from_repository_root"]
    if not (checkout / "agentrx/ir/trajectory_ir.py").is_file():
        raise FileNotFoundError(f"Missing AgentRx checkout: {checkout}; run fetch_external.sh")
    import subprocess

    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != manifest["commit"]:
        raise RuntimeError(f"AgentRx revision {revision} differs from pinned {manifest['commit']}")
    sys.path.insert(0, str(checkout))
    from agentrx.ir.trajectory_ir import validate_ir

    return validate_ir


def _source(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def _step(index: int, role: str, content: object, pointer: str) -> dict:
    if isinstance(content, (dict, list)):
        content = json.dumps(content, ensure_ascii=False)
    return {"index": index, "substeps": [{"sub_index": 1, "role": role,
             "content": str(content or ""), "evidence_path": pointer}]}


def _messages(steps: list[dict], messages: object, pointer: str, coverage: dict) -> str:
    """Preserve model-visible messages and their source pointers in order."""
    if not isinstance(messages, list):
        return ""
    coverage["conversation_available"] = bool(messages)
    instruction = ""
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("sender") or "unknown")
        content = msg.get("content") or msg.get("message") or ""
        if msg.get("tool_calls"):
            content = str(content) + "\nTOOL_CALLS=" + json.dumps(msg["tool_calls"], ensure_ascii=False)
        steps.append(_step(len(steps) + 1, role, content, f"{pointer}[{i}]"))
        if role == "user" and not instruction:
            instruction = str(content)
        if role == "tool" or (role == "user" and str(content).startswith("Tool observation:")):
            coverage["model_visible_tool_observations"] = True
    return instruction


def normalize(row: dict, raw: dict, source: Path) -> tuple[dict, dict]:
    """Convert all nine benchmark formats to upstream-compatible IR."""
    benchmark = row["benchmark"]
    steps: list[dict] = []
    instruction = ""
    coverage = {"conversation_available": False, "instruction_available": False,
                "model_visible_tool_observations": False}
    if benchmark == "Hotpot FullWiki":
        conversation = source.with_name("conversation.json")
        if conversation.is_file():
            instruction = _messages(steps, json.loads(conversation.read_text()),
                                    f"{_source(conversation)}#$", coverage)
        if not steps:
            for i, call in enumerate((raw.get("telemetry") or {}).get("tool_calls") or [], 1):
                steps.append(_step(i, "tool_call_telemetry", json.dumps(call, ensure_ascii=False),
                                   f"{_source(source)}#$.telemetry.tool_calls[{i-1}]"))
        if raw.get("error"):
            steps.append(_step(len(steps) + 1, "runtime", raw["error"],
                               f"{_source(source)}#$.error"))
    elif benchmark == "UCSB SOP":
        selected = raw.get("selected") or {}
        instruction = str(selected.get("prompt") or "")
        _messages(steps, selected.get("interaction"),
                  f"{_source(source)}#$.selected.interaction", coverage)
    elif benchmark == "Spreadsheet":
        conversation = source.with_name("base_conversation.json")
        if conversation.is_file():
            instruction = _messages(steps, json.loads(conversation.read_text()),
                                    f"{_source(conversation)}#$", coverage)
        artifact = source.with_name("final_solution.py")
        if artifact.is_file():
            steps.append(_step(len(steps) + 1, "artifact", artifact.read_text(), _source(artifact)))
    elif benchmark == "Amazon":
        attempts = raw.get("attempts") or []
        selected_index = raw.get("selected_attempt")
        if not isinstance(selected_index, int) or not 0 <= selected_index < len(attempts):
            selected_index = len(attempts) - 1
        if attempts and isinstance(attempts[selected_index], dict):
            selected = attempts[selected_index]
            instruction = _messages(steps, selected.get("messages"),
                                    f"{_source(source)}#$.attempts[{selected_index}].messages", coverage)
            coverage["attempt_index"] = selected_index
            if not steps and selected.get("answer"):
                steps.append(_step(1, "assistant_final", selected["answer"],
                                   f"{_source(source)}#$.attempts[{selected_index}].answer"))
    elif benchmark == "BigCode":
        attempts = raw.get("attempts") or []
        for i, attempt in enumerate(attempts):
            if not isinstance(attempt, dict):
                continue
            if attempt.get("solution") is not None:
                steps.append(_step(len(steps) + 1, "artifact", attempt["solution"],
                                   f"{_source(source)}#$.attempts[{i}].solution"))
            evaluation = attempt.get("evaluation") or {}
            if evaluation:
                steps.append(_step(len(steps) + 1, "evaluator_feedback",
                                   {"status": evaluation.get("status"),
                                    "details": evaluation.get("details")},
                                   f"{_source(source)}#$.attempts[{i}].evaluation"))
    elif benchmark in {"LiveMath", "SimpleQA", "SQuAD", "Hotpot Context"}:
        conversation = source.with_name("conversation.json")
        if conversation.is_file():
            instruction = _messages(steps, json.loads(conversation.read_text()),
                                    f"{_source(conversation)}#$", coverage)
        if not steps:
            final_key = "response" if benchmark == "LiveMath" else "answer"
            if raw.get(final_key):
                steps.append(_step(1, "assistant_final", raw[final_key],
                                   f"{_source(source)}#$.{final_key}"))
    else:
        raise ValueError(f"unsupported benchmark: {benchmark}")
    coverage["instruction_available"] = bool(instruction)
    ir = {"trajectory_id": row["execution_id"], "instruction": instruction, "steps": steps}
    return ir, coverage


def _violation(kind: str, category: str | None, pointer: str, step: int | None,
               evidence: str, *, alternative: str | None = None,
               provenance: str = "direct_log") -> dict:
    if category is not None and category not in ROOTS:
        raise ValueError(f"unknown root: {category}")
    return {"kind": kind, "candidate_root": category, "alternative_root": alternative,
            "ir_step": step, "evidence_path": pointer, "evidence_excerpt": evidence[:240],
            "provenance": provenance}


def check(row: dict, raw: dict, source: Path, ir: dict) -> list[dict]:
    """Record guarded, step-indexed violations; do not infer causality here."""
    bench = row["benchmark"]
    pointer = _source(source)
    violations: list[dict] = []
    if bench == "Hotpot FullWiki":
        tagged: dict[tuple[str, str], list[int]] = {}
        for step in ir["steps"]:
            sub = step["substeps"][0]
            if sub["role"] != "assistant":
                continue
            match = ACTION.fullmatch(sub["content"].strip())
            if match:
                tagged.setdefault((match.group(1), match.group(2).strip()), []).append(step["index"])
        calls = (raw.get("telemetry") or {}).get("tool_calls") or []
        assistant_steps = [step["index"] for step in ir["steps"]
                           if step["substeps"][0]["role"] == "assistant"]
        for i, call in enumerate(calls):
            if not isinstance(call, dict) or not call.get("error"):
                continue
            action = str(call.get("action") or "")
            argument = str(call.get("argument") or "").strip()
            matches = tagged.get((action, argument)) or []
            step = matches.pop(0) if matches else None
            if step is None and len(assistant_steps) == len(calls):
                step = assistant_steps[i]  # ordinal alignment is only safe for equal-length traces
            assistant_text = ir["steps"][step - 1]["substeps"][0]["content"].strip() if step else ""
            malformed_final = (action == "invalid" and step is not None and
                               step == assistant_steps[-1] and assistant_text.startswith("<answer>") and
                               not ACTION.fullmatch(assistant_text) and not str(raw.get("answer") or "").strip())
            subtype = ("invalid_final_answer_envelope" if malformed_final else
                       "invalid_action" if action == "invalid" else
                       "tool_lookup_error" if action == "open" else "tool_error")
            category = "evaluation_answer_contract" if malformed_final else "execution_tool"
            alternative = "state_grounding" if action == "open" else None
            violations.append(_violation(subtype, category, f"{pointer}#$.telemetry.tool_calls[{i}]",
                                         step, str(call["error"]), alternative=alternative))
        error = str(raw.get("error") or "")
        if "task budget exhausted" in error.lower():
            violations.append(_violation("task_budget_exhausted", "horizon_termination",
                                         pointer + "#$.error", ir["steps"][-1]["index"], error))
        elif error:
            violations.append(_violation("runtime_error", "execution_tool", pointer + "#$.error",
                                         ir["steps"][-1]["index"], error))
    elif bench == "UCSB SOP":
        selected = raw.get("selected") or {}
        telemetry = selected.get("telemetry") or {}
        for i, error in enumerate(telemetry.get("runtime_errors") or []):
            violations.append(_violation("runtime_error", "execution_tool",
                                         f"{pointer}#$.selected.telemetry.runtime_errors[{i}]", None,
                                         str(error)))
        evaluation = selected.get("evaluation") or {}
        for key, category in (("constraint_not_violated", "procedural"),
                              ("dirgraph_satisfied", "procedural"),
                              ("database_match", "state_grounding"),
                              ("no_tool_call_error", "execution_tool")):
            if evaluation.get(key) is False:
                violations.append(_violation("evaluator_" + key, category,
                                             f"{pointer}#$.selected.evaluation.{key}", None,
                                             f"{key}=false", provenance="posthoc_evaluator"))
    elif bench == "Spreadsheet":
        artifact_step = next((step["index"] for step in reversed(ir["steps"])
                              if step["substeps"][0]["role"] == "artifact"), None)
        for i, case in enumerate(raw.get("cases") or []):
            error = str(case.get("error") or (case.get("recalculation") or {}).get("error") or "")
            if error or case.get("exec_ok") is False or case.get("failure_stage") in {"execution", "formula_recalculation"}:
                timed_out = bool(re.search(r"timeout|timed out|time limit", error, re.I))
                violations.append(_violation("resource_cap" if timed_out else "artifact_execution_error",
                                             "horizon_termination" if timed_out else "execution_tool",
                                             f"{pointer}#$.cases[{i}]", artifact_step,
                                             error or str(case.get("failure_stage") or "execution failed")))
    elif bench == "BigCode":
        attempts = raw.get("attempts") or []
        for i, attempt in enumerate(attempts):
            if not isinstance(attempt, dict):
                continue
            evaluation = attempt.get("evaluation") or {}
            status = str(evaluation.get("status") or "").casefold()
            if status in {"error", "exception", "timeout", "runtime_error"}:
                artifact_step = next((s["index"] for s in ir["steps"]
                                      if s["substeps"][0]["evidence_path"] ==
                                      f"{pointer}#$.attempts[{i}].solution"), None)
                violations.append(_violation("resource_cap" if status == "timeout" else "artifact_execution_error",
                                             "horizon_termination" if status == "timeout" else "execution_tool",
                                             f"{pointer}#$.attempts[{i}].evaluation", artifact_step,
                                             json.dumps(evaluation.get("details") or status, ensure_ascii=False)))
    elif bench == "Amazon":
        attempts = raw.get("attempts") or []
        selected_index = raw.get("selected_attempt")
        if not isinstance(selected_index, int) or not 0 <= selected_index < len(attempts):
            selected_index = len(attempts) - 1
        if attempts and isinstance(attempts[selected_index], dict):
            selected = attempts[selected_index]
            for i, event in enumerate(selected.get("protocol_events") or []):
                if not isinstance(event, dict):
                    continue
                if event.get("accepted") is False or event.get("error"):
                    violations.append(_violation("rejected_action", "execution_tool",
                                                 f"{pointer}#$.attempts[{selected_index}].protocol_events[{i}]",
                                                 None, json.dumps(event, ensure_ascii=False)))
    error = str(raw.get("error") or "")
    if bench != "Hotpot FullWiki" and error:
        if re.search(r"task budget exhausted|turn cap|token cap|context length|maximum context|task timeout", error, re.I):
            violations.append(_violation("resource_cap", "horizon_termination",
                                         pointer + "#$.error", ir["steps"][-1]["index"] if ir["steps"] else None,
                                         error))
        else:
            violations.append(_violation("runtime_error", "execution_tool", pointer + "#$.error",
                                         ir["steps"][-1]["index"] if ir["steps"] else None, error))
    if bench in {"SimpleQA", "SQuAD", "Hotpot Context", "LiveMath"} and not error:
        if bench == "LiveMath":
            invalid_final = not str(raw.get("predicted_label") or "").strip() and bool(str(raw.get("response") or "").strip())
        else:
            invalid_final = row.get("harness") != "H0" and not str(raw.get("answer") or "").strip()
        if invalid_final:
            violations.append(_violation("invalid_final_answer_contract", "evaluation_answer_contract",
                                         pointer + ("#$.predicted_label" if bench == "LiveMath" else "#$.answer"),
                                         ir["steps"][-1]["index"] if ir["steps"] else None,
                                         "required final answer is absent"))
    return violations


def attribute(row: dict, violations: list[dict]) -> dict:
    """Promote only directly decisive terminal conditions; otherwise abstain."""
    causes = sorted({v["candidate_root"] for v in violations if v["candidate_root"]})
    direct_tools = [v for v in violations if v["provenance"] == "direct_log" and
                    v["candidate_root"] == "execution_tool" and v["kind"] != "runtime_error"]
    caps = [v for v in violations if v["kind"] in {"task_budget_exhausted", "resource_cap"}]
    artifacts = [v for v in violations if v["kind"] == "artifact_execution_error"]
    contracts = [v for v in violations if v["kind"] == "invalid_final_answer_envelope"]
    if artifacts and row["benchmark"] in {"Spreadsheet", "BigCode"}:
        root, critical, reason = "execution_tool", artifacts[0]["ir_step"], "artifact_failed_to_execute"
        status = "direct_artifact_evidence"
    elif contracts and not direct_tools:
        root, critical, reason = "evaluation_answer_contract", contracts[-1]["ir_step"], "terminal_malformed_answer_envelope"
        status = "direct_final_output_evidence"
    elif caps and not direct_tools:
        root, critical, reason = "horizon_termination", caps[-1]["ir_step"], "terminal_cap_without_prior_logged_tool_error"
        status = "direct_terminal_evidence"
    else:
        root, critical, reason = None, None, "critical_causal_step_not_established"
        status = "candidate_only" if violations else "undetermined"
    return {"status": status, "top_level_root": root, "critical_step": critical,
            "candidate_roots": causes, "reason": reason,
            "earliest_observed_violation_step": min((v["ir_step"] for v in violations
                                                      if v["ir_step"] is not None), default=None)}


def run_one(row: dict, validate_ir: Any) -> dict:
    if row["benchmark"] not in {"Hotpot FullWiki", "UCSB SOP", "Spreadsheet"}:
        raise ValueError("pilot supports only the three specified benchmarks")
    source = REPO / row["source"]
    if not source.is_file():
        raise FileNotFoundError(source)
    raw = json.loads(source.read_text())
    ir, coverage = normalize(row, raw, source)
    validate_ir(ir)
    violations = check(row, raw, source, ir)
    attribution = attribute(row, violations)
    return {"execution_id": row["execution_id"], "benchmark": row["benchmark"],
            "model": row["model"], "task_id": row["task_id"], "source": row["source"],
            "source_sha256": sha256(source), "score": row["score"],
            "previous_v3_root": row.get("confirmed_root"), "ir": ir,
            "coverage": coverage, "violations": violations, "attribution": attribution,
            "human_gold_status": "not_adjudicated"}
