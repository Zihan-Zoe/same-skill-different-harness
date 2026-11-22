"""Run the pinned AgentRx judge locally on the existing Paper 1 pilot traces.

This is an endpoint and taxonomy adaptation of the *upstream judge*, not the
complete AgentRx static/dynamic invariant pipeline.  The input violation log
comes from Paper 1's deterministic checker.  Keep the native AgentRx output
and the eight-category projection separate in all saved records.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from pathlib import Path

from openai import OpenAI

from pipeline import REPO, ROOTS, upstream_validator


PILOT = REPO / "iclr_paper/eval/20260919/agentrx_pilot/results/pilot_records.json"
OUTPUT = REPO / "iclr_paper/eval/20260919/agentrx_local_pilot/results"
NAMES = (
    "Procedural", "Reasoning/planning", "Execution/tool", "State/grounding",
    "Horizon/termination", "Factual knowledge/recall",
    "Abstention/calibration", "Evaluation/answer contract",
)
DEFINITIONS = (
    "Necessary information was present, but a required rule, step, order, or format was violated.",
    "Available facts and evidence were used, but calculation, inference, or global planning failed.",
    "A tool invocation, API call, code artifact, or runtime operation failed.",
    "The decision relied on the wrong entity, retrieved evidence, tool result, or environment state.",
    "The run stopped too early, looped, or hit a turn, token, or time cap before completion.",
    "A directly queried fact was unavailable in the task evidence and was recalled incorrectly.",
    "The model explicitly abstained or refused to answer when the task expected an answer.",
    "A visible output protocol defect broke a required schema, envelope, extraction span, or format. A syntactically valid but semantically wrong answer is NOT this class.",
)

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "failure_case": {"type": "integer", "enum": list(range(1, 10))},
        "index": {"type": "integer", "minimum": 0},
        "reason_for_failure": {"type": "string", "maxLength": 400},
        "reason_for_index": {"type": "string", "maxLength": 200},
    },
    "required": ["failure_case", "index", "reason_for_failure", "reason_for_index"],
    "additionalProperties": False,
}
COMPACT_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "failure_case": {"type": "integer", "enum": list(range(1, 10))},
        "index": {"type": "integer", "minimum": 0},
    },
    "required": ["failure_case", "index"],
    "additionalProperties": False,
}

_local_endpoint = threading.local()


def set_thread_local_endpoint(endpoint: str | None, *, compact: bool = False) -> None:
    """Select a localhost endpoint without mutating process-global environment."""
    _local_endpoint.value = endpoint
    _local_endpoint.compact = compact


class LocalQwenAgent:
    """AgentRx's LLMAgent interface backed by an existing local vLLM server."""

    def __init__(self, api_version: str, model_name: str, model_version: str,
                 deployment_name: str) -> None:
        del api_version, model_name, model_version, deployment_name
        self.model = os.environ.get("AGENTRX_LOCAL_MODEL", "Qwen/Qwen3.5-9B")
        self.base_url = getattr(_local_endpoint, "value", None) or os.environ.get(
            "AGENTRX_LOCAL_BASE_URL", "http://127.0.0.1:8102/v1"
        )
        if not self.base_url.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise ValueError("AgentRx local pilot requires a localhost model endpoint")
        self.client = OpenAI(base_url=self.base_url, api_key="EMPTY", timeout=180)
        self.last_usage: dict[str, int] = {}
        self.last_content = ""
        self.compact = bool(getattr(_local_endpoint, "compact", False))
        self.allowed_cases = list(range(1, 10))

    def set_allowed_cases(self, cases: list[int]) -> None:
        self.allowed_cases = sorted(set(int(case) for case in cases))

    def get_llm_response(self, messages: list[dict]):
        bounded_messages = [dict(message) for message in messages]
        if self.compact:
            bounded_messages[0]["content"] = bounded_messages[0]["content"] + (
                "\n\nCOMPACT FALLBACK: Return only failure_case and index in the required "
                "JSON. Do not emit explanations."
            )
        else:
            bounded_messages[0]["content"] = bounded_messages[0]["content"] + (
                "\n\nOUTPUT BREVITY REQUIREMENT: Return only the required JSON. Put "
                "failure_case and index first. Keep reason_for_failure under 400 "
                "characters and reason_for_index under 200 characters. Do not repeat "
                "the trajectory."
            )
        schema = json.loads(json.dumps(COMPACT_JUDGE_SCHEMA if self.compact else JUDGE_SCHEMA))
        schema["properties"]["failure_case"]["enum"] = self.allowed_cases
        response = self.client.chat.completions.create(
            model=self.model,
            messages=bounded_messages,
            temperature=0,
            max_tokens=128 if self.compact else 1024,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "agentrx_root_cause", "strict": True,
                                "schema": schema},
            },
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        usage = response.usage
        self.last_content = response.choices[0].message.content or ""
        self.last_usage = {
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": usage.completion_tokens if usage else 0,
            "total_tokens": usage.total_tokens if usage else 0,
        }
        return response


def configure_agentrx():
    import agentrx.judge.judge as upstream

    # The pinned upstream dispatcher only names Azure/TRAPI/Copilot.  Replace
    # its Azure class in memory; no Azure endpoint, credential, or SDK is used.
    upstream.LLMAgentAzure = LocalQwenAgent
    upstream.ENDPOINT_USED = "azure"
    upstream.PROMPT_MODE = "baseline"
    upstream.EXECUTION_MODE = "violations-before"
    upstream.TAXONOMY_DATA = {
        i: {"name": name, "desc_standard": definition,
            "desc_checklist": definition, "checklist": []}
        for i, (name, definition) in enumerate(zip(NAMES, DEFINITIONS), 1)
    }
    upstream.TAXONOMY_DATA[9] = {
        "name": "Undetermined", "desc_standard": "The saved trace does not justify a unique causal root.",
        "desc_checklist": "The saved trace does not justify a unique causal root.",
        "checklist": [],
    }
    upstream._TMPL_VIOLATIONS_BEFORE = upstream._TMPL_VIOLATIONS_BEFORE.replace(
        "<int 1-10>", "<int 1-9>"
    )
    return upstream


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.start_row < 0 or args.max_rows < 1:
        raise ValueError("--start-row must be nonnegative and --max-rows positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    validate = upstream_validator()
    upstream = configure_agentrx()
    judge = upstream.get_llm_judge_class()(api_version="local", model_name="local",
                                            model_version="local", deployment_name="local")
    rows = json.loads(PILOT.read_text())[args.start_row:args.start_row + args.max_rows]
    results = []
    for row in rows:
        validate(row["ir"])
        context = json.dumps({"observed_violations": row["violations"]}, ensure_ascii=False)
        item = {key: row[key] for key in ("pilot_slot", "execution_id", "benchmark",
                                            "model", "source", "source_sha256", "score")}
        item["source_v3_root"] = row["previous_v3_root"]
        item["model_visible_trace_steps"] = len(row["ir"]["steps"])
        try:
            result = judge.judge_response(row["execution_id"], row["ir"]["steps"],
                                          invariants_violation_context=context)
            case = int(result.failure_case.value)
            item.update({"agentrx_judge_case_id": case,
                         "paper1_root": ROOTS[case - 1] if 1 <= case <= 8 else None,
                         "critical_step": result.step_number,
                         "judge_reason": result.description,
                         "judge_usage": judge.last_usage, "error": None})
        except Exception as exc:
            item.update({"agentrx_judge_case_id": None, "paper1_root": None,
                         "critical_step": None, "judge_reason": None,
                         "judge_usage": judge.last_usage,
                         "error": f"{type(exc).__name__}: {exc}"})
        results.append(item)
        print(json.dumps({"slot": item["pilot_slot"], "root": item["paper1_root"],
                          "error": item["error"]}, ensure_ascii=False), flush=True)
    output = {"schema_version": "1.0", "status": "local AgentRx judge pilot; not full AgentRx pipeline",
              "model": judge.model, "base_url": judge.base_url,
              "upstream_revision": json.loads((REPO / "paper1_final_implenment/root_cause/upstream_manifest.json").read_text())["commit"],
              "temperature": 0, "max_completion_tokens": 1024, "enable_thinking": False,
              "taxonomy": {str(i): name for i, name in enumerate(NAMES, 1)} | {"9": "Undetermined"},
              "input_violation_source": "Paper 1 deterministic checker, not AgentRx generated invariants",
              "rows": results}
    target = args.output_dir / "pilot_judgments.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(target)


if __name__ == "__main__":
    main()
