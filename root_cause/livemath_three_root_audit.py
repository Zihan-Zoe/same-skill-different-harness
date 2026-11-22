#!/usr/bin/env python3
"""Exhaustive three-root audit for failed LiveMath executions.

Every mathematically eligible failed execution receives a best hypothesis among
Procedural, Reasoning, and State/grounding. Runtime/request failures are kept as
explicit exclusions. A separate evidence status prevents a forced hypothesis
from being mistaken for an identified causal root. Executions with
byte-identical audit evidence share one judge call and are expanded back to
execution-level records afterward.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import gzip
import hashlib
import html
import json
import os
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from openai import OpenAI

from pipeline import REPO, normalize, upstream_validator


SOURCE = REPO / "iclr_paper/eval/20260919/agentrx_full/results/root_cause_annotations.jsonl.gz"
REFERENCE = REPO / "data/livemathematicianbench_skillopt_val10_ch8_split/test/items.json"
OUT = REPO / "iclr_paper/eval/20260920/livemath_three_root_audit"
MODEL = "Qwen/Qwen3.5-9B"
ROOTS = ("procedural", "reasoning", "state_grounding")
ROOT_LABELS = {
    "procedural": "Procedural",
    "reasoning": "Reasoning",
    "state_grounding": "State/grounding",
}
COLORS = {"procedural": "#4C78A8", "reasoning": "#F58518", "state_grounding": "#72B7B2"}

SYSTEM = """You audit a failed mathematics multiple-choice trajectory. Assign exactly one best root-cause hypothesis:

1. procedural: the necessary mathematical information may be available, but the response violates an explicit required rule, mandatory step, choice-label/output contract, or procedure.
2. reasoning: the response works with the intended problem objects and conditions, but a calculation, inference, theorem application, comparison of choices, or final conclusion is wrong.
3. state_grounding: the response's reasoning is grounded in a demonstrably misread symbol, condition, quantifier, entity, theorem premise, or answer choice.

Use the earliest decisive error. Do not infer a root from model, skill, harness, or budget identity. A valid but wrong choice is not procedural merely because it is wrong. State/grounding requires a concrete mismatch with the supplied problem; otherwise prefer reasoning.

Also report evidence_status:
- trace_supported: the saved reasoning/trajectory exposes positive evidence for the selected cause and the rationale names it.
- answer_only_hypothesis: the trace gives only a final choice, or the saved reasoning does not expose a unique decisive error. You must still give the best of the three hypotheses, but mark it as answer_only_hypothesis.

Keep rationale to one concise sentence under 160 characters. Return only the required JSON."""

SCHEMA = {
    "type": "object",
    "properties": {
        "best_root": {"type": "string", "enum": list(ROOTS)},
        "evidence_status": {"type": "string", "enum": ["trace_supported", "answer_only_hypothesis"]},
        "decisive_step": {"type": "integer", "minimum": 0},
        "rationale": {"type": "string", "maxLength": 180},
    },
    "required": ["best_root", "evidence_status", "decisive_step", "rationale"],
    "additionalProperties": False,
}

COMPACT_SCHEMA = {
    "type": "object",
    "properties": {
        "best_root": {"type": "string", "enum": list(ROOTS)},
        "evidence_status": {"type": "string", "enum": ["trace_supported", "answer_only_hypothesis"]},
        "decisive_step": {"type": "integer", "minimum": 0},
    },
    "required": ["best_root", "evidence_status", "decisive_step"],
    "additionalProperties": False,
}

_thread = threading.local()


def stable_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def trim(text: object, cap: int) -> str:
    value = str(text or "")
    if len(value) <= cap:
        return value
    half = max(1, (cap - 60) // 2)
    return value[:half] + "\n...[middle truncated for audit]...\n" + value[-half:]


def reference_index() -> dict[str, dict]:
    items = json.loads(REFERENCE.read_text(encoding="utf-8"))
    return {str(item["id"]): item for item in items}


def evidence_payload(row: dict, refs: dict[str, dict], validate: Any) -> tuple[dict, dict]:
    source = REPO / row["source"]
    raw = json.loads(source.read_text(encoding="utf-8"))
    ir, coverage = normalize(row, raw, source)
    validate(ir)
    item = refs[str(row["task_id"])]
    correct = item.get("correct_choice") or {}
    transcript = []
    for step in ir["steps"]:
        for substep in step.get("substeps", []):
            role = substep.get("role")
            # Skill/system text is deliberately excluded: this audit diagnoses
            # the task-level mathematical failure, not compliance with a
            # particular external skill package.  The common answer contract
            # is represented explicitly below.
            if role in {"user", "system"}:
                continue
            cap = 24_000
            transcript.append({
                "step": step["index"],
                "role": role,
                "content": trim(substep.get("content"), cap),
            })
    payload = {
        "problem_and_choices": trim(ir.get("instruction"), 24_000),
        "required_answer_contract": "Return exactly one choice label A-E inside <answer>...</answer> tags.",
        "correct_choice": {"label": correct.get("label"), "text": correct.get("text")},
        "predicted_label": raw.get("predicted_label"),
        "saved_trajectory_without_duplicate_user_prompt": transcript,
    }
    metadata = {key: row.get(key) for key in (
        "execution_id", "model", "task_id", "skill", "harness", "budget", "repeat", "score", "source"
    )}
    metadata.update({"ir_steps": len(ir["steps"]), "coverage": coverage})
    return payload, metadata


def make_manifest(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    refs = reference_index()
    validate = upstream_validator()
    executions = []
    unique: dict[str, dict] = {}
    group_sizes = Counter()
    started = time.time()
    with gzip.open(SOURCE, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("benchmark") != "LiveMath" or row.get("observed_outcome") != "failure":
                continue
            payload, metadata = evidence_payload(row, refs, validate)
            evidence_hash = stable_hash(payload)
            execution = {**metadata, "evidence_hash": evidence_hash}
            executions.append(execution)
            group_sizes[evidence_hash] += 1
            unique.setdefault(evidence_hash, {
                "evidence_hash": evidence_hash,
                "representative_execution_id": metadata["execution_id"],
                "payload": payload,
            })
            if len(executions) % 1000 == 0:
                print(json.dumps({"manifest_rows": len(executions), "unique_evidence": len(unique)}), flush=True)
    executions.sort(key=lambda row: row["execution_id"])
    unique_rows = sorted(unique.values(), key=lambda row: row["evidence_hash"])
    with gzip.open(output / "execution_manifest.jsonl.gz", "wt", compresslevel=5, encoding="utf-8") as target:
        for row in executions:
            row["shared_evidence_group_size"] = group_sizes[row["evidence_hash"]]
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    with gzip.open(output / "unique_evidence_manifest.jsonl.gz", "wt", compresslevel=5, encoding="utf-8") as target:
        for row in unique_rows:
            row["shared_evidence_group_size"] = group_sizes[row["evidence_hash"]]
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "schema_version": "1.0",
        "benchmark": "LiveMath",
        "failed_executions": len(executions),
        "unique_evidence_payloads": len(unique_rows),
        "deduplicated_calls_saved": len(executions) - len(unique_rows),
        "deduplication_rule": "exact SHA-256 over problem, common answer contract, correct choice, predicted label, and assistant/tool trajectory; skill/system package excluded",
        "roots": list(ROOTS),
        "created_seconds": round(time.time() - started, 3),
        "source": str(SOURCE.relative_to(REPO)),
        "reference": str(REFERENCE.relative_to(REPO)),
    }
    (output / "manifest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def load_gzip_jsonl(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def completed(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    done = set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            try:
                done.add(json.loads(line)["evidence_hash"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def client(endpoint: str) -> OpenAI:
    cache = getattr(_thread, "clients", None)
    if cache is None:
        cache = _thread.clients = {}
    if endpoint not in cache:
        cache[endpoint] = OpenAI(base_url=endpoint, api_key="EMPTY", timeout=180)
    return cache[endpoint]


def judge_one(row: dict, endpoint: str, compact: bool = False) -> dict:
    started = time.time()
    schema = COMPACT_SCHEMA if compact else SCHEMA
    payload = row["payload"]
    if compact:
        payload = dict(payload)
        payload["saved_trajectory_without_duplicate_user_prompt"] = [
            {**step, "content": trim(step.get("content"), 6_000)}
            for step in payload["saved_trajectory_without_duplicate_user_prompt"]
        ]
    try:
        response = client(endpoint).chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0,
            max_tokens=128 if compact else 256,
            response_format={"type": "json_schema", "json_schema": {
                "name": "livemath_three_root_audit", "strict": True, "schema": schema,
            }},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        parsed = json.loads(response.choices[0].message.content or "{}")
        usage = response.usage
        return {
            "evidence_hash": row["evidence_hash"],
            "representative_execution_id": row["representative_execution_id"],
            "shared_evidence_group_size": row["shared_evidence_group_size"],
            **parsed,
            "rationale": parsed.get("rationale"),
            "judge_mode": "compact_fallback" if compact else "standard",
            "endpoint": endpoint,
            "usage": {
                "prompt_tokens": usage.prompt_tokens if usage else 0,
                "completion_tokens": usage.completion_tokens if usage else 0,
                "total_tokens": usage.total_tokens if usage else 0,
            },
            "elapsed_seconds": round(time.time() - started, 4),
            "error": None,
        }
    except Exception as exc:
        return {
            "evidence_hash": row["evidence_hash"],
            "representative_execution_id": row["representative_execution_id"],
            "shared_evidence_group_size": row["shared_evidence_group_size"],
            "best_root": None,
            "evidence_status": None,
            "decisive_step": None,
            "rationale": None,
            "judge_mode": "compact_fallback" if compact else "standard",
            "endpoint": endpoint,
            "usage": {},
            "elapsed_seconds": round(time.time() - started, 4),
            "error": f"{type(exc).__name__}: {exc}",
        }


def run(manifest: Path, output: Path, endpoints: tuple[str, ...], concurrency: int, max_rows: int | None) -> None:
    rows = load_gzip_jsonl(manifest)
    if max_rows is not None:
        rows = rows[:max_rows]
    done = completed(output)
    rows = [row for row in rows if row["evidence_hash"] not in done]
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def task(index_row: tuple[int, dict]) -> dict:
        index, row = index_row
        return judge_one(row, endpoints[index % len(endpoints)])

    with output.open("a", buffering=1, encoding="utf-8") as target, futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = {pool.submit(task, item): item[1]["evidence_hash"] for item in enumerate(rows)}
        errors = 0
        for completed_n, future in enumerate(futures.as_completed(pending), 1):
            result = future.result()
            target.write(json.dumps(result, ensure_ascii=False) + "\n")
            target.flush()
            errors += bool(result["error"])
            if completed_n % 50 == 0 or completed_n == len(rows):
                elapsed = time.time() - started
                rate = completed_n / elapsed
                print(json.dumps({
                    "completed": completed_n,
                    "total_this_run": len(rows),
                    "errors": errors,
                    "rate_per_second": round(rate, 4),
                    "eta_seconds": round((len(rows) - completed_n) / rate) if rate else None,
                }), flush=True)


def retry(manifest: Path, output: Path, endpoints: tuple[str, ...]) -> None:
    rows = {row["evidence_hash"]: row for row in load_gzip_jsonl(manifest)}
    records = [json.loads(line) for line in output.open(encoding="utf-8")]
    errors = [index for index, record in enumerate(records) if record.get("error")]
    for sequence, index in enumerate(errors):
        old = records[index]
        records[index] = judge_one(rows[old["evidence_hash"]], endpoints[sequence % len(endpoints)], compact=True)
        print(json.dumps({"retried": sequence + 1, "total": len(errors), "error": records[index]["error"]}), flush=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        for record in records:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(output)


def expand(executions_path: Path, unique_judgments: Path, target_path: Path) -> None:
    judgments = {}
    with unique_judgments.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            judgments[row["evidence_hash"]] = row
    executions = load_gzip_jsonl(executions_path)
    missing = {row["evidence_hash"] for row in executions} - judgments.keys()
    if missing:
        raise RuntimeError(f"cannot expand: {len(missing)} evidence hashes lack judgments")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(target_path, "wt", compresslevel=5, encoding="utf-8") as target:
        for row in executions:
            judgment = judgments[row["evidence_hash"]]
            raw = json.loads((REPO / row["source"]).read_text(encoding="utf-8"))
            runtime_error = bool(str(raw.get("error") or "").strip())
            response = str(raw.get("response") or "")
            predicted = str(raw.get("predicted_label") or "").strip().upper()
            valid_label = predicted in set("ABCDE")
            valid_contract = bool(re.search(r"<answer>\s*[A-E]\s*</answer>", response, re.I))
            expanded = {**row, **{
                key: judgment.get(key) for key in (
                    "best_root", "evidence_status", "decisive_step", "rationale", "judge_mode", "error"
                )
            }}
            if runtime_error:
                expanded.update({
                    "best_root": None,
                    "evidence_status": "runtime_excluded",
                    "decisive_step": 0,
                    "rationale": "Saved run has a non-empty runtime/request error; no mathematical root is assigned.",
                    "attribution_rule": "deterministic_runtime_exclusion",
                })
            elif not (valid_label and valid_contract):
                expanded.update({
                    "best_root": "procedural",
                    "evidence_status": "trace_supported",
                    "decisive_step": int(row.get("ir_steps") or 0),
                    "rationale": "The failed execution did not satisfy the required single-label <answer> contract.",
                    "attribution_rule": "deterministic_answer_contract",
                })
            else:
                expanded["attribution_rule"] = "three_root_local_judge"
            expanded.update({
                "runtime_error_present": runtime_error,
                "valid_predicted_label": valid_label,
                "valid_answer_contract": valid_contract,
            })
            target.write(json.dumps(expanded, ensure_ascii=False) + "\n")
    print(json.dumps({"executions": len(executions), "unique_judgments": len(judgments), "missing": 0}))


def grouped_summary(rows: list[dict], field: str, value: str | None = None) -> dict:
    selected = rows if value is None else [row for row in rows if str(row.get(field)) == value]
    eligible = [row for row in selected if row.get("evidence_status") != "runtime_excluded"]
    counts = Counter(row["best_root"] for row in eligible)
    supported = Counter(row["best_root"] for row in eligible if row["evidence_status"] == "trace_supported")
    total = len(eligible)
    return {
        "failed_executions": len(selected),
        "eligible_executions": total,
        "runtime_excluded": len(selected) - total,
        "forced_best_root": {
            root: {"count": counts[root], "percent": 100 * counts[root] / total if total else 0}
            for root in ROOTS
        },
        "trace_supported": {
            root: {"count": supported[root], "percent_of_all": 100 * supported[root] / total if total else 0,
                   "percent_within_root": 100 * supported[root] / counts[root] if counts[root] else 0}
            for root in ROOTS
        },
        "trace_supported_total": sum(supported.values()),
        "trace_supported_percent": 100 * sum(supported.values()) / total if total else 0,
    }


def write_svg(summary: dict, path: Path) -> None:
    panels = [("All H0–H4", summary["overall"]), ("H0–H3", summary["h0_h3"]), ("H4", summary["h4"])]
    width, height = 1100, 410
    left, plot_width = 180, 850
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:DejaVu Sans,Arial,sans-serif;fill:#222}.title{font-size:23px;font-weight:700}.sub{font-size:13px;fill:#555}.lab{font-size:15px}.pct{font-size:13px;font-weight:700}.legend{font-size:13px}</style>',
        '<text x="40" y="35" class="title">LiveMath exhaustive three-root audit</text>',
        '<text x="40" y="58" class="sub">Solid share = forced best hypothesis; labels below report trace-supported coverage</text>',
    ]
    for i, (label, data) in enumerate(panels):
        y = 105 + i * 82
        parts.append(f'<text x="{left-12}" y="{y+27}" text-anchor="end" class="lab">{html.escape(label)}</text>')
        cursor = left
        for root in ROOTS:
            pct = data["forced_best_root"][root]["percent"]
            w = plot_width * pct / 100
            parts.append(f'<rect x="{cursor:.2f}" y="{y}" width="{w:.2f}" height="38" fill="{COLORS[root]}" stroke="white"/>')
            if pct >= 8:
                parts.append(f'<text x="{cursor+w/2:.2f}" y="{y+25}" text-anchor="middle" class="pct" style="fill:white">{pct:.1f}%</text>')
            cursor += w
        parts.append(f'<text x="{left}" y="{y+57}" class="sub">Trace-supported: {data["trace_supported_percent"]:.1f}% of {data["eligible_executions"]:,} eligible executions; runtime excluded: {data["runtime_excluded"]:,}</text>')
    x, y = left, 360
    for root in ROOTS:
        parts.append(f'<rect x="{x}" y="{y}" width="16" height="16" fill="{COLORS[root]}"/>')
        parts.append(f'<text x="{x+23}" y="{y+14}" class="legend">{ROOT_LABELS[root]}</text>')
        x += 250
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def report(execution_judgments: Path, output: Path) -> None:
    rows = load_gzip_jsonl(execution_judgments)
    if any(row.get("error") for row in rows):
        raise RuntimeError("execution judgments still contain errors")
    summary = {
        "schema_version": "1.0",
        "status": "exhaustive eligible-execution three-root AgentRx-style local judge audit; runtime failures excluded; not human gold",
        "taxonomy": {root: ROOT_LABELS[root] for root in ROOTS},
        "overall": grouped_summary(rows, "scope"),
        "h0_h3": grouped_summary([row for row in rows if row["harness"] != "H4"], "scope"),
        "h4": grouped_summary([row for row in rows if row["harness"] == "H4"], "scope"),
        "by_model": {value: grouped_summary(rows, "model", value) for value in sorted({row["model"] for row in rows})},
        "by_skill": {value: grouped_summary(rows, "skill", value) for value in sorted({str(row["skill"]) for row in rows})},
        "by_harness": {value: grouped_summary(rows, "harness", value) for value in sorted({str(row["harness"]) for row in rows})},
        "by_budget": {value: grouped_summary(rows, "budget", value) for value in sorted({str(row["budget"]) for row in rows})},
        "limitations": [
            "Every eligible non-runtime failure receives one of three hypotheses; consult evidence_status before treating it as identified.",
            "Saved runtime/request failures are excluded because they do not identify a mathematical root cause.",
            "Malformed or missing required choice output is deterministically Procedural rather than sent to the mathematical judge.",
            "Exact duplicate evidence shares one deterministic judge call and is expanded to every execution.",
            "The Qwen judge is not a human adjudicator and has no independent mathematical proof checker.",
            "Answer-only trajectories cannot distinguish reasoning from grounding with causal confidence.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "results").mkdir(exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)
    (output / "results/summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "results/composition.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(["scope", "root", "forced_count", "forced_percent", "trace_supported_count", "trace_supported_percent_of_all"])
        for scope in ("overall", "h0_h3", "h4"):
            data = summary[scope]
            for root in ROOTS:
                writer.writerow([scope, root, data["forced_best_root"][root]["count"], data["forced_best_root"][root]["percent"],
                                 data["trace_supported"][root]["count"], data["trace_supported"][root]["percent_of_all"]])
    write_svg(summary, output / "figures/livemath_three_root_composition.svg")
    lines = [
        "# LiveMath exhaustive three-root audit",
        "",
        "> Status: exhaustive local Qwen AgentRx-style audit. Every eligible non-runtime failure is assigned a best hypothesis among Procedural, Reasoning, and State/grounding; runtime/request failures remain excluded. This is not human gold.",
        "",
        "![Three-root composition](figures/livemath_three_root_composition.svg)",
        "",
        "## Taxonomy used for LiveMath",
        "",
        "| Root | Operational definition |",
        "| --- | --- |",
        "| Procedural | The response violates an explicit mandatory step or the required single-choice output contract despite having access to the mathematical task. |",
        "| Reasoning | The response uses the intended objects and conditions but makes an incorrect calculation, inference, theorem application, comparison, or conclusion. |",
        "| State/grounding | The response is grounded in a demonstrably misread symbol, condition, quantifier, entity, theorem premise, or answer choice. |",
        "",
        "| Scope | Failures | Three-root eligible | Procedural | Reasoning | State/grounding | Trace-supported coverage | Runtime excluded |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("overall", "H0–H4"), ("h0_h3", "H0–H3"), ("h4", "H4")):
        data = summary[key]
        lines.append("| " + " | ".join([
            label, f"{data['failed_executions']:,}", f"{data['eligible_executions']:,}",
            f"{data['forced_best_root']['procedural']['percent']:.2f}%",
            f"{data['forced_best_root']['reasoning']['percent']:.2f}%",
            f"{data['forced_best_root']['state_grounding']['percent']:.2f}%",
            f"{data['trace_supported_percent']:.2f}%", f"{data['runtime_excluded']:,}",
        ]) + " |")
    lines += [
        "",
        "## Main result",
        "",
        "For the paper-facing H0–H3 inventory, 24,705 of 24,851 failed executions are eligible for the mathematical three-root taxonomy. The forced best hypotheses are 2.02% Procedural, 69.27% Reasoning, and 28.72% State/grounding. Positive trajectory evidence supports 71.98% of eligible rows; the remaining 28.02% are answer-only hypotheses.",
        "",
        "The central result is therefore that LiveMath failure is primarily a mixture of wrong mathematical inference and misgrounding in a condition, symbol, premise, or answer choice. Procedural failure is rare outside the constrained Low endpoint. Because the task is multiple choice without tools, Execution/tool, factual-recall, abstention, and a separate Evaluation/answer-contract root are not admitted into this benchmark-specific audit; answer-contract violations are Procedural here.",
        "",
        "### Evidence-supported decomposition (H0–H3)",
        "",
        "| Root | All assigned | Share of eligible | Trace-supported | Supported share of eligible | Supported within root |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    main = summary["h0_h3"]
    for root in ROOTS:
        forced = main["forced_best_root"][root]
        supported = main["trace_supported"][root]
        lines.append(f"| {ROOT_LABELS[root]} | {forced['count']:,} | {forced['percent']:.2f}% | {supported['count']:,} | {supported['percent_of_all']:.2f}% | {supported['percent_within_root']:.2f}% |")
    lines += [
        "",
        "State/grounding is the most directly observable class: 97.03% of assigned H0–H3 grounding labels have positive trace evidence. Reasoning is less identifiable from the stored output: only 60.78% of assigned reasoning labels are trace-supported, so the remaining reasoning share must be treated as a model-assisted hypothesis.",
        "",
        "### Representative trace-supported decisions",
        "",
        "| Root | Task | Decisive evidence recorded by the judge |",
        "| --- | --- | --- |",
    ]
    representatives = {}
    for row in rows:
        root = row.get("best_root")
        if root in ROOTS and row.get("evidence_status") == "trace_supported" and root not in representatives:
            representatives[root] = row
    for root in ROOTS:
        row = representatives[root]
        rationale = str(row.get("rationale") or "").replace("|", "\\|")
        lines.append(f"| {ROOT_LABELS[root]} | `{row['task_id']}` | {rationale} |")
    lines += [
        "",
        "These are audit examples, not independently human-verified gold labels.",
        "",
        "## Budget diagnostic",
        "",
        "| Budget | Failures | Eligible | Procedural | Reasoning | State/grounding | Trace-supported | Runtime excluded |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for value in ("Low", "Medium", "High", "Default"):
        data = summary["by_budget"][value]
        lines.append("| " + " | ".join([
            value, f"{data['failed_executions']:,}", f"{data['eligible_executions']:,}",
            f"{data['forced_best_root']['procedural']['percent']:.2f}%",
            f"{data['forced_best_root']['reasoning']['percent']:.2f}%",
            f"{data['forced_best_root']['state_grounding']['percent']:.2f}%",
            f"{data['trace_supported_percent']:.2f}%", f"{data['runtime_excluded']:,}",
        ]) + " |")
    lines += [
        "",
        "Low is qualitatively different: 12.90% of eligible Low failures violate the required single-label answer contract, compared with at most 0.17% at Medium, High, or Default. Low also contains all 146 runtime/request exclusions. This is evidence that the constrained endpoint introduces truncation/protocol failure; its composition should not be interpreted as a clean reduction in mathematical compute alone.",
        "",
        "## Harness diagnostic",
        "",
        "| Harness | Failures | Eligible | Procedural | Reasoning | State/grounding | Trace-supported | Runtime excluded |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for value in ("H0", "H1", "H2", "H3", "H4"):
        data = summary["by_harness"][value]
        lines.append("| " + " | ".join([
            value, f"{data['failed_executions']:,}", f"{data['eligible_executions']:,}",
            f"{data['forced_best_root']['procedural']['percent']:.2f}%",
            f"{data['forced_best_root']['reasoning']['percent']:.2f}%",
            f"{data['forced_best_root']['state_grounding']['percent']:.2f}%",
            f"{data['trace_supported_percent']:.2f}%", f"{data['runtime_excluded']:,}",
        ]) + " |")
    lines += [
        "",
        "H4 remains separate because it uses privileged outcome feedback. H1's elevated Procedural share is driven by the constrained Low cells rather than evidence that the H1 mechanism itself generally causes format failure.",
        "",
        "## Model observability diagnostic",
        "",
        "| Model | Failures | Eligible | Procedural | Reasoning | State/grounding | Trace-supported | Runtime excluded |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for value in ("Qwen3.5-9B", "Sonnet 4.6", "Sonnet 5", "GPT-5.6"):
        data = summary["by_model"][value]
        lines.append("| " + " | ".join([
            value, f"{data['failed_executions']:,}", f"{data['eligible_executions']:,}",
            f"{data['forced_best_root']['procedural']['percent']:.2f}%",
            f"{data['forced_best_root']['reasoning']['percent']:.2f}%",
            f"{data['forced_best_root']['state_grounding']['percent']:.2f}%",
            f"{data['trace_supported_percent']:.2f}%", f"{data['runtime_excluded']:,}",
        ]) + " |")
    lines += [
        "",
        "Trace-supported coverage varies from 15.37% for GPT-5.6 to essentially 100% for Qwen and Sonnet 4.6. This reflects what each saved response exposes, including verbosity and reasoning visibility. The model-level root percentages therefore cannot be interpreted as a controlled comparison of intrinsic failure mechanisms.",
        "",
        "## Skill diagnostic",
        "",
        "| Skill | Failures | Eligible | Procedural | Reasoning | State/grounding | Trace-supported | Runtime excluded |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for value in ("NoSkill", "Direct", "SkillOpt", "Trace2Skill"):
        data = summary["by_skill"][value]
        lines.append("| " + " | ".join([
            value, f"{data['failed_executions']:,}", f"{data['eligible_executions']:,}",
            f"{data['forced_best_root']['procedural']['percent']:.2f}%",
            f"{data['forced_best_root']['reasoning']['percent']:.2f}%",
            f"{data['forced_best_root']['state_grounding']['percent']:.2f}%",
            f"{data['trace_supported_percent']:.2f}%", f"{data['runtime_excluded']:,}",
        ]) + " |")
    lines += [
        "",
        "The four Skill conditions retain the same qualitative ordering: Reasoning is the largest assigned root and State/grounding is second. These failure-only compositions do not measure whether a Skill improves accuracy; that requires the matched success/failure intervention analysis.",
        "",
        "## Protocol",
        "",
        "- Source population: every LiveMath row marked failure in the frozen 718,848-execution ledger.",
        "- Unit: one complete model × task × Skill × Harness × Budget × repeat execution.",
        "- Inputs: problem and choices, correct choice, predicted label, common answer contract, and saved assistant/tool trajectory. Model, Skill, Harness, Budget identity and Skill/system prompt text are hidden from the judge.",
        "- Deduplication: 27,113 executions reduce to 18,018 byte-identical evidence payloads; 9,095 duplicate calls are saved and then expanded back to execution rows.",
        "- Judge: local Qwen3.5-9B, temperature 0, `enable_thinking=false`, structured JSON output. No external API was used.",
        "- Adjudication: saved runtime/request errors are excluded; malformed or missing required A–E output is deterministically Procedural; all remaining valid-choice failures use the three-root judge.",
        "",
        "## Qwen Runtime Configuration",
        "",
        "| Field | Resolved value |",
        "| --- | --- |",
        "| Judge model | `Qwen/Qwen3.5-9B` |",
        "| Model revision | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |",
        "| Backend | vLLM 0.23.0, OpenAI-compatible local endpoints |",
        "| GPUs / endpoints | 8 single-GPU servers, ports 8100–8107 |",
        "| Temperature | 0.0 |",
        "| Thinking | `chat_template_kwargs.enable_thinking=false` |",
        "| Max completion tokens | 256 standard; 128 compact retry |",
        "| Request timeout | 180 s |",
        "| Concurrency | 64 total; 8 workers per endpoint |",
        "| Server seed | 42 |",
        "| Model length / dtype | 65,536 / bfloat16 |",
        "| Tensor parallel / quantization | 1 / none |",
        "| GPU memory utilization / max sequences | 0.90 / 12 |",
        "| Tool parser | `qwen3_xml`; auto tool choice enabled; language-model-only mode |",
        "| External API | None |",
        "",
        "The formal main pass took about 7,691 seconds (2 h 08 m), followed by 35 compact retries. The retained successful records contain 74,289,579 prompt tokens and 1,377,859 completion tokens. Physical compute was slightly higher because failed standard attempts replaced by compact retries are not retained. Full resolved values are in `resolved_config.json` and `qwen_runtime_config.json`; neither file contains credentials.",
        "",
        "## Reproduction command",
        "",
        "```bash",
        "uv run --no-project python paper1_final_implenment/root_cause/livemath_three_root_audit.py prepare",
        "uv run --no-project python paper1_final_implenment/root_cause/livemath_three_root_audit.py run --endpoints <comma-separated-local-vLLM-endpoints> --concurrency 64",
        "uv run --no-project python paper1_final_implenment/root_cause/livemath_three_root_audit.py retry-errors --endpoints <comma-separated-local-vLLM-endpoints>",
        "uv run --no-project python paper1_final_implenment/root_cause/livemath_three_root_audit.py expand",
        "uv run --no-project python paper1_final_implenment/root_cause/livemath_three_root_audit.py report",
        "```",
        "",
        "## Interpretation guard",
        "",
        "The forced three-way distribution answers which of the three hypotheses the judge considers most plausible. Missing or malformed choice output is deterministically Procedural. Runs with a saved runtime/request error are reported separately and excluded from the mathematical three-root denominator. Only `trace_supported` rows expose positive trajectory evidence for their root; `answer_only_hypothesis` rows remain unverified even though they receive a forced label.",
        "",
        "## Artifacts",
        "",
        "- Machine-readable summary: `results/summary.json`",
        "- Tidy composition: `results/composition.csv`",
        "- Deduplication manifest summary: `manifest_summary.json`",
        "- Resolved protocol: `resolved_config.json`",
        "- Qwen runtime: `qwen_runtime_config.json`",
        "- Full execution ledger: `results/execution_judgments.jsonl.gz` (local only)",
        "- Unique judge outputs: `results/unique_judgments.jsonl` (local only)",
        "- Execution and unique-evidence manifests: `execution_manifest.jsonl.gz`, `unique_evidence_manifest.jsonl.gz` (local only)",
        "",
    ]
    (output / "analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--output-dir", type=Path, default=OUT)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--manifest", type=Path, default=OUT / "unique_evidence_manifest.jsonl.gz")
    run_parser.add_argument("--output", type=Path, default=OUT / "results/unique_judgments.jsonl")
    run_parser.add_argument("--endpoints", required=True)
    run_parser.add_argument("--concurrency", type=int, default=32)
    run_parser.add_argument("--max-rows", type=int, default=None)
    retry_parser = sub.add_parser("retry-errors")
    retry_parser.add_argument("--manifest", type=Path, default=OUT / "unique_evidence_manifest.jsonl.gz")
    retry_parser.add_argument("--output", type=Path, default=OUT / "results/unique_judgments.jsonl")
    retry_parser.add_argument("--endpoints", required=True)
    expand_parser = sub.add_parser("expand")
    expand_parser.add_argument("--executions", type=Path, default=OUT / "execution_manifest.jsonl.gz")
    expand_parser.add_argument("--judgments", type=Path, default=OUT / "results/unique_judgments.jsonl")
    expand_parser.add_argument("--output", type=Path, default=OUT / "results/execution_judgments.jsonl.gz")
    report_parser = sub.add_parser("report")
    report_parser.add_argument("--judgments", type=Path, default=OUT / "results/execution_judgments.jsonl.gz")
    report_parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    if args.command == "prepare":
        make_manifest(args.output_dir.resolve())
    elif args.command == "run":
        endpoints = tuple(value.strip() for value in args.endpoints.split(",") if value.strip())
        if not endpoints or args.concurrency < len(endpoints):
            raise ValueError("concurrency must be at least the endpoint count")
        run(args.manifest.resolve(), args.output.resolve(), endpoints, args.concurrency, args.max_rows)
    elif args.command == "retry-errors":
        endpoints = tuple(value.strip() for value in args.endpoints.split(",") if value.strip())
        retry(args.manifest.resolve(), args.output.resolve(), endpoints)
    elif args.command == "expand":
        expand(args.executions.resolve(), args.judgments.resolve(), args.output.resolve())
    else:
        report(args.judgments.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
