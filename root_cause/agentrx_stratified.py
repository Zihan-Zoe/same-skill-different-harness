"""Stratified, resumable local AgentRx judge study for unresolved Paper 1 runs.

This deliberately runs only the pinned AgentRx *judge stage*.  Paper 1's
deterministic trace normalizer and violation records are supplied as context.
It never overwrites the v3 evidence labels.  The sample manifest, row output,
and audit queue are local research data; compact summaries are reviewable.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agentrx_local_pilot import configure_agentrx, set_thread_local_endpoint
from pipeline import REPO, ROOTS, check, normalize, upstream_validator


SOURCE = REPO / "iclr_paper/eval/20260919/agentrx_full/results/root_cause_annotations.jsonl.gz"
OUT = REPO / "iclr_paper/eval/20260920/agentrx_stratified"
QUOTAS = {"Hotpot FullWiki": 3000, "Hotpot Context": 1700,
          "LiveMath": 1650, "SQuAD": 1650}
SEED = 42
ENDPOINTS = tuple(f"http://127.0.0.1:{port}/v1" for port in range(8100, 8108))
REFERENCE_FILES = {
    "Hotpot FullWiki": REPO / "data/hotpotqa_paper1_train70_methodval20_harnessval15_test300/fullwiki/test/items.json",
    "Hotpot Context": REPO / "data/hotpotqa_paper1_train70_methodval20_harnessval15_test300/context/test/items.json",
    "SQuAD": REPO / "data/squad_v1_1_paper1_train70_methodval20_harnessval15_test300/test/items.json",
    "LiveMath": REPO / "data/livemathematicianbench_skillopt_val10_ch8_split/test/items.json",
    "Spreadsheet": REPO / "data/spreadsheetbench_split/test/items.json",
    "SimpleQA": REPO / "data/simpleqa_paper1_train70_methodval20_harnessval15_test300/test/items.json",
}


def signature(row: dict) -> str:
    kinds = row.get("violation_kinds") or {}
    violations = "|".join(f"{key}:{value}" for key, value in sorted(kinds.items()))
    steps = int(row.get("ir_steps") or 0)
    bucket = "1-3" if steps <= 3 else "4-7" if steps <= 7 else "8-15" if steps <= 15 else "16+"
    visible = "conversation" if (row.get("coverage") or {}).get("conversation_available") else "answer_only"
    return f"{violations or 'no_logged_violation'}::{bucket}::{visible}"


def stratum(row: dict) -> tuple[str, ...]:
    return tuple(str(row.get(key)) for key in
                 ("benchmark", "model", "skill", "harness", "budget")) + (signature(row),)


def stable_key(execution_id: str, seed: int = SEED) -> str:
    return hashlib.sha256(f"{seed}:{execution_id}".encode()).hexdigest()


def allocate(sizes: dict[tuple[str, ...], int], quota: int) -> dict[tuple[str, ...], int]:
    """Give every nonempty stratum one case, then capped Hamilton allocation."""
    if quota < len(sizes):
        raise ValueError(f"quota {quota} cannot cover {len(sizes)} nonempty strata")
    take = {key: 1 for key in sizes}
    remaining = quota - len(take)
    while remaining:
        capacity = {key: sizes[key] - take[key] for key in sizes if sizes[key] > take[key]}
        if not capacity:
            break
        total = sum(capacity.values())
        exact = {key: remaining * value / total for key, value in capacity.items()}
        additions = {key: min(capacity[key], int(math.floor(exact[key]))) for key in capacity}
        used = sum(additions.values())
        for key, value in additions.items():
            take[key] += value
        remaining -= used
        if not remaining:
            break
        order = sorted(capacity, key=lambda key: (exact[key] - math.floor(exact[key]), stable_key("|".join(key))),
                       reverse=True)
        progressed = False
        for key in order:
            if remaining == 0:
                break
            if take[key] < sizes[key]:
                take[key] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    if sum(take.values()) != min(quota, sum(sizes.values())):
        raise AssertionError("allocation does not meet quota")
    return take


def make_sample(output: Path) -> None:
    groups: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    with gzip.open(SOURCE, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("root_tier") not in {"candidate_only", "undetermined"}:
                continue
            if row["benchmark"] not in QUOTAS:
                continue
            groups[stratum(row)].append(row)
    selected: list[dict] = []
    audit: dict[str, Any] = {"population": 0, "sample": 0, "by_benchmark": {}, "strata": 0}
    for benchmark, quota in QUOTAS.items():
        subset = {key: len(rows) for key, rows in groups.items() if key[0] == benchmark}
        take = allocate(subset, quota)
        bench_selected = 0
        for key, count in take.items():
            population = len(groups[key])
            chosen = sorted(groups[key], key=lambda row: stable_key(row["execution_id"]))[:count]
            for row in chosen:
                row = dict(row)
                row.update({"failure_signature": key[-1], "stratum_id": hashlib.sha256("|".join(key).encode()).hexdigest()[:16],
                            "stratum_population": population, "stratum_sample_n": count,
                            "inclusion_probability": count / population,
                            "sampling_weight": population / count})
                selected.append(row)
            bench_selected += count
        population_n = sum(subset.values())
        audit["by_benchmark"][benchmark] = {"population": population_n, "sample": bench_selected,
                                               "strata": len(subset)}
        audit["population"] += population_n
        audit["sample"] += bench_selected
        audit["strata"] += len(subset)
    selected.sort(key=lambda row: stable_key(row["execution_id"], SEED + 1))
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "sample_manifest.jsonl.gz"
    with gzip.open(manifest, "wt", compresslevel=5) as target:
        for row in selected:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    audit.update({"seed": SEED, "quotas": QUOTAS, "source": str(SOURCE.relative_to(REPO)),
                  "manifest": str(manifest.relative_to(REPO)),
                  "design": "one per nonempty stratum plus capped proportional allocation; deterministic hash sample",
                  "stratum_fields": ["benchmark", "model", "skill", "harness", "budget", "failure_signature"]})
    (output / "sampling_summary.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


def make_calibration_sample(output: Path, per_benchmark: int = 100) -> None:
    """Sample existing v3 evidence labels as an automated agreement anchor."""
    groups: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    with gzip.open(SOURCE, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("benchmark") not in QUOTAS or row.get("v3_confirmed_root") not in ROOTS:
                continue
            key = (row["benchmark"], row["v3_confirmed_root"], str(row.get("model")),
                   str(row.get("harness")))
            groups[key].append(row)
    selected = []
    summary = {"purpose": "automated agreement anchor; v3 evidence labels are not human gold",
               "per_benchmark_target": per_benchmark, "by_benchmark": {}}
    for benchmark in QUOTAS:
        sizes = {key: len(values) for key, values in groups.items() if key[0] == benchmark}
        take = allocate(sizes, min(per_benchmark, sum(sizes.values())))
        for key, count in take.items():
            population = len(groups[key])
            for row in sorted(groups[key], key=lambda value: stable_key("cal:" + value["execution_id"]))[:count]:
                row = dict(row)
                row.update({"failure_signature": "v3_evidence_anchor",
                            "stratum_id": hashlib.sha256("|".join(key).encode()).hexdigest()[:16],
                            "stratum_population": population, "stratum_sample_n": count,
                            "inclusion_probability": count / population,
                            "sampling_weight": population / count})
                selected.append(row)
        summary["by_benchmark"][benchmark] = {"population": sum(sizes.values()),
                                               "sample": sum(take.values()), "strata": len(sizes)}
    selected.sort(key=lambda row: stable_key("cal-order:" + row["execution_id"]))
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "calibration_manifest.jsonl.gz"
    with gzip.open(manifest, "wt", compresslevel=5) as target:
        for row in selected:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary.update({"sample": len(selected), "seed": SEED,
                    "stratum_fields": ["benchmark", "v3_confirmed_root", "model", "harness"],
                    "manifest": str(manifest.relative_to(REPO))})
    (output / "calibration_sampling_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def load_manifest(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def completed_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    done = set()
    with path.open() as stream:
        for line in stream:
            try:
                done.add(json.loads(line)["execution_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


_thread = threading.local()
_upstream = None
_upstream_lock = threading.Lock()
_reference_indices = None
_reference_lock = threading.Lock()


def configured_upstream():
    global _upstream
    if _upstream is None:
        with _upstream_lock:
            if _upstream is None:
                _upstream = configure_agentrx()
    return _upstream


def reference_indices() -> dict[str, dict[str, dict]]:
    global _reference_indices
    if _reference_indices is None:
        with _reference_lock:
            if _reference_indices is None:
                built = {}
                for benchmark, path in REFERENCE_FILES.items():
                    items = json.loads(path.read_text())
                    built[benchmark] = {str(item["id"]): item for item in items}
                _reference_indices = built
    return _reference_indices


def _answer_normalize(value: object) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold())
    words = [word for word in text.split() if word not in {"a", "an", "the"}]
    return " ".join(words)


def evaluation_evidence(row: dict, raw: dict, violations: list[dict]) -> dict:
    benchmark = row["benchmark"]
    task_id = str(row["task_id"])
    item = reference_indices()[benchmark].get(task_id)
    if item is None:
        raise KeyError(f"reference item missing for {benchmark} {task_id}")
    if benchmark == "LiveMath":
        reference = item.get("correct_choice") or {}
        predicted = {"label": raw.get("predicted_label"), "response": raw.get("response")}
        metrics = {key: raw.get(key) for key in ("hard", "soft", "error") if key in raw}
        predicted_label = str(raw.get("predicted_label") or "").strip().upper()
        reference_label = str(reference.get("label") or "").strip().upper()
        if predicted_label and predicted_label in {"A", "B", "C", "D", "E"}:
            answer_relation = "label_match" if predicted_label == reference_label else "valid_label_semantic_mismatch"
            contract_possible = predicted_label == reference_label and not bool(raw.get("hard"))
        else:
            answer_relation, contract_possible = "missing_or_invalid_label", True
    elif benchmark == "Spreadsheet":
        reference = {"instruction": item.get("instruction"),
                     "instruction_type": item.get("instruction_type"),
                     "answer_position": item.get("answer_position")}
        predicted = {"cases": (raw.get("cases") or [])[:3], "error": raw.get("error")}
        metrics = {key: raw.get(key) for key in ("hard", "soft", "error") if key in raw}
        answer_relation = "artifact_task_no_exact_answer"
        contract_possible = False
    elif benchmark == "SimpleQA":
        reference = item.get("answer")
        predicted = raw.get("answer")
        metrics = {"source_score": row.get("score"),
                   "raw_grade": raw.get("grade"),
                   "grading_status": raw.get("grading_status")}
        prediction_norm, reference_norm = _answer_normalize(predicted), _answer_normalize(reference)
        if prediction_norm == reference_norm and prediction_norm:
            answer_relation = "normalized_match"
        elif reference_norm and reference_norm in prediction_norm:
            answer_relation = "reference_contained_in_prediction"
        elif prediction_norm and prediction_norm in reference_norm:
            answer_relation = "prediction_contained_in_reference"
        else:
            answer_relation = "semantic_mismatch_or_no_overlap"
        contract_possible = answer_relation != "semantic_mismatch_or_no_overlap" or not prediction_norm
    elif benchmark == "SQuAD":
        reference = {"canonical_answer": item.get("canonical_answer"),
                     "accepted_answers": [answer.get("text") for answer in item.get("answers", [])]}
        predicted = raw.get("answer")
        metrics = {key: raw.get(key) for key in ("exact_match", "f1", "error") if key in raw}
        accepted = [str(answer.get("text") or "") for answer in item.get("answers", [])]
        prediction_norm = _answer_normalize(predicted)
        accepted_norms = [_answer_normalize(answer) for answer in accepted]
        if prediction_norm and prediction_norm in accepted_norms:
            answer_relation = "normalized_match"
        elif prediction_norm and any(answer and answer in prediction_norm for answer in accepted_norms):
            answer_relation = "reference_contained_in_prediction"
        elif prediction_norm and any(prediction_norm in answer for answer in accepted_norms):
            answer_relation = "prediction_contained_in_reference"
        else:
            answer_relation = "semantic_mismatch_or_no_overlap"
        contract_possible = answer_relation != "semantic_mismatch_or_no_overlap" or not prediction_norm
    else:
        reference = item.get("answer")
        predicted = raw.get("answer")
        metrics = {key: raw.get(key) for key in ("exact_match", "f1", "error") if key in raw}
        prediction_norm, reference_norm = _answer_normalize(predicted), _answer_normalize(reference)
        if prediction_norm == reference_norm and prediction_norm:
            answer_relation = "normalized_match"
        elif reference_norm and reference_norm in prediction_norm:
            answer_relation = "reference_contained_in_prediction"
        elif prediction_norm and prediction_norm in reference_norm:
            answer_relation = "prediction_contained_in_reference"
        else:
            answer_relation = "semantic_mismatch_or_no_overlap"
        contract_possible = answer_relation != "semantic_mismatch_or_no_overlap" or not prediction_norm
    if any(v.get("candidate_root") == "evaluation_answer_contract" for v in violations):
        contract_possible = True
    # Evidence-admissibility mask.  Context QA and LiveMath provide the facts or
    # theorem needed to answer, so a wrong answer cannot be attributed to
    # unavailable factual recall.  Tool failure requires a logged tool/runtime
    # signal, and abstention requires an explicit refusal/abstention string.
    allowed_cases = {1, 2, 4, 5, 9}
    if benchmark in {"Hotpot FullWiki", "SimpleQA"}:
        allowed_cases.add(6)
    if any(v.get("candidate_root") == "execution_tool" for v in violations):
        allowed_cases.add(3)
    if benchmark == "Spreadsheet" and any(case.get("exec_ok") is False for case in raw.get("cases") or []):
        allowed_cases.add(3)
    prediction_text = json.dumps(predicted, ensure_ascii=False) if isinstance(predicted, dict) else str(predicted or "")
    if re.search(r"\b(cannot answer|can't answer|unable to answer|insufficient information|abstain|refuse)\b",
                 prediction_text, re.I):
        allowed_cases.add(7)
    if contract_possible:
        allowed_cases.add(8)
    allowed_cases = sorted(allowed_cases)
    return {
        "observed_failure_score": row.get("score"),
        "prediction": predicted,
        "reference": reference,
        "benchmark_metrics": metrics,
        "answer_relation": answer_relation,
        "output_contract_failure_is_eligible": contract_possible,
        "allowed_failure_cases": allowed_cases,
        "admissibility_policy": (
            "Factual recall is eligible only for open-retrieval FullWiki; Execution/tool requires logged "
            "execution evidence; Abstention requires explicit abstention; output contract requires visible "
            "format/span eligibility; Undetermined is always eligible."
        ),
        "reference_provenance": str(REFERENCE_FILES[benchmark].relative_to(REPO)),
        "audit_guidance": [
            "Use the reference only to establish what outcome was expected.",
            "A semantic mismatch with the reference is not by itself an Evaluation/answer contract failure.",
            "Category 8 is only a visible schema, envelope, format, or extraction-span defect. A valid output with the wrong semantic answer must not be category 8.",
            "Assign Reasoning/planning, State/grounding, Factual knowledge/recall, or another causal class only when the saved trajectory provides positive evidence for it.",
            "If the trajectory establishes that the answer is wrong but does not expose a unique earliest decisive cause, choose category 9 Undetermined.",
        ],
    }


def judge_for(endpoint: str, compact: bool = False):
    cache = getattr(_thread, "judges", None)
    if cache is None:
        cache = _thread.judges = {}
    key = (endpoint, compact)
    if key not in cache:
        set_thread_local_endpoint(endpoint, compact=compact)
        upstream = configured_upstream()
        cls = upstream.get_llm_judge_class()
        judge = cls(api_version="local", model_name="local", model_version="local", deployment_name="local")
        cache[key] = judge
    return cache[key]


def compact_trajectory(steps: list[dict], total_chars: int = 180_000) -> tuple[list[dict], bool]:
    """Bound pathological saved contexts while preserving step indices and ends."""
    current = sum(len(str(sub.get("content") or "")) for step in steps for sub in step.get("substeps", []))
    if current <= total_chars:
        return steps, False
    substeps = sum(max(1, len(step.get("substeps", []))) for step in steps) or 1
    cap = max(2_000, total_chars // substeps)
    trimmed = json.loads(json.dumps(steps, ensure_ascii=False))
    for step in trimmed:
        for sub in step.get("substeps", []):
            content = str(sub.get("content") or "")
            if len(content) > cap:
                half = (cap - 80) // 2
                sub["content"] = content[:half] + "\n...[compact fallback truncation]...\n" + content[-half:]
    return trimmed, True


def run_one(row: dict, endpoint: str, validate_ir: Any, compact: bool = False) -> dict:
    started = time.time()
    source = REPO / row["source"]
    raw = json.loads(source.read_text())
    ir, coverage = normalize(row, raw, source)
    validate_ir(ir)
    violations = check(row, raw, source, ir)
    evaluator = evaluation_evidence(row, raw, violations)
    trajectory, truncated = compact_trajectory(ir["steps"]) if compact else (ir["steps"], False)
    judge = judge_for(endpoint, compact=compact)
    judge.set_allowed_cases(evaluator["allowed_failure_cases"])
    context = json.dumps({"observed_violations": violations,
                          "posthoc_evaluator_evidence": evaluator}, ensure_ascii=False)
    base = {key: row.get(key) for key in ("execution_id", "benchmark", "model", "task_id", "skill",
                                            "harness", "budget", "repeat", "score", "source",
                                            "failure_signature", "stratum_id", "stratum_population",
                                            "stratum_sample_n", "inclusion_probability", "sampling_weight")}
    try:
        result = judge.judge_response(row["execution_id"], trajectory, invariants_violation_context=context)
        case = int(result.failure_case.value)
        return {**base, "paper1_root": ROOTS[case - 1] if 1 <= case <= 8 else "undetermined",
                "agentrx_case_id": case, "critical_step": result.step_number,
                "judge_reason": result.description, "judge_usage": judge.last_usage,
                "endpoint": endpoint, "ir_steps": len(ir["steps"]), "coverage": coverage,
                "violation_kinds": dict(Counter(v["kind"] for v in violations)),
                "evaluator_evidence": evaluator,
                "v3_root": row.get("v3_confirmed_root"), "error": None,
                "judge_mode": "compact_fallback" if compact else "standard",
                "trajectory_truncated_for_fallback": truncated,
                "elapsed_seconds": round(time.time() - started, 4)}
    except Exception as exc:
        return {**base, "paper1_root": "undetermined", "agentrx_case_id": None,
                "critical_step": None, "judge_reason": None,
                "judge_usage": getattr(judge, "last_usage", {}), "endpoint": endpoint,
                "ir_steps": len(ir["steps"]), "coverage": coverage,
                "violation_kinds": dict(Counter(v["kind"] for v in violations)),
                "evaluator_evidence": evaluator,
                "v3_root": row.get("v3_confirmed_root"),
                "judge_mode": "compact_fallback" if compact else "standard",
                "trajectory_truncated_for_fallback": truncated,
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_seconds": round(time.time() - started, 4)}


def run_sample(manifest: Path, output: Path, endpoints: tuple[str, ...], concurrency: int,
               max_rows: int | None) -> None:
    rows = load_manifest(manifest)
    if max_rows is not None:
        rows = rows[:max_rows]
    output.parent.mkdir(parents=True, exist_ok=True)
    done = completed_ids(output)
    rows = [row for row in rows if row["execution_id"] not in done]
    validate_ir = upstream_validator()
    lock = threading.Lock()
    counters = Counter(done=len(done), pending=len(rows))
    started = time.time()

    def task(index_row: tuple[int, dict]) -> dict:
        index, row = index_row
        endpoint = endpoints[index % len(endpoints)]
        return run_one(row, endpoint, validate_ir)

    with output.open("a", buffering=1) as target, futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = {pool.submit(task, item): item[1]["execution_id"] for item in enumerate(rows)}
        for future in futures.as_completed(pending):
            record = future.result()
            with lock:
                target.write(json.dumps(record, ensure_ascii=False) + "\n")
                target.flush()
                counters["completed"] += 1
                counters["errors"] += bool(record["error"])
                if counters["completed"] % 25 == 0 or counters["completed"] == len(rows):
                    elapsed = time.time() - started
                    rate = counters["completed"] / elapsed
                    eta = (len(rows) - counters["completed"]) / rate if rate else 0
                    print(json.dumps({"completed": counters["completed"], "total_this_run": len(rows),
                                      "errors": counters["errors"], "rate_per_second": round(rate, 4),
                                      "eta_seconds": round(eta)}, ensure_ascii=False), flush=True)


def retry_errors(manifest: Path, output: Path, endpoints: tuple[str, ...]) -> None:
    rows = load_manifest(manifest)
    manifest_by_id = {row["execution_id"]: row for row in rows}
    records = []
    with output.open() as stream:
        records = [json.loads(line) for line in stream]
    error_indices = [index for index, row in enumerate(records) if row.get("error")]
    validate_ir = upstream_validator()
    history = output.with_name("compact_retry_history.jsonl")
    with history.open("a") as log:
        for sequence, index in enumerate(error_indices):
            old = records[index]
            source = manifest_by_id[old["execution_id"]]
            new = run_one(source, endpoints[sequence % len(endpoints)], validate_ir, compact=True)
            log.write(json.dumps({"before": old, "after": new}, ensure_ascii=False) + "\n")
            records[index] = new
            print(json.dumps({"retried": sequence + 1, "total": len(error_indices),
                              "execution_id": new["execution_id"], "error": new["error"]}), flush=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w") as target:
        for row in records:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample")
    sample.add_argument("--output-dir", type=Path, default=OUT)
    calibration = sub.add_parser("sample-calibration")
    calibration.add_argument("--output-dir", type=Path, default=OUT)
    calibration.add_argument("--per-benchmark", type=int, default=100)
    run = sub.add_parser("run")
    run.add_argument("--manifest", type=Path, default=OUT / "sample_manifest.jsonl.gz")
    run.add_argument("--output", type=Path, default=OUT / "results/judgments.jsonl")
    run.add_argument("--endpoints", default=",".join(ENDPOINTS))
    run.add_argument("--concurrency", type=int, default=32)
    run.add_argument("--max-rows", type=int, default=None)
    retry = sub.add_parser("retry-errors")
    retry.add_argument("--manifest", type=Path, default=OUT / "sample_manifest.jsonl.gz")
    retry.add_argument("--output", type=Path, default=OUT / "results/judgments.jsonl")
    retry.add_argument("--endpoints", default=",".join(ENDPOINTS))
    args = parser.parse_args()
    if args.command == "sample":
        make_sample(args.output_dir.resolve())
    elif args.command == "sample-calibration":
        make_calibration_sample(args.output_dir.resolve(), args.per_benchmark)
    elif args.command == "run":
        endpoints = tuple(value.strip() for value in args.endpoints.split(",") if value.strip())
        if not endpoints or args.concurrency < len(endpoints):
            raise ValueError("concurrency must be at least the number of endpoints")
        run_sample(args.manifest.resolve(), args.output.resolve(), endpoints, args.concurrency, args.max_rows)
    else:
        endpoints = tuple(value.strip() for value in args.endpoints.split(",") if value.strip())
        if not endpoints:
            raise ValueError("at least one endpoint is required")
        retry_errors(args.manifest.resolve(), args.output.resolve(), endpoints)


if __name__ == "__main__":
    main()
