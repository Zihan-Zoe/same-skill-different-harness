#!/usr/bin/env python3
"""Export every Paper 1 execution and all available root-cause layers to JSON.

The output is a single standard JSON object with a streamed ``records`` array.
It deliberately preserves strict evidence, probable inference, sampled
AgentRx-style judgments, and the exhaustive LiveMath three-root audit as
separate layers. Later model-assisted labels never overwrite strict evidence.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "iclr_paper/eval/20260919/agentrx_full/results/root_cause_annotations.jsonl.gz"
PROBABLE = REPO / "iclr_paper/eval/20260919/root_cause_audit_v4/results/probable_root_annotations.jsonl.gz"
STRATIFIED = REPO / "iclr_paper/eval/20260920/agentrx_stratified/results/judgments.jsonl"
LIVEMATH = REPO / "iclr_paper/eval/20260920/livemath_three_root_audit/results/execution_judgments.jsonl.gz"
OUTPUT = REPO / "iclr_paper/paper1_senior_researcher_20260912/report/data/all_sample_root_cause_data.json"

CORE = (
    "execution_id",
    "benchmark",
    "model",
    "task_id",
    "skill",
    "harness",
    "budget",
    "repeat",
    "score",
    "source",
    "observed_outcome",
)

BASE_ROOT_FIELDS = (
    "primary_root",
    "root_tier",
    "provisional_root",
    "candidate_roots",
    "critical_step",
    "evidence_paths",
    "ir_steps",
    "coverage",
    "violation_kinds",
    "attribution_reason",
    "v3_confirmed_root",
    "direct_vs_v3_disagreement",
)

PROBABLE_FIELDS = (
    "strict_root",
    "strict_root_status",
    "probable_primary_root",
    "secondary_possible_roots",
    "historical_secondary_candidates",
    "inference_tier",
    "decision_rule",
    "evaluation_validity",
    "observable_mode",
    "supplementary_cue_inspected",
)

STRATIFIED_FIELDS = (
    "paper1_root",
    "agentrx_case_id",
    "critical_step",
    "judge_reason",
    "judge_mode",
    "failure_signature",
    "stratum_id",
    "stratum_population",
    "stratum_sample_n",
    "inclusion_probability",
    "sampling_weight",
    "v3_root",
    "trajectory_truncated_for_fallback",
    "ir_steps",
    "coverage",
    "violation_kinds",
    "evaluator_evidence",
    "error",
)

LIVEMATH_FIELDS = (
    "best_root",
    "evidence_status",
    "decisive_step",
    "rationale",
    "judge_mode",
    "attribution_rule",
    "runtime_error_present",
    "valid_predicted_label",
    "valid_answer_contract",
    "evidence_hash",
    "shared_evidence_group_size",
    "ir_steps",
    "coverage",
    "error",
)


def rows(path: Path) -> Iterable[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def select(row: dict, fields: tuple[str, ...]) -> dict:
    return {field: row.get(field) for field in fields}


def index(path: Path, fields: tuple[str, ...]) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for row in rows(path):
        execution_id = row["execution_id"]
        if execution_id in result:
            raise RuntimeError(f"duplicate execution_id in {path}: {execution_id}")
        result[execution_id] = select(row, fields)
    return result


def normalized_counter(counter: Counter) -> dict[str, int]:
    return {str(key): value for key, value in sorted(counter.items(), key=lambda item: str(item[0]))}


def nested_counter(counter: dict[str, Counter]) -> dict[str, dict[str, int]]:
    return {key: normalized_counter(value) for key, value in sorted(counter.items())}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(output: Path) -> dict:
    for source in (BASE, PROBABLE, STRATIFIED, LIVEMATH):
        if not source.is_file():
            raise FileNotFoundError(source)

    probable = index(PROBABLE, PROBABLE_FIELDS)
    stratified = index(STRATIFIED, STRATIFIED_FIELDS)
    livemath = index(LIVEMATH, LIVEMATH_FIELDS)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()

    seen: set[str] = set()
    outcomes = Counter()
    benchmark_rows = Counter()
    benchmark_failures = Counter()
    strict_tiers = Counter()
    strict_roots = Counter()
    probable_tiers = Counter()
    probable_roots = Counter()
    stratified_roots = Counter()
    livemath_roots = Counter()
    livemath_status = Counter()
    by_benchmark_strict: dict[str, Counter] = defaultdict(Counter)
    record_count = 0

    header = {
        "schema_version": "1.0",
        "title": "Paper 1 all-sample root-cause data",
        "generation": "deterministic export from the four frozen source ledgers listed below",
        "unit": "one model × task × skill × harness × budget × repeat execution",
        "layer_policy": "Layers are preserved separately. Model-assisted or benchmark-specific labels do not overwrite strict evidence.",
        "root_cause_layers": {
            "strict_evidence": "Full nine-benchmark AgentRx-style deterministic/v3 evidence inventory; success rows are not_applicable.",
            "probable_inference": "V4 probable root for failed executions; includes evidence-backed and heuristic tiers.",
            "stratified_agentrx_judge": "AgentRx-style local Qwen judgment for the 8,000-row stratified sample only; model-assisted, not human gold.",
            "livemath_three_root": "Exhaustive LiveMath failed-execution audit restricted to Procedural, Reasoning, and State/grounding; runtime failures are excluded within this layer.",
        },
        "source_files": {
            "strict_evidence": str(BASE.relative_to(REPO)),
            "probable_inference": str(PROBABLE.relative_to(REPO)),
            "stratified_agentrx_judge": str(STRATIFIED.relative_to(REPO)),
            "livemath_three_root": str(LIVEMATH.relative_to(REPO)),
        },
        "records": None,
    }

    with temporary.open("w", encoding="utf-8") as target:
        prefix = json.dumps({key: value for key, value in header.items() if key != "records"}, ensure_ascii=False, separators=(",", ":"))
        target.write(prefix[:-1] + ',"records":[')
        first = True
        for base in rows(BASE):
            execution_id = base["execution_id"]
            if execution_id in seen:
                raise RuntimeError(f"duplicate execution_id in base ledger: {execution_id}")
            seen.add(execution_id)
            record_count += 1
            outcome = base["observed_outcome"]
            benchmark = base["benchmark"]
            strict = select(base, BASE_ROOT_FIELDS)
            record = {
                **select(base, CORE),
                "root_cause": {
                    "strict_evidence": strict,
                    "probable_inference": probable.get(execution_id),
                    "stratified_agentrx_judge": stratified.get(execution_id),
                    "livemath_three_root": livemath.get(execution_id),
                },
            }
            if first:
                first = False
            else:
                target.write(",")
            target.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))

            outcomes[outcome] += 1
            benchmark_rows[benchmark] += 1
            if outcome == "failure":
                benchmark_failures[benchmark] += 1
            strict_tiers[str(strict.get("root_tier"))] += 1
            strict_root = strict.get("primary_root") or strict.get("provisional_root") or "undetermined_or_not_applicable"
            strict_roots[str(strict_root)] += 1
            by_benchmark_strict[benchmark][str(strict_root)] += 1
            probable_row = probable.get(execution_id)
            if probable_row is not None:
                probable_tiers[str(probable_row.get("inference_tier"))] += 1
                probable_roots[str(probable_row.get("probable_primary_root") or "undetermined")] += 1
            stratified_row = stratified.get(execution_id)
            if stratified_row is not None:
                stratified_roots[str(stratified_row.get("paper1_root") or "undetermined")] += 1
            live_row = livemath.get(execution_id)
            if live_row is not None:
                livemath_roots[str(live_row.get("best_root") or "runtime_excluded")] += 1
                livemath_status[str(live_row.get("evidence_status"))] += 1

            if record_count % 50_000 == 0:
                print(json.dumps({"written": record_count, "output_bytes": target.tell()}), flush=True)

        missing_probable = set(probable) - seen
        missing_stratified = set(stratified) - seen
        missing_livemath = set(livemath) - seen
        if missing_probable or missing_stratified or missing_livemath:
            raise RuntimeError(
                "extension layer contains unknown execution IDs: "
                f"probable={len(missing_probable)}, stratified={len(missing_stratified)}, livemath={len(missing_livemath)}"
            )

        summary = {
            "total_records": record_count,
            "unique_execution_ids": len(seen),
            "outcomes": normalized_counter(outcomes),
            "benchmark_records": normalized_counter(benchmark_rows),
            "benchmark_failures": normalized_counter(benchmark_failures),
            "layer_coverage": {
                "strict_evidence": record_count,
                "probable_inference": len(probable),
                "stratified_agentrx_judge": len(stratified),
                "livemath_three_root": len(livemath),
            },
            "strict_root_tiers": normalized_counter(strict_tiers),
            "strict_root_distribution": normalized_counter(strict_roots),
            "strict_root_distribution_by_benchmark": nested_counter(by_benchmark_strict),
            "probable_inference_tiers": normalized_counter(probable_tiers),
            "probable_root_distribution": normalized_counter(probable_roots),
            "stratified_judge_distribution": normalized_counter(stratified_roots),
            "livemath_three_root_distribution": normalized_counter(livemath_roots),
            "livemath_evidence_status": normalized_counter(livemath_status),
        }
        target.write('],"summary":')
        target.write(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
        target.write("}\n")
        target.flush()
        os.fsync(target.fileno())

    temporary.replace(output)
    result = {
        "output": str(output),
        "bytes": output.stat().st_size,
        "sha256": file_sha256(output),
        **summary,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    export(args.output.resolve())


if __name__ == "__main__":
    main()
