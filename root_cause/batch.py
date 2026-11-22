"""Stream the frozen nine-benchmark execution ledger through the root-cause adapters.

This is deterministic evidence triage, not a semantic or human adjudication.
The large row-level output is local-only; the small aggregate and report are
reviewable Git artifacts. Successful executions have no failure root.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from pipeline import REPO, ROOTS, attribute, check, normalize, sha256, upstream_validator


LEDGER = REPO / "iclr_paper/eval/20260919/root_cause_audit_v3/results/row_annotations.jsonl.gz"
DEFAULT_OUTPUT = REPO / "iclr_paper/eval/20260919/agentrx_full/results"
BENCHMARKS = frozenset({
    "Amazon", "BigCode", "Hotpot Context", "Hotpot FullWiki", "LiveMath",
    "SQuAD", "SimpleQA", "Spreadsheet", "UCSB SOP",
})


def _record(row: dict, validate_ir: object) -> dict:
    base = {key: row.get(key) for key in (
        "execution_id", "benchmark", "model", "task_id", "skill", "harness",
        "budget", "repeat", "score", "source", "observed_outcome",
    )}
    if row["observed_outcome"] != "failure":
        return {**base, "primary_root": None, "root_tier": "not_applicable",
                "provisional_root": None, "candidate_roots": [], "critical_step": None,
                "evidence_paths": [], "ir_steps": None, "coverage": None}
    source = REPO / row["source"]
    if not source.is_file():
        raise FileNotFoundError(source)
    raw = json.loads(source.read_text())
    ir, coverage = normalize(row, raw, source)
    validate_ir(ir)
    violations = check(row, raw, source, ir)
    attribution = attribute(row, violations)
    direct_root = attribution["top_level_root"]
    legacy_root = row.get("confirmed_root")
    if direct_root:
        primary_root, tier = direct_root, "localized_direct"
        evidence_paths = [v["evidence_path"] for v in violations
                          if v["candidate_root"] == direct_root and
                          v["kind"] in {"resource_cap", "task_budget_exhausted",
                                        "artifact_execution_error", "invalid_final_answer_envelope",
                                        "invalid_final_answer_contract"}]
        if not evidence_paths:
            evidence_paths = [v["evidence_path"] for v in violations if v["candidate_root"] == direct_root]
    elif legacy_root:
        primary_root, tier = legacy_root, "v3_evidence_unlocalized"
        evidence_paths = row.get("v3_evidence_paths") or row.get("v1_evidence_paths") or []
    else:
        primary_root, tier = None, "provisional_answer" if row.get("provisional_root") else (
            "candidate_only" if violations else "undetermined")
        evidence_paths = []
    if primary_root and primary_root not in ROOTS:
        raise ValueError(f"unknown root: {primary_root}")
    return {**base, "primary_root": primary_root, "root_tier": tier,
            "provisional_root": row.get("provisional_root"),
            "candidate_roots": attribution["candidate_roots"],
            "critical_step": attribution["critical_step"] if tier == "localized_direct" else None,
            "evidence_paths": evidence_paths,
            "ir_steps": len(ir["steps"]), "coverage": coverage,
            "violation_kinds": dict(Counter(v["kind"] for v in violations)),
            "attribution_reason": attribution["reason"],
            "v3_confirmed_root": legacy_root,
            "direct_vs_v3_disagreement": bool(direct_root and legacy_root and direct_root != legacy_root)}


def summarize(records: Path, output_dir: Path, *, complete: bool) -> dict:
    overall = Counter()
    by_benchmark: dict[str, Counter] = defaultdict(Counter)
    by_model: dict[str, Counter] = defaultdict(Counter)
    root_by_benchmark: dict[str, Counter] = defaultdict(Counter)
    root_by_model_benchmark: dict[tuple[str, str], Counter] = defaultdict(Counter)
    provisional_by_benchmark: dict[str, Counter] = defaultdict(Counter)
    source_missing = 0
    with gzip.open(records, "rt") as stream:
        for line in stream:
            r = json.loads(line)
            b, m = r["benchmark"], r["model"]
            for c in (overall, by_benchmark[b], by_model[m]):
                c["executions"] += 1
                if r["observed_outcome"] == "failure":
                    c["failures"] += 1
                    c[r["root_tier"]] += 1
                    if r["coverage"]["conversation_available"]:
                        c["conversation_available"] += 1
                    if r["direct_vs_v3_disagreement"]:
                        c["direct_vs_v3_disagreement"] += 1
                    if r["root_tier"] == "localized_direct" and not r["v3_confirmed_root"]:
                        c["localized_direct_without_v3"] += 1
            if r["observed_outcome"] == "failure":
                root_by_benchmark[b][r["primary_root"] or "undetermined"] += 1
                root_by_model_benchmark[(m, b)][r["primary_root"] or "undetermined"] += 1
                if r["provisional_root"] and not r["primary_root"]:
                    provisional_by_benchmark[b][r["provisional_root"]] += 1
    if complete and (overall["executions"] != 718848 or set(by_benchmark) != BENCHMARKS):
        raise AssertionError("full batch did not cover the frozen 718,848 executions and nine benchmarks")
    result = {
        "schema_version": "1.0", "status": "deterministic full-ledger triage; no human or LLM adjudication",
        "complete": complete, "source_ledger": str(LEDGER.relative_to(REPO)),
        "source_ledger_sha256": sha256(LEDGER),
        "row_output": str(records.relative_to(REPO)),
        "root_definition": "Eight frozen Paper 1 root labels. Null means no causal root established.",
        "tier_definition": {
            "localized_direct": "Direct terminal/artifact evidence with a trajectory or result pointer; not a human-verified causal diagnosis.",
            "v3_evidence_unlocalized": "Retained prior log/evaluator evidence without a new decisive-step localization.",
            "provisional_answer": "Answer-based hypothesis, excluded from confirmed-root counts.",
            "candidate_only": "A logged violation exists but its causal role is unresolved.",
            "undetermined": "No decisive root evidence in saved trace.",
        },
        "totals": dict(overall),
        "by_benchmark": {b: dict(by_benchmark[b]) for b in sorted(by_benchmark)},
        "by_model": {m: dict(by_model[m]) for m in sorted(by_model)},
        "root_by_benchmark": {b: dict(root_by_benchmark[b]) for b in sorted(root_by_benchmark)},
        "root_by_model_benchmark": {
            m: {b: dict(root_by_model_benchmark[(m, b)]) for b in sorted(by_benchmark)}
            for m in sorted(by_model)
        },
        "provisional_by_benchmark": {
            b: dict(provisional_by_benchmark[b]) for b in sorted(by_benchmark)
        },
        "model_calls": 0, "human_adjudications": 0, "source_missing": source_missing,
    }
    (output_dir / "root_cause_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-rows", type=int, default=None, help="Smoke run only; omit for full ledger")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    validate_ir = upstream_validator()
    records = output_dir / "root_cause_annotations.jsonl.gz"
    with gzip.open(LEDGER, "rt") as source, gzip.open(records, "wt", compresslevel=4) as target:
        for i, line in enumerate(source):
            if args.max_rows is not None and i >= args.max_rows:
                break
            row = json.loads(line)
            if row["benchmark"] not in BENCHMARKS:
                raise ValueError(f"unsupported benchmark: {row['benchmark']}")
            target.write(json.dumps(_record(row, validate_ir), ensure_ascii=False) + "\n")
            if (i + 1) % 50000 == 0:
                print(f"processed {i + 1:,}", flush=True)
    summary = summarize(records, output_dir, complete=args.max_rows is None)
    print(json.dumps({"totals": summary["totals"], "by_benchmark": summary["by_benchmark"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
