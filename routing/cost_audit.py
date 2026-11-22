"""Read-only recovery audit of historical S4 H1/H2 execution measurements.

This module does not score outcomes, fit a router, call a model, or change the
frozen E00/E01 manifest. Successful-response usage is an observed subtotal; the
native clients can retry requests without recording unsuccessful attempts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

from paper_router.code.paths import ROOT, E00_DIR, REFINEMENT_DIR

DEFAULT_MANIFEST = E00_DIR / "run_manifest.jsonl.gz"
DEFAULT_OUT = REFINEMENT_DIR
PROTOCOLS = {
    "Amazon": "AmazonSOPBench/paper1_final/paper1_aircraft_final_v2/protocol.py",
    "BigCode": "BigCodeBench/paper1_final/paper1_bigcodebench_hard_final/protocol.py",
    "Hotpot Context": "HotpotQA/paper1_final/paper1_hotpotqa_final/protocol.py",
    "Hotpot FullWiki": "HotpotQA/paper1_final/paper1_hotpotqa_final/protocol.py",
    "LiveMath": "LiveMathematicianBench/paper1_final/paper1_livemath_final/protocol.py",
    "SQuAD": "SQuAD/paper1_final/paper1_squad_final/protocol.py",
    "SimpleQA": "SimpleQA/paper1_final/paper1_simpleqa_final/protocol.py",
    "Spreadsheet": "SpreadsheetBench/paper1_final/paper1_spreadsheet_final/val16_protocol/harness.py",
    "UCSB SOP": "SOPBench/paper1_final/paper1_sop_final/run_val15.py",
}


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def strict_sum(values):
    """An empty or partly missing measurement never becomes a measured zero."""
    return sum(values) if values and all(numeric(v) for v in values) else None


def usage_list(value):
    if isinstance(value, dict):
        return [value]
    return value if isinstance(value, list) else []


def extract_measurements(benchmark, result):
    """Use exactly one canonical path for each measurement, never recursion."""
    attempts = result.get("attempts") or []
    telemetry = result.get("telemetry") or {}
    expected = None
    calls_source = None
    attempt_latency = None
    usage_path = "result.usage"
    usage = usage_list(result.get("usage"))
    if benchmark == "Amazon":
        usage_path = "result.attempts[*].usage[*]"
        usage = [u for a in attempts for u in usage_list(a.get("usage"))]
        if attempts and all(isinstance(a.get("raw_turns"), list) for a in attempts):
            expected = sum(len(a["raw_turns"]) for a in attempts)
        calls_source = "attempts[*].raw_turns length"
        # H1/H2 have no reflection request. Reject unexpected extra usage.
        if result.get("reflection_usage"):
            raise ValueError("Unexpected reflection in H1/H2 audit")
    elif benchmark == "UCSB SOP":
        usage_path = "result.attempts[*].token_usage (historically null)"
        usage = [u for a in attempts for u in usage_list(a.get("token_usage"))]
        if attempts and all(isinstance(a.get("interaction"), list) for a in attempts):
            expected = sum(m.get("role") == "assistant"
                           for a in attempts for m in a["interaction"])
        calls_source = "assistant messages in attempts[*].interaction"
        attempt_latency = strict_sum([a.get("latency_seconds") for a in attempts])
        # result.selected duplicates an attempt; telemetry duplicates latency.
        # Neither alias is summed again.
    elif benchmark == "Spreadsheet":
        expected = telemetry.get("base_turns")
        calls_source = "telemetry.base_turns (generation stage)"
    elif benchmark == "BigCode":
        expected = len(attempts) if attempts else None
        calls_source = "attempts length"
    else:
        expected = telemetry.get("turns")
        calls_source = "telemetry.turns"

    good = [u for u in usage if isinstance(u, dict)
            and numeric(u.get("prompt_tokens")) and numeric(u.get("completion_tokens"))]
    observed_in = strict_sum([u["prompt_tokens"] for u in good])
    observed_out = strict_sum([u["completion_tokens"] for u in good])
    expected = expected if numeric(expected) and expected > 0 else None
    error = bool(result.get("error"))
    covered_returned_responses = bool(good) and len(good) == len(usage) == expected and not error
    return {
        "usage_path": usage_path,
        "observed_input_tokens": observed_in,
        "observed_output_tokens": observed_out,
        "observed_usage_entries": len(usage) if usage else None,
        "observed_entries_with_both_tokens": len(good) if good else None,
        "observed_returned_calls": expected,
        "returned_calls_source": calls_source,
        "returned_response_tokens_count_consistent": covered_returned_responses,
        "observed_attempt_wall_seconds": attempt_latency,
        "latency_scope": "attempt wall time including tools; excludes final evaluator"
                         if benchmark == "UCSB SOP" else "not recovered",
        "error_present": error,
        "verified_total_input_tokens": None,
        "verified_total_output_tokens": None,
        "verified_total_calls": None,
        "verified_end_to_end_latency_seconds": None,
        "verified_total_cost": None,
        "verified_total_cost_complete": False,
        "measurement_status": "partial_observed" if observed_in is not None
                              or expected is not None or attempt_latency is not None else "unknown",
    }


def sidecar_sample(path, result):
    """Inspect named adjacent traces, never unrelated task files or recurse."""
    samples = []
    for name in ("conversation.json", "base_conversation.json", "response.json", "trace.json"):
        candidate = path.parent / name
        if not candidate.is_file():
            continue
        raw = candidate.read_bytes()
        value = json.loads(raw)
        sample = {"name": name, "sha256": hashlib.sha256(raw).hexdigest(),
                  "type": type(value).__name__}
        if isinstance(value, list):
            sample.update(entries=len(value),
                          entry_keys=sorted({k for entry in value if isinstance(entry, dict)
                                             for k in entry}),
                          assistant_messages=sum(isinstance(m, dict) and m.get("role") == "assistant"
                                                 for m in value))
        elif isinstance(value, dict):
            sample["keys"] = sorted(value)
        samples.append(sample)
    return {"source": str(path.relative_to(ROOT)), "result_keys": sorted(result),
            "first_attempt_keys": sorted(result["attempts"][0]) if result.get("attempts") else [],
            "sidecars": samples}


def aggregate(benchmark, harness, rows):
    def observed_sum(key):
        return strict_sum([r[key] for r in rows if r[key] is not None])
    return {
        "benchmark": benchmark, "harness": harness, "records": len(rows),
        "manifest_top_level_token_records": sum(r["manifest_tokens_present"] for r in rows),
        "recovered_observed_token_records": sum(r["observed_input_tokens"] is not None for r in rows),
        "new_observed_token_records": sum(not r["manifest_tokens_present"] and
                                           r["observed_input_tokens"] is not None for r in rows),
        "returned_response_tokens_count_consistent_records": sum(
            r["returned_response_tokens_count_consistent"] for r in rows),
        "observed_returned_call_records": sum(r["observed_returned_calls"] is not None for r in rows),
        "observed_attempt_wall_records": sum(r["observed_attempt_wall_seconds"] is not None for r in rows),
        "observed_input_tokens_subtotal": observed_sum("observed_input_tokens"),
        "observed_output_tokens_subtotal": observed_sum("observed_output_tokens"),
        "observed_returned_calls_subtotal": observed_sum("observed_returned_calls"),
        "observed_attempt_wall_seconds_subtotal": observed_sum("observed_attempt_wall_seconds"),
        "verified_total_cost_records": 0,
        "verified_end_to_end_latency_records": 0,
        "raw_errors": sum(r["error_present"] for r in rows),
    }


def audit(manifest=DEFAULT_MANIFEST, out=DEFAULT_OUT, samples_per_harness=2):
    grouped = defaultdict(list)
    samples = defaultdict(list)
    manifest_bytes = manifest.read_bytes()
    with gzip.open(manifest, "rt") as f:
        records = [json.loads(line) for line in f]
    out.mkdir(parents=True, exist_ok=True)
    recovered_path = out / "observed_cost_records.jsonl.gz"
    with gzip.GzipFile(filename=str(recovered_path), mode="wb", mtime=0) as gz, io.TextIOWrapper(gz) as f:
        for record in records:
            benchmark = record["benchmark"]
            harness = record["action"].split("/")[0]
            if benchmark not in PROTOCOLS or harness not in {"H1", "H2"}:
                raise ValueError("This audit only supports frozen Qwen S4 H1/H2 sources")
            if not record["model"].startswith("Qwen/") or "/S4/" not in record["source"]:
                raise ValueError("Unexpected model or experiment stage")
            path = ROOT / record["source"]
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["source_sha256"]:
                raise ValueError(f"Changed source: {record['source']}")
            result = json.loads(raw)
            row = {key: record[key] for key in
                   ("benchmark", "task_id", "canonical_group", "action", "repeat", "source", "source_sha256")}
            row.update(extract_measurements(benchmark, result))
            row["manifest_tokens_present"] = (record["observed_input_tokens"] is not None
                                               and record["observed_output_tokens"] is not None)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            grouped[benchmark, harness].append(row)
            if len(samples[benchmark, harness]) < samples_per_harness:
                samples[benchmark, harness].append(sidecar_sample(path, result))

    summary_rows = [aggregate(b, h, rows) for (b, h), rows in sorted(grouped.items())]
    by_benchmark = []
    for benchmark in sorted(PROTOCOLS):
        rows = grouped[benchmark, "H1"] + grouped[benchmark, "H2"]
        by_benchmark.append(aggregate(benchmark, "H1/H2", rows))
    protocol_evidence = []
    for benchmark, relative in PROTOCOLS.items():
        path = ROOT / relative
        raw = path.read_bytes()
        lines = raw.decode().splitlines()
        matches = [i + 1 for i, line in enumerate(lines)
                   if any(token in line for token in ("usage.append", '"usage": usage',
                       '"token_usage": None', '"latency_seconds": time.monotonic()',
                       '"base_turns"', "for attempt in range(1, 4)"))]
        protocol_evidence.append({"benchmark": benchmark, "path": relative,
                                  "current_sha256": hashlib.sha256(raw).hexdigest(),
                                  "relevant_lines": matches,
                                  "scope": "current code explains schema; not a historical hash-equivalence assertion"})
    report = {
        "schema_version": 1,
        "scope": "Qwen S4 H1/H2, measurement fields only; scores not analyzed",
        "manifest": str(manifest.relative_to(ROOT)),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "raw_sources_sha256_verified": len(records),
        "records": len(records),
        "benchmark_summary": by_benchmark,
        "harness_summary": summary_rows,
        "verified_total_cost_records": 0,
        "methods": [
            "Every result is hash-checked and scanned using benchmark-specific nonrecursive field paths.",
            "Amazon attempts[*].usage is read once; reflection usage must be absent in H1/H2.",
            "UCSB selected aliases an attempt; telemetry aliases its latency. Only attempts are counted.",
            "SimpleQA target usage excludes grader_records. Common-grader recomputation is not execution cost.",
            "Adjacent trace structure is sampled deterministically, not exhaustively audited for missing costs.",
            "Returned-response token coverage checks saved token entries against recorded returned turns/attempts.",
        ],
        "limitations": [
            "Transport/server retries may consume resources without returning usage. Native wrappers do not log every attempt.",
            "Count-consistent returned responses do not prove total request token/call completeness.",
            "Spreadsheet lacks token usage in its result schema; sampled conversations store text, not exact usage.",
            "UCSB explicitly stores token_usage=null; attempt wall time includes tools and excludes final evaluation.",
            "No exact token totals are inferred by retokenizing stored text or adding duplicated subtrees.",
            "Tool, routing, probe, grading, retry, and end-to-end latency accounting are not certified complete.",
            "No dollar cost or cost-matched superiority can be claimed from these partial observations.",
        ],
        "protocol_evidence": protocol_evidence,
        "sidecar_samples_per_benchmark_harness": samples_per_harness,
        "structure_samples": {f"{b}/{h}": values for (b, h), values in sorted(samples.items())},
    }
    (out / "cost_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with (out / "cost_audit.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)
    print(json.dumps({"records": len(records), "benchmark_summary": by_benchmark,
                      "verified_total_cost_records": 0, "output": str(out)}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--samples-per-harness", type=int, default=2)
    args = parser.parse_args()
    audit(args.manifest.resolve(), args.out.resolve(), args.samples_per_harness)


if __name__ == "__main__":
    main()
