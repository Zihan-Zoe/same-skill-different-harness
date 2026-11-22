"""Run a reproducible, no-model-call AgentRx-style Paper 1 diagnostic pilot."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from pipeline import MANIFEST, REPO, run_one, upstream_validator


SOURCE = REPO / "iclr_paper/eval/20260919/root_cause_audit_v3/results/row_annotations.jsonl.gz"
DEFAULT_OUTPUT = REPO / "iclr_paper/eval/20260919/agentrx_pilot/results"
SLOTS = (
    "fullwiki_invalid_action", "fullwiki_open_error", "fullwiki_turn_cap", "fullwiki_unresolved",
    "ucsb_procedural", "ucsb_state", "spreadsheet_execution", "spreadsheet_unresolved",
)


def slot_for(row: dict, raw: dict) -> str | None:
    bench = row["benchmark"]
    root = row.get("confirmed_root")
    calls = (raw.get("telemetry") or {}).get("tool_calls") or []
    if bench == "Hotpot FullWiki":
        if root == "execution_tool" and any(c.get("action") == "invalid" and c.get("error") for c in calls):
            return "fullwiki_invalid_action"
        if root == "execution_tool" and any(c.get("action") == "open" and c.get("error") for c in calls):
            return "fullwiki_open_error"
        if root == "horizon_termination" and "task budget exhausted" in str(raw.get("error") or "").lower():
            return "fullwiki_turn_cap"
        if row["root_status"] == "undetermined" and (raw.get("f1") or 0) > 0:
            return "fullwiki_unresolved"
    if bench == "UCSB SOP":
        if root == "procedural":
            return "ucsb_procedural"
        if root == "state_grounding":
            return "ucsb_state"
    if bench == "Spreadsheet":
        if root == "execution_tool":
            return "spreadsheet_execution"
        if row["root_status"] == "undetermined":
            return "spreadsheet_unresolved"
    return None


def select_rows() -> dict[str, dict]:
    chosen: dict[str, dict] = {}
    used: set[str] = set()
    with gzip.open(SOURCE, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["observed_outcome"] != "failure" or row["benchmark"] not in {
                "Hotpot FullWiki", "UCSB SOP", "Spreadsheet"
            } or row["execution_id"] in used:
                continue
            path = REPO / row["source"]
            if not path.is_file():
                continue
            raw = json.loads(path.read_text())
            slot = slot_for(row, raw)
            if slot and slot not in chosen:
                chosen[slot] = row
                used.add(row["execution_id"])
            if len(chosen) == len(SLOTS):
                break
    missing = set(SLOTS) - set(chosen)
    if missing:
        raise RuntimeError(f"pilot slots unavailable: {sorted(missing)}")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    validate = upstream_validator()
    selected = select_rows()
    records = []
    for slot in SLOTS:
        record = run_one(selected[slot], validate)
        record["pilot_slot"] = slot
        records.append(record)
    full = args.output_dir / "pilot_records.json"
    full.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    summary = {
        "schema_version": "1.0", "status": "automated diagnostic pilot; no human gold or LLM judge",
        "upstream": json.loads(MANIFEST.read_text()), "source_ledger": str(SOURCE.relative_to(REPO)),
        "record_count": len(records), "ir_validated_against_pinned_upstream": True,
        "model_calls": 0, "results": [
            {"pilot_slot": r["pilot_slot"], "execution_id": r["execution_id"],
             "benchmark": r["benchmark"], "model": r["model"], "score": r["score"],
             "source": r["source"], "source_sha256": r["source_sha256"],
             "ir_steps": len(r["ir"]["steps"]), "coverage": r["coverage"],
             "violation_count": len(r["violations"]),
             "violation_kinds": dict(Counter(v["kind"] for v in r["violations"])),
             "attribution": r["attribution"], "previous_v3_root": r["previous_v3_root"],
             "human_gold_status": r["human_gold_status"]}
            for r in records],
        "full_local_record_path": str(full.relative_to(REPO)),
    }
    (args.output_dir / "pilot_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"records": len(records), "status_counts": dict(Counter(
        r["attribution"]["status"] for r in records)), "output": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
