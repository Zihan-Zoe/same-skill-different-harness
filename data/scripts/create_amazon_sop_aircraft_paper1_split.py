#!/usr/bin/env python3
"""Freeze the Paper 1 split for Amazon SOP-Bench aircraft inspection."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO / (
    "external/SOP-Bench/src/amazon_sop_bench/benchmarks/data/"
    "aircraft_inspection/test_set_with_outputs.csv"
)
DEFAULT_OUTPUT = REPO / "data/amazon_sop_aircraft_train30_methodval10_harnessval10_test50"
SOURCE_URL = "https://huggingface.co/datasets/amazon/sop-bench"
SOURCE_REVISION = "2fdce4c57e6b02b725d5437ec079c142cffd8e07"
TARGETS = {"train": 30, "method_val": 10, "harness_val": 10, "test": 50, "audit_reserve": 12}
OUTPUT_FIELDS = (
    "aircraft_ready",
    "mechanical_inspection_result",
    "electrical_inspection_result",
    "component_incident_response",
    "component_mismatch_response",
    "cross_check_response",
    "cross_check_reporting_response",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def convert(value: str) -> Any:
    lowered = value.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return float(value) if "." in value else int(value)
    except ValueError:
        return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source_hash = sha256(args.source)
    with args.source.open(newline="", encoding="utf-8-sig") as handle:
        raw = list(csv.DictReader(handle))
    if len(raw) != 112:
        raise RuntimeError(f"expected 112 official aircraft rows, found {len(raw)}")
    if not set(OUTPUT_FIELDS).issubset(raw[0]):
        raise RuntimeError("official output schema drift")

    rows = []
    for index, record in enumerate(raw):
        values = {key: convert(value) for key, value in record.items()}
        inputs = {key: value for key, value in values.items() if key not in OUTPUT_FIELDS}
        expected = {key: values[key] for key in OUTPUT_FIELDS}
        rows.append({
            "id": f"aircraft_inspection:{values['aircraft_id']}",
            "source_row": index,
            "inputs": inputs,
            "expected": expected,
        })

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    cursor = 0
    partitions: dict[str, list[dict[str, Any]]] = {}
    for role, count in TARGETS.items():
        partitions[role] = rows[cursor:cursor + count]
        cursor += count
    ids = [item["id"] for items in partitions.values() for item in items]
    if cursor != len(rows) or len(ids) != len(set(ids)):
        raise RuntimeError("split coverage or disjointness failure")

    for role, items in partitions.items():
        write_json(args.output / role / "items.json", items)
        write_json(args.output / role / "ids.json", [item["id"] for item in items])

    files = {}
    for role in TARGETS:
        for name in ("items.json", "ids.json"):
            path = args.output / role / name
            files[f"{role}/{name}"] = {"sha256": sha256(path), "count": len(partitions[role])}
    manifest = {
        "schema_version": 1,
        "benchmark": "Amazon SOP-Bench",
        "configuration": "aircraft_inspection",
        "split_seed": args.seed,
        "partitions": TARGETS,
        "source": {
            "url": SOURCE_URL,
            "official_repository_revision": SOURCE_REVISION,
            "file": "test_set_with_outputs.csv",
            "sha256": source_hash,
            "row_count": len(raw),
        },
        "agent_visible_fields": sorted(rows[0]["inputs"]),
        "evaluator_only_fields": list(OUTPUT_FIELDS),
        "official_split_note": "The official release is test-only; these are project-defined roles.",
        "files": files,
    }
    write_json(args.output / "split_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
