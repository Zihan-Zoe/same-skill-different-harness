#!/usr/bin/env python3
"""Materialize the official Trace2Skill SpreadsheetBench split.

The upstream Trace2Skill recipe uses dataset rows 0:200 for development and
rows 200:400 for held-out evaluation. SkillOpt additionally needs a frozen
selection set, so the development half is deterministically partitioned into
rows 0:160 for updates and rows 160:200 for its full validation gate. For the
non-full qualification, rows 160:184 are the method gate and disjoint rows
184:200 are reserved for harness qualification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_SOURCE = Path("data/spreadsheetbench_verified_400/dataset.json")
DEFAULT_OUTPUT = Path("data/spreadsheetbench_trace2skill_original_split")
DEFAULT_ID_OUTPUT = Path("data/spreadsheetbench_trace2skill_original_id_split")
DEFAULT_HISTORICAL_ID_SPLIT = Path("data/spreadsheetbench_id_split")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize the official Trace2Skill 0:200/200:400 split.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--id-output", type=Path, default=DEFAULT_ID_OUTPUT)
    parser.add_argument("--historical-id-split", type=Path, default=DEFAULT_HISTORICAL_ID_SPLIT)
    return parser.parse_args()


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> str:
    payload = canonical_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != payload:
        raise RuntimeError(f"refusing to overwrite a different split artifact: {path}")
    if not path.exists():
        path.write_bytes(payload)
    return sha256_bytes(payload)


def ids(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row["id"]) for row in rows]


def id_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = ("id", "spreadsheet_path", "instruction_type")
    return [{field: row[field] for field in fields} for row in rows]


def read_manifest_ids(path: Path) -> set[str]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {str(row["id"]) for row in rows}


def main() -> int:
    args = parse_args()
    source_label = args.source.as_posix()
    source = args.source.resolve()
    output = args.output.resolve()
    id_output = args.id_output.resolve()
    rows = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 400:
        raise RuntimeError("expected the verified 400-row SpreadsheetBench dataset")
    if len(set(ids(rows))) != 400:
        raise RuntimeError("dataset IDs must be unique")

    partitions = {
        "development": rows[0:200],
        "skillopt_train": rows[0:160],
        "method_val24": rows[160:184],
        "harness_val16": rows[184:200],
        "skillopt_val": rows[160:200],
        "test": rows[200:400],
    }
    partition_records: dict[str, Any] = {}
    id_partition_records: dict[str, Any] = {}
    for name, partition in partitions.items():
        items_path = output / name / "items.json"
        ids_path = output / name / "ids.json"
        partition_records[name] = {
            "count": len(partition),
            "items": items_path.relative_to(output).as_posix(),
            "items_sha256": write_json(items_path, partition),
            "ids": ids_path.relative_to(output).as_posix(),
            "ids_sha256": write_json(ids_path, ids(partition)),
        }
        id_items_path = id_output / name / "items.json"
        id_partition_records[name] = {
            "count": len(partition),
            "items": id_items_path.relative_to(id_output).as_posix(),
            "items_sha256": write_json(id_items_path, id_records(partition)),
        }

    development_ids = set(ids(partitions["development"]))
    test_ids = set(ids(partitions["test"]))
    train_ids = set(ids(partitions["skillopt_train"]))
    val_ids = set(ids(partitions["skillopt_val"]))
    method_val_ids = set(ids(partitions["method_val24"]))
    harness_val_ids = set(ids(partitions["harness_val16"]))
    if development_ids & test_ids or train_ids & val_ids:
        raise RuntimeError("materialized split contains overlapping roles")
    if train_ids | val_ids != development_ids:
        raise RuntimeError("SkillOpt train/val must exactly partition development")
    if method_val_ids & harness_val_ids or method_val_ids | harness_val_ids != val_ids:
        raise RuntimeError("method-val24/harness-val16 must partition full validation")

    historical = args.historical_id_split.resolve()
    old_generation_ids = read_manifest_ids(historical / "train/items.json") | read_manifest_ids(
        historical / "val/items.json"
    )
    old_test_ids = read_manifest_ids(historical / "test/items.json")
    old_generation_in_new_test = old_generation_ids & test_ids
    old_test_in_new_test = old_test_ids & test_ids
    historical_exposure = {
        "historical_split": args.historical_id_split.as_posix(),
        "old_generation_in_new_test": len(old_generation_in_new_test),
        "old_test_in_new_test": len(old_test_in_new_test),
        "new_test_previously_exposed_total": len(old_generation_in_new_test | old_test_in_new_test),
        "new_test_untouched_count": len(test_ids - old_generation_in_new_test - old_test_in_new_test),
        "interpretation": "official-split replication, not first-use untouched confirmation",
    }

    manifest = {
        "schema_version": 1,
        "benchmark": "spreadsheetbench_verified_400",
        "source_dataset": source_label,
        "source_dataset_sha256": sha256_file(source),
        "source_order_is_semantic": True,
        "trace2skill_original_split": {
            "development": {"start_idx": 0, "end_idx": 200},
            "test": {"start_idx": 200, "end_idx": 400},
            "evidence": "external/skill_evolution_methods/Trace2Skill/README.md",
        },
        "skillopt_internal_split": {
            "train": {"start_idx": 0, "end_idx": 160},
            "val": {"start_idx": 160, "end_idx": 200},
            "purpose": "frozen validation gate wholly inside official development",
        },
        "nonfull_split": {
            "train": {"start_idx": 0, "end_idx": 160},
            "method_val": {"start_idx": 160, "end_idx": 184},
            "harness_val": {"start_idx": 184, "end_idx": 200},
            "purpose": "method debugging and harness qualification use disjoint validation tasks",
        },
        "direct_synthesis_generation_data": "development",
        "released_trace2skill_generation_data": "repository-declared official development split; the release does not include a task-level source-ID manifest",
        "final_test_access_policy": "held out from SkillOpt and Direct-Synthesis generation, updates, and selection",
        "partitions": partition_records,
        "integrity": {
            "development_test_overlap": 0,
            "skillopt_train_val_overlap": 0,
            "skillopt_train_val_union_equals_development": True,
            "method_val_harness_val_overlap": 0,
            "method_val_harness_val_union_equals_full_val": True,
        },
        "historical_exposure_audit": historical_exposure,
    }
    manifest_path = output / "split_manifest.json"
    write_json(manifest_path, manifest)
    id_manifest = {
        "schema_version": 1,
        "benchmark": "spreadsheetbench_verified_400",
        "source_dataset": source_label,
        "source_dataset_sha256": sha256_file(source),
        "trace2skill_original_split": {
            "development": {"start_idx": 0, "end_idx": 200},
            "test": {"start_idx": 200, "end_idx": 400},
        },
        "skillopt_internal_split": {
            "train": {"start_idx": 0, "end_idx": 160},
            "val": {"start_idx": 160, "end_idx": 200},
        },
        "nonfull_split": {
            "train": {"start_idx": 0, "end_idx": 160},
            "method_val": {"start_idx": 160, "end_idx": 184},
            "harness_val": {"start_idx": 184, "end_idx": 200},
        },
        "partitions": id_partition_records,
        "integrity": manifest["integrity"],
        "historical_exposure_audit": historical_exposure,
    }
    id_manifest_path = id_output / "split_manifest.json"
    write_json(id_manifest_path, id_manifest)
    print(f"Materialized split: {output}")
    print(f"ID split: {id_output}")
    print("development=200 skillopt_train=160 method_val=24 harness_val=16 skillopt_val=40 test=200")
    print(f"Manifest: {manifest_path}")
    print(f"ID manifest: {id_manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
