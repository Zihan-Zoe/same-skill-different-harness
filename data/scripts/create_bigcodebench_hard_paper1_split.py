#!/usr/bin/env python3
"""Freeze the complete 148-task BigCodeBench-Hard v0.1.4 Paper 1 split."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO / "data/bigcodebench_hard_train70_methodval20_harnessval15_test43"
TARGETS = {"train": 70, "method_val": 20, "harness_val": 15, "test": 43}
PUBLIC_FIELDS = ("task_id", "instruct_prompt", "code_prompt", "entry_point", "libs")
PRIVATE_FIELDS = ("canonical_solution", "test")
DATASET = "bigcode/bigcodebench-hard"
REVISION = "v0.1.4"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = [dict(row) for row in load_dataset(DATASET, split=REVISION)]
    if len(rows) != 148 or len({row["task_id"] for row in rows}) != 148:
        raise RuntimeError("BigCodeBench-Hard v0.1.4 count/identity drift")
    random.Random(args.seed).shuffle(rows)
    cursor = 0
    for role, count in TARGETS.items():
        selected = rows[cursor:cursor + count]; cursor += count
        public = [{key: row[key] for key in PUBLIC_FIELDS} for row in selected]
        private = {row["task_id"]: {key: row[key] for key in PRIVATE_FIELDS} for row in selected}
        write_json(args.output / role / "items.json", public)
        write_json(args.output / role / "evaluator_private.json", private)
        write_json(args.output / role / "ids.json", [row["task_id"] for row in selected])
    files = {}
    for role, count in TARGETS.items():
        for name in ("items.json", "evaluator_private.json", "ids.json"):
            path = args.output / role / name
            files[f"{role}/{name}"] = {"sha256": sha256(path), "role_count": count}
    manifest = {
        "schema_version": 1, "benchmark": "BigCodeBench-Hard", "configuration": "instruct",
        "dataset": DATASET, "dataset_revision": REVISION, "split_seed": args.seed,
        "partitions": TARGETS, "selected_total": cursor, "discarded": len(rows) - cursor,
        "agent_visible_fields": list(PUBLIC_FIELDS), "evaluator_only_fields": list(PRIVATE_FIELDS),
        "official_split_note": "The official release has one versioned split; these are project-defined roles.",
        "files": files,
    }
    write_json(args.output / "split_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
