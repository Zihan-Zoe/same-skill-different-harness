#!/usr/bin/env python3
"""Create the frozen Paper 1 SimpleQA split and optionally remove the source CSV."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO / "data/simpleqa_official/simple_qa_test_set.csv"
DEFAULT_OUTPUT = REPO / "data/simpleqa_paper1_train70_methodval20_harnessval15_test300"
SOURCE_URL = "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv"
TARGETS = {"train": 70, "method_val": 20, "harness_val": 15, "test": 300}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def largest_remainder(counts: Counter[tuple[str, str]], target: int) -> dict[tuple[str, str], int]:
    total = sum(counts.values())
    raw = {key: target * count / total for key, count in counts.items()}
    allocation = {key: min(counts[key], int(value)) for key, value in raw.items()}
    remaining = target - sum(allocation.values())
    order = sorted(counts, key=lambda key: (raw[key] - int(raw[key]), counts[key], key), reverse=True)
    while remaining:
        progressed = False
        for key in order:
            if allocation[key] < counts[key]:
                allocation[key] += 1
                remaining -= 1
                progressed = True
                if not remaining:
                    break
        if not progressed:
            raise RuntimeError("unable to satisfy stratified target")
    return allocation


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delete-source", action="store_true")
    args = parser.parse_args()

    source_hash = sha256(args.source)
    with args.source.open(newline="", encoding="utf-8-sig") as handle:
        raw_rows = list(csv.DictReader(handle))
    if len(raw_rows) != 4326:
        raise RuntimeError(f"expected 4326 official rows, found {len(raw_rows)}")

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(raw_rows):
        metadata = ast.literal_eval(row["metadata"])
        item = {
            "id": f"simpleqa:{index:04d}",
            "source_row": index,
            "problem": row["problem"],
            "answer": row["answer"],
            "metadata": metadata,
        }
        key = (str(metadata.get("topic", "unknown")), str(metadata.get("answer_type", "unknown")))
        groups[key].append(item)

    rng = random.Random(args.seed)
    for key in sorted(groups):
        rng.shuffle(groups[key])

    partitions: dict[str, list[dict[str, Any]]] = {}
    for role, target in TARGETS.items():
        counts = Counter({key: len(rows) for key, rows in groups.items() if rows})
        allocation = largest_remainder(counts, target)
        selected = []
        for key in sorted(allocation):
            take = allocation[key]
            selected.extend(groups[key][:take])
            del groups[key][:take]
        rng.shuffle(selected)
        partitions[role] = selected

    ids = [item["id"] for rows in partitions.values() for item in rows]
    if len(ids) != sum(TARGETS.values()) or len(set(ids)) != len(ids):
        raise RuntimeError("split count or disjointness failure")

    for role, rows in partitions.items():
        write_json(args.output / role / "items.json", rows)
        write_json(args.output / role / "ids.json", [item["id"] for item in rows])

    files = {}
    for role in TARGETS:
        for name in ("items.json", "ids.json"):
            path = args.output / role / name
            files[f"{role}/{name}"] = {"path": str(path), "sha256": sha256(path)}
    manifest = {
        "schema_version": 1,
        "benchmark": "SimpleQA",
        "split_seed": args.seed,
        "stratification": ["metadata.topic", "metadata.answer_type"],
        "source": {"url": SOURCE_URL, "sha256": source_hash, "row_count": len(raw_rows)},
        "partitions": TARGETS,
        "selected_total": len(ids),
        "discarded_unselected": len(raw_rows) - len(ids),
        "official_split_note": "The official release is test-only; these are project-defined roles.",
        "files": files,
    }
    write_json(args.output / "split_manifest.json", manifest)

    if args.delete_source:
        args.source.unlink()
        manifest["source"]["local_source_deleted_after_freeze"] = True
        write_json(args.output / "split_manifest.json", manifest)

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
