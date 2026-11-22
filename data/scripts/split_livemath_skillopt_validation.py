#!/usr/bin/env python3
"""Partition SkillOpt's LiveMath validation set into method and harness sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data/livemathematicianbench_split"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/livemathematicianbench_skillopt_val10_ch8_split"),
    )
    parser.add_argument("--method-val-size", type=int, default=10)
    return parser.parse_args()


def read_items(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        items = json.load(handle)
    if not isinstance(items, list):
        raise TypeError(f"Expected a JSON list: {path}")
    return items


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main() -> int:
    args = parse_args()
    train = read_items(args.source_dir / "train" / "items.json")
    validation = read_items(args.source_dir / "val" / "items.json")
    test = read_items(args.source_dir / "test" / "items.json")

    if not 0 < args.method_val_size < len(validation):
        raise ValueError("method-val-size must leave a non-empty harness set")

    method_val = validation[: args.method_val_size]
    harness_val = validation[args.method_val_size :]
    method_ids = {str(item["id"]) for item in method_val}
    harness_ids = {str(item["id"]) for item in harness_val}
    if method_ids & harness_ids:
        raise RuntimeError("Method and harness validation partitions overlap")
    if method_ids | harness_ids != {str(item["id"]) for item in validation}:
        raise RuntimeError("Validation partitions do not reconstruct source val")

    partitions = {
        "train": train,
        "method_val10": method_val,
        "harness_val8": harness_val,
        "test": test,
    }
    for name, items in partitions.items():
        write_json(args.out_dir / name / "items.json", items)

    manifest = {
        "benchmark": "LiveMathematicianBench",
        "source_split": str(args.source_dir),
        "partition_rule": "preserve source order; first 10 val items for method validation, remaining 8 for CH2/CH3 qualification",
        "counts": {name: len(items) for name, items in partitions.items()},
        "overlap": {"method_val10_harness_val8": 0},
        "train_unchanged": True,
        "test_unchanged": True,
    }
    write_json(args.out_dir / "split_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
