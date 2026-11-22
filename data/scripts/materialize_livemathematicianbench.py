#!/usr/bin/env python3
"""Download and materialize LiveMathematicianBench data for Benchmark Selection.

This joins the repo's ID-only split manifest with the official Hugging Face
monthly JSON files, producing the runnable split expected by
configs/livemathematicianbench/default.yaml.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

from benchmark_selection.envs.livemathematicianbench.dataloader import load_items


SPLITS = ("train", "val", "test")
DEFAULT_REPO_ID = "LiveMathematicianBench/LiveMathematicianBench"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize LiveMathematicianBench data for Benchmark Selection.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--raw-dir", default="data/livemathematicianbench_raw")
    parser.add_argument("--id-split-dir", default="data/livemathematicianbench_id_split")
    parser.add_argument("--out-split-dir", default="data/livemathematicianbench_split")
    parser.add_argument("--revision", default="", help="HF dataset revision. Defaults to manifest source_revision.")
    parser.add_argument("--skip-download", action="store_true", help="Use existing --raw-dir without downloading.")
    return parser.parse_args()


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def load_manifest(id_split_dir: Path) -> dict:
    manifest_path = id_split_dir / "split_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing split manifest: {manifest_path}")
    manifest = read_json(manifest_path)
    if manifest.get("benchmark") != "LiveMathematicianBench":
        raise ValueError(f"Unexpected benchmark in {manifest_path}: {manifest.get('benchmark')!r}")
    return manifest


def download_raw(args: argparse.Namespace, manifest: dict) -> None:
    raw_dir = Path(args.raw_dir)
    revision = args.revision or str(manifest.get("source_revision") or "")
    allow_patterns = sorted(set(manifest.get("source_files") or ["data/**/*.json"]))

    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=revision or None,
        local_dir=raw_dir,
        allow_patterns=allow_patterns,
    )


def materialize_splits(id_split_dir: Path, raw_dir: Path, out_split_dir: Path) -> dict[str, int]:
    items = load_items(str(raw_dir))
    by_id = {str(item["id"]): item for item in items}
    counts: dict[str, int] = {}
    missing: list[str] = []

    for split in SPLITS:
        manifest_items = read_json(id_split_dir / split / "items.json")
        out_items: list[dict] = []
        for manifest_item in manifest_items:
            item_id = str(manifest_item.get("id") or "").strip()
            item = by_id.get(item_id)
            if item is None:
                missing.append(item_id)
                continue
            out_items.append({**item, "source_split": split})

        write_json(out_split_dir / split / "items.json", out_items)
        counts[split] = len(out_items)

    if missing:
        preview = ", ".join(missing[:10])
        raise RuntimeError(f"Missing {len(missing)} manifest item(s) in raw data: {preview}")

    manifest = {
        "benchmark": "LiveMathematicianBench",
        "materialized_from": str(id_split_dir),
        "raw_dir": str(raw_dir),
        "counts": counts,
    }
    write_json(out_split_dir / "materialization_manifest.json", manifest)
    return counts


def main() -> int:
    args = parse_args()
    id_split_dir = Path(args.id_split_dir)
    raw_dir = Path(args.raw_dir)
    out_split_dir = Path(args.out_split_dir)
    manifest = load_manifest(id_split_dir)

    if not args.skip_download:
        download_raw(args, manifest)

    counts = materialize_splits(id_split_dir, raw_dir, out_split_dir)
    print(f"Materialized split: {out_split_dir.resolve()}")
    print("Counts:", " ".join(f"{split}={count}" for split, count in counts.items()))
    print(f"Raw dir: {raw_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
