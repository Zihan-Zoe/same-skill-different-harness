#!/usr/bin/env python3
"""Freeze paired HotpotQA Context/FullWiki views with identical task IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "data/hotpotqa_paper1_train70_methodval20_harnessval15_test300"
REVISION = "1908d6a"
TARGETS = {"train": 70, "method_val": 20, "harness_val": 15, "test": 300}


def atomic_json(path: Path, value: Any) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.replace(raw, path)
    finally:
        if os.path.exists(raw): os.unlink(raw)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flatten(row: dict[str, Any], source_split: str) -> dict[str, Any]:
    context = row["context"]
    paragraphs = [{"title": title, "sentences": sentences}
                  for title, sentences in zip(context["title"], context["sentences"])]
    facts = row["supporting_facts"]
    return {
        "id": f"hotpotqa:{row['id']}", "source_id": row["id"], "source_split": source_split,
        "question": row["question"], "answer": row["answer"], "type": row["type"],
        "level": row["level"], "context": paragraphs,
        "supporting_facts": [{"title": title, "sent_id": sent_id}
                             for title, sent_id in zip(facts["title"], facts["sent_id"])],
    }


def balanced(rows: list[dict[str, Any]], count: int, rng: random.Random) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows: groups[(row["type"], row["level"])].append(row)
    for values in groups.values(): rng.shuffle(values)
    chosen: list[dict[str, Any]] = []
    keys = sorted(groups)
    while len(chosen) < count:
        progressed = False
        for key in keys:
            if groups[key] and len(chosen) < count:
                chosen.append(groups[key].pop()); progressed = True
        if not progressed: raise RuntimeError("insufficient rows")
    rng.shuffle(chosen)
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=42); args = parser.parse_args()
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", revision=REVISION)
    train = [flatten(dict(row), "train") for row in dataset["train"]]
    dev = [flatten(dict(row), "validation") for row in dataset["validation"]]
    if len(train) != 90447 or len(dev) != 7405: raise RuntimeError("official HotpotQA counts changed")
    rng = random.Random(args.seed); rng.shuffle(train)
    partitions: dict[str, list[dict[str, Any]]] = {}
    cursor = 0
    for role in ("train", "method_val", "harness_val"):
        partitions[role] = balanced(train[cursor:], TARGETS[role], rng); cursor += TARGETS[role] * 4
        used = {x["id"] for values in partitions.values() for x in values}
        train = [x for x in train if x["id"] not in used]
        cursor = 0
    partitions["test"] = balanced(dev, TARGETS["test"], rng)
    ids = [x["id"] for values in partitions.values() for x in values]
    if len(ids) != 405 or len(set(ids)) != 405: raise RuntimeError("split overlap/count failure")
    files = {}
    for role, rows in partitions.items():
        # Context view contains the official gold+distractor paragraphs. FullWiki hides all paragraphs.
        context_rows = rows
        fullwiki_rows = [{k: v for k, v in row.items() if k not in {"context", "supporting_facts"}} for row in rows]
        for view, values in (("context", context_rows), ("fullwiki", fullwiki_rows)):
            path = args.output / view / role / "items.json"; atomic_json(path, values)
            atomic_json(args.output / view / role / "ids.json", [x["id"] for x in values])
            files[f"{view}/{role}/items.json"] = {"sha256": sha256(path), "count": len(values)}
    manifest = {
        "schema_version": 1, "benchmark": "HotpotQA paired Context/FullWiki", "split_seed": args.seed,
        "source": {"dataset": "hotpotqa/hotpot_qa", "config": "distractor", "revision": REVISION,
                   "official_train_count": 90447, "official_validation_count": 7405},
        "partitions": TARGETS, "paired_views": ["context", "fullwiki"],
        "pairing_key": "id", "pairing_exact": True,
        "context_policy": "official gold plus distractor paragraphs supplied",
        "fullwiki_policy": "question only; evidence accessible solely through frozen local 2017 Wikipedia search",
        "gold_titles_used_to_construct_search_index": False, "test_access_during_generation": False,
        "files": files,
    }
    atomic_json(args.output / "split_manifest.json", manifest)
    print(json.dumps(manifest, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
