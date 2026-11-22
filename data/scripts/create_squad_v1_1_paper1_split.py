#!/usr/bin/env python3
"""Create the frozen article-aware Paper 1 subset of SQuAD 1.1."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "data/squad_v1_1_official"
OUTPUT = REPO / "data/squad_v1_1_paper1_train70_methodval20_harnessval15_test300"
TARGETS = {"train": 70, "method_val": 20, "harness_val": 15, "test": 300}
URLS = {
    "train": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json",
    "dev": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.replace(raw, path)
    finally:
        if os.path.exists(raw): os.unlink(raw)


def question_type(question: str) -> str:
    match = re.match(r"\s*([A-Za-z]+)", question)
    first = match.group(1).lower() if match else "other"
    return first if first in {"who", "what", "when", "where", "why", "how", "which"} else "other"


def answer_bucket(answers: list[dict[str, Any]]) -> str:
    length = len(str(answers[0]["text"]).split()) if answers else 0
    return "1" if length <= 1 else ("2-4" if length <= 4 else "5+")


def flatten(source: dict[str, Any], source_split: str) -> list[dict[str, Any]]:
    rows = []
    for article_index, article in enumerate(source["data"]):
        for paragraph_index, paragraph in enumerate(article["paragraphs"]):
            for qa in paragraph["qas"]:
                answers = qa["answers"]
                rows.append({
                    "id": f"squad1.1:{source_split}:{qa['id']}",
                    "source_split": source_split,
                    "source_qa_id": qa["id"],
                    "article_id": f"{source_split}:article:{article_index:03d}",
                    "article_index": article_index,
                    "article_title": article["title"],
                    "paragraph_id": f"{source_split}:article:{article_index:03d}:paragraph:{paragraph_index:03d}",
                    "paragraph_index": paragraph_index,
                    "context": paragraph["context"],
                    "question": qa["question"],
                    "answers": answers,
                    "canonical_answer": answers[0]["text"],
                    "question_type": question_type(qa["question"]),
                    "answer_length_bucket": answer_bucket(answers),
                })
    return rows


def largest_remainder(counts: Counter[tuple[str, str]], target: int) -> dict[tuple[str, str], int]:
    total = sum(counts.values())
    raw = {key: target * count / total for key, count in counts.items()}
    result = {key: int(value) for key, value in raw.items()}
    for key in sorted(counts, key=lambda k: (raw[k] - result[k], counts[k], k), reverse=True)[: target - sum(result.values())]:
        result[key] += 1
    return result


def select_train_role(rows: list[dict[str, Any]], target: int, used_articles: set[str], rng: random.Random) -> list[dict[str, Any]]:
    available = [row for row in rows if row["article_id"] not in used_articles]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in available:
        groups[(row["question_type"], row["answer_length_bucket"])].append(row)
    for group in groups.values(): rng.shuffle(group)
    allocation = largest_remainder(Counter({key: len(value) for key, value in groups.items()}), target)
    selected = []
    local_articles: set[str] = set()
    for key in sorted(groups):
        for row in groups[key]:
            if allocation[key] == 0: break
            if row["article_id"] in local_articles: continue
            selected.append(row); local_articles.add(row["article_id"]); allocation[key] -= 1
    if len(selected) < target:
        rng.shuffle(available)
        selected_ids = {row["id"] for row in selected}
        for row in available:
            if row["id"] in selected_ids or row["article_id"] in local_articles: continue
            selected.append(row); local_articles.add(row["article_id"])
            if len(selected) == target: break
    if len(selected) != target:
        raise RuntimeError(f"could not select {target} article-disjoint questions")
    used_articles.update(local_articles); rng.shuffle(selected)
    return selected


def select_test(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    by_article: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows: by_article[row["article_id"]][row["paragraph_id"]].append(row)
    articles = sorted(by_article)
    if len(articles) != 48: raise RuntimeError(f"expected 48 dev articles, found {len(articles)}")
    extra = set(rng.sample(articles, 12))  # 48*6 + 12 = 300
    selected = []
    for article in articles:
        paragraph_ids = sorted(by_article[article]); rng.shuffle(paragraph_ids)
        need = 7 if article in extra else 6
        if len(paragraph_ids) < need: raise RuntimeError(f"too few paragraphs in {article}")
        for paragraph in paragraph_ids[:need]:
            candidates = by_article[article][paragraph]
            selected.append(rng.choice(candidates))
    rng.shuffle(selected)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_path, dev_path = args.source / "train-v1.1.json", args.source / "dev-v1.1.json"
    train_source, dev_source = read_json(train_path), read_json(dev_path)
    train_rows, dev_rows = flatten(train_source, "train"), flatten(dev_source, "dev")
    if len(train_rows) != 87599 or len(dev_rows) != 10570: raise RuntimeError("official SQuAD counts changed")

    rng = random.Random(args.seed); used_articles: set[str] = set()
    partitions = {
        "train": select_train_role(train_rows, 70, used_articles, rng),
        "method_val": select_train_role(train_rows, 20, used_articles, rng),
        "harness_val": select_train_role(train_rows, 15, used_articles, rng),
        "test": select_test(dev_rows, rng),
    }
    all_ids = [row["id"] for values in partitions.values() for row in values]
    if len(all_ids) != 405 or len(set(all_ids)) != 405: raise RuntimeError("count/disjointness failure")
    role_articles = {role: {row["article_id"] for row in values} for role, values in partitions.items()}
    development_roles = ("train", "method_val", "harness_val")
    for index, left in enumerate(development_roles):
        for right in development_roles[index + 1:]:
            if role_articles[left] & role_articles[right]: raise RuntimeError(f"article leakage: {left}/{right}")

    for role, values in partitions.items():
        write_json(args.output / role / "items.json", values)
        write_json(args.output / role / "ids.json", [row["id"] for row in values])
    files = {}
    for role in partitions:
        for name in ("items.json", "ids.json"):
            path = args.output / role / name
            files[f"{role}/{name}"] = {"path": str(path), "sha256": sha256(path)}
    manifest = {
        "schema_version": 1, "benchmark": "SQuAD 1.1", "split_seed": args.seed,
        "source": {
            "train": {"url": URLS["train"], "path": str(train_path), "sha256": sha256(train_path), "questions": 87599},
            "dev": {"url": URLS["dev"], "path": str(dev_path), "sha256": sha256(dev_path), "questions": 10570},
        },
        "partitions": TARGETS,
        "policy": {
            "development_source": "official train-v1.1",
            "locked_test_source": "official dev-v1.1",
            "development_article_disjoint": True,
            "one_question_per_development_article": True,
            "test_covers_all_48_dev_articles": True,
            "test_unique_paragraphs_within_article": True,
            "development_stratification": ["question_type", "answer_length_bucket"],
            "cluster_uncertainty_unit": "article_id"
        },
        "partition_article_counts": {role: len(values) for role, values in role_articles.items()},
        "files": files,
    }
    write_json(args.output / "split_manifest.json", manifest)
    print(json.dumps(manifest, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
