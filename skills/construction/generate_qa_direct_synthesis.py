#!/usr/bin/env python3
"""Generate one frozen Direct-Synthesis skill without rollouts or validation."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from openai import OpenAI

REPO = Path(__file__).resolve().parents[1]


def decrypt_item(row: dict[str, Any]) -> dict[str, Any]:
    def decrypt(value: str) -> str:
        encrypted = base64.b64decode(value)
        digest = hashlib.sha256(row["canary"].encode()).digest()
        key = digest * (len(encrypted) // len(digest)) + digest[: len(encrypted) % len(digest)]
        return bytes(left ^ right for left, right in zip(encrypted, key)).decode()

    return {"problem": decrypt(row["problem"]), "answer": decrypt(row["answer"])}
BENCHMARKS = {
    "simpleqa": {
        "input": REPO / "data/simpleqa_paper1_train70_methodval20_harnessval15_test300/train/items.json",
        "output": REPO / "outputs/evolution/paper1_final/paper1_final_skills/simpleqa/direct_synthesis_seed42/frozen_candidate",
        "render": lambda x: {"question": x["problem"], "answer": x["answer"]},
    },
    "squad_v1_1": {
        "input": REPO / "data/squad_v1_1_paper1_train70_methodval20_harnessval15_test300/train/items.json",
        "output": REPO / "outputs/evolution/paper1_final/paper1_final_skills/squad_v1_1/direct_synthesis_seed42/frozen_candidate",
        "render": lambda x: {"context": x["context"], "question": x["question"], "answer": x["canonical_answer"]},
    },
    "hotpotqa": {
        "input": REPO / "data/hotpotqa_paper1_train70_methodval20_harnessval15_test300/context/train/items.json",
        "output": REPO / "outputs/evolution/paper1_final/paper1_final_skills/hotpotqa/direct_synthesis_seed42/frozen_candidate",
        "render": lambda x: {"question": x["question"], "answer": x["answer"],
                             "evidence": x["context"], "reasoning_type": x["type"]},
    },
    "browsecomp": {
        "input": REPO / "data/browsecomp_paper1_train70_methodval20_harnessval15_test150/train/items.encrypted.json",
        "output": REPO / "outputs/evolution/paper1_final/paper1_final_skills/browsecomp/direct_synthesis_seed42/frozen_candidate",
        "render": lambda x: {"question": decrypt_item(x)["problem"], "answer": decrypt_item(x)["answer"]},
    },
    "swebench_verified": {
        "input": REPO / "data/swebench_verified_paper1_train70_methodval20_harnessval15_test100/train/items.json",
        "output": REPO / "outputs/evolution/paper1_final/paper1_final_skills/swebench_verified/direct_synthesis_seed42_train70/frozen_candidate",
        "render": lambda x: {"repository": x["repo"], "problem": x["problem_statement"]},
    },
    "bigcodebench_hard": {
        "input": REPO / "data/bigcodebench_hard_train70_methodval20_harnessval15_test43/train/items.json",
        "output": REPO / "outputs/evolution/paper1_final/paper1_final_skills/bigcodebench_hard/direct_synthesis_seed42_train70/frozen_candidate",
        "render": lambda x: {"instruction": x["instruct_prompt"], "entry_point": x["entry_point"], "libraries": x["libs"]},
    },
    "amazon_aircraft": {
        "input": REPO / "data/amazon_sop_aircraft_train30_methodval10_harnessval10_test50/train/items.json",
        "output": REPO / "outputs/evolution/paper1_final/paper1_final_skills/amazon_sop_bench/aircraft_inspection/direct_synthesis_seed42/frozen_candidate",
        "render": lambda x: {"inspection_input": x["inputs"]},
        "context_file": REPO / "external/SOP-Bench/src/amazon_sop_bench/benchmarks/data/aircraft_inspection/sop.txt",
    },
    "officeqa": {
        "input": REPO / "data/officeqa_paper1_train50_methodval12_harnessval12_test172/train/items.json",
        "output": REPO / "outputs/evolution/paper1_final/paper1_final_skills/officeqa/direct_synthesis_seed42_train50/frozen_candidate",
        "render": lambda x: {
            "question": x["question"],
            "answer": x.get("ground_truth", x.get("answer", "")),
            "source_files": x.get("source_files", []),
            "source_docs": x.get("source_docs", []),
        },
    },
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", choices=tuple(BENCHMARKS))
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    args = parser.parse_args()
    spec: dict[str, Any] = BENCHMARKS[args.benchmark]
    rows = json.loads(spec["input"].read_text())
    catalog = [spec["render"](row) for row in rows]
    domain_context = ""
    if spec.get("context_file"):
        domain_context = "\n\nOfficial domain procedure:\n" + spec["context_file"].read_text()
    prompt = (
        "Create one concise, reusable domain skill in Markdown from the frozen training catalog below. "
        "Do not solve or enumerate individual examples. Synthesize general procedures, checks, output discipline, "
        "and common failure avoidance. This is a single Direct-Synthesis call: no rollout, execution feedback, "
        "validation gate, retrieval, or later update. Return only the Markdown skill.\n\n"
        + domain_context + "\n\nFrozen training catalog:\n" + json.dumps(catalog, ensure_ascii=False)
    )
    client = OpenAI(base_url=args.endpoint, api_key="EMPTY", timeout=700)
    response = client.chat.completions.create(
        model=args.model, messages=[{"role": "user", "content": prompt}], temperature=0.0,
        top_p=1.0, max_tokens=16384, seed=42,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    skill = (response.choices[0].message.content or "").strip() + "\n"
    output: Path = spec["output"]
    atomic_write(output / "final_skill.md", skill)
    manifest = {
        "schema_version": 1, "source_method": "direct_synthesis", "generation_seed": 42,
        "training_examples": len(rows), "training_data_sha256": sha256_bytes(spec["input"].read_bytes()),
        "skill_sha256": sha256_bytes(skill.encode()), "rollouts": 0, "validation_gate": False,
        "test_access": False, "model": args.model, "temperature": 0.0, "enable_thinking": False,
    }
    atomic_write(output / "skill_manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
