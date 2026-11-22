"""One-call, train-only Direct-Synthesis for UCSB SOPBench."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from SpreadsheetBench.paper1_final.paper1_spreadsheet_final.val16_protocol.model_api import (
    chat_completion,
)

REPO = Path(__file__).resolve().parents[3]
TRAIN = REPO / "data/ucsb_sop280_split/train/items.json"
DEFAULT_OUTPUT = (
    REPO
    / "outputs/evolution/paper1_final/paper1_final_skills"
    / "ucsb_sop_bench/one_shot_seed42"
)
MODEL = "Qwen/Qwen3.5-9B"
SEED = 42


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_text(path: Path, value: str) -> None:
    if path.exists():
        if path.read_text() != value:
            raise RuntimeError(f"immutable artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(raw, path)
    finally:
        Path(raw).unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def catalog(rows: list[dict[str, Any]]) -> str:
    entries = []
    for index, row in enumerate(rows, 1):
        instruction = " ".join(str(row["user_instruction"]).split())
        known = ", ".join(sorted(str(key) for key in (row.get("user_known") or {})))
        entries.append(
            f"{index}. domain={row['domain']}; operation={row['user_goal']}; "
            f"known_fields=[{known}]\n   task={instruction}"
        )
    return "\n".join(entries)


def clean_skill(text: str) -> str:
    value = text.strip()
    fenced = re.fullmatch(r"```(?:markdown|md)?\s*(.*?)\s*```", value, flags=re.DOTALL)
    if fenced:
        value = fenced.group(1).strip()
    if len(value) < 200:
        raise RuntimeError("Direct-Synthesis returned an implausibly short skill")
    return value + "\n"


def run(*, output: Path, base_url: str) -> dict[str, Any]:
    rows = json.loads(TRAIN.read_text())
    if len(rows) != 70 or len({str(row["id"]) for row in rows}) != 70:
        raise RuntimeError("Direct-Synthesis requires the frozen train70 catalog")
    prompt = catalog(rows)
    messages = [
        {
            "role": "system",
            "content": (
                "You synthesize one portable UCSB SOPBench domain skill. Produce only a "
                "general reusable skill in Markdown. It must guide a tool-using service "
                "assistant to verify structured prerequisites, respect ordered procedures, "
                "use only available tool arguments, handle refusal/success outcomes, and stop "
                "safely. Do not reproduce task IDs, instance-specific values, hidden graphs, "
                "expected tool calls, expected database states, or discuss this request."
            ),
        },
        {
            "role": "user",
            "content": (
                "Create one frozen domain skill from this train-only catalog in a single call. "
                "There is no rollout, tool execution, execution feedback, validation feedback, "
                "selection gate, or revision. The skill will be fixed for every evaluation "
                "task.\n\n" + prompt
            ),
        },
    ]
    native = output / "native_run"
    frozen = output / "frozen_candidate"
    write_json(native / "frozen_train_catalog.json", {"count": 70, "items": rows})
    write_text(native / "generation_prompt.txt", prompt + "\n")
    response, usage, request = chat_completion(
        base_url=base_url,
        model=MODEL,
        messages=messages,
        seed=SEED,
        max_tokens=16384,
        timeout=700,
    )
    write_json(native / "request.json", request)
    write_json(native / "usage.json", usage)
    write_text(native / "raw_response.md", response)
    skill = clean_skill(response)
    write_text(frozen / "final_skill.md", skill)
    generation_data = {
        "count": 70,
        "task_ids": [str(row["id"]) for row in rows],
        "source_split": str(TRAIN),
        "source_split_sha256": sha256(TRAIN),
        "roles": ["train"],
        "method_val_examples_used": 0,
        "harness_val_examples_used": 0,
        "test_examples_used": 0,
        "model_calls": 1,
        "rollouts": 0,
        "execution_feedback": False,
        "validation_feedback": False,
        "revision_calls": 0,
    }
    config = {
        "model": MODEL,
        "seed": SEED,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 16384,
        "enable_thinking": False,
        "base_url": base_url,
    }
    write_json(frozen / "generation_data.json", generation_data)
    write_json(frozen / "generation_config.json", config)
    manifest = {
        "schema_version": 1,
        "status": "frozen_candidate",
        "artifact_id": "ucsb_sop_bench_one_shot_seed42",
        "benchmark": "ucsb_sop_bench",
        "source_method": "single-call Direct-Synthesis",
        "generation_seed": 42,
        "entrypoint": "final_skill.md",
        "skill_sha256": sha256(frozen / "final_skill.md"),
        "generation_data": generation_data,
        "generation_config": config,
        "test_evaluated": False,
    }
    write_json(frozen / "manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--base-url", default="http://127.0.0.1:8103/v1")
    args = parser.parse_args()
    print(json.dumps(run(output=args.output, base_url=args.base_url), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
