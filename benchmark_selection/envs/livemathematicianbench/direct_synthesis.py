"""Train-only, single-call Direct-Synthesis for LiveMathematicianBench."""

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
TRAIN = REPO / "data/livemathematicianbench_skillopt_val10_ch8_split/train/items.json"
DEFAULT_OUTPUT = (
    REPO
    / "outputs/evolution/paper1_final/paper1_final_skills/livemathematicianbench"
    / "one_shot_seed42_train35"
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
        choices = row.get("choices") or []
        rendered_choices = "\n".join(
            f"      {chr(65 + choice_index)}. {choice}"
            for choice_index, choice in enumerate(choices)
        )
        entries.append(
            f"{index}. Problem:\n{str(row['question']).strip()}\n"
            f"   Choices:\n{rendered_choices}"
        )
    return "\n\n".join(entries)


def clean_skill(text: str) -> str:
    value = text.strip()
    fenced = re.fullmatch(r"```(?:markdown|md)?\s*(.*?)\s*```", value, flags=re.DOTALL)
    if fenced:
        value = fenced.group(1).strip()
    if len(value) < 300:
        raise RuntimeError("Direct-Synthesis returned an implausibly short skill")
    return value + "\n"


def run(*, output: Path, base_url: str) -> dict[str, Any]:
    rows = json.loads(TRAIN.read_text())
    ids = [str(row["id"]) for row in rows]
    if len(rows) != 35 or len(set(ids)) != 35:
        raise RuntimeError("Direct-Synthesis requires the frozen train35 catalog")
    prompt = catalog(rows)
    if "correct_choice" in prompt or any(task_id in prompt for task_id in ids):
        raise RuntimeError("answer-key field or task ID leaked into generation prompt")
    messages = [
        {
            "role": "system",
            "content": (
                "You synthesize one portable LiveMathematicianBench reasoning skill. "
                "Produce only a general reusable skill in Markdown for solving difficult "
                "multiple-choice research mathematics questions. Emphasize theorem recognition, "
                "assumption checking, derivation, counterexample testing, and disciplined choice "
                "selection. Do not reproduce task IDs, instance-specific answers, answer keys, "
                "or discuss this request."
            ),
        },
        {
            "role": "user",
            "content": (
                "Create one frozen domain skill from this train-only question-and-choice catalog "
                "in a single call. No correct choices are provided. There is no rollout, execution "
                "feedback, validation feedback, selection gate, or revision. The same skill will "
                "be fixed for every evaluation task.\n\n" + prompt
            ),
        },
    ]
    native = output / "native_run"
    frozen = output / "frozen_candidate"
    generation_catalog = {
        "count": 35,
        "task_ids": ids,
        "input_fields": ["question", "choices"],
        "excluded_fields": ["correct_choice", "theorem", "sketch"],
        "items": [
            {"id": row["id"], "question": row["question"], "choices": row["choices"]}
            for row in rows
        ],
    }
    write_json(native / "frozen_train_catalog.json", generation_catalog)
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
    write_text(frozen / "final_skill.md", clean_skill(response))
    generation_data = {
        "count": 35,
        "task_ids": ids,
        "source_split": str(TRAIN.relative_to(REPO)),
        "source_split_sha256": sha256(TRAIN),
        "input_fields": ["question", "choices"],
        "answer_key_used": False,
        "theorem_used": False,
        "sketch_used": False,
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
        "protocol": "single-call train35 Direct-Synthesis",
    }
    write_json(frozen / "generation_data.json", generation_data)
    write_json(frozen / "generation_config.json", config)
    manifest = {
        "schema_version": 1,
        "status": "frozen_candidate",
        "artifact_id": "livemathematicianbench_one_shot_seed42_train35",
        "benchmark": "livemathematicianbench",
        "source_method": "single-call Direct-Synthesis",
        "generation_seed": SEED,
        "entrypoint": "final_skill.md",
        "skill_sha256": sha256(frozen / "final_skill.md"),
        "generation_data": generation_data,
        "generation_config": config,
        "method_val10_used": False,
        "harness_val8_used": False,
        "test124_used": False,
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
