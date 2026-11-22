from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONFIG = json.loads((HERE / "protocol.json").read_text())
SPLIT = REPO / "data/squad_v1_1_paper1_train70_methodval20_harnessval15_test300"
OFFICIAL_EVALUATOR = REPO / "external/squad_v1_1/evaluate-v1.1.py"
DEFAULT_ROOT = REPO / "outputs/paper1_final/squad_v1_1/val15_eval42_v1"
ARMS = ("no_skill", "direct_synthesis", "skillopt", "trace2skill")
HARNESSES = ("H0", "H1", "H2", "H3", "H4")
SKILLS = REPO / "outputs/evolution/paper1_final/paper1_final_skills/squad_v1_1"
ARM_PATHS = {
    "direct_synthesis": SKILLS / "direct_synthesis_seed42/frozen_candidate/final_skill.md",
    "skillopt": REPO / "outputs/evolution/squad_v1_1/skillopt_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
    "trace2skill": REPO / "outputs/evolution/squad_v1_1/trace2skill_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
}


def _load_official_evaluator():
    spec = importlib.util.spec_from_file_location("squad_v1_1_official_evaluator", OFFICIAL_EVALUATOR)
    if spec is None or spec.loader is None: raise RuntimeError("cannot load official SQuAD evaluator")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


EVALUATOR = _load_official_evaluator()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any, *, immutable: bool = False) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if immutable and path.exists():
        if path.read_text() != payload: raise RuntimeError(f"immutable artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.replace(raw, path)
    finally:
        if os.path.exists(raw): os.unlink(raw)


def score(prediction: str, answers: list[dict[str, Any]]) -> dict[str, float]:
    golds = [str(answer["text"]) for answer in answers]
    return {
        "exact_match": float(EVALUATOR.metric_max_over_ground_truths(EVALUATOR.exact_match_score, prediction, golds)),
        "f1": float(EVALUATOR.metric_max_over_ground_truths(EVALUATOR.f1_score, prediction, golds)),
    }


def package_text(arm: str, standardized: bool) -> str:
    body = "" if arm == "no_skill" else ARM_PATHS[arm].read_text().strip()
    if not standardized: return body
    if not body: body = "No skill is available. Answer directly from the supplied context."
    return ('<fixed_skill_package retrieval="false">\nThe same complete frozen package is supplied for every task. '
            'Apply it directly; do not retrieve another skill.\n\n' + body + "\n</fixed_skill_package>")


def system_prompt(arm: str, harness: str) -> str:
    interface = "" if harness == "H0" else "\nReturn only the shortest answer span that resolves the question inside <answer>...</answer>."
    return ("Answer using only the supplied context. Do not browse, use tools, or introduce unsupported facts.\n"
            + package_text(arm, standardized=harness != "H0") + interface)


def user_prompt(item: dict[str, Any]) -> str:
    return f"Context:\n{item['context']}\n\nQuestion:\n{item['question']}"


def call(client: OpenAI, messages: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
    last: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = client.chat.completions.create(
                model=CONFIG["model"], messages=messages, temperature=0.0, top_p=1.0,
                max_tokens=CONFIG["max_tokens"], seed=CONFIG["evaluation_seed"],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return response.choices[0].message.content or "", response.usage.model_dump() if response.usage else {}
        except Exception as error:
            last = error
            if attempt < 3: time.sleep(5 * attempt)
    raise RuntimeError(f"request failed after 3 attempts: {last}")


def extract_answer(response: str, standardized: bool) -> str:
    if not standardized: return response.strip()
    matches = re.findall(r"<answer>(.*?)</answer>", response, flags=re.I | re.S)
    return matches[-1].strip() if matches else ""


def run_task(item: dict[str, Any], arm: str, harness: str, endpoint: str, out: Path) -> dict[str, Any]:
    result_path = out / "result.json"
    if result_path.is_file(): return read_json(result_path)
    out.mkdir(parents=True, exist_ok=True)
    messages = [{"role": "system", "content": system_prompt(arm, harness)}, {"role": "user", "content": user_prompt(item)}]
    telemetry = {"measurement_only": True, "fixed_package": True, "retrieval": False, "harness": harness,
                 "turns": 0, "recovery_attempts": 0, "reflection": False, "oracle_feedback": False}
    usage: list[dict[str, Any]] = []
    try:
        client = OpenAI(base_url=endpoint, api_key="EMPTY", timeout=CONFIG["timeout_seconds"])
        response, used = call(client, messages); usage.append(used); telemetry["turns"] += 1
        messages.append({"role": "assistant", "content": response})
        answer = extract_answer(response, standardized=harness != "H0")
        if harness in {"H2", "H3", "H4"} and not answer:
            for _ in range(CONFIG["max_recovery_attempts"]):
                telemetry["recovery_attempts"] += 1
                messages.append({"role": "user", "content": "The answer interface was empty or invalid. Return one concise context-supported span inside <answer>...</answer>."})
                response, used = call(client, messages); usage.append(used); telemetry["turns"] += 1
                messages.append({"role": "assistant", "content": response})
                answer = extract_answer(response, standardized=True)
                if answer: break
        if harness == "H3":
            telemetry["reflection"] = True
            messages.append({"role": "user", "content": "Perform exactly one outcome-blind reflection. You receive no evaluator result or gold answer. Recheck the context and return only the revised span inside <answer>...</answer>."})
            response, used = call(client, messages); usage.append(used); telemetry["turns"] += 1
            messages.append({"role": "assistant", "content": response})
            revised = extract_answer(response, standardized=True)
            if revised: answer = revised
        elif harness == "H4":
            first_score = score(answer, item["answers"])
            if not first_score["exact_match"]:
                telemetry["oracle_feedback"] = True
                messages.append({"role": "user", "content": "The official evaluator did not accept the previous answer as an exact match. The reference answer is withheld. Re-read the context and revise once inside <answer>...</answer>."})
                response, used = call(client, messages); usage.append(used); telemetry["turns"] += 1
                messages.append({"role": "assistant", "content": response})
                revised = extract_answer(response, standardized=True)
                if revised: answer = revised
        scored = score(answer, item["answers"])
        result = {"task_id": item["id"], "article_id": item["article_id"], "arm": arm, "harness": harness,
                  "answer": answer, "exact_match": scored["exact_match"], "f1": scored["f1"],
                  "telemetry": telemetry, "usage": usage, "error": ""}
    except Exception as error:
        result = {"task_id": item["id"], "article_id": item["article_id"], "arm": arm, "harness": harness,
                  "answer": "", "exact_match": 0.0, "f1": 0.0, "telemetry": telemetry, "usage": usage,
                  "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
    write_json(out / "conversation.json", messages)
    write_json(result_path, result, immutable=True); return result


def freeze_s0(root: Path) -> dict[str, Any]:
    split_manifest = SPLIT / "split_manifest.json"
    files = {role: {"path": str(SPLIT / role / "items.json"), "count": len(read_json(SPLIT / role / "items.json")),
                    "sha256": sha256(SPLIT / role / "items.json")} for role in ("train", "method_val", "harness_val", "test")}
    value = {"schema_version": 1, "status": "frozen", "protocol": CONFIG, "data": files,
             "split_manifest": {"path": str(split_manifest), "sha256": sha256(split_manifest)},
             "official_evaluator": {"path": str(OFFICIAL_EVALUATOR), "sha256": sha256(OFFICIAL_EVALUATOR)},
             "test_access": False}
    write_json(root / "S0/freeze_manifest.json", value); return value


def freeze_s1(root: Path) -> dict[str, Any]:
    arms = {"no_skill": {"entrypoint": "", "sha256": hashlib.sha256(b"").hexdigest()}}
    for arm, path in ARM_PATHS.items():
        if not path.is_file(): raise RuntimeError(f"missing frozen skill: {path}")
        arms[arm] = {"entrypoint": str(path), "sha256": sha256(path)}
    value = {"schema_version": 1, "status": "frozen_import_only", "generation_seed": 42,
             "arms": arms, "test_access": False}
    write_json(root / "S1/freeze_manifest.json", value); return value


def run_s2(root: Path, arm: str, endpoint: str, workers: int) -> dict[str, Any]:
    for path in (root / "S0/freeze_manifest.json", root / "S1/freeze_manifest.json"):
        if not path.is_file(): raise RuntimeError(f"missing prerequisite: {path}")
    rows = read_json(SPLIT / "harness_val/items.json")
    work = [(h, item, root / f"S2/harness_val/{h}/repeat_1/{arm}/{item['id']}") for h in HARNESSES for item in rows]
    results = []
    with ThreadPoolExecutor(max_workers=min(workers, len(work))) as pool:
        futures = [pool.submit(run_task, item, arm, harness, endpoint, out) for harness, item, out in work]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 10 == 0 or index == len(work): print(f"S2 {arm}: {index}/{len(work)}", flush=True)
    errors = sum(bool(row["error"]) for row in results)
    summary = {"schema_version": 1, "status": "complete" if not errors else "complete_with_errors", "arm": arm,
               "evaluation_seed": 42, "repeat": 1, "task_executions": len(results), "infrastructure_errors": errors,
               "cells": {h: {"count": sum(x["harness"] == h for x in results),
                               "exact_match_mean": sum(x["exact_match"] for x in results if x["harness"] == h) / len(rows),
                               "f1_mean": sum(x["f1"] for x in results if x["harness"] == h) / len(rows)} for h in HARNESSES},
               "cluster_uncertainty_unit": "article_id", "performance_tuning_permitted": False, "test_access": False}
    write_json(root / f"S2/summaries/{arm}.json", summary); return summary


def run_s4(root: Path, arm: str, endpoint: str, workers: int) -> dict[str, Any]:
    for path in (root / "S0/freeze_manifest.json", root / "S1/freeze_manifest.json", root / "S3/qualification_freeze.json"):
        if not path.is_file(): raise RuntimeError(f"missing prerequisite: {path}")
    rows = read_json(SPLIT / "test/items.json")
    work = [(h, item, root / f"S4/test/{h}/repeat_1/{arm}/{item['id']}") for h in HARNESSES for item in rows]
    results = []
    with ThreadPoolExecutor(max_workers=min(workers, len(work))) as pool:
        futures = [pool.submit(run_task, item, arm, harness, endpoint, out) for harness, item, out in work]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 25 == 0 or index == len(work): print(f"S4 {arm}: {index}/{len(work)}", flush=True)
    errors = sum(bool(row["error"]) for row in results)
    summary = {"schema_version": 1, "status": "complete" if not errors else "complete_with_errors", "arm": arm,
               "evaluation_seed": 42, "repeat": 1, "task_executions": len(results), "infrastructure_errors": errors,
               "cells": {h: {"count": sum(x["harness"] == h for x in results),
                               "exact_match_mean": sum(x["exact_match"] for x in results if x["harness"] == h) / len(rows),
                               "f1_mean": sum(x["f1"] for x in results if x["harness"] == h) / len(rows)} for h in HARNESSES},
               "cluster_uncertainty_unit": "article_id", "locked_test": True}
    write_json(root / f"S4/summaries/{arm}.json", summary); return summary


def freeze_s3(root: Path) -> dict[str, Any]:
    cells = []
    for arm in ARMS:
        path = root / f"S2/summaries/{arm}.json"
        if not path.is_file(): raise RuntimeError(f"missing S2 arm: {arm}")
        value = read_json(path)
        if value.get("status") != "complete" or value.get("task_executions") != 75 or value.get("infrastructure_errors"):
            raise RuntimeError(f"incomplete S2 arm: {arm}")
        cells.append({"path": str(path), "sha256": sha256(path)})
    value = {"schema_version": 1, "status": "qualified_code_and_interface_only", "harnesses": list(HARNESSES),
             "arms": list(ARMS), "conditions": len(ARMS) * len(HARNESSES), "task_executions": len(ARMS) * 75, "evaluation_seed": 42, "repeat": 1,
             "primary_metrics": ["exact_match", "f1"], "cluster_uncertainty_unit": "article_id",
             "performance_used_for_tuning": False, "test_access": False, "cells": cells}
    write_json(root / "S3/qualification_freeze.json", value); return value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    for name in ("S0", "S1", "S3"):
        command = sub.add_parser(name); command.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    for phase in ("S2", "S4"):
        run = sub.add_parser(phase); run.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        run.add_argument("--arm", choices=ARMS, required=True); run.add_argument("--endpoint", required=True)
        run.add_argument("--workers", type=int, default=15)
    args = parser.parse_args(argv)
    if args.command == "S0": value = freeze_s0(args.root)
    elif args.command == "S1": value = freeze_s1(args.root)
    elif args.command == "S3": value = freeze_s3(args.root)
    elif args.command == "S2": value = run_s2(args.root, args.arm, args.endpoint, args.workers)
    else: value = run_s4(args.root, args.arm, args.endpoint, args.workers)
    print(json.dumps(value, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
