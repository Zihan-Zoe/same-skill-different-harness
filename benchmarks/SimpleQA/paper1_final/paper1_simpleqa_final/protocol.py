from __future__ import annotations

import argparse
import ast
import hashlib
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
SPLIT = REPO / "data/simpleqa_paper1_train70_methodval20_harnessval15_test300"
OFFICIAL = REPO / "external/simple-evals/simpleqa_eval.py"
DEFAULT_ROOT = REPO / "outputs/paper1_final/simpleqa/val15_eval42_v1"
ARMS = ("no_skill", "direct_synthesis", "skillopt", "trace2skill")
HARNESSES = ("H0", "H1", "H2", "H3", "H4")
SKILLS = REPO / "outputs/evolution/paper1_final/paper1_final_skills/simpleqa"
ARM_PATHS = {
    "direct_synthesis": SKILLS / "direct_synthesis_seed42/frozen_candidate/final_skill.md",
    "skillopt": REPO / "outputs/evolution/simpleqa/skillopt_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
    "trace2skill": REPO / "outputs/evolution/simpleqa/trace2skill_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any, *, immutable: bool = False) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if immutable and path.exists():
        if path.read_text() != payload:
            raise RuntimeError(f"immutable artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.replace(raw, path)
    finally:
        if os.path.exists(raw): os.unlink(raw)


def official_grader_template() -> str:
    tree = ast.parse(OFFICIAL.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "GRADER_TEMPLATE" for t in node.targets):
            expression = node.value
            if isinstance(expression, ast.Call) and isinstance(expression.func, ast.Attribute) and expression.func.attr == "strip":
                expression = expression.func.value
            value = ast.literal_eval(expression)
            return str(value)
    raise RuntimeError("official SimpleQA GRADER_TEMPLATE not found")


GRADER_TEMPLATE = official_grader_template()


def package_text(arm: str, standardized: bool) -> str:
    body = "" if arm == "no_skill" else ARM_PATHS[arm].read_text().strip()
    if not standardized:
        return body
    if not body:
        body = "No skill is available. Answer from your own knowledge."
    return (
        '<fixed_skill_package retrieval="false">\n'
        "The same complete frozen package is supplied for every question. Apply it directly; do not retrieve another skill.\n\n"
        f"{body}\n</fixed_skill_package>"
    )


def answer_system(arm: str, harness: str) -> str:
    package = package_text(arm, standardized=harness != "H0")
    interface = ""
    if harness != "H0":
        interface = "\nReturn a concise factual answer inside <answer>...</answer>. If you do not know, write <answer>I don't know</answer>."
    return "Answer the factual question. Do not browse or use external tools.\n" + package + interface


def call(client: OpenAI, model: str, messages: list[dict[str, str]], seed: int, max_tokens: int) -> tuple[str, dict[str, Any]]:
    last: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, temperature=0.0, top_p=1.0,
                max_tokens=max_tokens, seed=seed,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return response.choices[0].message.content or "", response.usage.model_dump() if response.usage else {}
        except Exception as error:
            last = error
            if attempt < 3: time.sleep(5 * attempt)
    raise RuntimeError(f"request failed after 3 attempts: {last}")


def extract_answer(response: str, standardized: bool) -> str:
    if not standardized:
        return response.strip()
    matches = re.findall(r"<answer>(.*?)</answer>", response, flags=re.I | re.S)
    return matches[-1].strip() if matches else ""


def grade(client: OpenAI, item: dict[str, Any], predicted: str) -> tuple[str, str, dict[str, Any]]:
    prompt = GRADER_TEMPLATE.format(question=item["problem"], target=item["answer"], predicted_answer=predicted)
    response, usage = call(client, CONFIG["grader_model"], [{"role": "user", "content": prompt}], CONFIG["grader_seed"], 16)
    match = re.search(r"(?:^|\b)(A|B|C)(?:\b|$)", response.upper())
    letter = match.group(1) if match else "C"
    return letter, response, usage


def run_task(item: dict[str, Any], arm: str, harness: str, endpoint: str, grader_endpoint: str, out: Path) -> dict[str, Any]:
    result_path = out / "result.json"
    if result_path.is_file(): return read_json(result_path)
    out.mkdir(parents=True, exist_ok=True)
    messages = [{"role": "system", "content": answer_system(arm, harness)}, {"role": "user", "content": item["problem"]}]
    telemetry = {"measurement_only": True, "fixed_package": True, "retrieval": False, "harness": harness,
                 "turns": 0, "recovery_attempts": 0, "reflection": False, "oracle_feedback": False}
    usage: list[dict[str, Any]] = []
    grader_records: list[dict[str, Any]] = []
    try:
        target = OpenAI(base_url=endpoint, api_key="EMPTY", timeout=CONFIG["timeout_seconds"])
        grader = OpenAI(base_url=grader_endpoint, api_key="EMPTY", timeout=CONFIG["timeout_seconds"])
        response, used = call(target, CONFIG["model"], messages, CONFIG["evaluation_seed"], CONFIG["max_tokens"])
        usage.append(used); telemetry["turns"] += 1; messages.append({"role": "assistant", "content": response})
        answer = extract_answer(response, standardized=harness != "H0")
        if harness in {"H2", "H3", "H4"} and not answer:
            for _ in range(CONFIG["max_recovery_attempts"]):
                telemetry["recovery_attempts"] += 1
                messages.append({"role": "user", "content": "The answer interface was empty or invalid. Return one concise answer inside <answer>...</answer>."})
                response, used = call(target, CONFIG["model"], messages, CONFIG["evaluation_seed"], CONFIG["max_tokens"])
                usage.append(used); telemetry["turns"] += 1; messages.append({"role": "assistant", "content": response})
                answer = extract_answer(response, standardized=True)
                if answer: break
        if harness == "H3":
            telemetry["reflection"] = True
            messages.append({"role": "user", "content": "Perform exactly one outcome-blind reflection. You receive no correctness signal and no reference answer. Recheck factual precision, then return only the revised answer inside <answer>...</answer>."})
            response, used = call(target, CONFIG["model"], messages, CONFIG["evaluation_seed"], CONFIG["max_tokens"])
            usage.append(used); telemetry["turns"] += 1; messages.append({"role": "assistant", "content": response})
            revised = extract_answer(response, standardized=True)
            if revised: answer = revised
        elif harness == "H4":
            first_letter, raw_grade, grader_usage = grade(grader, item, answer)
            grader_records.append({"stage": "feedback", "grade": first_letter, "raw": raw_grade, "usage": grader_usage})
            if first_letter != "A":
                telemetry["oracle_feedback"] = True
                category = "INCORRECT" if first_letter == "B" else "NOT_ATTEMPTED"
                messages.append({"role": "user", "content": f"The official evaluator classified the answer as {category}. The gold answer is withheld. Revise once and return only <answer>...</answer>."})
                response, used = call(target, CONFIG["model"], messages, CONFIG["evaluation_seed"], CONFIG["max_tokens"])
                usage.append(used); telemetry["turns"] += 1; messages.append({"role": "assistant", "content": response})
                revised = extract_answer(response, standardized=True)
                if revised: answer = revised
        letter, raw_grade, grader_usage = grade(grader, item, answer)
        grader_records.append({"stage": "final", "grade": letter, "raw": raw_grade, "usage": grader_usage})
        result = {"task_id": item["id"], "arm": arm, "harness": harness, "answer": answer,
                  "grade": {"A": "CORRECT", "B": "INCORRECT", "C": "NOT_ATTEMPTED"}[letter],
                  "hard": int(letter == "A"), "attempted": int(letter != "C"), "telemetry": telemetry,
                  "usage": usage, "grader_records": grader_records, "error": ""}
    except Exception as error:
        result = {"task_id": item["id"], "arm": arm, "harness": harness, "answer": "", "grade": "ERROR",
                  "hard": 0, "attempted": 0, "telemetry": telemetry, "usage": usage,
                  "grader_records": grader_records, "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
    write_json(out / "conversation.json", messages)
    write_json(result_path, result, immutable=True)
    return result


def freeze_s0(root: Path) -> dict[str, Any]:
    split_manifest = SPLIT / "split_manifest.json"
    files = {role: {"path": str(SPLIT / role / "items.json"), "count": len(read_json(SPLIT / role / "items.json")),
                    "sha256": sha256(SPLIT / role / "items.json")} for role in ("train", "method_val", "harness_val", "test")}
    value = {"schema_version": 1, "status": "frozen", "protocol": CONFIG, "data": files,
             "split_manifest": {"path": str(split_manifest), "sha256": sha256(split_manifest)},
             "official_grader": {"path": str(OFFICIAL), "sha256": sha256(OFFICIAL)}, "test_access": False}
    write_json(root / "S0/freeze_manifest.json", value); return value


def freeze_s1(root: Path) -> dict[str, Any]:
    arms = {"no_skill": {"entrypoint": "", "sha256": hashlib.sha256(b"").hexdigest()}}
    for arm, path in ARM_PATHS.items():
        if not path.is_file(): raise RuntimeError(f"missing frozen skill: {path}")
        arms[arm] = {"entrypoint": str(path), "sha256": sha256(path)}
    value = {"schema_version": 1, "status": "frozen_import_only", "generation_seed": 42,
             "arms": arms, "test_access": False}
    write_json(root / "S1/freeze_manifest.json", value); return value


def run_s2(root: Path, arm: str, endpoint: str, grader_endpoint: str, workers: int) -> dict[str, Any]:
    for path in (root / "S0/freeze_manifest.json", root / "S1/freeze_manifest.json"):
        if not path.is_file(): raise RuntimeError(f"missing prerequisite: {path}")
    rows = read_json(SPLIT / "harness_val/items.json")
    work = [(h, item, root / f"S2/harness_val/{h}/repeat_1/{arm}/{item['id']}") for h in HARNESSES for item in rows]
    results = []
    with ThreadPoolExecutor(max_workers=min(workers, len(work))) as pool:
        futures = [pool.submit(run_task, item, arm, harness, endpoint, grader_endpoint, out) for harness, item, out in work]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 10 == 0 or index == len(work): print(f"S2 {arm}: {index}/{len(work)}", flush=True)
    errors = sum(bool(row["error"]) for row in results)
    summary = {"schema_version": 1, "status": "complete" if not errors else "complete_with_errors", "arm": arm,
               "evaluation_seed": 42, "repeat": 1, "task_executions": len(results), "infrastructure_errors": errors,
               "cells": {h: {"count": sum(x["harness"] == h for x in results),
                               "correct_mean": sum(x["hard"] for x in results if x["harness"] == h) / len(rows),
                               "attempted_mean": sum(x["attempted"] for x in results if x["harness"] == h) / len(rows)} for h in HARNESSES},
               "performance_tuning_permitted": False, "test_access": False}
    write_json(root / f"S2/summaries/{arm}.json", summary); return summary


def run_s4(root: Path, arm: str, endpoint: str, grader_endpoint: str, workers: int) -> dict[str, Any]:
    for path in (root / "S0/freeze_manifest.json", root / "S1/freeze_manifest.json", root / "S3/qualification_freeze.json"):
        if not path.is_file(): raise RuntimeError(f"missing prerequisite: {path}")
    rows = read_json(SPLIT / "test/items.json")
    work = [(h, item, root / f"S4/test/{h}/repeat_1/{arm}/{item['id']}") for h in HARNESSES for item in rows]
    results = []
    with ThreadPoolExecutor(max_workers=min(workers, len(work))) as pool:
        futures = [pool.submit(run_task, item, arm, harness, endpoint, grader_endpoint, out) for harness, item, out in work]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 25 == 0 or index == len(work): print(f"S4 {arm}: {index}/{len(work)}", flush=True)
    errors = sum(bool(row["error"]) for row in results)
    summary = {"schema_version": 1, "status": "complete" if not errors else "complete_with_errors", "arm": arm,
               "evaluation_seed": 42, "repeat": 1, "task_executions": len(results), "infrastructure_errors": errors,
               "cells": {h: {"count": sum(x["harness"] == h for x in results),
                               "accuracy": sum(x["hard"] for x in results if x["harness"] == h) / len(rows)} for h in HARNESSES},
               "locked_test": True}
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
             "performance_used_for_tuning": False, "test_access": False, "cells": cells}
    write_json(root / "S3/qualification_freeze.json", value); return value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    for name in ("S0", "S1", "S3"):
        command = sub.add_parser(name); command.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    for phase in ("S2", "S4"):
        run = sub.add_parser(phase); run.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        run.add_argument("--arm", choices=ARMS, required=True); run.add_argument("--endpoint", required=True)
        run.add_argument("--grader-endpoint", default=""); run.add_argument("--workers", type=int, default=15)
    args = parser.parse_args(argv)
    if args.command == "S0": value = freeze_s0(args.root)
    elif args.command == "S1": value = freeze_s1(args.root)
    elif args.command == "S3": value = freeze_s3(args.root)
    elif args.command == "S2": value = run_s2(args.root, args.arm, args.endpoint, args.grader_endpoint or args.endpoint, args.workers)
    else: value = run_s4(args.root, args.arm, args.endpoint, args.grader_endpoint or args.endpoint, args.workers)
    print(json.dumps(value, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
