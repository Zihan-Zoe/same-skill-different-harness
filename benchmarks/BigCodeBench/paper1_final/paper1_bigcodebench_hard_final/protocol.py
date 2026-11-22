from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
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
SPLIT = REPO / "data/bigcodebench_hard_train70_methodval20_harnessval15_test43"
DEFAULT_ROOT = REPO / "outputs/paper1_final/bigcodebench_hard/qwen35_9b_seed42_eval42_v1"
SKILLS = {
    "direct_synthesis": REPO / "outputs/evolution/paper1_final/paper1_final_skills/bigcodebench_hard/direct_synthesis_seed42_train70/frozen_candidate/final_skill.md",
    "skillopt": REPO / "outputs/evolution/bigcodebench_hard/skillopt_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
    "trace2skill": REPO / "outputs/evolution/bigcodebench_hard/trace2skill_seed42_train70_method_val20/native_run/frozen_candidate/final_skill.md",
}
ARMS = ("no_skill", "direct_synthesis", "skillopt", "trace2skill")
HARNESSES = ("H0", "H1", "H2", "H3", "H4")
OFFICIAL = REPO / "external/bigcodebench"
LOCAL_RUNNER = HERE / "local_evaluator_runner.py"
PREFLIGHT_RUNNER = HERE / "evaluator_preflight_runner.py"
_EVAL_ENV_VALUE = Path(os.environ.get("BIGCODEBENCH_EVAL_ENV", CONFIG["evaluator_environment"]))
EVAL_ENV = _EVAL_ENV_VALUE if _EVAL_ENV_VALUE.is_absolute() else REPO / _EVAL_ENV_VALUE
EXPECTED_REVISION = CONFIG["official_repository_revision"]
MODEL_ALIAS = os.environ.get("PAPER1_MODEL_ALIAS", CONFIG["model"])


def _load_private() -> dict[str, dict[str, Any]]:
    values: dict[str, dict[str, Any]] = {}
    for role in ("train", "method_val", "harness_val", "test"):
        values.update(read_json(SPLIT / role / "evaluator_private.json"))
    return values


PRIVATE = None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any, *, immutable: bool = False) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n"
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


def package_text(arm: str, standardized: bool) -> str:
    body = "" if arm == "no_skill" else SKILLS[arm].read_text().strip()
    if not standardized: return body
    if not body: body = "No domain skill is available; solve from the public instruction."
    return ('<fixed_skill_package retrieval="false">\nUse this same complete package for every task. '
            'Do not retrieve, route, edit, or replace it.\n\n' + body + "\n</fixed_skill_package>")


def system_prompt(arm: str, harness: str) -> str:
    interface = "" if harness == "H0" else "\nReturn exactly one self-contained Python solution in a ```python code block."
    return ("Solve the BigCodeBench-Hard Instruct task. Implement the requested entry point and required imports. "
            "Do not access hidden tests or external networks.\n" + package_text(arm, harness != "H0") + interface)


def model_call(client: OpenAI, messages: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
    last: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = client.chat.completions.create(
                model=MODEL_ALIAS, messages=messages, temperature=0.0, top_p=1.0,
                max_tokens=CONFIG["max_tokens"], seed=CONFIG["evaluation_seed"],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return response.choices[0].message.content or "", response.usage.model_dump() if response.usage else {}
        except Exception as error:
            last = error
            if attempt < 3: time.sleep(5 * attempt)
    raise RuntimeError(f"model request failed after 3 attempts: {last}")


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.I | re.S)
    return (blocks[-1] if blocks else text).strip()


def _sandbox_command(runner: Path, sandbox_runner: str) -> list[str]:
    if not (EVAL_ENV / "bin/python").is_file():
        raise RuntimeError(f"missing local evaluator environment: {EVAL_ENV}")
    if not runner.is_file():
        raise RuntimeError(f"missing sandbox runner: {runner}")
    return [
        "bwrap", "--die-with-parent", "--new-session", "--unshare-all",
        "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib",
        "--ro-bind-try", "/lib64", "/lib64", "--ro-bind", str(EVAL_ENV), str(EVAL_ENV),
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
        "--ro-bind", str(OFFICIAL), "/opt/bigcodebench",
        "--ro-bind", str(runner), sandbox_runner,
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", "/work",
        "--chdir", "/work", "--clearenv", "--setenv", "HOME", "/tmp",
        "--setenv", "PATH", f"{EVAL_ENV}/bin:/usr/bin",
        "--setenv", "PYTHONPATH", "/opt/bigcodebench",
        str(EVAL_ENV / "bin/python"), sandbox_runner,
    ]


def remote_evaluate(item: dict[str, Any], solution: str) -> dict[str, Any]:
    global PRIVATE
    if PRIVATE is None: PRIVATE = _load_private()
    private = PRIVATE[item["task_id"]]
    request = {
        "task_id": item["task_id"], "solution": solution, "test": private["test"],
        "entry_point": item["entry_point"], "min_time_limit": 1,
        "gt_time_limit": 20, "max_as_limit": 30720, "max_data_limit": 30720,
        "max_stack_limit": 10, "timeout_limit": CONFIG["official_task_timeout_seconds"],
    }
    command = _sandbox_command(LOCAL_RUNNER, "/opt/local_evaluator_runner.py")
    completed = subprocess.run(command, input=json.dumps(request), text=True, capture_output=True,
                               timeout=CONFIG["sandbox_outer_timeout_seconds"], check=False)
    if completed.returncode:
        raise RuntimeError(f"sandbox evaluator failed rc={completed.returncode}: {completed.stderr[-2000:]}")
    marker = next((line for line in reversed(completed.stdout.splitlines())
                   if line.startswith("BIGCODEBENCH_RESULT=")), "")
    if not marker: raise RuntimeError(f"sandbox evaluator returned no result: {completed.stdout[-2000:]}")
    record = json.loads(marker.split("=", 1)[1]); status = str(record["status"]).lower()
    details = record.get("details", {})
    declared_modules = {name.split(".", 1)[0] for name in ast.literal_eval(item.get("libs", "[]"))}
    missing_declared = [
        name for name in declared_modules
        if re.search(rf"No module named ['\"]{re.escape(name)}(?:[.'\"])", str(details))
    ]
    if missing_declared:
        raise RuntimeError(
            f"evaluator environment missing declared task dependencies: {sorted(missing_declared)}"
        )
    return {"completed": True, "passed": status == "pass", "status": status,
            "details": details, "backend": CONFIG["evaluator_backend"]}


def _official_revision() -> str:
    packaged_revision = OFFICIAL / ".paper1-revision"
    if packaged_revision.is_file():
        return packaged_revision.read_text().strip()
    return subprocess.check_output(
        ["git", "-C", str(OFFICIAL), "rev-parse", "HEAD"], text=True
    ).strip()


def required_imports() -> list[str]:
    modules: set[str] = set()
    for role in ("harness_val", "test"):
        for item in read_json(SPLIT / role / "items.json"):
            raw = ast.literal_eval(item.get("libs", "[]"))
            if not isinstance(raw, list) or not all(isinstance(value, str) for value in raw):
                raise RuntimeError(f"invalid public libs field for {item['task_id']}")
            modules.update(value.split(".", 1)[0] for value in raw)
    return sorted(modules)


def _import_preflight(modules: list[str]) -> dict[str, Any]:
    command = _sandbox_command(PREFLIGHT_RUNNER, "/opt/evaluator_preflight_runner.py")
    completed = subprocess.run(
        command,
        input=json.dumps({"modules": modules}),
        text=True,
        capture_output=True,
        timeout=CONFIG["sandbox_outer_timeout_seconds"],
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"evaluator import preflight failed rc={completed.returncode}: "
            f"{completed.stderr[-4000:]} {completed.stdout[-4000:]}"
        )
    marker = next(
        (line for line in reversed(completed.stdout.splitlines()) if line.startswith("BIGCODEBENCH_PREFLIGHT=")),
        "",
    )
    if not marker:
        raise RuntimeError(f"evaluator import preflight returned no result: {completed.stdout[-4000:]}")
    record = json.loads(marker.split("=", 1)[1])
    if record.get("missing"):
        raise RuntimeError(f"evaluator dependencies missing: {record['missing']}")
    return record


def verify_official_evaluator(*, canonical_qualification: bool = True) -> dict[str, Any]:
    global PRIVATE
    actual = _official_revision()
    if actual != EXPECTED_REVISION: raise RuntimeError(f"official evaluator revision drift: {actual}")
    if not LOCAL_RUNNER.is_file(): raise RuntimeError(f"missing local evaluator runner: {LOCAL_RUNNER}")
    if not PREFLIGHT_RUNNER.is_file(): raise RuntimeError(f"missing evaluator preflight runner: {PREFLIGHT_RUNNER}")
    modules = required_imports()
    imports = _import_preflight(modules)
    canonical: list[dict[str, Any]] = []
    if canonical_qualification:
        private = read_json(SPLIT / "harness_val/evaluator_private.json")
        expected_network = set(
            CONFIG["evaluator_preflight"].get("expected_network_blocked_validation_tasks", [])
        )
        network_signature = CONFIG["evaluator_preflight"]["expected_network_failure_signature"]
        previous_private = PRIVATE
        PRIVATE = private
        try:
            items = read_json(SPLIT / "harness_val/items.json")
            if not expected_network <= {item["task_id"] for item in items}:
                raise RuntimeError("expected network-blocked validation task is absent from the frozen split")
            for item in items:
                solution = item["code_prompt"] + private[item["task_id"]]["canonical_solution"]
                evaluation = remote_evaluate(item, solution)
                expected_block = (
                    item["task_id"] in expected_network
                    and not evaluation["passed"]
                    and network_signature in str(evaluation.get("details"))
                )
                qualified = expected_block if item["task_id"] in expected_network else evaluation["passed"]
                canonical.append({
                    "task_id": item["task_id"],
                    "passed": evaluation["passed"],
                    "expected_network_blocked": expected_block,
                    "qualified": qualified,
                })
        finally:
            PRIVATE = previous_private
        failed = [record["task_id"] for record in canonical if not record["qualified"]]
        if failed:
            raise RuntimeError(f"canonical evaluator qualification failed: {failed}")
    return {
        "repository": str(OFFICIAL),
        "revision": actual,
        "runner": str(LOCAL_RUNNER),
        "runner_sha256": sha256(LOCAL_RUNNER),
        "preflight_runner_sha256": sha256(PREFLIGHT_RUNNER),
        "environment": str(EVAL_ENV),
        "python": imports["python"],
        "public_imports": imports["imported"],
        "canonical_harness_val": canonical,
        "canonical_harness_val_passed": sum(record["passed"] for record in canonical),
        "canonical_harness_val_expected_passes": (
            CONFIG["evaluator_preflight"]["canonical_solution_expected_passes"]
            if canonical_qualification else 0
        ),
        "canonical_harness_val_expected_network_blocked": sum(
            record["expected_network_blocked"] for record in canonical
        ),
        "canonical_harness_val_qualified": sum(record["qualified"] for record in canonical),
        "canonical_harness_val_expected_total": len(canonical),
        "locked_test_public_dependency_metadata_read": True,
        "locked_test_private_payload_loaded": False,
        "locked_test_solutions_executed": False,
        "isolation": "bubblewrap_unshare_all_no_network_read_only_runtime",
    }


def redacted_feedback(evaluation: dict[str, Any], oracle: bool) -> str:
    status = evaluation.get("status", "execution failure")
    if not oracle:
        return f"Official execution did not pass (status={status}). Hidden tests and expected values are withheld. Repair the implementation."
    details = evaluation.get("details")
    categories = sorted(set(re.findall(r"[A-Za-z_]+(?:Error|Failure|Timeout)", str(details))))
    return "Official diagnostic with all test inputs/expected values withheld: " + json.dumps({"status": status, "categories": categories})


def initial_messages(item: dict[str, Any], arm: str, harness: str) -> list[dict[str, str]]:
    task = {key: item[key] for key in ("instruct_prompt", "entry_point", "libs")}
    return [{"role": "system", "content": system_prompt(arm, harness)},
            {"role": "user", "content": json.dumps(task, ensure_ascii=False, indent=2)}]


def h2_attempt(client: OpenAI, item: dict[str, Any], arm: str, harness: str) -> tuple[list[dict[str, str]], list[dict[str, Any]], list[dict[str, Any]]]:
    messages = initial_messages(item, arm, harness); attempts, usage = [], []
    for repair in range(CONFIG["max_recovery_attempts"] + 1):
        response, used = model_call(client, messages); usage.append(used)
        solution = extract_code(response); evaluation = remote_evaluate(item, solution)
        attempts.append({"model_response": response, "solution": solution,
                         "evaluation": evaluation, "repair_index": repair})
        messages.append({"role": "assistant", "content": response})
        if evaluation["passed"] or harness not in {"H2", "H3", "H4"} or repair == CONFIG["max_recovery_attempts"]:
            break
        messages.append({"role": "user", "content": redacted_feedback(evaluation, False)})
    return messages, attempts, usage


def run_task(item: dict[str, Any], arm: str, harness: str, endpoint: str, out: Path) -> dict[str, Any]:
    result_path = out / "result.json"
    if result_path.is_file(): return read_json(result_path)
    out.mkdir(parents=True, exist_ok=True)
    telemetry = {"measurement_only": True, "model_visible_structured_state_summary": False,
                 "fixed_package": True, "retrieval": False, "harness": harness}
    try:
        client = OpenAI(base_url=endpoint, api_key="EMPTY", timeout=CONFIG["timeout_seconds"])
        messages, attempts, usage = h2_attempt(client, item, arm, harness)
        selected = attempts[-1]
        if harness in {"H3", "H4"}:
            instruction = ("Perform exactly one outcome-blind reflection on the code. You receive no score, hidden test, "
                           "expected output, or correctness signal. Return a revised solution." if harness == "H3" else
                           redacted_feedback(selected["evaluation"], True) + " Revise once.")
            messages.append({"role": "user", "content": instruction})
            response, used = model_call(client, messages); usage.append(used)
            solution = extract_code(response); evaluation = remote_evaluate(item, solution)
            messages.append({"role": "assistant", "content": response})
            replay = {"model_response": response, "solution": solution, "evaluation": evaluation,
                      "stage": "reflection" if harness == "H3" else "oracle"}
            attempts.append(replay)
            if evaluation.get("completed"): selected = replay
        result = {"task_id": item["task_id"], "arm": arm, "harness": harness,
                  "hard": int(selected["evaluation"]["passed"]), "attempts": attempts, "usage": usage,
                  "conversation": messages,
                  "telemetry": telemetry, "error": ""}
    except Exception as error:
        result = {"task_id": item["task_id"], "arm": arm, "harness": harness, "hard": 0,
                  "attempts": [], "usage": [], "telemetry": telemetry,
                  "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
    write_json(result_path, result, immutable=True); return result


def freeze_s0(root: Path) -> dict[str, Any]:
    manifest = SPLIT / "split_manifest.json"
    data = {role: {"count": len(read_json(SPLIT / role / "items.json")),
                   "public_sha256": sha256(SPLIT / role / "items.json"),
                   "private_sha256": sha256(SPLIT / role / "evaluator_private.json")} for role in ("train", "method_val", "harness_val", "test")}
    value = {"schema_version": 1, "status": "frozen", "protocol": CONFIG, "data": data,
             "effective_model_alias": MODEL_ALIAS,
             "official_evaluator": verify_official_evaluator(),
             "split_manifest_sha256": sha256(manifest), "test_access": False}
    write_json(root / "S0/freeze_manifest.json", value); return value


def freeze_s1(root: Path) -> dict[str, Any]:
    missing = [arm for arm, path in SKILLS.items() if not path.is_file()]
    if missing: raise RuntimeError(f"missing frozen skills: {missing}")
    arms = {"no_skill": {"sha256": hashlib.sha256(b"").hexdigest()}}
    arms.update({arm: {"path": str(path), "sha256": sha256(path)} for arm, path in SKILLS.items()})
    value = {"schema_version": 1, "status": "frozen_import_only", "generation_seed": 42,
             "arms": arms, "test_access": False}
    write_json(root / "S1/freeze_manifest.json", value); return value


def run_phase(root: Path, phase: str, role: str, arm: str, endpoint: str, workers: int,
              repeat: int = 1) -> dict[str, Any]:
    global PRIVATE
    prerequisites = [root / "S0/freeze_manifest.json", root / "S1/freeze_manifest.json"]
    if phase == "S4": prerequisites.append(root / "S3/qualification_freeze.json")
    for path in prerequisites:
        if not path.is_file(): raise RuntimeError(f"missing prerequisite: {path}")
    rows = read_json(SPLIT / role / "items.json")
    PRIVATE = read_json(SPLIT / role / "evaluator_private.json")
    work = [(h, item, root / f"{phase}/{role}/{h}/repeat_{repeat}/{arm}/{item['task_id'].replace('/', '__')}") for h in HARNESSES for item in rows]
    results = []
    with ThreadPoolExecutor(max_workers=min(workers, len(work))) as pool:
        futures = [pool.submit(run_task, item, arm, harness, endpoint, out) for harness, item, out in work]
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 5 == 0 or index == len(work): print(f"{phase} {arm}: {index}/{len(work)}", flush=True)
    errors = sum(bool(row["error"]) for row in results)
    summary = {"schema_version": 1, "status": "complete" if not errors else "complete_with_errors", "arm": arm,
               "evaluation_seed": 42, "repeat": repeat, "task_executions": len(results), "infrastructure_errors": errors,
               "cells": {h: {"count": sum(x["harness"] == h for x in results),
                               "pass_at_1": sum(x["hard"] for x in results if x["harness"] == h) / len(rows)} for h in HARNESSES},
               "test_access": phase == "S4"}
    summary_path = (root / f"{phase}/summaries/{arm}.json" if phase == "S2" else
                    root / f"{phase}/summaries/repeat_{repeat}/{arm}.json")
    write_json(summary_path, summary); return summary


def freeze_s3(root: Path) -> dict[str, Any]:
    cells = []
    for arm in ARMS:
        path = root / f"S2/summaries/{arm}.json"
        if not path.is_file(): raise RuntimeError(f"missing S2 arm: {arm}")
        value = read_json(path)
        if value.get("status") != "complete" or value.get("task_executions") != 75 or value.get("infrastructure_errors"):
            raise RuntimeError(f"incomplete S2 arm: {arm}")
        cells.append({"path": str(path), "sha256": sha256(path)})
    value = {"schema_version": 1, "status": "qualified_code_and_interface_only", "arms": list(ARMS),
             "harnesses": list(HARNESSES), "conditions": 20, "task_executions": 300,
             "evaluation_seed": 42, "repeat": 1, "performance_used_for_tuning": False,
             "official_evaluator_backend": CONFIG["evaluator_backend"],
             "official_evaluator_revision": EXPECTED_REVISION, "test_access": False, "cells": cells}
    write_json(root / "S3/qualification_freeze.json", value); return value


def finalize_s4(root: Path, repeats: tuple[int, ...]) -> dict[str, Any]:
    cells = []
    expected = 43 * len(HARNESSES)
    for repeat in repeats:
        for arm in ARMS:
            path = root / f"S4/summaries/repeat_{repeat}/{arm}.json"
            if not path.is_file(): raise RuntimeError(f"missing S4 summary: repeat={repeat} arm={arm}")
            value = read_json(path)
            if (value.get("status") != "complete" or value.get("task_executions") != expected
                    or value.get("infrastructure_errors")):
                raise RuntimeError(f"incomplete S4 summary: {path}")
            cells.append({"repeat": repeat, "arm": arm, "path": str(path), "sha256": sha256(path)})
    manifest = {
        "schema_version": 2,
        "status": "complete",
        "arms": list(ARMS),
        "harnesses": list(HARNESSES),
        "evaluation_seed": 42,
        "repeats": list(repeats),
        "conditions": len(ARMS) * len(HARNESSES) * len(repeats),
        "task_executions": 43 * len(ARMS) * len(HARNESSES) * len(repeats),
        "infrastructure_errors": 0,
        "cells": cells,
        "test_access": True,
    }
    write_json(root / "S4/final_manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    for name in ("S0", "S1", "S3"):
        command = sub.add_parser(name); command.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    finalize = sub.add_parser("S4-finalize"); finalize.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    finalize.add_argument("--repeats", type=int, nargs="+", default=(1, 2, 3))
    for phase in ("S2", "S4"):
        run = sub.add_parser(phase); run.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        run.add_argument("--arm", choices=ARMS, required=True); run.add_argument("--endpoint", required=True)
        run.add_argument("--workers", type=int, default=2)
        run.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args(argv)
    if args.command == "S0": value = freeze_s0(args.root)
    elif args.command == "S1": value = freeze_s1(args.root)
    elif args.command == "S3": value = freeze_s3(args.root)
    elif args.command == "S4-finalize": value = finalize_s4(args.root, tuple(args.repeats))
    else:
        if args.command == "S2" and args.repeat != 1:
            raise RuntimeError("S2 qualification uses repeat 1 only")
        value = run_phase(args.root, args.command, "harness_val" if args.command == "S2" else "test",
                          args.arm, args.endpoint, args.workers, args.repeat)
    print(json.dumps(value, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
