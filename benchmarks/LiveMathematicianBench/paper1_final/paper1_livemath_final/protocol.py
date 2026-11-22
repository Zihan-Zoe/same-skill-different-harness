from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI

from benchmark_selection.envs.livemathematicianbench.evaluator import evaluate, parse_choice_label
from benchmark_selection.envs.livemathematicianbench.rollout import _build_system, _build_user

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONFIG = json.loads((HERE / "protocol.json").read_text())
ARMS = ("no_skill", "direct_synthesis", "skillopt", "trace2skill")
HARNESSES = ("H0", "H1", "H2", "H3", "H4")
DEFAULT_ROOT = REPO / "outputs/paper1_final/livemathematicianbench/qwen35_9b_seed42_eval42_final_v1"
SPLIT = REPO / "data/livemathematicianbench_skillopt_val10_ch8_split"
SKILLS = REPO / "outputs/evolution/paper1_final/paper1_final_skills/livemathematicianbench"
ARM_PATHS = {
    "direct_synthesis": SKILLS / "one_shot_seed42_train35/frozen_candidate/final_skill.md",
    "skillopt": SKILLS / "skillopt_seed42_method_val10/frozen_candidate/final_skill.md",
    "trace2skill": SKILLS / "trace2skill_seed42_train35_method_val10/frozen_candidate/final_skill.md",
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


def _skill(arm: str, standardized: bool) -> str:
    if arm == "no_skill":
        body = ""
    else:
        body = ARM_PATHS[arm].read_text().strip()
    if not standardized:
        return body
    if not body:
        return "<fixed_skill_package id=\"no_skill\">No skill is available. Solve the problem directly.</fixed_skill_package>"
    return (
        "<fixed_skill_package retrieval=\"false\">\n"
        "The same complete frozen package is provided for every task. Apply it directly; do not retrieve another skill.\n\n"
        f"{body}\n</fixed_skill_package>"
    )


def _call(client: OpenAI, messages: list[dict[str, str]], budget: dict[str, int]) -> tuple[str, dict[str, Any]]:
    last: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = client.chat.completions.create(
                model=CONFIG["model"], messages=messages, temperature=0.0, top_p=1.0,
                max_tokens=budget["max_tokens"], seed=CONFIG["evaluation_seed"],
                timeout=budget["timeout_seconds"], extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            text = response.choices[0].message.content or ""
            usage = response.usage.model_dump() if response.usage else {}
            return text, usage
        except Exception as error:  # retry transport failures within the same frozen request policy
            last = error
            if attempt < 3: time.sleep(5 * attempt)
    raise RuntimeError(f"LLM request failed after 3 attempts: {last}")


def _valid(response: str, item: dict[str, Any]) -> bool:
    label = parse_choice_label(response, item["choices"])
    return label in {str(x["label"]).strip().upper() for x in item["choices"]}


def run_task(*, item: dict[str, Any], arm: str, harness: str, budget: dict[str, int], base_url: str, out: Path) -> dict[str, Any]:
    result_path = out / "result.json"
    if result_path.is_file(): return read_json(result_path)
    out.mkdir(parents=True, exist_ok=True)
    telemetry = {"harness": harness, "fixed_package": True, "retrieval": False, "turns": 0, "recovery": False, "reflection": False, "oracle_feedback": False, "effective_budget": budget}
    messages: list[dict[str, str]] = []
    usage: list[dict[str, Any]] = []
    try:
        client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=budget["timeout_seconds"])
        system = _build_system(_skill(arm, standardized=harness != "H0"))
        user = _build_user(item, use_theorem=False, use_sketch=False)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        response, used = _call(client, messages, budget); usage.append(used); telemetry["turns"] += 1
        messages.append({"role": "assistant", "content": response})
        if harness in {"H2", "H3", "H4"} and not _valid(response, item):
            telemetry["recovery"] = True
            for _ in range(max(0, min(3, budget["max_turns"] - telemetry["turns"]))):
                messages.append({"role": "user", "content": "The answer interface is invalid. Recheck the problem and output exactly one valid choice label inside <answer>...</answer>."})
                response, used = _call(client, messages, budget); usage.append(used); telemetry["turns"] += 1
                messages.append({"role": "assistant", "content": response})
                if _valid(response, item): break
        if harness == "H3" and telemetry["turns"] < budget["max_turns"]:
            telemetry["reflection"] = True
            messages.append({"role": "user", "content": "Perform exactly one outcome-blind self-reflection. You receive no correctness signal and no gold answer. Recheck the mathematics and option wording, then output only the revised label inside <answer>...</answer>."})
            response, used = _call(client, messages, budget); usage.append(used); telemetry["turns"] += 1
            messages.append({"role": "assistant", "content": response})
        elif harness == "H4" and telemetry["turns"] < budget["max_turns"]:
            first_eval = evaluate(response, item["correct_choice"], item["choices"])
            if not first_eval["em"]:
                telemetry["oracle_feedback"] = True
                messages.append({"role": "user", "content": "The evaluator marked the previous choice incorrect. The correct answer is withheld. Re-solve once and output only the revised label inside <answer>...</answer>."})
                response, used = _call(client, messages, budget); usage.append(used); telemetry["turns"] += 1
                messages.append({"role": "assistant", "content": response})
        scored = evaluate(response, item["correct_choice"], item["choices"])
        result = {"task_id": str(item["id"]), "arm": arm, "harness": harness, "hard": int(scored["em"]), "soft": scored["f1"], "predicted_label": scored["predicted_label"], "response": response, "telemetry": telemetry, "usage": usage, "error": ""}
    except Exception as error:
        result = {"task_id": str(item["id"]), "arm": arm, "harness": harness, "hard": 0, "soft": 0.0, "predicted_label": "", "response": "", "telemetry": telemetry, "usage": usage, "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
    write_json(out / "conversation.json", messages)
    write_json(result_path, result, immutable=True)
    return result


def s0(root: Path) -> dict[str, Any]:
    files = {
        role: {"path": str(path), "count": len(read_json(path)), "sha256": sha256(path)}
        for role, path in {
            "train": SPLIT/"train/items.json",
            "method_val10": SPLIT/"method_val10/items.json",
            "harness_val8": SPLIT/"harness_val8/items.json",
            "locked_test124": SPLIT/"test/items.json",
        }.items()
    }
    manifest = {"schema_version": 1, "status": "frozen", "protocol": CONFIG, "data": files, "test_access": False}
    write_json(root/"S0/freeze_manifest.json", manifest); return manifest


def s1(root: Path) -> dict[str, Any]:
    arms = {"no_skill": {"entrypoint": "", "sha256": hashlib.sha256(b"").hexdigest()}}
    for arm,path in ARM_PATHS.items():
        if not path.is_file(): raise RuntimeError(f"missing frozen skill: {path}")
        arms[arm] = {"entrypoint": str(path), "sha256": sha256(path)}
    value={"schema_version":1,"status":"frozen_import_only","generation_seed":42,"arms":arms,"test_access":False}
    write_json(root/"S1/freeze_manifest.json",value); return value


def _require(root: Path) -> None:
    for p in [root/"S0/freeze_manifest.json",root/"S1/freeze_manifest.json"]:
        if not p.is_file(): raise RuntimeError(f"missing prerequisite: {p}")


def run_matrix(root: Path, phase: str, split: str, arm: str, repeat: int, base_url: str, workers: int, budget_name: str = "") -> dict[str, Any]:
    _require(root)
    if split == "val8": rows=read_json(SPLIT/"harness_val8/items.json")
    elif split == "test124":
        gate=root/("S9/qualification_freeze.json" if phase=="S9" else "S3/qualification_freeze.json")
        if not gate.is_file(): raise RuntimeError(f"locked test requires freeze: {gate}")
        rows=read_json(SPLIT/"test/items.json")
    else: raise ValueError(split)
    if phase=="S2": harnesses=HARNESSES; budget=CONFIG["default_budget"]; budget_name="Default"
    elif phase=="S4": harnesses=HARNESSES; budget=CONFIG["default_budget"]; budget_name="Default"
    elif phase=="S9": harnesses=("H2",); budget=CONFIG["s9_budgets"][budget_name]
    else: raise ValueError(phase)
    results=[]
    work=[]
    for harness in harnesses:
        for item in rows:
            out=root/f"{phase}/{split}/{budget_name}/{harness}/repeat_{repeat}/{arm}/{item['id']}"
            work.append((harness,item,out))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run_task,item=item,arm=arm,harness=h,budget=budget,base_url=base_url,out=out) for h,item,out in work]
        for i,future in enumerate(as_completed(futures),1):
            results.append(future.result())
            if i%10==0 or i==len(work): print(f"{phase} {split} {arm} repeat{repeat} {budget_name}: {i}/{len(work)}",flush=True)
    budget_exhausted=sum("timed out" in str(x.get("error","")).lower() for x in results) if phase=="S9" else 0
    infrastructure=sum(bool(x.get("error")) for x in results)-budget_exhausted
    summary={"schema_version":1,"status":"complete","phase":phase,"split":split,"arm":arm,"repeat":repeat,"budget_name":budget_name,"effective_budget":budget,"task_executions":len(results),"hard_mean":sum(x["hard"] for x in results)/len(results),"budget_exhausted":budget_exhausted,"infrastructure_errors":infrastructure}
    write_json(root/f"{phase}/summaries/{split}_{budget_name}_{arm}_repeat{repeat}.json",summary); return summary


def freeze(root: Path, phase: str) -> dict[str, Any]:
    if phase=="S3":
        paths=[root/f"S2/summaries/val8_Default_{arm}_repeat1.json" for arm in ARMS]; expected=len(ARMS)*len(HARNESSES)*8
    else:
        paths=[root/f"S9/summaries/val8_{budget}_{arm}_repeat1.json" for budget in CONFIG["s9_budgets"] for arm in ARMS]; expected=12*8
    values=[]
    for p in paths:
        if not p.is_file(): raise RuntimeError(f"missing summary: {p}")
        x=read_json(p)
        if x["infrastructure_errors"]: raise RuntimeError(f"infrastructure errors remain: {p}")
        values.append({"path":str(p),"sha256":sha256(p),"budget_exhausted":x["budget_exhausted"]})
    value={"schema_version":1,"status":"qualified_code_and_interface_only","phase":phase,"task_executions":expected,"evaluation_seed":42,"performance_used_for_tuning":False,"test_access":False,"summaries":values}
    write_json(root/("S3/qualification_freeze.json" if phase=="S3" else "S9/qualification_freeze.json"),value); return value


def finalize(root: Path) -> dict[str, Any]:
    """Fail closed unless every frozen qualification and locked-test cell is complete."""
    required = [
        root / "S0/freeze_manifest.json",
        root / "S1/freeze_manifest.json",
        root / "S3/qualification_freeze.json",
        root / "S9/qualification_freeze.json",
    ]
    for path in required:
        if not path.is_file():
            raise RuntimeError(f"missing freeze artifact: {path}")

    # Frozen inputs must still match the bytes used when S0/S1 were created.
    s0_value, s1_value = read_json(required[0]), read_json(required[1])
    for item in s0_value["data"].values():
        path = Path(item["path"])
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise RuntimeError(f"S0 input hash mismatch: {path}")
    for item in s1_value["arms"].values():
        if not item["entrypoint"]:
            continue
        path = Path(item["entrypoint"])
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise RuntimeError(f"S1 skill hash mismatch: {path}")

    matrices = [
        ("S2", "val8", ("Default",), HARNESSES, (1,), 8, False),
        ("S4", "test124", ("Default",), HARNESSES, (1, 2, 3), 124, False),
        ("S9_val", "val8", tuple(CONFIG["s9_budgets"]), ("H2",), (1,), 8, False),
        ("S9_test", "test124", tuple(CONFIG["s9_budgets"]), ("H2",), (1, 2, 3), 124, True),
    ]
    audits: dict[str, Any] = {}
    for label, split, budgets, harnesses, repeats, task_count, allow_timeout in matrices:
        phase = "S9" if label.startswith("S9_") else label
        observed: set[tuple[str, str, int, str, str]] = set()
        timeout_errors = infrastructure_errors = 0
        summary_paths: list[Path] = []
        for budget in budgets:
            for arm in ARMS:
                for repeat in repeats:
                    summary = root / phase / "summaries" / f"{split}_{budget}_{arm}_repeat{repeat}.json"
                    if not summary.is_file():
                        raise RuntimeError(f"missing summary: {summary}")
                    summary_value = read_json(summary)
                    expected_cell = len(harnesses) * task_count
                    if summary_value["task_executions"] != expected_cell:
                        raise RuntimeError(f"summary count mismatch: {summary}")
                    if summary_value["infrastructure_errors"]:
                        raise RuntimeError(f"infrastructure errors remain: {summary}")
                    summary_paths.append(summary)
                    for harness in harnesses:
                        cell = root / phase / split / budget / harness / f"repeat_{repeat}" / arm
                        paths = list(cell.glob("*/result.json"))
                        if len(paths) != task_count:
                            raise RuntimeError(f"result count mismatch: {cell}: {len(paths)}/{task_count}")
                        for path in paths:
                            result = read_json(path)
                            key = (budget, harness, repeat, arm, str(result["task_id"]))
                            if key in observed:
                                raise RuntimeError(f"duplicate observation key: {key}")
                            observed.add(key)
                            error = str(result.get("error", "")).lower()
                            if not error:
                                continue
                            if allow_timeout and ("timeout" in error or "timed out" in error):
                                timeout_errors += 1
                            else:
                                infrastructure_errors += 1
        expected = len(budgets) * len(harnesses) * len(repeats) * len(ARMS) * task_count
        if len(observed) != expected or infrastructure_errors:
            raise RuntimeError(
                f"{label} audit failed: observations={len(observed)}/{expected}, "
                f"infrastructure_errors={infrastructure_errors}"
            )
        audits[label] = {
            "status": "complete",
            "task_executions": expected,
            "unique_observation_keys": len(observed),
            "budget_exhausted": timeout_errors,
            "infrastructure_errors": infrastructure_errors,
            "summary_count": len(summary_paths),
            "summary_hashes": {str(p.relative_to(root)): sha256(p) for p in summary_paths},
        }

    value = {
        "schema_version": 1,
        "status": "complete",
        "benchmark": CONFIG["benchmark"],
        "model": CONFIG["model"],
        "generation_seed": CONFIG["generation_seed"],
        "evaluation_seed": CONFIG["evaluation_seed"],
        "freeze_hashes": {str(p.relative_to(root)): sha256(p) for p in required},
        "audits": audits,
    }
    # The original completion manifest freezes the published one-repeat S9.
    # Keep it immutable and write the expanded diagnostic to a new manifest.
    write_json(root / "completion_manifest_s9_repeat3.json", value, immutable=True)
    return value


def main(argv=None) -> int:
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="command",required=True)
    for name in ["S0","S1","finalize"]: q=sub.add_parser(name); q.add_argument("--root",type=Path,default=DEFAULT_ROOT)
    q=sub.add_parser("run"); q.add_argument("--root",type=Path,default=DEFAULT_ROOT); q.add_argument("--phase",choices=("S2","S4","S9"),required=True); q.add_argument("--split",choices=("val8","test124"),required=True); q.add_argument("--arm",choices=ARMS,required=True); q.add_argument("--repeat",type=int,default=1); q.add_argument("--budget",choices=tuple(CONFIG["s9_budgets"]),default=""); q.add_argument("--base-url",required=True); q.add_argument("--workers",type=int,default=24)
    q=sub.add_parser("freeze"); q.add_argument("--root",type=Path,default=DEFAULT_ROOT); q.add_argument("--phase",choices=("S3","S9"),required=True)
    a=p.parse_args(argv)
    if a.command=="S0": value=s0(a.root)
    elif a.command=="S1": value=s1(a.root)
    elif a.command=="finalize": value=finalize(a.root)
    elif a.command=="freeze": value=freeze(a.root,a.phase)
    else: value=run_matrix(a.root,a.phase,a.split,a.arm,a.repeat,a.base_url,a.workers,a.budget)
    print(json.dumps(value,indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
