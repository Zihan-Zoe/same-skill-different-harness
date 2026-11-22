"""Judge every unresolved failure in the paper's repeat-1 source cohort.

The source condition is NoSkill + H1 + Medium.  Existing evidence-backed roots
and the separately audited LiveMath labels remain frozen.  This script only
fills an independent, explicitly model-assisted sensitivity ledger; it never
edits the paper's original source labels.

Run from the repository root with ``uv run --no-project python``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from agentrx_stratified import signature, stable_key
from pipeline import REPO


OUT = REPO / "iclr_paper/eval/20260923/agentrx_paper_source_full"
SOURCE = REPO / "iclr_paper/eval/20260919/agentrx_full/results/root_cause_annotations.jsonl.gz"
PRIOR = REPO / "iclr_paper/eval/20260920/agentrx_stratified/results/judgments.jsonl"
LIVEMATH = REPO / "iclr_paper/eval/20260920/livemath_three_root_audit/results/execution_judgments.jsonl.gz"
MANIFEST = OUT / "sample_manifest.jsonl.gz"
JUDGMENTS = OUT / "results/judgments.jsonl"
ROOTS = {
    "procedural", "reasoning_planning", "execution_tool", "state_grounding",
    "horizon_termination", "factual_knowledge_recall",
    "unjustified_abstention_calibration", "evaluation_answer_contract",
}
GPUS = (4, 5, 6, 7)
PORTS = tuple(8100 + gpu for gpu in GPUS)
ENDPOINTS = tuple(f"http://127.0.0.1:{port}/v1" for port in PORTS)
SERVE_SCRIPT = REPO / "scripts/serve_paper1_qwen35_9b.sh"
JUDGE_SCRIPT = REPO / "paper1_final_implenment/root_cause/agentrx_stratified.py"


def stream_gzip(path: Path):
    with gzip.open(path, "rt") as handle:
        for line in handle:
            yield json.loads(line)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_cohort() -> tuple[list[dict], dict]:
    livemath = {}
    for row in stream_gzip(LIVEMATH):
        root = "execution_tool" if row["evidence_status"] == "runtime_excluded" else row["best_root"]
        livemath[row["execution_id"]] = {"ambiguous": "undetermined", "reasoning": "reasoning_planning"}.get(root, root)
    counts = Counter()
    unresolved = []
    for row in stream_gzip(SOURCE):
        if (row["benchmark"] == "BigCode" or row["skill"] != "NoSkill"
                or row["harness"] != "H1" or row["budget"] != "Medium"
                or int(row["repeat"]) != 1 or float(row["score"]) >= 1):
            continue
        counts["source_failures"] += 1
        root = row.get("primary_root") or row.get("provisional_root")
        if row["benchmark"] == "LiveMath":
            root = livemath.get(row["execution_id"], "undetermined")
        if root in ROOTS:
            counts["frozen_assigned"] += 1
            continue
        counts["unassigned"] += 1
        updated = dict(row)
        updated.update({
            "failure_signature": signature(row),
            "stratum_id": "paper_repeat1_full_cohort",
            "stratum_population": 1,
            "stratum_sample_n": 1,
            "inclusion_probability": 1.0,
            "sampling_weight": 1.0,
        })
        unresolved.append(updated)
    if counts != Counter(source_failures=3939, frozen_assigned=2225, unassigned=1714):
        raise ValueError(f"Paper cohort changed: {dict(counts)}")
    ids = [row["execution_id"] for row in unresolved]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate execution IDs in source cohort")
    unresolved.sort(key=lambda row: stable_key(row["execution_id"], 43))
    return unresolved, dict(counts)


def prepare() -> None:
    if MANIFEST.exists() or JUDGMENTS.exists():
        raise FileExistsError("A prepared/run cohort exists; preserve it and resume with 'launch'")
    rows, counts = source_cohort()
    OUT.mkdir(parents=True, exist_ok=True)
    JUDGMENTS.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(MANIFEST, "wt", compresslevel=5) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    wanted = {row["execution_id"] for row in rows}
    reused = {}
    with PRIOR.open() as handle:
        for line in handle:
            row = json.loads(line)
            execution_id = row["execution_id"]
            if execution_id not in wanted:
                continue
            if execution_id in reused or row.get("error"):
                raise ValueError(f"Prior AgentRx judgment invalid or duplicate: {execution_id}")
            reused[execution_id] = {**row, "judge_origin": "reused_stratified_20260920"}
    if len(reused) != 74:
        raise ValueError(f"Expected 74 existing judgments, got {len(reused)}")
    with JUDGMENTS.open("w") as handle:
        for row in rows:
            if row["execution_id"] in reused:
                handle.write(json.dumps(reused[row["execution_id"]], ensure_ascii=False) + "\n")
    prior_runtime = json.loads((PRIOR.parents[1] / "qwen_runtime_config.json").read_text())
    prior_runtime["base_urls"] = list(ENDPOINTS)
    prior_runtime["serve_command"] = (
        "CUDA_VISIBLE_DEVICES=<4-7> HOST=127.0.0.1 PORT=<8104-8107> "
        "MAX_MODEL_LEN=65536 MAX_NUM_SEQS=12 HF_HUB_OFFLINE=1 "
        "TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 "
        "bash scripts/serve_paper1_qwen35_9b.sh serve"
    )
    (OUT / "qwen_runtime_config.json").write_text(
        json.dumps(prior_runtime, ensure_ascii=False, indent=2) + "\n"
    )
    protocol = {
        "cohort": "All repeat-1 NoSkill+H1+Medium failed sources, excluding BigCode",
        "cohort_counts": counts,
        "frozen_assigned_policy": "Preserve all 2,225 existing root labels; judge only 1,714 unassigned",
        "source_ledger": str(SOURCE.relative_to(REPO)),
        "source_ledger_sha256": sha256(SOURCE),
        "livemath_override": str(LIVEMATH.relative_to(REPO)),
        "livemath_override_sha256": sha256(LIVEMATH),
        "prior_judgments": str(PRIOR.relative_to(REPO)),
        "prior_judgments_sha256": sha256(PRIOR),
        "manifest": str(MANIFEST.relative_to(REPO)),
        "manifest_sha256": sha256(MANIFEST),
        "reused_exact_id_judgments": len(reused),
        "new_judgments_required": len(rows) - len(reused),
        "sampling": "census of unassigned paper sources; inclusion_probability=1",
        "judge_protocol": "same pinned AgentRx judge, taxonomy and post-hoc reference/evaluator context as 20260920 stratified study",
        "endpoints": list(ENDPOINTS),
        "gpu_indices": list(GPUS),
        "concurrency": 16,
        "output": str(JUDGMENTS.relative_to(REPO)),
        "source_outcome_rule": "source score < 1; no matched intervention outcome read by judge",
        "qwen_runtime_config": str((OUT / "qwen_runtime_config.json").relative_to(REPO)),
    }
    (OUT / "resolved_config.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(protocol, ensure_ascii=False, indent=2), flush=True)


def ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def launch() -> None:
    if not MANIFEST.is_file() or not JUDGMENTS.is_file():
        raise FileNotFoundError("Run 'prepare' first")
    if any(ready(port) for port in PORTS):
        raise RuntimeError("A selected port already has a model service; refusing to take it over")
    logs = OUT / "runtime"
    logs.mkdir(exist_ok=True)
    processes = []
    log_handles = []
    env_base = os.environ.copy()
    env_base.update({
        "HOST": "127.0.0.1", "MAX_MODEL_LEN": "65536", "MAX_NUM_SEQS": "12",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "AGENTRX_LOCAL_MODEL": "Qwen/Qwen3.5-9B",
    })
    try:
        for gpu, port in zip(GPUS, PORTS):
            env = dict(env_base, CUDA_VISIBLE_DEVICES=str(gpu), PORT=str(port))
            log = (logs / f"vllm_gpu{gpu}.log").open("a")
            log_handles.append(log)
            process = subprocess.Popen(
                ["bash", str(SERVE_SCRIPT), "serve"], cwd=REPO, env=env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            processes.append(process)
            print(f"Started GPU {gpu} endpoint {port}, pid {process.pid}", flush=True)
        deadline = time.monotonic() + 420
        while not all(ready(port) for port in PORTS):
            failed = [process.pid for process in processes if process.poll() is not None]
            if failed:
                raise RuntimeError(f"vLLM process exited during startup: {failed}")
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for four local Qwen endpoints")
            time.sleep(5)
        print("All four endpoints ready; judging remaining unassigned sources", flush=True)
        cmd = [
            sys.executable, str(JUDGE_SCRIPT), "run", "--manifest", str(MANIFEST),
            "--output", str(JUDGMENTS), "--endpoints", ",".join(ENDPOINTS),
            "--concurrency", "16",
        ]
        with (logs / "judge.log").open("a") as log:
            judge = subprocess.Popen(cmd, cwd=REPO, env=env_base, stdout=log,
                                     stderr=subprocess.STDOUT)
            start = time.monotonic()
            while judge.poll() is None:
                time.sleep(20)
                with JUDGMENTS.open() as handle:
                    completed = sum(1 for _ in handle)
                print(f"AgentRx progress: {completed}/1714, elapsed {round(time.monotonic()-start)} s", flush=True)
            if judge.returncode:
                raise subprocess.CalledProcessError(judge.returncode, cmd)
        with JUDGMENTS.open() as handle:
            current = [json.loads(line) for line in handle]
        errors = sum(bool(row.get("error")) for row in current)
        if errors:
            print(f"Retrying {errors} errors with compact fallback", flush=True)
            retry = [sys.executable, str(JUDGE_SCRIPT), "retry-errors", "--manifest", str(MANIFEST),
                     "--output", str(JUDGMENTS), "--endpoints", ",".join(ENDPOINTS)]
            with (logs / "compact_retry.log").open("a") as log:
                subprocess.run(retry, cwd=REPO, env=env_base, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
        print("Judge run finished", flush=True)
    finally:
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for log in log_handles:
            log.close()
        print("Stopped the four dedicated vLLM services", flush=True)


def summarize() -> None:
    manifest = list(stream_gzip(MANIFEST))
    by_id = {}
    with JUDGMENTS.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["execution_id"] in by_id:
                raise ValueError(f"Duplicate judgment: {row['execution_id']}")
            by_id[row["execution_id"]] = row
    manifest_ids = {row["execution_id"] for row in manifest}
    if len(manifest) != 1714 or set(by_id) != manifest_ids:
        raise ValueError(f"Incomplete judgment ledger: {len(by_id)}/{len(manifest)}")
    rows = list(by_id.values())
    origins = Counter(row.get("judge_origin", "new_20260923") for row in rows)
    errors = [row["execution_id"] for row in rows if row.get("error")]
    labels = Counter(row.get("paper1_root", "undetermined") for row in rows)
    if errors:
        print(f"Warning: {len(errors)} unresolved inference errors", flush=True)
    summary = {
        "cohort": "repeat-1 NoSkill+H1+Medium source failures; BigCode excluded",
        "total_source_failures": 3939,
        "frozen_existing_assigned": 2225,
        "formerly_unassigned_judged": len(rows),
        "judge_origins": dict(origins),
        "new_judge_assigned": len(rows) - labels["undetermined"],
        "still_undetermined": labels["undetermined"],
        "inference_errors": len(errors),
        "judge_label_counts": dict(labels),
        "by_benchmark": {},
        "by_model": {},
        "critical_step_recorded": sum(row.get("critical_step") is not None for row in rows),
        "trajectory_truncated_for_fallback": sum(bool(row.get("trajectory_truncated_for_fallback")) for row in rows),
        "usage_lower_bound": {
            key: sum(int((row.get("judge_usage") or {}).get(key, 0)) for row in rows)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
        "human_gold": False,
        "paper_main_table_updated": False,
    }
    for field in ("benchmark", "model"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[field]].append(row)
        target = summary["by_benchmark" if field == "benchmark" else "by_model"]
        for name, group in sorted(groups.items()):
            counts = Counter(row.get("paper1_root", "undetermined") for row in group)
            target[name] = {
                "n": len(group), "label_counts": dict(counts),
                "assigned_percent": 100 * (len(group) - counts["undetermined"]) / len(group),
            }
    (OUT / "results/summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "launch", "summarize"))
    args = parser.parse_args()
    {"prepare": prepare, "launch": launch, "summarize": summarize}[args.command]()


if __name__ == "__main__":
    main()
