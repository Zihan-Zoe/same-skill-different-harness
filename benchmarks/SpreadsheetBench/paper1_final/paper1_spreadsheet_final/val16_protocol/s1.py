"""Native non-full S1 generation and package freezing."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .io_utils import atomic_write_text, read_json, sha256_file, tree_hash, write_json
from .model_api import chat_completion
from .paths import (
    BLANK_SKILL,
    DATASET_ROOT,
    EXTERNAL_SKILLOPT,
    PACKAGE,
    REPOSITORY,
    TRACE2SKILL_RELEASED,
)
from .recalculation import formula_cache_diagnostics

MODEL = "Qwen/Qwen3.5-9B"
SEED = 42


def _require_s0(root: Path) -> dict[str, Any]:
    path = root.resolve() / "S0/freeze_manifest.json"
    if not path.is_file():
        raise RuntimeError("run S0 freeze before S1")
    manifest = read_json(path)
    if manifest.get("status") != "nonfull_infrastructure_frozen_test_locked":
        raise RuntimeError("invalid S0 freeze")
    if manifest["dataset"]["locked_test"]["rows_materialized_in_run"] != 0:
        raise RuntimeError("test rows must remain absent during non-full S1")
    current_code_hash, current_files = tree_hash(PACKAGE)
    frozen_code_hash = manifest["code"]["tree_sha256"]
    if current_code_hash != frozen_code_hash:
        amendment_path = root.resolve() / "S0/code_amendment.json"
        if not amendment_path.is_file():
            raise RuntimeError("clean protocol code drift after S0 freeze")
        amendment = read_json(amendment_path)
        frozen_files = manifest["code"]["files"]
        changed_files = sorted(
            name
            for name in set(frozen_files) | set(current_files)
            if frozen_files.get(name) != current_files.get(name)
        )
        if (
            amendment.get("amendment_type") != "post_s1_audit_classification_fix"
            or amendment.get("pre_amendment_tree_sha256") != frozen_code_hash
            or amendment.get("post_amendment_tree_sha256") != current_code_hash
            or amendment.get("changed_files") != changed_files
            or changed_files != ["s1.py"]
            or amendment.get("model_calls_required") is not False
            or amendment.get("scores_modified") is not False
        ):
            raise RuntimeError("invalid or stale post-S0 code amendment")
        manifest = {**manifest, "accepted_code_amendment": amendment}
    return manifest


def _package_manifest(*, root: Path, arm: str, source_method: str, generation_data: dict[str, Any]) -> dict[str, Any]:
    package = root / "frozen_packages" / arm / "package"
    digest, files = tree_hash(package)
    manifest = {
        "schema_version": 1,
        "arm": arm,
        "source_method": source_method,
        "generation_seed": SEED if arm != "no_skill" else None,
        "package_tree_sha256": digest,
        "files": files,
        "generation_data": generation_data,
        "retrieval": False,
        "loading": "same complete fixed package for every task",
        "test_split_used": False,
    }
    write_json(root / "frozen_packages" / arm / "manifest.json", manifest, immutable=True)
    return manifest


def freeze_no_skill(root: Path) -> dict[str, Any]:
    _require_s0(root)
    package = root.resolve() / "frozen_packages/no_skill/package"
    package.mkdir(parents=True, exist_ok=True)
    atomic_write_text(package / "SKILL.md", "", immutable=True)
    return _package_manifest(root=root.resolve(), arm="no_skill", source_method="none", generation_data={"count": 0})


def freeze_trace2skill(root: Path) -> dict[str, Any]:
    s0 = _require_s0(root)
    expected = s0["external_dependencies"]["trace2skill_released_35b"]["tree_sha256"]
    actual, _ = tree_hash(TRACE2SKILL_RELEASED)
    if actual != expected:
        raise RuntimeError("released Trace2Skill-35B package drift")
    destination = root.resolve() / "frozen_packages/trace2skill_35b/package"
    if destination.exists():
        current, _ = tree_hash(destination)
        if current != actual:
            raise RuntimeError("existing Trace2Skill frozen package differs")
    else:
        shutil.copytree(TRACE2SKILL_RELEASED, destination)
    return _package_manifest(
        root=root.resolve(),
        arm="trace2skill_35b",
        source_method="Trace2Skill released self-deepen 35B combined",
        generation_data={
            "declared_split": "official SpreadsheetBench development rows 0:200",
            "task_level_source_manifest_available": False,
            "skillopt_split_test_overlap_status": "unknown",
            "eligible_for_skillopt_split_primary_s4": False,
            "qualification_use": "interface-only on common_eval_val16",
            "external_evolution_rerun": False,
        },
    )


def import_skillopt_qualification(
    root: Path, *, source_skill: Path, source_manifest: Path
) -> dict[str, Any]:
    """Import a lineage-audited native-init skill for VAL16 qualification only."""
    s0 = _require_s0(root)
    root = root.resolve()
    source_skill = source_skill.resolve()
    source_manifest = source_manifest.resolve()
    manifest = read_json(source_manifest)
    expected_skill_hash = str(manifest.get("frozen_skill_sha256") or "")
    actual_skill_hash = sha256_file(source_skill)
    if expected_skill_hash != actual_skill_hash:
        raise RuntimeError("imported SkillOpt skill hash does not match its source manifest")
    if manifest.get("method") != "skillopt" or manifest.get("model") != MODEL:
        raise RuntimeError("imported artifact is not the expected Qwen SkillOpt skill")
    if int(manifest.get("evolution_request_seed", -1)) != SEED:
        raise RuntimeError("imported SkillOpt generation seed is not 42")
    if manifest.get("test_locked") is not True:
        raise RuntimeError("imported SkillOpt artifact did not keep test locked")
    if manifest.get("common_evaluation_eligible") is not True:
        raise RuntimeError("imported SkillOpt artifact is not eligible for common VAL16")

    train_source = s0["dataset"]["partitions"]["skillopt_train"]["source_roles"][0]
    selection_source = next(
        record
        for record in s0["dataset"]["partitions"]["method_val24"]["source_roles"]
        if record["role"] == "native_selection_val"
    )
    harness_val = s0["dataset"]["partitions"]["harness_val16"]
    if manifest.get("train", {}).get("source_sha256") != train_source["sha256"]:
        raise RuntimeError("imported SkillOpt train80 hash differs from the frozen split")
    if manifest.get("selection", {}).get("source_sha256") != selection_source["sha256"]:
        raise RuntimeError("imported SkillOpt selection-val8 hash differs from the frozen split")
    if selection_source["sha256"] == harness_val["source_roles"][0]["sha256"]:
        raise RuntimeError("SkillOpt selection data overlaps the qualification split")

    package = root / "frozen_packages/skillopt/package"
    package.mkdir(parents=True, exist_ok=True)
    destination = package / "SKILL.md"
    if destination.exists() and sha256_file(destination) != actual_skill_hash:
        raise RuntimeError("existing qualification SkillOpt package differs")
    if not destination.exists():
        shutil.copyfile(source_skill, destination)
    generation_data = {
        "purpose": "H0-H4 common_eval_val16 code/interface qualification only",
        "qualification_only": True,
        "eligible_for_primary_s4": False,
        "reason_not_primary": "native initial.md; formal paper protocol is blank-init",
        "train_count": 80,
        "train_sha256": train_source["sha256"],
        "selection_count": 8,
        "selection_sha256": selection_source["sha256"],
        "qualification_count": 16,
        "qualification_sha256": harness_val["source_roles"][0]["sha256"],
        "qualification_data_used_for_generation_or_selection": False,
        "initialization": "native external SkillOpt initial.md",
        "source_skill": str(source_skill),
        "source_skill_sha256": actual_skill_hash,
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256_file(source_manifest),
    }
    write_json(
        root / "S1/method_runs/skillopt/seed42/qualification_import.json",
        generation_data,
        immutable=True,
    )
    return _package_manifest(
        root=root,
        arm="skillopt",
        source_method="native external SkillOpt; imported for qualification only",
        generation_data=generation_data,
    )


def _catalog_prompt(rows: list[dict[str, Any]]) -> str:
    entries = []
    for index, row in enumerate(rows, start=1):
        instruction = " ".join(str(row["instruction"]).split())
        entries.append(f"{index}. type={row.get('instruction_type', 'unknown')}\n   task={instruction}")
    return "\n".join(entries)


def _clean_skill(text: str) -> str:
    value = text.strip()
    fenced = re.fullmatch(r"```(?:markdown|md)?\s*(.*?)\s*```", value, flags=re.DOTALL)
    if fenced:
        value = fenced.group(1).strip()
    if len(value) < 200:
        raise RuntimeError("Direct-Synthesis returned an implausibly short skill")
    return value + "\n"


def run_direct_synthesis(root: Path, *, base_url: str) -> dict[str, Any]:
    s0 = _require_s0(root)
    root = root.resolve()
    catalog_path = Path(s0["dataset"]["direct_synthesis_catalog104"]["path"])
    if sha256_file(catalog_path) != s0["dataset"]["direct_synthesis_catalog104"]["sha256"]:
        raise RuntimeError("Direct-Synthesis catalog drift")
    rows = read_json(catalog_path)
    messages = [
        {
            "role": "system",
            "content": (
                "You synthesize one portable SpreadsheetBench domain skill. Produce only the "
                "general reusable skill in Markdown. Do not include task IDs, copied answers, "
                "specific expected cell values, or a discussion of this request. The package "
                "must guide a code-generating spreadsheet agent using Python and openpyxl."
            ),
        },
        {
            "role": "user",
            "content": (
                "Create one frozen domain skill from this development catalog in a single call. "
                "There is no rollout, execution feedback, validation feedback, or revision.\n\n" + _catalog_prompt(rows)
            ),
        },
    ]
    response, usage, request = chat_completion(
        base_url=base_url,
        model=MODEL,
        messages=messages,
        seed=SEED,
        max_tokens=16384,
    )
    native = root / "S1/method_runs/direct_synthesis/seed42"
    write_json(native / "request.json", request, immutable=True)
    write_json(native / "usage.json", usage, immutable=True)
    atomic_write_text(native / "raw_response.md", response, immutable=True)
    skill = _clean_skill(response)
    package = root / "frozen_packages/direct_synthesis/package"
    atomic_write_text(package / "SKILL.md", skill, immutable=True)
    ids = [str(row["id"]) for row in rows]
    generation_data = {
        "count": len(rows),
        "task_ids": ids,
        "catalog_sha256": sha256_file(catalog_path),
        "roles": ["skillopt_train", "method_val24"],
        "model_calls": 1,
        "rollouts": 0,
        "feedback": False,
    }
    write_json(native / "generation_data.json", generation_data, immutable=True)
    write_json(
        native / "generation_config.json",
        {
            "model": MODEL,
            "seed": SEED,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 16384,
            "enable_thinking": False,
        },
        immutable=True,
    )
    return _package_manifest(
        root=root,
        arm="direct_synthesis",
        source_method="single-call Direct-Synthesis",
        generation_data=generation_data,
    )


def skillopt_command(root: Path, *, base_url: str, workers: int = 24) -> list[str]:
    root = root.resolve()
    return [
        sys.executable,
        "-m",
        "SpreadsheetBench.paper1_final.paper1_spreadsheet_final.val16_protocol.skillopt_entry",
        "--config",
        str(EXTERNAL_SKILLOPT / "configs/spreadsheetbench/default.yaml"),
        "--backend",
        "qwen_chat",
        "--optimizer_backend",
        "qwen_chat",
        "--target_backend",
        "qwen_chat",
        "--optimizer_model",
        MODEL,
        "--target_model",
        MODEL,
        "--qwen_chat_base_url",
        base_url,
        "--qwen_chat_api_key",
        "EMPTY",
        "--qwen_chat_temperature",
        "0",
        "--qwen_chat_timeout_seconds",
        "660",
        "--qwen_chat_max_tokens",
        "16384",
        "--qwen_chat_enable_thinking",
        "false",
        "--skill_init",
        str(BLANK_SKILL),
        "--num_epochs",
        "4",
        "--train_size",
        "80",
        "--batch_size",
        "40",
        "--accumulation",
        "1",
        "--seed",
        str(SEED),
        "--split_mode",
        "split_dir",
        "--split_dir",
        str(root / "S0/method_split"),
        "--data_root",
        str(DATASET_ROOT),
        "--sel_env_num",
        "24",
        "--eval_test",
        "false",
        "--workers",
        str(workers),
        "--max_api_workers",
        str(workers),
        "--analyst_workers",
        "16",
        "--max_turns",
        "30",
        "--cfg-options",
        "env.exec_timeout=1800",
        "--out_root",
        str(root / "S1/method_runs/skillopt/seed42/native"),
    ]


def run_skillopt(root: Path, *, base_url: str, workers: int = 24) -> None:
    _require_s0(root)
    command = skillopt_command(root, base_url=base_url, workers=workers)
    run_dir = root.resolve() / "S1/method_runs/skillopt/seed42"
    write_json(run_dir / "resolved_command.json", command, immutable=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            (str(REPOSITORY), str(EXTERNAL_SKILLOPT), env.get("PYTHONPATH", "")),
        )
    )
    subprocess.run(command, cwd=EXTERNAL_SKILLOPT, env=env, check=True)


def _skillopt_formula_output_audit(
    native: Path, s0: dict[str, Any]
) -> dict[str, Any]:
    """Audit native rollout outputs before their scores can support a freeze.

    Native SkillOpt instructs the spreadsheet agent to write literal values in
    scored cells. Therefore any scored formula means that the native evaluator
    may have observed a missing openpyxl cache and the evolution lineage is not
    safe to freeze. This is an audit only; it does not rewrite external outputs.
    """
    items: dict[str, dict[str, Any]] = {}
    for role in ("skillopt_train", "method_val24"):
        for row in read_json(Path(s0["dataset"]["partitions"][role]["path"])):
            items[str(row["id"])] = row

    prediction_files = sorted(native.glob("**/predictions/*/*_pred.xlsx"))
    formula_outputs: list[dict[str, Any]] = []
    evaluator_rejected_outputs: list[dict[str, Any]] = []
    unmapped_outputs: list[str] = []
    missing_or_failed_recalculation: list[str] = []
    timeout_results: list[dict[str, str]] = []
    total_formula_cells = 0
    total_missing_caches = 0
    def inspect(
        prediction: Path,
    ) -> tuple[Path, str, dict[str, Any] | None, str | None]:
        task_id = prediction.parent.name
        item = items.get(task_id)
        if item is None:
            return prediction, task_id, None, None
        try:
            diagnostics = formula_cache_diagnostics(
                prediction, str(item.get("answer_position", ""))
            )
        except Exception as error:  # malformed model-produced workbook
            return (
                prediction,
                task_id,
                None,
                f"{type(error).__name__}: {error}",
            )
        return prediction, task_id, diagnostics, None

    audit_workers = min(8, len(prediction_files)) or 1
    with ThreadPoolExecutor(max_workers=audit_workers) as pool:
        inspections = list(pool.map(inspect, prediction_files))
    invalid_workbooks: list[dict[str, str]] = []
    for prediction, task_id, diagnostics, diagnostic_error in inspections:
        relative_path = str(prediction.relative_to(native))
        telemetry_path = prediction.with_name(f"{prediction.stem}.recalculation.json")
        telemetry = read_json(telemetry_path) if telemetry_path.is_file() else None
        evaluator_invoked = bool(telemetry and telemetry.get("evaluator_invoked"))

        # A malformed workbook or failed recalculation is an expected model
        # failure when the adapter rejected it before evaluator access.  Keep
        # it in lineage, but do not require an unscored workbook to have valid
        # caches.  Conversely, missing telemetry or any unsafe evaluator-scored
        # output remains a hard freeze failure.
        if telemetry is not None and not evaluator_invoked:
            evaluator_rejected_outputs.append(
                {
                    "task_id": task_id,
                    "prediction": relative_path,
                    "telemetry": str(telemetry_path.relative_to(native)),
                    "failure_stage": telemetry.get("failure_stage"),
                    "error": str(telemetry.get("error", "")),
                }
            )
            continue
        if diagnostic_error is not None:
            invalid_workbooks.append(
                {
                    "task_id": task_id,
                    "prediction": relative_path,
                    "error": diagnostic_error,
                }
            )
            continue
        if diagnostics is None:
            unmapped_outputs.append(relative_path)
            continue
        if telemetry is None or not telemetry.get("ok") or not evaluator_invoked:
            missing_or_failed_recalculation.append(relative_path)
        if diagnostics["formula_cell_count"]:
            total_formula_cells += int(diagnostics["formula_cell_count"])
            total_missing_caches += int(diagnostics["missing_cache_count"])
            formula_outputs.append(
                {
                    "task_id": task_id,
                    "prediction": relative_path,
                    **diagnostics,
                }
            )

    result_files = sorted(native.glob("**/results.jsonl"))
    for result_file in result_files:
        with result_file.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("phase") == "timeout" or str(
                    record.get("fail_reason", "")
                ).startswith("task-timeout-"):
                    timeout_results.append(
                        {
                            "result_file": str(result_file.relative_to(native)),
                            "line": str(line_number),
                            "task_id": str(record.get("id", "")),
                            "fail_reason": str(record.get("fail_reason", "")),
                        }
                    )

    audit = {
        "schema_version": 1,
        "policy": (
            "every native SkillOpt scored output must pass the common recalculation "
            "adapter before its native evaluator; formula caches must be present"
        ),
        "audit_workers": audit_workers,
        "prediction_workbooks_scanned": len(prediction_files),
        "mapped_prediction_workbooks": len(prediction_files) - len(unmapped_outputs),
        "unmapped_prediction_workbooks": unmapped_outputs,
        "invalid_prediction_workbooks": invalid_workbooks,
        "evaluator_rejected_outputs": evaluator_rejected_outputs,
        "evaluator_rejected_output_count": len(evaluator_rejected_outputs),
        "missing_or_failed_recalculation": missing_or_failed_recalculation,
        "result_jsonl_files_scanned": len(result_files),
        "timeout_results": timeout_results,
        "formula_output_workbooks": formula_outputs,
        "scored_formula_cell_count": total_formula_cells,
        "missing_formula_cache_count": total_missing_caches,
        "safe_to_freeze": bool(prediction_files)
        and not unmapped_outputs
        and not invalid_workbooks
        and not missing_or_failed_recalculation
        and not timeout_results
        and total_missing_caches == 0,
    }
    return audit


def freeze_skillopt(root: Path) -> dict[str, Any]:
    s0 = _require_s0(root)
    root = root.resolve()
    native = root / "S1/method_runs/skillopt/seed42/native"
    best = native / "best_skill.md"
    runtime_state = native / "runtime_state.json"
    history = native / "history.json"
    if not best.is_file() or not runtime_state.is_file() or not history.is_file():
        raise RuntimeError("native SkillOpt run is incomplete")
    state = read_json(runtime_state)
    if int(state.get("last_completed_step", -1)) < 8:
        raise RuntimeError("SkillOpt did not complete the expected 8 update steps")
    formula_audit = _skillopt_formula_output_audit(native, s0)
    formula_audit_path = root / "S1/method_runs/skillopt/seed42/formula_output_audit.json"
    write_json(formula_audit_path, formula_audit, immutable=True)
    if not formula_audit["safe_to_freeze"]:
        raise RuntimeError(
            "SkillOpt formula-output audit failed; native rollout scores are not safe to freeze"
        )
    package = root / "frozen_packages/skillopt/package"
    skill = best.read_text(encoding="utf-8")
    if not skill.strip():
        raise RuntimeError("SkillOpt best skill is blank")
    atomic_write_text(package / "SKILL.md", skill, immutable=True)
    generation_data = {
        "train_count": 80,
        "validation_count": 24,
        "train_sha256": s0["dataset"]["partitions"]["skillopt_train"]["sha256"],
        "validation_sha256": s0["dataset"]["partitions"]["method_val24"]["sha256"],
        "blank_initialization": True,
        "expected_update_steps": 8,
        "native_best_skill_sha256": sha256_file(best),
        "native_runtime_state_sha256": sha256_file(runtime_state),
        "native_history_sha256": sha256_file(history),
        "formula_output_audit_sha256": sha256_file(formula_audit_path),
        "formula_output_audit": formula_audit,
        "best_step": state.get("best_step"),
        "best_score": state.get("best_score"),
    }
    write_json(
        root / "S1/method_runs/skillopt/seed42/generation_data.json",
        generation_data,
        immutable=True,
    )
    return _package_manifest(
        root=root,
        arm="skillopt",
        source_method="native external SkillOpt blank-init",
        generation_data=generation_data,
    )
