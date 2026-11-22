"""Independent H0-H4 implementation over pinned external SkillOpt primitives."""

from __future__ import annotations

import glob
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.utils.cell import get_column_letter

from .io_utils import atomic_write_text, read_json, write_json
from .paths import DATASET_ROOT, EXTERNAL_SKILLOPT
from .recalculation import RecalculationError, _scored_ranges, recalculate_for_evaluation

HARNESSES = ("H0", "H1", "H2", "H3", "H4")


def configure_external_target(base_url: str) -> dict[str, Any]:
    external = str(EXTERNAL_SKILLOPT)
    if external not in sys.path:
        sys.path.insert(0, external)
    from skillopt.model import (  # type: ignore[import-not-found]
        configure_qwen_chat,
        set_target_backend,
        set_target_deployment,
    )

    set_target_backend("qwen_chat")
    set_target_deployment("Qwen/Qwen3.5-9B")
    configure_qwen_chat(
        base_url=base_url,
        api_key="EMPTY",
        temperature=0.0,
        timeout_seconds=660,
        max_tokens=16384,
        enable_thinking=False,
    )
    return {
        "external": str(EXTERNAL_SKILLOPT),
        "base_url": base_url,
        "model": "Qwen/Qwen3.5-9B",
        "temperature": 0.0,
        "max_tokens": 16384,
        "enable_thinking": False,
        "request_seed": "injected by clean seeded pool proxy",
    }


def _external_functions():
    external = str(EXTERNAL_SKILLOPT)
    if external not in sys.path:
        sys.path.insert(0, external)
    from skillopt.envs.spreadsheetbench.codegen_agent import run_multi, run_single
    from skillopt.envs.spreadsheetbench.evaluator import evaluate
    from skillopt.envs.spreadsheetbench.executor import run_generated_code

    return run_single, run_multi, run_generated_code, evaluate


def _evaluate_with_official_values(
    pred_path: str, gold_path: str, instruction_type: str, answer_position: str
) -> dict[str, Any]:
    """Apply official value semantics with robust SpreadsheetBench ranges.

    The pinned external evaluator cannot parse whole-column ranges (``A:G``)
    or quoted sheet names containing commas.  This wrapper changes only range
    parsing; cell-value transformation/comparison remains the pinned official
    implementation.
    """
    external = str(EXTERNAL_SKILLOPT)
    if external not in sys.path:
        sys.path.insert(0, external)
    from skillopt.envs.spreadsheetbench.evaluator import _compare_cell_value

    def materialized_extent(sheet) -> tuple[int, int]:
        """Return reliable dimensions for read-only worksheets.

        Some valid SpreadsheetBench workbooks omit dimension metadata. In
        openpyxl read-only mode that leaves ``max_row``/``max_column`` as
        ``None`` until the worksheet stream is scanned explicitly.
        """
        if sheet.max_row is None or sheet.max_column is None:
            sheet.calculate_dimension(force=True)
        return int(sheet.max_row or 0), int(sheet.max_column or 0)

    try:
        gold = openpyxl.load_workbook(gold_path, data_only=True, read_only=True)
        pred = openpyxl.load_workbook(pred_path, data_only=True, read_only=True)
    except Exception as error:  # noqa: BLE001
        return {"ok": False, "reason": f"load error: {error}", "instruction_type": instruction_type}
    try:
        ranges = _scored_ranges(gold.sheetnames, answer_position)
        if not ranges:
            return {"ok": False, "reason": "no valid scored ranges", "instruction_type": instruction_type}
        for sheet_name, specs in ranges.items():
            if sheet_name not in pred.sheetnames:
                return {"ok": False, "reason": f"worksheet not found: {sheet_name}", "instruction_type": instruction_type}
            gold_sheet, pred_sheet = gold[sheet_name], pred[sheet_name]
            gold_max_row, gold_max_col = materialized_extent(gold_sheet)
            pred_max_row, pred_max_col = materialized_extent(pred_sheet)
            for min_col, min_row, max_col, max_row in specs:
                # Whole-row/column annotations are semantically bounded by the
                # union of materialized gold and prediction cells.
                max_col = min(max_col, max(gold_max_col, pred_max_col))
                max_row = min(max_row, max(gold_max_row, pred_max_row))
                if max_col < min_col or max_row < min_row:
                    return {
                        "ok": False,
                        "reason": f"empty scored range: {sheet_name}",
                        "instruction_type": instruction_type,
                    }
                for row in range(min_row, max_row + 1):
                    for col in range(min_col, max_col + 1):
                        gold_value = gold_sheet.cell(row=row, column=col).value
                        pred_value = pred_sheet.cell(row=row, column=col).value
                        if not _compare_cell_value(gold_value, pred_value):
                            return {
                                "ok": False,
                                # Read-only worksheets may return EmptyCell,
                                # which intentionally has no ``coordinate``.
                                "reason": f"value@{sheet_name}!{get_column_letter(col)}{row}",
                                "instruction_type": instruction_type,
                            }
        return {"ok": True, "reason": "", "instruction_type": instruction_type}
    finally:
        gold.close()
        pred.close()


def package_text(package: Path, *, standardized: bool) -> str:
    files = sorted(path for path in package.rglob("*") if path.is_file())
    parts = []
    for path in files:
        relative = path.relative_to(package).as_posix()
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if content.strip():
            parts.append(f"## Package file: {relative}\n\n{content.strip()}")
    body = "\n\n".join(parts)
    if not standardized:
        return body
    if not body:
        return (
            '<fixed_skill_package id="no_skill" retrieval="false">\n'
            "No skill package is available. Solve from the task and workbook only.\n"
            "</fixed_skill_package>"
        )
    return (
        '<fixed_skill_package retrieval="false">\n'
        "The complete package below is fixed for every task. Apply it directly; "
        "do not retrieve or select another skill.\n\n"
        f"{body}\n"
        "</fixed_skill_package>"
    )


def _answer_position(item: dict[str, Any]) -> str:
    position = str(item.get("answer_position") or "")
    sheet = str(item.get("answer_sheet") or "")
    if position and sheet and "!" not in position:
        return f"'{sheet}'!{position}"
    return position


def _find_cases(item: dict[str, Any]) -> list[tuple[str, Path, Path]]:
    task_id = str(item["id"])
    relative = str(item.get("spreadsheet_path") or f"spreadsheet/{task_id}")
    task_dir = Path(relative) if os.path.isabs(relative) else DATASET_ROOT / relative
    cases: list[tuple[str, Path, Path]] = []
    for input_name, answer_name in (("*_input.xlsx", "_answer.xlsx"), ("*_init.xlsx", "_golden.xlsx")):
        for raw in sorted(glob.glob(str(task_dir / input_name))):
            input_path = Path(raw)
            suffix = "_input.xlsx" if input_name.startswith("*_input") else "_init.xlsx"
            answer_suffix = answer_name
            answer_path = Path(str(input_path).replace(suffix, answer_suffix))
            if answer_path.is_file():
                cases.append((input_path.name.split("_", 1)[0], input_path, answer_path))
    if not cases:
        initial = task_dir / "initial.xlsx"
        golden = task_dir / "golden.xlsx"
        if initial.is_file() and golden.is_file():
            cases.append(("1", initial, golden))
    if not cases:
        raise RuntimeError(f"no workbook cases for task {task_id}")
    return cases


def _preview(path: Path, *, max_rows: int = 30, max_cols: int = 16) -> str:
    workbook = openpyxl.load_workbook(path, data_only=False, read_only=True)
    lines = []
    try:
        for sheet in workbook.worksheets[:5]:
            lines.append(f"[{sheet.title}]")
            for row in sheet.iter_rows(
                min_row=1,
                max_row=min(sheet.max_row, max_rows),
                min_col=1,
                max_col=min(sheet.max_column, max_cols),
                values_only=True,
            ):
                lines.append(" | ".join("" if value is None else str(value)[:120] for value in row))
    finally:
        workbook.close()
    return "\n".join(lines)[:30000]


def _mismatch_feedback(pred: Path, gold: Path, answer_position: str) -> str:
    # The external evaluator remains authoritative. This diagnostic reveals
    # only mismatch locations, never expected values.
    wb_pred = openpyxl.load_workbook(pred, data_only=True, read_only=True)
    wb_gold = openpyxl.load_workbook(gold, data_only=True, read_only=True)
    mismatches: list[str] = []
    try:
        ranges = _scored_ranges(wb_gold.sheetnames, answer_position)
        for sheet_name, bounds in ranges.items():
            if sheet_name not in wb_pred.sheetnames:
                mismatches.append(f"missing sheet: {sheet_name}")
                continue
            from openpyxl.utils.cell import get_column_letter, range_boundaries
            pred_sheet = wb_pred[sheet_name]
            gold_sheet = wb_gold[sheet_name]
            gold_extent = range_boundaries(gold_sheet.calculate_dimension(force=True))
            pred_extent = range_boundaries(pred_sheet.calculate_dimension(force=True))
            materialized_col = max(gold_extent[2], pred_extent[2])
            materialized_row = max(gold_extent[3], pred_extent[3])
            for min_col, min_row, max_col, max_row in bounds:
                max_col = min(max_col, materialized_col)
                max_row = min(max_row, materialized_row)
                # Read-only worksheets are streaming XML readers. Iterate each
                # finite range once instead of repeated random cell access.
                pred_rows = pred_sheet.iter_rows(
                    min_row=min_row, max_row=max_row, min_col=min_col,
                    max_col=max_col, values_only=True,
                )
                gold_rows = gold_sheet.iter_rows(
                    min_row=min_row, max_row=max_row, min_col=min_col,
                    max_col=max_col, values_only=True,
                )
                for row, (pred_values, gold_values) in enumerate(
                    zip(pred_rows, gold_rows), start=min_row
                ):
                    for col, (pred_value, gold_value) in enumerate(
                        zip(pred_values, gold_values), start=min_col
                    ):
                        if pred_value != gold_value:
                            coordinate = f"{get_column_letter(col)}{row}"
                            mismatches.append(f"{sheet_name}!{coordinate}")
                            if len(mismatches) >= 200:
                                break
                    if len(mismatches) >= 200:
                        break
    finally:
        wb_pred.close()
        wb_gold.close()
    locations = ", ".join(mismatches) if mismatches else "evaluator reported a mismatch"
    return (
        "The official evaluator marked the output incorrect. Mismatch locations only "
        f"(expected values intentionally withheld): {locations}."
    )


def _execute_all_cases(
    *, code: str, cases: list[tuple[str, Path, Path]], out_dir: Path, item: dict[str, Any]
) -> tuple[list[dict[str, Any]], bool]:
    _, _, run_generated_code, _ = _external_functions()
    evaluate = _evaluate_with_official_values
    records = []
    hard = True
    for case_id, input_path, gold_path in cases:
        pred = out_dir / f"{case_id}_pred.xlsx"
        ok_exec, error = run_generated_code(code, str(input_path), str(pred), timeout=120)
        if not ok_exec:
            records.append(
                {
                    "case": case_id,
                    "exec_ok": False,
                    "pass": False,
                    "failure_stage": "execution",
                    "error": error[:3000],
                }
            )
            hard = False
            continue
        try:
            recalculation = recalculate_for_evaluation(
                pred,
                _answer_position(item),
                timeout_seconds=120,
            )
        except RecalculationError as recalculation_error:
            records.append(
                {
                    "case": case_id,
                    "exec_ok": True,
                    "pass": False,
                    "failure_stage": "formula_recalculation",
                    "error": str(recalculation_error)[:3000],
                    "recalculation": recalculation_error.metadata,
                }
            )
            hard = False
            continue
        evaluation = evaluate(
            str(pred),
            str(gold_path),
            str(item.get("instruction_type") or ""),
            _answer_position(item),
        )
        passed = bool(evaluation["ok"])
        records.append(
            {
                "case": case_id,
                "exec_ok": True,
                "pass": passed,
                "failure_stage": "" if passed else "evaluator",
                "reason": str(evaluation.get("reason") or "")[:3000],
                "recalculation": recalculation,
            }
        )
        hard = hard and passed
    return records, hard


def run_task(*, item: dict[str, Any], harness: str, package: Path, out_dir: Path) -> dict[str, Any]:
    if harness not in HARNESSES:
        raise ValueError(f"unknown harness: {harness}")
    result_path = out_dir / "result.json"
    if result_path.is_file():
        return read_json(result_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_single, run_multi, run_generated_code, _ = _external_functions()
    evaluate = _evaluate_with_official_values
    cases = _find_cases(item)
    first_id, first_input, first_gold = cases[0]
    standardized = harness != "H0"
    skill = package_text(package, standardized=standardized)
    first_pred = out_dir / f"{first_id}_initial_pred.xlsx"
    answer_position = _answer_position(item)
    telemetry: dict[str, Any] = {
        "harness": harness,
        "retrieval": False,
        "package_invoked": bool(skill.strip()),
        "runtime_feedback": harness in {"H2", "H3", "H4"},
        "outcome_blind_reflection": harness == "H3",
        "gold_feedback": harness == "H4",
        "fallback": False,
        "recalculation_policy": (
            "common post-execution LibreOffice UNO recalculation before every evaluator; "
            "per-invocation isolated profile; fail closed on missing scored formula caches"
        ),
    }
    try:
        if harness in {"H0", "H1"}:
            generation = run_single(
                instruction=str(item["instruction"]),
                input_xlsx=str(first_input),
                output_path=str(first_pred),
                instruction_type=str(item.get("instruction_type") or ""),
                answer_position=answer_position,
                skill_content=skill,
                max_output_tokens=16384,
                llm_timeout=660,
                task_timeout=700,
            )
        else:
            generation = run_multi(
                instruction=str(item["instruction"]),
                input_xlsx=str(first_input),
                output_path=str(first_pred),
                instruction_type=str(item.get("instruction_type") or ""),
                answer_position=answer_position,
                skill_content=skill,
                max_turns=3,
                max_output_tokens=16384,
                llm_timeout=660,
                task_timeout=700,
                gold_path="",
            )
        base_code = str(generation.get("code") or "")
        if not base_code.strip():
            raise RuntimeError("model produced no executable code")
        atomic_write_text(out_dir / "base_solution.py", base_code)
        write_json(out_dir / "base_conversation.json", generation.get("conversation") or [])
        telemetry["base_turns"] = int(generation.get("n_turns") or 0)

        final_code = base_code
        if harness == "H3":
            ok_exec, error = run_generated_code(base_code, str(first_input), str(first_pred), timeout=120)
            output_preview = (
                _preview(first_pred) if ok_exec and first_pred.is_file() else f"execution error: {error[:3000]}"
            )
            reflection_instruction = (
                f"{item['instruction']}\n\n"
                "Perform exactly one outcome-blind self-reflection. You receive no evaluator "
                "result and no gold values. Inspect the attempted output preview and previous "
                "code for likely instruction, preservation, formatting, or generalization errors. "
                "Return one complete revised Python program.\n\n"
                f"Previous code:\n```python\n{base_code}\n```\n\n"
                f"Attempted output preview:\n{output_preview}"
            )
            revision = run_single(
                instruction=reflection_instruction,
                input_xlsx=str(first_input),
                output_path=str(out_dir / f"{first_id}_reflection_pred.xlsx"),
                instruction_type=str(item.get("instruction_type") or ""),
                answer_position=answer_position,
                skill_content=skill,
                max_output_tokens=16384,
                llm_timeout=660,
                task_timeout=700,
            )
            candidate = str(revision.get("code") or "")
            check_path = out_dir / f"{first_id}_reflection_check.xlsx"
            ok_revision, _ = (
                run_generated_code(candidate, str(first_input), str(check_path), timeout=120)
                if candidate.strip()
                else (False, "empty revision")
            )
            if ok_revision:
                final_code = candidate
            else:
                telemetry["fallback"] = True
            write_json(out_dir / "revision_conversation.json", revision.get("conversation") or [])
        elif harness == "H4":
            ok_exec, error = run_generated_code(base_code, str(first_input), str(first_pred), timeout=120)
            passed = False
            if ok_exec:
                try:
                    oracle_recalculation = recalculate_for_evaluation(
                        first_pred,
                        answer_position,
                        timeout_seconds=120,
                    )
                    telemetry["oracle_initial_recalculation"] = oracle_recalculation
                    passed = bool(
                        _evaluate_with_official_values(
                            str(first_pred),
                            str(first_gold),
                            str(item.get("instruction_type") or ""),
                            answer_position,
                        )["ok"]
                    )
                except RecalculationError as recalculation_error:
                    ok_exec = False
                    error = f"Formula recalculation failed: {recalculation_error}"
                    telemetry["oracle_initial_recalculation"] = {
                        **recalculation_error.metadata,
                        "ok": False,
                        "error": str(recalculation_error),
                    }
            if not passed:
                feedback = (
                    _mismatch_feedback(first_pred, first_gold, answer_position)
                    if ok_exec
                    else f"Execution failed: {error[:3000]}"
                )
                oracle_instruction = (
                    f"{item['instruction']}\n\n"
                    "Revise the previous program once using the diagnostic evaluator feedback. "
                    "Expected values are not provided. Return one complete Python program.\n\n"
                    f"Previous code:\n```python\n{base_code}\n```\n\nFeedback:\n{feedback}"
                )
                revision = run_single(
                    instruction=oracle_instruction,
                    input_xlsx=str(first_input),
                    output_path=str(out_dir / f"{first_id}_oracle_pred.xlsx"),
                    instruction_type=str(item.get("instruction_type") or ""),
                    answer_position=answer_position,
                    skill_content=skill,
                    max_output_tokens=16384,
                    llm_timeout=660,
                    task_timeout=700,
                )
                candidate = str(revision.get("code") or "")
                check_path = out_dir / f"{first_id}_oracle_check.xlsx"
                ok_revision, _ = (
                    run_generated_code(candidate, str(first_input), str(check_path), timeout=120)
                    if candidate.strip()
                    else (False, "empty revision")
                )
                if ok_revision:
                    final_code = candidate
                else:
                    telemetry["fallback"] = True
                write_json(out_dir / "revision_conversation.json", revision.get("conversation") or [])

        atomic_write_text(out_dir / "final_solution.py", final_code)
        cases_result, hard = _execute_all_cases(code=final_code, cases=cases, out_dir=out_dir, item=item)
        telemetry["recalculation"] = [
            record.get("recalculation")
            for record in cases_result
            if record.get("recalculation") is not None
        ]
        result = {
            "task_id": str(item["id"]),
            "harness": harness,
            "hard": int(hard),
            "soft": sum(int(record["pass"]) for record in cases_result) / len(cases_result),
            "cases": cases_result,
            "telemetry": telemetry,
            "error": "",
        }
    except Exception as error:  # noqa: BLE001
        result = {
            "task_id": str(item["id"]),
            "harness": harness,
            "hard": 0,
            "soft": 0.0,
            "cases": [],
            "telemetry": telemetry,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
    write_json(result_path, result, immutable=True)
    return result
