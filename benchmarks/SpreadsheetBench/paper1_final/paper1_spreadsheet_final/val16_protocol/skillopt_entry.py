"""Launch pinned external SkillOpt with the clean recalculation adapter.

The external checkout remains byte-identical. This module replaces only the
runtime evaluator function references before executing its native train.py.
"""

from __future__ import annotations

import functools
import random
import runpy
import sys
import time
from pathlib import Path
from typing import Any, Callable

from .io_utils import write_json
from .paths import EXTERNAL_SKILLOPT
from .recalculation import RecalculationError, recalculate_for_evaluation

SKILLOPT_OUTER_TASK_TIMEOUT_SECONDS = 1800
SKILLOPT_CLEANUP_GRACE_SECONDS = 360


def internal_task_timeout(outer_timeout: int) -> int:
    """Reserve time for a worker to unwind before the future-level deadline."""
    if outer_timeout <= 0:
        return outer_timeout
    if outer_timeout <= SKILLOPT_CLEANUP_GRACE_SECONDS:
        raise ValueError("outer task timeout must exceed cleanup grace")
    return outer_timeout - SKILLOPT_CLEANUP_GRACE_SECONDS


def telemetry_path(prediction: str | Path) -> Path:
    path = Path(prediction)
    return path.with_name(f"{path.stem}.recalculation.json")


def recalculate_then_evaluate(
    original_evaluate: Callable[..., dict[str, Any]],
    prediction: str,
    gold: str,
    instruction_type: str,
    answer_position: str,
) -> dict[str, Any]:
    """Run the common recalculation before the native evaluator, fail closed."""
    record_path = telemetry_path(prediction)
    try:
        metadata = recalculate_for_evaluation(prediction, answer_position)
    except Exception as error:
        metadata = (
            error.metadata
            if isinstance(error, RecalculationError)
            else {
                "ok": False,
                "required": None,
                "attempted": False,
                "error": f"{type(error).__name__}: {error}",
                "failure_stage": "workbook_validation",
            }
        )
        metadata["adapter"] = "paper1_original_split_clean"
        metadata["evaluator_invoked"] = False
        write_json(record_path, metadata)
        raise
    metadata["adapter"] = "paper1_original_split_clean"
    metadata["evaluator_invoked"] = True
    write_json(record_path, metadata)
    return original_evaluate(prediction, gold, instruction_type, answer_position)


def install_external_evaluator_adapter() -> None:
    if str(EXTERNAL_SKILLOPT) not in sys.path:
        sys.path.insert(0, str(EXTERNAL_SKILLOPT))
    from skillopt.envs.spreadsheetbench import codegen_agent, evaluator, rollout

    if not getattr(
        codegen_agent._llm_call_with_retry,
        "_paper1_total_retry_deadline",
        False,
    ):
        def llm_call_with_total_retry_deadline(
            call_fn: Callable[..., Any],
            *,
            retries: int = 5,
            timeout: int | float | None = 120,
        ) -> Any:
            """Treat ``timeout`` as one budget shared by all retry attempts."""
            deadline = None if timeout is None else time.monotonic() + float(timeout)
            last_error: Exception | None = None
            for attempt in range(retries):
                if deadline is None:
                    call_timeout = None
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    call_timeout = max(0.001, remaining)
                try:
                    return call_fn(timeout=call_timeout)
                except Exception as error:  # noqa: BLE001
                    last_error = error
                    delay = min(2**attempt + random.random(), 60)
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        delay = min(delay, remaining)
                    if delay > 0:
                        time.sleep(delay)
            raise RuntimeError(
                f"LLM call failed within total retry deadline after at most "
                f"{retries} attempts: {last_error}"
            )

        llm_call_with_total_retry_deadline._paper1_total_retry_deadline = True  # type: ignore[attr-defined]
        codegen_agent._llm_call_with_retry = llm_call_with_total_retry_deadline

    if not getattr(
        rollout.run_spreadsheet_batch_codegen,
        "_paper1_wait_for_worker_cleanup",
        False,
    ):
        original_batch_codegen = rollout.run_spreadsheet_batch_codegen

        @functools.wraps(original_batch_codegen)
        def batch_codegen_without_future_timeout(*args: Any, **kwargs: Any):
            """Let the in-task deadline stop work, then join every worker.

            The external future-level timeout records a timeout and calls
            ``Future.cancel()`` on an already-running thread.  Python cannot
            cancel that thread, so it may keep writing predictions after the
            step has advanced.  Passing zero disables only that outer timer;
            ``process_one_with_grace`` below restores the pinned 1440-second
            in-task deadline, and the external executor consequently waits for
            each worker to unwind before returning.
            """
            if "task_timeout" in kwargs:
                requested_timeout = int(kwargs["task_timeout"] or 0)
                kwargs["task_timeout"] = 0
            else:
                positional = list(args)
                requested_timeout = int(positional[7] or 0) if len(positional) > 7 else 0
                if len(positional) > 7:
                    positional[7] = 0
                args = tuple(positional)
            if requested_timeout not in (0, SKILLOPT_OUTER_TASK_TIMEOUT_SECONDS):
                raise ValueError(
                    "unexpected SkillOpt batch timeout: "
                    f"{requested_timeout}; expected "
                    f"{SKILLOPT_OUTER_TASK_TIMEOUT_SECONDS}"
                )
            return original_batch_codegen(*args, **kwargs)

        batch_codegen_without_future_timeout._paper1_wait_for_worker_cleanup = True  # type: ignore[attr-defined]
        rollout.run_spreadsheet_batch_codegen = batch_codegen_without_future_timeout

    if not getattr(rollout.process_one_codegen, "_paper1_timeout_grace", False):
        original_process_one = rollout.process_one_codegen

        @functools.wraps(original_process_one)
        def process_one_with_grace(
            item: dict,
            data_root: str,
            out_root: str,
            skill_content: str,
            mode: str = "single",
            max_turns: int = 5,
            max_completion_tokens: int = 16384,
            task_timeout: int = 600,
            use_eval_feedback: bool = False,
            diagnostic_mode: bool = False,
            diagnostic_instruction: str = "",
            diagnostic_trace_context: str = "",
        ) -> dict[str, Any]:
            # The clean batch adapter disables the unsafe future-level timer by
            # passing zero.  Restore the frozen outer contract here so the LLM
            # loop still has a bounded 1440-second deadline and 360 seconds to
            # finish execution, recalculation, telemetry, and thread cleanup.
            effective_outer_timeout = (
                SKILLOPT_OUTER_TASK_TIMEOUT_SECONDS
                if task_timeout == 0
                else task_timeout
            )
            inner_timeout = internal_task_timeout(effective_outer_timeout)
            result = original_process_one(
                item,
                data_root,
                out_root,
                skill_content,
                mode,
                max_turns,
                max_completion_tokens,
                inner_timeout,
                use_eval_feedback,
                diagnostic_mode,
                diagnostic_instruction,
                diagnostic_trace_context,
            )
            result["timeout_contract"] = {
                "outer_seconds": effective_outer_timeout,
                "internal_seconds": inner_timeout,
                "cleanup_grace_seconds": effective_outer_timeout - inner_timeout,
                "future_level_timeout_disabled": True,
                "worker_join_required": True,
            }
            return result

        process_one_with_grace._paper1_timeout_grace = True  # type: ignore[attr-defined]
        rollout.process_one_codegen = process_one_with_grace

    if getattr(evaluator.evaluate, "_paper1_common_recalculation", False):
        return
    original_evaluate = evaluator.evaluate

    @functools.wraps(original_evaluate)
    def wrapped(
        prediction: str,
        gold: str,
        instruction_type: str,
        answer_position: str,
    ) -> dict[str, Any]:
        return recalculate_then_evaluate(
            original_evaluate,
            prediction,
            gold,
            instruction_type,
            answer_position,
        )

    wrapped._paper1_common_recalculation = True  # type: ignore[attr-defined]
    evaluator.evaluate = wrapped
    rollout.evaluate = wrapped
    codegen_agent.evaluate = wrapped


def main() -> None:
    install_external_evaluator_adapter()
    native_entry = EXTERNAL_SKILLOPT / "scripts/train.py"
    sys.argv[0] = str(native_entry)
    runpy.run_path(str(native_entry), run_name="__main__")


if __name__ == "__main__":
    main()
