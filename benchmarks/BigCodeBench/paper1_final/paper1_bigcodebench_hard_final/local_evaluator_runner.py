"""Inside-sandbox entrypoint for the pinned official BigCodeBench evaluator."""

from __future__ import annotations

import json
import sys

import bigcodebench.eval as official_evaluator


def main() -> int:
    request = json.loads(sys.stdin.read())
    # The pinned revision reads BIGCODEBENCH_TIMEOUT_PER_TASK as a string and
    # compares it directly with a number. Set the imported numeric constant
    # instead, preserving the official untrusted_check implementation.
    official_evaluator.TIMEOUT_LIMIT = float(request["timeout_limit"])
    status, details = official_evaluator.untrusted_check(
        request["solution"],
        request["test"],
        request["entry_point"],
        request["max_as_limit"],
        request["max_data_limit"],
        request["max_stack_limit"],
        request["min_time_limit"],
        request["gt_time_limit"],
    )
    print("BIGCODEBENCH_RESULT=" + json.dumps({"status": status, "details": details}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
