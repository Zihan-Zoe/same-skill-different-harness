#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
RUN_ROOT="${RUN_ROOT:-$REPO/outputs/paper1_skillopt_split_clean/nonfull_seed42}"
BASE_URL="${BASE_URL:-http://127.0.0.1:18042/v1}"
PYTHON="$REPO/.venv/bin/python"
MODULE="SpreadsheetBench.paper1_final.paper1_spreadsheet_final.val16_protocol"

cd "$REPO"
"$PYTHON" -m "$MODULE" audit
"$PYTHON" -m "$MODULE" S0 freeze --root "$RUN_ROOT"
"$PYTHON" -m "$MODULE" S1 no-skill --root "$RUN_ROOT"
"$PYTHON" -m "$MODULE" S1 trace2skill --root "$RUN_ROOT"
"$PYTHON" -m "$MODULE" S1 direct-synthesis --root "$RUN_ROOT" --base-url "$BASE_URL"
"$PYTHON" -m "$MODULE" S1 run-skillopt --root "$RUN_ROOT" --base-url "$BASE_URL" --workers 24
"$PYTHON" -m "$MODULE" S1 freeze-skillopt --root "$RUN_ROOT"
"$PYTHON" -m "$MODULE" S2 run --root "$RUN_ROOT" --base-url "$BASE_URL" --workers 24
"$PYTHON" -m "$MODULE" S3 freeze --root "$RUN_ROOT"
