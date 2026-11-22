#!/usr/bin/env bash
set -euo pipefail

cd .
ROOT=$PWD/outputs/paper1_final/squad_v1_1/val15_eval42_v1
LOG=$PWD/outputs/paper1_final/sequence_1_5_logs/02_squad_s2_s3
MODULE=SQuAD.paper1_final.paper1_squad_final
mkdir -p "$LOG"

UV_PROJECT_ENVIRONMENT=.venv UV_CACHE_DIR=/tmp/uv-cache-seq15 uv run --no-sync python -m "$MODULE" S0 --root "$ROOT" >"$LOG/S0.log" 2>&1
UV_PROJECT_ENVIRONMENT=.venv UV_CACHE_DIR=/tmp/uv-cache-seq15 uv run --no-sync python -m "$MODULE" S1 --root "$ROOT" >"$LOG/S1.log" 2>&1

UV_PROJECT_ENVIRONMENT=.venv UV_CACHE_DIR=/tmp/uv-cache-seq15 uv run --no-sync python -m "$MODULE" S2 --root "$ROOT" \
  --arm no_skill --endpoint http://127.0.0.1:8100/v1 --workers 15 >"$LOG/no_skill.log" 2>&1 &
pid_no_skill=$!
UV_PROJECT_ENVIRONMENT=.venv UV_CACHE_DIR=/tmp/uv-cache-seq15 uv run --no-sync python -m "$MODULE" S2 --root "$ROOT" \
  --arm direct_synthesis --endpoint http://127.0.0.1:8101/v1 --workers 15 >"$LOG/direct_synthesis.log" 2>&1 &
pid_direct=$!
status=0
wait "$pid_no_skill" || status=1
wait "$pid_direct" || status=1
if (( status != 0 )); then
  printf '%s\n' "SQuAD S2 failed; S3 not frozen" >"$LOG/STATUS.txt"
  exit "$status"
fi
UV_PROJECT_ENVIRONMENT=.venv UV_CACHE_DIR=/tmp/uv-cache-seq15 uv run --no-sync python -m "$MODULE" S3 --root "$ROOT" >"$LOG/S3.log" 2>&1
printf '%s\n' "SQuAD S2/S3 complete" >"$LOG/STATUS.txt"
