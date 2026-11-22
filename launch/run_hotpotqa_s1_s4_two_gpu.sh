#!/usr/bin/env bash
set -euo pipefail

cd .
ROOT=$PWD/outputs/paper1_final/hotpotqa/qwen35_9b_seed42_eval42_v1
LOG=$PWD/outputs/paper1_final/hotpotqa/qwen35_9b_seed42_eval42_v1/logs
MODULE=HotpotQA.paper1_final.paper1_hotpotqa_final
mkdir -p "$LOG"

# S1 is a single model call over the frozen train70 catalog. It never reads
# method-val, harness-val, or locked-test examples.
.venv/bin/python scripts/generate_qa_direct_synthesis.py hotpotqa \
  --endpoint http://127.0.0.1:8106/v1 >"$LOG/S1_generate_direct_synthesis.log" 2>&1
.venv/bin/python -m "$MODULE" S0 --root "$ROOT" >"$LOG/S0.log" 2>&1
.venv/bin/python -m "$MODULE" S1 --root "$ROOT" >"$LOG/S1_freeze.log" 2>&1

run_pair() {
  local phase=$1
  local view=$2
  local workers=$3
  .venv/bin/python -m "$MODULE" "$phase" --root "$ROOT" --view "$view" \
    --arm no_skill --endpoint http://127.0.0.1:8106/v1 --workers "$workers" \
    >"$LOG/${phase}_${view}_no_skill.log" 2>&1 &
  local pid_no=$!
  .venv/bin/python -m "$MODULE" "$phase" --root "$ROOT" --view "$view" \
    --arm direct_synthesis --endpoint http://127.0.0.1:8107/v1 --workers "$workers" \
    >"$LOG/${phase}_${view}_direct_synthesis.log" 2>&1 &
  local pid_skill=$!
  local status=0
  wait "$pid_no" || status=1
  wait "$pid_skill" || status=1
  if (( status != 0 )); then
    printf '%s %s/%s failed; downstream freeze not run\n' "$(date -Iseconds)" "$phase" "$view" >"$LOG/STATUS.txt"
    exit "$status"
  fi
}

run_pair S2 context 15
run_pair S2 fullwiki 15
.venv/bin/python -m "$MODULE" S3 --root "$ROOT" >"$LOG/S3.log" 2>&1
printf '%s HotpotQA S2/S3 complete; starting locked S4\n' "$(date -Iseconds)" >"$LOG/STATUS.txt"

run_pair S4 context 24
run_pair S4 fullwiki 24
printf '%s HotpotQA paired Context/FullWiki S4 complete\n' "$(date -Iseconds)" >"$LOG/STATUS.txt"
