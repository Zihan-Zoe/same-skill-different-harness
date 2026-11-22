#!/usr/bin/env bash
set -euo pipefail

ROOT=.
BASE="$ROOT/outputs/paper1_final/hotpotqa/qwen35_9b_seed42_eval42_v1"
EXT="$ROOT/outputs/paper1_final/s4_extension_eval42_repeat3_v1/hotpot_context/S4"
LOG="$ROOT/outputs/paper1_final/s4_extension_eval42_repeat3_v1/logs"
PY="$ROOT/.venv/bin/python"
mkdir -p "$LOG"

cd "$ROOT"

"$PY" scripts/run_paper1_s4_extension_cell.py \
  --benchmark hotpot_context --arm skillopt --repeat 1 --phase S2 \
  --endpoint http://127.0.0.1:8102/v1 --root "$BASE/S2" --workers 24 \
  > "$LOG/hotpot_context__skillopt__s2.log" 2>&1 &
p1=$!
"$PY" scripts/run_paper1_s4_extension_cell.py \
  --benchmark hotpot_context --arm trace2skill --repeat 1 --phase S2 \
  --endpoint http://127.0.0.1:8103/v1 --root "$BASE/S2" --workers 24 \
  > "$LOG/hotpot_context__trace2skill__s2.log" 2>&1 &
p2=$!
wait "$p1"
wait "$p2"

"$PY" scripts/freeze_paper1_four_arm_s3.py hotpot_fullwiki --root "$BASE" \
  > "$LOG/hotpot_context__four_arm__s3.log" 2>&1

pids=()
index=0
for arm in skillopt trace2skill; do
  for repeat in 1 2 3; do
    endpoint=$((8102 + index))
    "$PY" scripts/run_paper1_s4_extension_cell.py \
      --benchmark hotpot_context --arm "$arm" --repeat "$repeat" --phase S4 \
      --endpoint "http://127.0.0.1:${endpoint}/v1" --root "$EXT" --workers 24 \
      > "$LOG/hotpot_context__${arm}__r${repeat}.log" 2>&1 &
    pids+=("$!")
    index=$((index + 1))
  done
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

printf '%s\n' '{"status":"complete","benchmark":"hotpot_context","arms":["no_skill","direct_synthesis","skillopt","trace2skill"],"repeats":[1,2,3]}' \
  > "$EXT/four_arm_completion.json"
