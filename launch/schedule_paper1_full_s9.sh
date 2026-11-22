#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${S9_ROOT:-$REPO/outputs/paper1_final/spreadsheetbench/s9_full_test280_eval42_diagnostic_v1}"
PKG="SpreadsheetBench.paper1_final.paper1_spreadsheet_final"
POLL_SECONDS="${POLL_SECONDS:-20}"
WORKERS="${WORKERS:-24}"
TMUX=(env -u LD_LIBRARY_PATH tmux)

mkdir -p "$ROOT/logs/S9/auto"

cells=(
  no_skill:Low no_skill:Medium no_skill:High
  direct_synthesis:Low direct_synthesis:Medium direct_synthesis:High
  skillopt:Low skillopt:Medium skillopt:High
  trace2skill:Low trace2skill:Medium trace2skill:High
)

session_exists() {
  "${TMUX[@]}" has-session -t "$1" 2>/dev/null
}

cell_complete() {
  local arm="$1" budget="$2"
  local summary="$ROOT/S9/summaries/test280_${budget}_${arm}.json"
  [[ -f "$summary" ]] &&
    jq -e '.status == "complete" and .task_executions == 280' "$summary" >/dev/null
}

cell_active() {
  local arm="$1" budget="$2"
  "${TMUX[@]}" list-sessions -F '#S' 2>/dev/null |
    grep -Eq "^paper1-s9-auto-${arm}-${budget}-gpu[0-7]$"
}

gpu_available() {
  local gpu="$1"
  ! session_exists "paper1-s4-v3-gpu${gpu}" &&
    ! "${TMUX[@]}" list-sessions -F '#S' 2>/dev/null |
      grep -Eq "^paper1-s9-auto-.*-gpu${gpu}$"
}

launch_cell() {
  local gpu="$1" arm="$2" budget="$3"
  local gpu_session="paper1-s9-auto-${arm}-${budget}-gpu${gpu}"
  local log="$ROOT/logs/S9/auto/${arm}_${budget}_gpu${gpu}.log"
  "${TMUX[@]}" new-session -d -s "$gpu_session" \
    "cd '$REPO' && echo 'START arm=$arm budget=$budget gpu=$gpu at='\$(date -Is) >> '$log' && UV_CACHE_DIR=/tmp/uv-cache-paper1-final uv run --no-sync python -m '$PKG' S9 run --root '$ROOT' --split test280 --budget '$budget' --arm '$arm' --base-url 'http://127.0.0.1:$((8100 + gpu))/v1' --workers '$WORKERS' >> '$log' 2>&1 && echo 'DONE arm=$arm budget=$budget gpu=$gpu at='\$(date -Is) >> '$log'"
  printf '%s\tGPU%s\t%s/%s\n' "$(date -Is)" "$gpu" "$arm" "$budget" >> "$ROOT/logs/S9/auto/assignments.tsv"
}

while true; do
  remaining=0
  for cell in "${cells[@]}"; do
    arm="${cell%%:*}"; budget="${cell##*:}"
    cell_complete "$arm" "$budget" || remaining=$((remaining + 1))
  done
  [[ "$remaining" -eq 0 ]] && exit 0

  for gpu in {0..7}; do
    gpu_available "$gpu" || continue
    for cell in "${cells[@]}"; do
      arm="${cell%%:*}"; budget="${cell##*:}"
      cell_complete "$arm" "$budget" && continue
      cell_active "$arm" "$budget" && continue
      launch_cell "$gpu" "$arm" "$budget"
      break
    done
  done
  sleep "$POLL_SECONDS"
done
