#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-status}"
SEEDS=(42 43 44)
GPUS=(0 1 2)
PORTS=(8000 8001 8002)
LOG_DIR="$ROOT_DIR/logs/paper1_full_parallel/vllm"
PID_DIR="$LOG_DIR/pids"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-12}"

# shellcheck disable=SC1091
source "$ROOT_DIR/scripts/paper1_shared_env.sh"
mkdir -p "$LOG_DIR" "$PID_DIR"

endpoint_ready() {
  local port="$1"
  curl -fsS --max-time 3 "http://localhost:${port}/v1/models" >/dev/null 2>&1
}

matching_server() {
  local port="$1"
  pgrep -af "vllm serve.*--port ${port}.*--max-num-seqs ${MAX_NUM_SEQS}" >/dev/null 2>&1
}

start_all() {
  local index seed gpu port log pid_file
  for index in "${!SEEDS[@]}"; do
    seed="${SEEDS[$index]}"
    gpu="${GPUS[$index]}"
    port="${PORTS[$index]}"
    log="$LOG_DIR/seed_${seed}_gpu${gpu}_port${port}.log"
    pid_file="$PID_DIR/seed_${seed}.pid"
    if endpoint_ready "$port"; then
      if matching_server "$port"; then
        echo "[ready] seed=$seed gpu=$gpu port=$port"
        continue
      fi
      echo "Port $port is occupied by a non-v5 runtime; stop it before start." >&2
      return 1
    fi
    nohup env \
      CUDA_VISIBLE_DEVICES="$gpu" \
      HOST=localhost \
      PORT="$port" \
      MAX_MODEL_LEN=32768 \
      MAX_NUM_SEQS="$MAX_NUM_SEQS" \
      VLLM_USE_FLASHINFER_SAMPLER=0 \
      bash "$ROOT_DIR/scripts/serve_paper1_qwen35_9b.sh" serve \
      >"$log" 2>&1 &
    echo "$!" >"$pid_file"
    echo "[start] seed=$seed gpu=$gpu port=$port pid=$! log=$log"
  done

  for index in "${!SEEDS[@]}"; do
    seed="${SEEDS[$index]}"
    port="${PORTS[$index]}"
    for attempt in $(seq 1 180); do
      if endpoint_ready "$port"; then
        echo "[ready] seed=$seed port=$port"
        break
      fi
      if [[ "$attempt" -eq 180 ]]; then
        echo "Endpoint seed=$seed port=$port did not become ready." >&2
        return 1
      fi
      sleep 2
    done
  done
}

status_all() {
  local index seed gpu port state
  for index in "${!SEEDS[@]}"; do
    seed="${SEEDS[$index]}"
    gpu="${GPUS[$index]}"
    port="${PORTS[$index]}"
    state="not-ready"
    if endpoint_ready "$port"; then
      state="ready"
    fi
    echo "seed=$seed gpu=$gpu port=$port state=$state"
  done
  nvidia-smi \
    --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader | sed -n '1,3p'
}

stop_all() {
  local seed pid_file pid command
  for seed in "${SEEDS[@]}"; do
    pid_file="$PID_DIR/seed_${seed}.pid"
    [[ -f "$pid_file" ]] || continue
    pid="$(tr -cd '0-9' <"$pid_file")"
    [[ -n "$pid" && -r "/proc/$pid/cmdline" ]] || continue
    command="$(tr '\0' ' ' <"/proc/$pid/cmdline")"
    if [[ "$command" != *"vllm serve"* ]]; then
      echo "Refusing to stop PID $pid because it is not vLLM." >&2
      continue
    fi
    kill -TERM "$pid"
    echo "[stop] seed=$seed pid=$pid"
  done
}

case "$MODE" in
  start) start_all ;;
  status|probe) status_all ;;
  stop) stop_all ;;
  *) echo "Usage: $0 start|status|stop" >&2; exit 2 ;;
esac
