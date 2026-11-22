#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM=./.venv-vllm-cu129/bin/vllm
MODEL=./models/Qwen3.5-9B
ROOT="$REPO/outputs/paper1_final/amazon_sop_bench/aircraft_strict_actions_v2_qwen_eval42_v1"
LOG_DIR="$ROOT/logs/vllm"
MODE="${1:-status}"

ready() {
  curl -fsS --max-time 3 "http://127.0.0.1:$1/v1/models" >/dev/null 2>&1
}

start_all() {
  mkdir -p "$LOG_DIR"
  for gpu in $(seq 0 7); do
    port=$((8100 + gpu))
    session="amazon-v2-vllm-gpu${gpu}"
    log="$LOG_DIR/gpu${gpu}_port${port}.log"
    if ready "$port"; then
      echo "Refusing to reuse occupied endpoint port=$port" >&2
      exit 1
    fi
    if tmux has-session -t "$session" 2>/dev/null; then
      echo "Refusing to replace existing tmux session=$session" >&2
      exit 1
    fi
    tmux new-session -d -s "$session" \
      "cd '$REPO' && env CUDA_VISIBLE_DEVICES='$gpu' VLLM_USE_FLASHINFER_SAMPLER=0 '$VLLM' serve '$MODEL' --served-model-name Qwen/Qwen3.5-9B --host 127.0.0.1 --port '$port' --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 24 --seed 42 --language-model-only > '$log' 2>&1"
    echo "started gpu=$gpu port=$port session=$session"
  done
  for attempt in $(seq 1 180); do
    count=0
    for port in $(seq 8100 8107); do
      ready "$port" && count=$((count + 1))
    done
    if [[ "$count" -eq 8 ]]; then
      echo "all eight Amazon v2 endpoints are ready"
      return
    fi
    sleep 5
  done
  echo "Only $count/8 endpoints became ready" >&2
  exit 1
}

status_all() {
  for gpu in $(seq 0 7); do
    port=$((8100 + gpu))
    state=not-ready
    ready "$port" && state=ready
    echo "gpu=$gpu port=$port state=$state session=amazon-v2-vllm-gpu${gpu}"
  done
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader
}

stop_all() {
  for gpu in $(seq 0 7); do
    session="amazon-v2-vllm-gpu${gpu}"
    if tmux has-session -t "$session" 2>/dev/null; then
      tmux kill-session -t "$session"
      echo "stopped session=$session"
    fi
  done
}

case "$MODE" in
  start) start_all ;;
  status) status_all ;;
  stop) stop_all ;;
  *) echo "Usage: $0 start|status|stop" >&2; exit 2 ;;
esac
