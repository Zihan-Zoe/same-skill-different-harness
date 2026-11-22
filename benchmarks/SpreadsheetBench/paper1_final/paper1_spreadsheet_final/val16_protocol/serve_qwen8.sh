#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-serve}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
VLLM_BIN="${VLLM_BIN:-./.venv-vllm-cu129/bin/vllm}"
MODEL_DIR="${MODEL_DIR:-./models/Qwen3.5-9B}"
RUN_ROOT="${RUN_ROOT:-$REPO/outputs/paper1_skillopt_split_clean/nonfull_seed42}"
GPUS="${GPUS:-0}"
SESSION="paper1-clean-vllm"
OLD_SESSION="paper1-clean-vllm8"
PROXY_SESSION="paper1-clean-seed-proxy"
TMUX=(env -u LD_LIBRARY_PATH tmux)

if [[ "$ACTION" == "stop" ]]; then
  "${TMUX[@]}" kill-session -t "$PROXY_SESSION" 2>/dev/null || true
  "${TMUX[@]}" kill-session -t "$SESSION" 2>/dev/null || true
  "${TMUX[@]}" kill-session -t "$OLD_SESSION" 2>/dev/null || true
  exit 0
fi
if [[ "$ACTION" != "serve" ]]; then
  echo "usage: $0 {serve|stop}" >&2
  exit 2
fi

mkdir -p "$RUN_ROOT/logs/vllm"
IFS=',' read -r -a gpu_list <<< "$GPUS"
endpoints=()
first=1
for gpu in "${gpu_list[@]}"; do
  gpu="${gpu// /}"
  if [[ ! "$gpu" =~ ^[0-7]$ ]]; then
    echo "invalid GPU index: $gpu" >&2
    exit 2
  fi
  port=$((8100 + gpu))
  command="CUDA_VISIBLE_DEVICES=$gpu VLLM_USE_FLASHINFER_SAMPLER=0 $VLLM_BIN serve $MODEL_DIR \
--served-model-name Qwen/Qwen3.5-9B --host 127.0.0.1 --port $port \
--dtype bfloat16 --tensor-parallel-size 1 --max-model-len 262144 \
--gpu-memory-utilization 0.90 --max-num-seqs 24 --seed 42 \
--language-model-only --enable-auto-tool-choice --tool-call-parser qwen3_xml \
> $RUN_ROOT/logs/vllm/gpu${gpu}.log 2>&1"
  if [[ "$first" == "1" ]]; then
    "${TMUX[@]}" new-session -d -s "$SESSION" -n "gpu${gpu}" "$command"
    first=0
  else
    "${TMUX[@]}" new-window -t "$SESSION" -n "gpu${gpu}" "$command"
  fi
  endpoints+=("http://127.0.0.1:$port")
done

endpoint_csv="$(IFS=,; echo "${endpoints[*]}")"
proxy_command="cd $REPO && $REPO/.venv/bin/python -m SpreadsheetBench.paper1_final.paper1_spreadsheet_final.val16_protocol.seeded_pool_proxy \
--port 18042 --seed 42 --endpoints $endpoint_csv --upstream-timeout 630 \
--log $RUN_ROOT/logs/seeded_proxy.jsonl \
> $RUN_ROOT/logs/seeded_proxy.log 2>&1"
"${TMUX[@]}" new-session -d -s "$PROXY_SESSION" "$proxy_command"

echo "Started clean Qwen endpoint(s) on GPU(s) $GPUS and seeded proxy on 18042."
echo "Logs: $RUN_ROOT/logs"
