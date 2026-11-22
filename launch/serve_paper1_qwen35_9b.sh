#!/usr/bin/env bash
set -euo pipefail

# FlashInfer's sampler may attempt to JIT-compile CUDA kernels at startup and
# therefore require a local nvcc installation.  The pinned runtime does not
# need that optional sampler; use vLLM's PyTorch implementation by default.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv-vllm-cu129}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-9B}"
MODEL_REVISION="${MODEL_REVISION:-c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
MODEL_DIR="${MODEL_DIR:-$ROOT_DIR/models/Qwen3.5-9B}"
HOST="${HOST:-localhost}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-12}"
MODE="${1:-serve}"

if [[ "$MODE" == "probe" ]]; then
  curl -fsS "http://$HOST:$PORT/v1/models"
  echo
  exit 0
fi
if [[ "$MODE" != "serve" ]]; then
  echo "Usage: $0 [serve|probe]"
  exit 2
fi
if [[ ! -x "$VENV_DIR/bin/vllm" ]]; then
  echo "Missing vLLM executable. Run scripts/setup_paper1_skillopt_handoff.sh first."
  exit 1
fi

mkdir -p "$MODEL_DIR" "$ROOT_DIR/.hf_home"
export HF_HOME="${HF_HOME:-$ROOT_DIR/.hf_home}"

MODEL_SOURCE="$MODEL_ID"
MODEL_LOCATION_ARGS=(
  --download-dir "$MODEL_DIR"
  --revision "$MODEL_REVISION"
)
LOCAL_SNAPSHOT="$MODEL_DIR/models--Qwen--Qwen3.5-9B/snapshots/$MODEL_REVISION"
if [[ -f "$LOCAL_SNAPSHOT/model.safetensors.index.json" ]]; then
  MODEL_SOURCE="$LOCAL_SNAPSHOT"
  MODEL_LOCATION_ARGS=(--served-model-name "$MODEL_ID")
  echo "Using complete local snapshot directly; no model download will be attempted."
fi

echo "Starting pinned Paper 1 runtime. The first launch downloads about 19 GB if the model is absent."
echo "Model revision: $MODEL_REVISION"
echo "Download directory: $MODEL_DIR"

exec "$VENV_DIR/bin/vllm" serve "$MODEL_SOURCE" \
  --host "$HOST" \
  --port "$PORT" \
  "${MODEL_LOCATION_ARGS[@]}" \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.90 \
  --seed 42 \
  --language-model-only \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml
