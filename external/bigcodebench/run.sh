DATASET=bigcodebench
MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct
BACKEND=vllm
NUM_GPU=2
SPLIT=complete
SUBSET=full
: "${E2B_API_KEY:?set your own E2B API key}"

bigcodebench.evaluate \
  --model $MODEL \
  --split $SPLIT \
  --subset $SUBSET \
  --backend $BACKEND