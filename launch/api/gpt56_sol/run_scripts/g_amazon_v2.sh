cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
# Ownership guard. amazon_v2 is being run in parallel by
# logs_gpt56/g_amazon_v2_parallel.sh so it does not have to wait for
# amazon_sop to finish. Two writers on one cell would trip
# write_json(immutable=True), so chain B's invocation exits here instead.
if [ -f outputs/gpt56/AMAZON_V2_RUN_IN_PARALLEL ]; then
  echo "[$(date -u +%H:%M:%S)] amazon_v2 skipped: already owned by g_amazon_v2_parallel.sh"
  exit 0
fi
export PATH="$HOME/bin:$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/paper1-uv-cache
export PAPER1_MODEL_PROVENANCE="$PWD/model_provenance_gpt56_sol.json"
PY=.venv/bin/python; EP=http://127.0.0.1:9310/v1
M=AmazonSOPBench.paper1_final.paper1_aircraft_final_v2
R=$PWD/outputs/gpt56/amazon_v2
# S0/S1 must be frozen for this model: the sonnet5 script inherited an existing
# freeze, this run starts from nothing. The bedrock_sonnet_bridge runtime profile
# is reused because its flags (seed_supported/send_top_p/send_enable_thinking all
# false) are exactly what this provider needs; protocol.json is NOT edited.
echo "[$(date -u +%H:%M:%S)] amazon_v2 S0"
$PY -m $M S0 --root "$R" --profile bedrock_sonnet_bridge --model us.openai.gpt-5.6-sol \
  2>&1 | tee -a logs_gpt56/amazon_v2_detail.log | tail -1
echo "[$(date -u +%H:%M:%S)] amazon_v2 S1"
$PY -m $M S1 --root "$R" 2>&1 | tee -a logs_gpt56/amazon_v2_detail.log | tail -1
for arm in no_skill direct_synthesis skillopt trace2skill; do
  echo "[$(date -u +%H:%M:%S)] amazon_v2 S2 $arm"
  $PY -m $M S2 --root "$R" --arm "$arm" --endpoint $EP --workers 6 2>&1 | tee -a logs_gpt56/amazon_v2_detail.log | tail -1
done
echo "[$(date -u +%H:%M:%S)] amazon_v2 S3"
$PY -m $M S3 --root "$R" 2>&1 | tee -a logs_gpt56/amazon_v2_detail.log | tail -1
for r in 1 2 3; do for arm in no_skill direct_synthesis skillopt trace2skill; do
  echo "[$(date -u +%H:%M:%S)] amazon_v2 S4 r$r $arm"
  $PY -m $M S4 --root "$R" --arm "$arm" --repeat $r --endpoint $EP --workers 6 2>&1 | tee -a logs_gpt56/amazon_v2_detail.log | tail -1
done; done
echo ">>> DONE_amazon_v2"
