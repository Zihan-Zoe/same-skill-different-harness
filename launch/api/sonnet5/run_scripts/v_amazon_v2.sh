cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
export PATH="$HOME/bin:$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/paper1-uv-cache
export PAPER1_MODEL_PROVENANCE="$PWD/model_provenance_sonnet5.json"
PY=.venv/bin/python; EP=http://127.0.0.1:9300/v1
M=AmazonSOPBench.paper1_final.paper1_aircraft_final_v2
R=$PWD/outputs/sonnet5/amazon_v2
for arm in no_skill direct_synthesis skillopt trace2skill; do
  echo "[$(date -u +%H:%M:%S)] amazon_v2 S2 $arm"
  $PY -m $M S2 --root "$R" --arm "$arm" --endpoint $EP --workers 6 2>&1 | tail -1
done
echo "[$(date -u +%H:%M:%S)] amazon_v2 S3"
$PY -m $M S3 --root "$R" 2>&1 | tail -1
for r in 1 2 3; do for arm in no_skill direct_synthesis skillopt trace2skill; do
  echo "[$(date -u +%H:%M:%S)] amazon_v2 S4 r$r $arm"
  $PY -m $M S4 --root "$R" --arm "$arm" --repeat $r --endpoint $EP --workers 6 2>&1 | tail -1
done; done
echo ">>> DONE_amazon_v2"
