cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
export PATH="$HOME/bin:$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/paper1-uv-cache
PY=.venv/bin/python; EP=http://127.0.0.1:9300/v1
M=SOPBench.paper1_final.paper1_sop_final.full_pipeline; R=outputs/sonnet5/ucsb_sop
for arm in no_skill direct_synthesis skillopt trace2skill; do
  echo "[$(date -u +%H:%M:%S)] ucsb S2 $arm"
  $PY SOPBench/paper1_final/paper1_sop_final/run_val15.py --arm "$arm" --endpoint $EP --workers 6 --output-root "$R/val15" 2>&1 | tail -1
done
for c in aggregate-val freeze-val freeze-full; do $PY -m $M $c --root "$R" >/dev/null 2>&1 && echo "ucsb $c ok"; done
for r in 1 2 3; do for arm in no_skill direct_synthesis skillopt trace2skill; do
  echo "[$(date -u +%H:%M:%S)] ucsb S4 r$r $arm"
  $PY -m $M run-cell --root "$R" --arm "$arm" --repeat $r --endpoint $EP --workers 6 2>&1 | tail -1
done; done
$PY -m $M finalize --root "$R" 2>&1 | tail -1
echo ">>> DONE_ucsb"
