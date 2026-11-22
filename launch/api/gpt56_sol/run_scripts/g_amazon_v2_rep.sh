#!/bin/sh
# One amazon_v2 repeat, as its own stream.  usage: g_amazon_v2_rep.sh <1|2|3>
#
# Unlike v1, v2 keeps all three repeats on ONE root and separates them by path:
# cells go to S4/test/<harness>/repeat_<r>/<arm>/ and the summary to
# S4/summaries/<arm>_repeat<r>.json (protocol.py:733 and :776).  Nothing is
# shared between repeats, so running them concurrently cannot collide on an
# immutable write.  S0-S3 must already be frozen; this script never re-freezes.
cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818 || exit 1
export PATH="$HOME/bin:$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/paper1-uv-cache
export PAPER1_MODEL_PROVENANCE="$PWD/model_provenance_gpt56_sol.json"
PY=.venv/bin/python
EP=http://127.0.0.1:9310/v1
M=AmazonSOPBench.paper1_final.paper1_aircraft_final_v2
R=$PWD/outputs/gpt56/amazon_v2
r=$1
[ -f "$R/S3/qualification_freeze.json" ] || { echo "FATAL: S3 not frozen yet"; exit 1; }

for arm in no_skill direct_synthesis skillopt trace2skill; do
  echo "[$(date -u +%H:%M:%S)] amazon_v2 r$r S4 $arm"
  $PY -m $M S4 --root "$R" --arm "$arm" --repeat "$r" --endpoint $EP --workers 6 \
    2>&1 | tee -a "logs_gpt56/amazon_v2_r${r}_detail.log" | tail -1
done
echo ">>> DONE_amazon_v2_r$r"
