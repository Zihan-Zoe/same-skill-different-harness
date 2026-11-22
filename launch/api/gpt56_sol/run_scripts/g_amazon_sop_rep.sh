#!/bin/sh
# One amazon_sop repeat, as its own stream.  usage: g_amazon_sop_rep.sh <1|2|3>
#
# The original g_amazon_sop.sh runs r1 -> r2 -> r3 serially inside one process,
# which put the last two repeats behind ~3 hours of wall clock for no reason:
# each repeat writes into its OWN root (amazon_sop, _r2, _r3), so they share no
# output path and can run concurrently.  The roots are cloned by the caller, not
# here, because two streams racing on the same `cp -r` of the S0-S3 freeze would
# leave a partially copied freeze behind.
cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818 || exit 1
export PATH="$HOME/bin:$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/paper1-uv-cache
export BIGCODEBENCH_EVAL_ENV=$HOME/bcb_env
PY=.venv/bin/python
EP=http://127.0.0.1:9310/v1
M=AmazonSOPBench.paper1_final.paper1_aircraft_final
r=$1
R=outputs/gpt56/amazon_sop
D=$R; [ "$r" -gt 1 ] && D=${R}_r$r
[ -d "$D/S3" ] || { echo "FATAL: $D/S3 missing, clone the root first"; exit 1; }

for arm in no_skill direct_synthesis skillopt trace2skill; do
  echo "[$(date -u +%H:%M:%S)] amazon_sop r$r S4 $arm"
  $PY -m $M S4 --root "$D" --arm "$arm" --endpoint $EP --workers 6 \
    2>&1 | tee -a "logs_gpt56/amazon_sop_r${r}_detail.log" | tail -1
done
echo ">>> DONE_amazon_sop_r$r"
