cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
export PATH="$HOME/bin:$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/paper1-uv-cache
PY=.venv/bin/python; EP=http://127.0.0.1:9310/v1
M=SOPBench.paper1_final.paper1_sop_final.full_pipeline
L=logs_gpt56/ucsb_detail.log

# Contamination guard. full_pipeline hardcodes VAL_ROOT and DEFAULT_ROOT under
# outputs/paper1_final/ucsb_sop_bench/, and the Sonnet 4.6 / Sonnet 5 reports
# aggregate that tree with a `*` glob. Writing this model's cells anywhere inside
# it would silently mix models (this exact bug produced the CONTAM_ucsb_mixed dir).
# Both roots below sit OUTSIDE that tree, and aggregate_val / freeze_val /
# freeze_full are called as functions with explicit paths because their CLI
# subcommands accept no --root and would fall back to the hardcoded defaults.
VAL=$PWD/outputs/gpt56/ucsb_val
FULL=$PWD/outputs/gpt56/ucsb_full
ARMS="no_skill direct_synthesis skillopt trace2skill"

for arm in $ARMS; do
  echo "[$(date -u +%H:%M:%S)] ucsb VAL15 $arm"
  $PY SOPBench/paper1_final/paper1_sop_final/run_val15.py --arm "$arm" \
    --endpoint $EP --workers 6 --output-root "$VAL" 2>&1 | tee -a $L | tail -1
done

echo "[$(date -u +%H:%M:%S)] ucsb aggregate-val / freeze-val / freeze-full (explicit roots)"
$PY - "$VAL" "$FULL" <<'PY' 2>&1 | tee -a $L | tail -3
import sys, json
from pathlib import Path
from SOPBench.paper1_final.paper1_sop_final.full_pipeline import aggregate_val, freeze_val, freeze_full
val, full = Path(sys.argv[1]), Path(sys.argv[2])
s = aggregate_val(val);   print("aggregate-val task_executions:", s["task_executions"])
f = freeze_val(val);      print("freeze-val status:", f["status"])
g = freeze_full(full, val); print("freeze-full status:", g.get("status"), "root:", full)
PY

for r in 1 2 3; do for arm in $ARMS; do
  echo "[$(date -u +%H:%M:%S)] ucsb S4 r$r $arm"
  $PY -m $M run-cell --root "$FULL" --arm "$arm" --repeat $r \
    --endpoint $EP --workers 6 2>&1 | tee -a $L | tail -1
done; done

$PY -m $M finalize --root "$FULL" 2>&1 | tee -a $L | tail -1
echo ">>> DONE_ucsb"
