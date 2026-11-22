cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
export PATH="$HOME/bin:$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/paper1-uv-cache
export BIGCODEBENCH_EVAL_ENV=$HOME/bcb_env
PY=.venv/bin/python; EP=http://127.0.0.1:9310/v1; GR=http://127.0.0.1:9311/v1
ARMS="no_skill direct_synthesis skillopt trace2skill"
R=outputs/gpt56/simpleqa
$PY -m SimpleQA.paper1_final.paper1_simpleqa_final S0 --root "$R" >/dev/null 2>&1 && echo "[$(date -u +%H:%M:%S)] simpleqa S0 ok"
$PY -m SimpleQA.paper1_final.paper1_simpleqa_final S1 --root "$R" >/dev/null 2>&1 && echo "[$(date -u +%H:%M:%S)] simpleqa S1 ok"
for arm in $ARMS; do
  echo "[$(date -u +%H:%M:%S)] simpleqa S2 $arm"
  $PY -m SimpleQA.paper1_final.paper1_simpleqa_final S2 --root "$R" --arm "$arm"  --grader-endpoint $GR --endpoint $EP --workers 6 2>&1 | tee -a logs_gpt56/simpleqa_detail.log | tail -1
done
$PY -m SimpleQA.paper1_final.paper1_simpleqa_final S3 --root "$R" >/dev/null 2>&1 && echo "[$(date -u +%H:%M:%S)] simpleqa S3 ok"
for r in 1 2 3; do
  D=$R; [ $r -gt 1 ] && { D=${R}_r$r; [ -d "$D" ] || { mkdir -p "$D"; for p in S0 S1 S2 S3; do cp -r $R/$p "$D/" 2>/dev/null; done; }; }
  for arm in $ARMS; do
    echo "[$(date -u +%H:%M:%S)] simpleqa S4 r$r $arm"
    $PY -m SimpleQA.paper1_final.paper1_simpleqa_final S4 --root "$D" --arm "$arm"  --grader-endpoint $GR --endpoint $EP --workers 6 2>&1 | tee -a logs_gpt56/simpleqa_detail.log | tail -1
  done
done
echo ">>> DONE_simpleqa"
