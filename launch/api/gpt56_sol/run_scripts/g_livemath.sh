cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
export PATH="$HOME/bin:$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/paper1-uv-cache
export PYTHONPATH=/home/gdu/USC/paper1_skillopt_full_version_handoff/paper1_skillopt_formal_full_handoff_20260804_v4/repository
PY=.venv/bin/python; EP=http://127.0.0.1:9310/v1; M=LiveMathematicianBench.paper1_final.paper1_livemath_final
R=outputs/gpt56/livemath
$PY -m $M S0 --root "$R" >/dev/null 2>&1 && echo "livemath S0 ok"
$PY -m $M S1 --root "$R" >/dev/null 2>&1 && echo "livemath S1 ok"
for arm in no_skill direct_synthesis skillopt trace2skill; do
  echo "[$(date -u +%H:%M:%S)] livemath S2 $arm"
  $PY -m $M run --root "$R" --phase S2 --split val8 --arm "$arm" --base-url $EP --workers 6 2>&1 | tee -a logs_gpt56/livemath_detail.log | tail -1
done
$PY -m $M freeze --root "$R" --phase S3 >/dev/null 2>&1 && echo "livemath S3 ok"
for r in 1 2 3; do for arm in no_skill direct_synthesis skillopt trace2skill; do
  echo "[$(date -u +%H:%M:%S)] livemath S4 r$r $arm"
  $PY -m $M run --root "$R" --phase S4 --split test124 --arm "$arm" --repeat $r --base-url $EP --workers 6 2>&1 | tee -a logs_gpt56/livemath_detail.log | tail -1
done; done
echo ">>> DONE_livemath"
