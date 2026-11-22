cd /home/gdu/USC/sb_bundle/paper1_spreadsheetbench_cross_model_bundle_20260822
export PATH="$HOME/bin:$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/paper1-uv-cache
export PYTHONPATH="$HOME/lo/opt/libreoffice6.4/program"
PY=.venv/bin/python; EP=http://127.0.0.1:9310/v1
P=SpreadsheetBench.paper1_final.paper1_spreadsheet_final; R=outputs/gpt56/spreadsheet
$PY -m $P S0 freeze --root "$R" >/dev/null 2>&1 && echo "sb S0 ok"
$PY -m $P S1 import --root "$R" >/dev/null 2>&1 && echo "sb S1 ok"
for r in 1 2 3; do for arm in no_skill direct_synthesis skillopt trace2skill; do
  echo "[$(date -u +%H:%M:%S)] sb S4 r$r $arm"
  $PY -m $P S4 --root "$R" --arm "$arm" --repeat $r --base-url $EP --workers 4 2>&1 | tee -a logs_gpt56/spreadsheet_detail.log | tail -1
done; done
echo ">>> DONE_spreadsheet"
