cd /home/gdu/USC/sb_bundle/paper1_spreadsheetbench_cross_model_bundle_20260822
export PATH="$HOME/bin:$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/paper1-uv-cache
export PYTHONPATH="$HOME/lo/opt/libreoffice6.4/program"
PY=.venv/bin/python; P=SpreadsheetBench.paper1_final.paper1_spreadsheet_final
R=outputs/gpt56/spreadsheet
$PY -m $P S0 freeze  --root "$R" 2>&1 | tee -a logs_gpt56/sb_detail.log | tail -1
$PY -m $P S1 import  --root "$R" 2>&1 | tee -a logs_gpt56/sb_detail.log | tail -1
echo ">>> DONE_sb_freeze"
