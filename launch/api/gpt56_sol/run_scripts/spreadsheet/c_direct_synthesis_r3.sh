cd /home/gdu/USC/sb_bundle/paper1_spreadsheetbench_cross_model_bundle_20260822
export PATH="$HOME/bin:$HOME/.local/bin:$PATH" UV_CACHE_DIR=/tmp/paper1-uv-cache
export PYTHONPATH="$HOME/lo/opt/libreoffice6.4/program"
.venv/bin/python -m SpreadsheetBench.paper1_final.paper1_spreadsheet_final S4 \
  --root outputs/gpt56/spreadsheet --arm direct_synthesis --repeat 3 \
  --base-url http://127.0.0.1:9310/v1 --workers 4 \
  2>&1 | tee -a logs_gpt56/sb_direct_synthesis_r3.log | tail -2
echo '>>> DONE_direct_synthesis_r3'
