cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
SB=/home/gdu/USC/sb_bundle/paper1_spreadsheetbench_cross_model_bundle_20260822
for i in $(seq 1 500); do
  n=$(find $SB/outputs/sonnet5/spreadsheet/S4 -name result.json 2>/dev/null|wc -l)
  d=$(ls $SB/outputs/sonnet5/log_c_*.txt 2>/dev/null | xargs grep -l 'DONE_' 2>/dev/null | wc -l)
  a=$(ps -eo cmd|grep -c '[c]_.*_r[123].sh')
  echo "[$(date -u +%H:%M)] sb $n/16800 | chains done $d/12 | active $a"
  [ "$n" -ge 16800 ] && break
  [ "$d" -ge 12 ] && break
  [ "$a" -eq 0 ] && { echo "All chains stopped (n=$n)"; break; }
  sleep 900
done
echo "=== Re-aggregate + build final PDF ==="
.venv/bin/python scripts/build_9view_report_s5.py 2>&1 | tail -11
# Update completion annotation
.venv/bin/python - <<'PY'
import json,pathlib,glob
SB='/home/gdu/USC/sb_bundle/paper1_spreadsheetbench_cross_model_bundle_20260822'
p=pathlib.Path('outputs/sonnet5/REPORT/nine_view_results.json'); d=json.loads(p.read_text())
n=len(glob.glob(f'{SB}/outputs/sonnet5/spreadsheet/S4/**/result.json',recursive=True))
d['note_v2_excluded']="ORIGINAL (v1) benchmark code; AmazonSOP-v2 / BigCodeBench-v2 not included."
for v in d['views']:
    d['views'][v]['completion']='complete' if v!='SpreadsheetBench' or n>=16800 else f'{n}/16800 ({100*n//16800}%) provisional'
p.write_text(json.dumps(d,indent=2))
print('completion:', {v:d['views'][v]['completion'] for v in d['views']})
PY
.venv/bin/python scripts/make_9view_pdf_s5.py 2>&1 | tail -1
cp outputs/sonnet5/REPORT/paper1_cross_model_claude_sonnet5.pdf /home/gdu/USC/
echo ">>> S5_FINAL_DONE"
