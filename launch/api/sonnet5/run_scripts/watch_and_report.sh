cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
VIEWS="amazon_sop simpleqa squad hotpot_ctx hotpot_fw bigcode livemath spreadsheet ucsb"
for i in $(seq 1 400); do
  d=0; a=0
  for v in $VIEWS; do
    grep -q "DONE_" outputs/sonnet5/log_$v.txt 2>/dev/null && d=$((d+1))
    ps -eo cmd | grep -q "[v]_$v.sh" && a=$((a+1))
  done
  echo "[$(date -u +%H:%M)] done $d/9 | active $a | calls $(wc -l < outputs/sonnet5/audit_target.jsonl 2>/dev/null)"
  [ "$d" -ge 9 ] && break
  [ "$a" -eq 0 ] && { echo "All views stopped (done $d/9)"; break; }
  sleep 900
done
echo "=== Generate report ==="
.venv/bin/python scripts/build_9view_report_s5.py 2>&1 | tail -12
.venv/bin/python scripts/make_9view_pdf_s5.py 2>&1 | tail -1
cp outputs/sonnet5/REPORT/paper1_cross_model_claude_sonnet5.pdf /home/gdu/USC/ 2>/dev/null && echo "PDF copied to /home/gdu/USC/"
echo ">>> REPORT_DONE"
