cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
SB=/home/gdu/USC/sb_bundle/paper1_spreadsheetbench_cross_model_bundle_20260822
A=outputs/sonnet5/audit_target.jsonl
kill_all(){ echo "[$(date -u +%H:%M:%S)] 🛑 Circuit breaker tripped: $1" | tee -a outputs/sonnet5/WATCHDOG_TRIPPED.txt
  for p in $(ps -eo pid,cmd|grep -E '[s]5_r[123].sh|[v]_ucsb2.sh|[p]aper1_spreadsheet_final|[f]ull_pipeline'|awk '{print $1}'); do kill "$p" 2>/dev/null; done; }
for i in $(seq 1 3000); do
  sleep 180
  [ -f "$A" ] || continue
  # Truly fatal: rejected on the AWS side (not local ada contention)
  if tail -80 "$A" | grep -qiE 'ExpiredToken|UnrecognizedClient|AccessDenied'; then
    kill_all "AWS credentials rejected"; exit 1; fi
  # Non-credential failure rate >40%
  r=$(.venv/bin/python - <<'PY'
import json
rows=[json.loads(l) for l in open('outputs/sonnet5/audit_target.jsonl')][-400:]
bad=[x for x in rows if not x.get('ok') and 'ada' not in str(x.get('error'))]
print(int(100*len(bad)/len(rows)) if len(rows)>=100 else 0)
PY
)
  [ "${r:-0}" -gt 40 ] && { kill_all "Non-credential failure rate ${r}%"; exit 1; }
  # Everything finished
  alive=$(ps -eo cmd|grep -cE '[s]5_r[123].sh|[v]_ucsb2.sh')
  [ "$alive" -eq 0 ] && { echo "[$(date -u +%H:%M:%S)] All finished, watchdog exiting"; exit 0; }
done
