#!/usr/bin/env bash
# Circuit breaker: failure rate >40% over the last 300 calls or expired credentials -> stop all views immediately to avoid burning API budget
cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
A=outputs/sonnet5/audit_target.jsonl
VIEWS="amazon_sop simpleqa squad hotpot_ctx hotpot_fw bigcode livemath spreadsheet ucsb"
kill_all(){
  echo "[$(date -u +%H:%M:%S)] 🛑 Circuit breaker tripped: $1"
  for v in $VIEWS; do
    for p in $(ps -eo pid,cmd | grep "[v]_$v.sh" | awk '{print $1}'); do kill "$p" 2>/dev/null; done
  done
  for pat in paper1_aircraft paper1_simpleqa paper1_squad paper1_hotpotqa paper1_bigcodebench paper1_livemath paper1_spreadsheet run_val15 full_pipeline; do
    for p in $(ps -eo pid,cmd | grep "[${pat:0:1}]${pat:1}" | awk '{print $1}'); do kill "$p" 2>/dev/null; done
  done
  echo "[$(date -u +%H:%M:%S)] Stopped all views. Reason: $1" >> outputs/sonnet5/WATCHDOG_TRIPPED.txt
}
for i in $(seq 1 2000); do
  sleep 120
  [ -f "$A" ] || continue
  # 1) Fatal credential error
  if tail -50 "$A" | grep -qiE 'ExpiredToken|UnrecognizedClient|AccessDenied'; then
    kill_all "Credentials invalid (ExpiredToken/AccessDenied)"; exit 1; fi
  # 2) Failure rate over the last 300 calls too high
  r=$(.venv/bin/python - <<'PY'
import json
rows=[json.loads(l) for l in open('outputs/sonnet5/audit_target.jsonl')][-300:]
bad=sum(1 for r in rows if not r.get('ok'))
print(int(100*bad/len(rows)) if len(rows)>=100 else 0)
PY
)
  if [ "${r:-0}" -gt 40 ]; then kill_all "Failure rate over last 300 calls: ${r}%"; exit 1; fi
  # 3) Exit the watchdog once all views have finished
  alive=0; for v in $VIEWS; do ps -eo cmd | grep -q "[v]_$v.sh" && alive=$((alive+1)); done
  [ "$alive" -eq 0 ] && { echo "[$(date -u +%H:%M:%S)] All views finished, watchdog exiting"; exit 0; }
done
