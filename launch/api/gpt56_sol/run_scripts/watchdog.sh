#!/bin/sh
# Circuit breaker for the gpt-5.6-sol run. Kills every chain when the run can no
# longer make progress, so a broken credential or a provider outage cannot burn
# hours of API calls unattended. Checks every 180s.
#
# Trips on:
#   1. AWS rejecting credentials (ExpiredToken / UnrecognizedClient / AccessDenied)
#   2. non-credential failure rate > 40% over the last 400 target calls
#      (ada-refresh races are excluded: they are local and self-healing)
#   3. both bridges down while chains are still alive
#
# IMPORTANT: every check is restricted to audit records with ts >= SINCE, where
# SINCE is the moment this watchdog started. The audit file is append-only and
# keeps the failures from an earlier trip, so a tail-based check would re-trip
# instantly on resume and kill a perfectly healthy run. Pass an explicit cutoff
# as $1 (ISO-8601 UTC) to override.
B=/home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
cd "$B" || exit 1
A=outputs/gpt56/audit_target.jsonl
SINCE=${1:-$(date -u +%Y-%m-%dT%H:%M:%S)}
export SINCE
echo "[$(date -u +%H:%M:%S)] watchdog armed, ignoring audit records before $SINCE"
CHAINS='[g]_(squad|hotpot|simpleqa|livemath|amazon|ucsb|bigcode)|[c]_(no_skill|direct_synthesis|skillopt|trace2skill)_r[123]\.sh|[g]_sb_freeze'

kill_all() {
  echo "[$(date -u +%H:%M:%S)] Circuit breaker tripped: $1" | tee -a outputs/gpt56/WATCHDOG_TRIPPED.txt
  for p in $(ps -eo pid,cmd | grep -E "$CHAINS" | awk '{print $1}'); do kill "$p" 2>/dev/null; done
  for p in $(ps -eo pid,cmd | grep -E '[p]aper1_spreadsheet_final|[f]ull_pipeline|[p]aper1_(squad|hotpotqa|simpleqa|livemath|aircraft|bigcodebench)' | awk '{print $1}'); do kill "$p" 2>/dev/null; done
}

for i in $(seq 1 3000); do
  sleep 180
  alive=$(ps -eo cmd | grep -cE "$CHAINS")
  if [ "$alive" -eq 0 ]; then
    echo "[$(date -u +%H:%M:%S)] All chains finished, watchdog exiting"; exit 0
  fi

  up=0
  for p in 9310 9311; do ss -ltn 2>/dev/null | grep -q ":$p " && up=$((up+1)); done
  [ "$up" -eq 0 ] && { kill_all "Both bridges are down"; exit 1; }

  [ -f "$A" ] || continue

  # One pass over the audit, windowed by SINCE. Prints "<fatal> <failrate>".
  out=$(.venv/bin/python - <<'PY'
import json, os
since = os.environ["SINCE"]
rows = []
with open('outputs/gpt56/audit_target.jsonl') as fh:
    for l in fh:
        try: r = json.loads(l)
        except Exception: continue
        if r.get('ts', '') >= since:
            rows.append(r)
w = rows[-400:]
fatal = sum(1 for r in w if not r.get('ok') and any(
    k in str(r.get('error', '')) for k in ('ExpiredToken', 'UnrecognizedClient', 'AccessDenied')))
if len(w) < 100:
    print(fatal, 0)
else:
    bad = [r for r in w if not r.get('ok') and 'ada' not in str(r.get('error'))]
    print(fatal, int(100 * len(bad) / len(w)))
PY
)
  fatal=$(echo "$out" | awk '{print $1}')
  rate=$(echo "$out" | awk '{print $2}')
  # A handful of ExpiredToken is survivable: RefreshableCredentials re-runs ada
  # and the bridge fails those calls fast. Sustained rejection is not.
  [ "${fatal:-0}" -gt 50 ] && { kill_all "AWS credentials rejected ${fatal} times (within window)"; exit 1; }
  [ "${rate:-0}" -gt 40 ] && { kill_all "Non-credential failure rate ${rate}%"; exit 1; }
  echo "[$(date -u +%H:%M:%S)] ok: chains=$alive bridges=$up fatal=${fatal} fail=${rate}%"
done
