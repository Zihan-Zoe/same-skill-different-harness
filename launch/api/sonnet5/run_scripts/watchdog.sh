#!/usr/bin/env bash
# 熔断:近 300 次调用失败率 >40% 或凭证过期 -> 立即停止全部 view,防止空烧 API
cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
A=outputs/sonnet5/audit_target.jsonl
VIEWS="amazon_sop simpleqa squad hotpot_ctx hotpot_fw bigcode livemath spreadsheet ucsb"
kill_all(){
  echo "[$(date -u +%H:%M:%S)] 🛑 熔断: $1"
  for v in $VIEWS; do
    for p in $(ps -eo pid,cmd | grep "[v]_$v.sh" | awk '{print $1}'); do kill "$p" 2>/dev/null; done
  done
  for pat in paper1_aircraft paper1_simpleqa paper1_squad paper1_hotpotqa paper1_bigcodebench paper1_livemath paper1_spreadsheet run_val15 full_pipeline; do
    for p in $(ps -eo pid,cmd | grep "[${pat:0:1}]${pat:1}" | awk '{print $1}'); do kill "$p" 2>/dev/null; done
  done
  echo "[$(date -u +%H:%M:%S)] 已停止全部 view。原因: $1" >> outputs/sonnet5/WATCHDOG_TRIPPED.txt
}
for i in $(seq 1 2000); do
  sleep 120
  [ -f "$A" ] || continue
  # 1) 致命凭证错误
  if tail -50 "$A" | grep -qiE 'ExpiredToken|UnrecognizedClient|AccessDenied'; then
    kill_all "凭证失效(ExpiredToken/AccessDenied)"; exit 1; fi
  # 2) 近 300 次失败率过高
  r=$(.venv/bin/python - <<'PY'
import json
rows=[json.loads(l) for l in open('outputs/sonnet5/audit_target.jsonl')][-300:]
bad=sum(1 for r in rows if not r.get('ok'))
print(int(100*bad/len(rows)) if len(rows)>=100 else 0)
PY
)
  if [ "${r:-0}" -gt 40 ]; then kill_all "近300次调用失败率 ${r}%"; exit 1; fi
  # 3) 全部 view 结束则退出看门狗
  alive=0; for v in $VIEWS; do ps -eo cmd | grep -q "[v]_$v.sh" && alive=$((alive+1)); done
  [ "$alive" -eq 0 ] && { echo "[$(date -u +%H:%M:%S)] 全部 view 结束,看门狗退出"; exit 0; }
done
