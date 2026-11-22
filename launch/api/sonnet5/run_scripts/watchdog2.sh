cd /home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
SB=/home/gdu/USC/sb_bundle/paper1_spreadsheetbench_cross_model_bundle_20260822
A=outputs/sonnet5/audit_target.jsonl
kill_all(){ echo "[$(date -u +%H:%M:%S)] 🛑 熔断: $1" | tee -a outputs/sonnet5/WATCHDOG_TRIPPED.txt
  for p in $(ps -eo pid,cmd|grep -E '[s]5_r[123].sh|[v]_ucsb2.sh|[p]aper1_spreadsheet_final|[f]ull_pipeline'|awk '{print $1}'); do kill "$p" 2>/dev/null; done; }
for i in $(seq 1 3000); do
  sleep 180
  [ -f "$A" ] || continue
  # 真正致命:AWS 侧拒绝(非 ada 本地竞争)
  if tail -80 "$A" | grep -qiE 'ExpiredToken|UnrecognizedClient|AccessDenied'; then
    kill_all "AWS 凭证被拒"; exit 1; fi
  # 非凭证类失败率 >40%
  r=$(.venv/bin/python - <<'PY'
import json
rows=[json.loads(l) for l in open('outputs/sonnet5/audit_target.jsonl')][-400:]
bad=[x for x in rows if not x.get('ok') and 'ada' not in str(x.get('error'))]
print(int(100*len(bad)/len(rows)) if len(rows)>=100 else 0)
PY
)
  [ "${r:-0}" -gt 40 ] && { kill_all "非凭证失败率 ${r}%"; exit 1; }
  # 全部结束
  alive=$(ps -eo cmd|grep -cE '[s]5_r[123].sh|[v]_ucsb2.sh')
  [ "$alive" -eq 0 ] && { echo "[$(date -u +%H:%M:%S)] 全部结束,看门狗退出"; exit 0; }
done
