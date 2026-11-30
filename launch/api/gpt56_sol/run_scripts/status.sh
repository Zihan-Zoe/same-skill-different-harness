#!/bin/sh
# Progress + health for the gpt-5.6-sol 9-view run. Safe to run any time.
B=/home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
SB=/home/gdu/USC/sb_bundle/paper1_spreadsheetbench_cross_model_bundle_20260822
cd "$B" || exit 1

echo "================ gpt-5.6-sol 9-view run ================"
date -u +"now: %Y-%m-%d %H:%M:%SZ"

if [ -f outputs/gpt56/WATCHDOG_TRIPPED.txt ]; then
  echo; echo "!!!!!! Circuit breaker tripped - run was stopped by the watchdog !!!!!!"
  cat outputs/gpt56/WATCHDOG_TRIPPED.txt
fi

echo
echo "---- bridges ----"
for p in 9310 9311; do
  if ss -ltn 2>/dev/null | grep -q ":$p "; then echo "  port $p  UP"; else echo "  port $p  DOWN  <-- model cannot be called"; fi
done

echo
echo "---- streams alive ----"
n=$(ps -eo cmd | grep -cE "[g]_(squad|hotpot|simpleqa|livemath|amazon|ucsb|bigcode)|[c]_(no_skill|direct_synthesis|skillopt|trace2skill)_r[123]\.sh|[g]_sb_freeze")
echo "  running view/arm scripts: $n"
# The original chain_A..D labels no longer describe the run: amazon_sop and
# amazon_v2 were split into per-repeat streams so their repeats run concurrently
# instead of behind each other. List whatever stream logs exist.
for f in logs_gpt56/chain_*.log; do
  [ -f "$f" ] || continue
  name=$(basename "$f" .log | sed 's/^chain_//')
  if grep -q ">>> DONE_" "$f" 2>/dev/null; then echo "  $name: done"
  else echo "  $name: running  | $(tail -1 "$f" 2>/dev/null | cut -c1-80)"; fi
done

echo
echo "---- cells written per view ----"
.venv/bin/python - <<'PY'
import glob, os, json
B='/home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818'
SB='/home/gdu/USC/sb_bundle/paper1_spreadsheetbench_cross_model_bundle_20260822'
# (label, glob, expected S4 cells) ; expected = n_test * 5 harnesses * 4 arms * 3 repeats
V=[('spreadsheet', SB+'/outputs/gpt56/spreadsheet/S4/**/result.json', 280*5*4*3),
   ('livemath',    B+'/outputs/gpt56/livemath/S4/**/result.json',     124*5*4*3),
   ('ucsb',        B+'/outputs/gpt56/ucsb_full/S4/cells/*/run_manifest.json', 12),
   ('amazon_sop',  B+'/outputs/gpt56/amazon_sop*/S4/**/result.json',   50*5*4*3),
   # 50 test tasks, not 60: protocol_v2 run_s4 asserts task_executions == 250
   # per (arm, repeat), i.e. 50 tasks x 5 harnesses. Same split as v1.
   ('amazon_v2',   B+'/outputs/gpt56/amazon_v2/S4/**/result.json',     50*5*4*3),
   ('simpleqa',    B+'/outputs/gpt56/simpleqa*/S4/**/result.json',    300*5*4*3),
   ('squad',       B+'/outputs/gpt56/squad*/S4/**/result.json',       300*5*4*3),
   ('hotpot_ctx',  B+'/outputs/gpt56/hotpot_ctx*/S4/**/result.json',  300*5*4*3),
   ('hotpot_fw',   B+'/outputs/gpt56/hotpot_fw*/S4/**/result.json',   300*5*4*3),
   ('bigcode',     B+'/outputs/gpt56/bigcode*/S4/**/result.json',      43*5*4*3)]
tot=exp=0
for name,pat,e in V:
    n=len(glob.glob(pat, recursive=True)); tot+=n; exp+=e
    pct=100.0*n/e if e else 0
    bar='#'*int(pct/5)+'.'*(20-int(pct/5))
    print(f"  {name:12} [{bar}] {n:6}/{e:<6} {pct:5.1f}%")
print(f"  {'TOTAL':12} {tot}/{exp}  {100.0*tot/exp:.1f}%")
PY

echo
echo "---- provider health ----"
.venv/bin/python - <<'PY'
import json, os, collections
p='outputs/gpt56/audit_target.jsonl'
if not os.path.exists(p):
    print("  (no audit yet)"); raise SystemExit
# The audit is append-only and still holds the failures from any earlier trip.
# Health must be judged only on records since the current run segment started,
# otherwise a resumed healthy run reads as 100% failing.
since = ''
if os.path.exists('outputs/gpt56/RESUME_SINCE.txt'):
    since = open('outputs/gpt56/RESUME_SINCE.txt').read().strip()
rows=[]; alltotal=0
with open(p) as fh:
    for l in fh:
        try: r=json.loads(l)
        except Exception: continue
        alltotal += 1
        if r.get('ts','') >= since: rows.append(r)
print(f"  total target calls (all time): {alltotal}")
if since: print(f"  health window starts at: {since}  ({len(rows)} calls since)")
w=rows[-400:]
ok=[r for r in w if r.get('ok')]
bad=[r for r in w if not r.get('ok')]
empty=[r for r in bad if r.get('empty_output_no_retry')]
cred=[r for r in bad if 'ada' in str(r.get('error'))]
fatal=[r for r in bad if any(k in str(r.get('error','')) for k in
       ('ExpiredToken','UnrecognizedClient','AccessDenied'))]
print(f"  window {len(w)}: ok={len(ok)} fail={len(bad)} "
      f"(empty_output={len(empty)} cred_race={len(cred)} FATAL={len(fatal)})")
if w:
    lat=[r.get('latency_s',0) for r in ok]
    if lat: print(f"  median latency: {sorted(lat)[len(lat)//2]:.1f}s   mean: {sum(lat)/len(lat):.1f}s")
    rate=100.0*len([r for r in bad if 'ada' not in str(r.get('error'))])/len(w)
    print(f"  Non-credential failure rate: {rate:.1f}%  (>40% trips the circuit breaker)")
    fin=collections.Counter(r.get('finish') for r in ok)
    print(f"  finish reasons: {dict(fin)}")
if fatal:
    print("  !! AWS rejected credentials; watchdog will trip the circuit breaker")
PY

echo
echo "---- errors recorded in cells (all views) ----"
.venv/bin/python - <<'PY'
import glob, json, collections
B='/home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818'
SB='/home/gdu/USC/sb_bundle/paper1_spreadsheetbench_cross_model_bundle_20260822'
c=collections.Counter(); n=0
for pat in (B+'/outputs/gpt56/*/S4/**/result.json', SB+'/outputs/gpt56/spreadsheet/S4/**/result.json'):
    for f in glob.glob(pat, recursive=True):
        try: r=json.load(open(f))
        except Exception: continue
        n+=1
        e=r.get('error')
        if e: c[str(e)[:60]]+=1
print(f"  cells scanned: {n}   cells with error: {sum(c.values())}")
for k,v in c.most_common(6): print(f"    {v:6}  {k}")
PY
echo "========================================================"
