#!/bin/sh
# Full 9-view run on us.openai.gpt-5.6-sol.
# 4 chains of non-SpreadsheetBench views + 12 SpreadsheetBench arm x repeat chains.
# Every phase is cell-level resumable (run_task returns the existing result.json),
# so re-running any chain after a kill costs no API calls.
B=/home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818
SB=/home/gdu/USC/sb_bundle/paper1_spreadsheetbench_cross_model_bundle_20260822
cd "$B" || exit 1
mkdir -p outputs/gpt56 logs_gpt56

# --- chain A: the three EM-scored QA views -------------------------------
( sh logs_gpt56/g_squad.sh; sh logs_gpt56/g_hotpot_ctx.sh; sh logs_gpt56/g_hotpot_fw.sh
  echo ">>> DONE_CHAIN_A" ) > logs_gpt56/chain_A.log 2>&1 &

# --- chain B: graded QA + math + both Amazon SOP code versions -----------
( sh logs_gpt56/g_simpleqa.sh; sh logs_gpt56/g_livemath.sh
  sh logs_gpt56/g_amazon_sop.sh; sh logs_gpt56/g_amazon_v2.sh
  echo ">>> DONE_CHAIN_B" ) > logs_gpt56/chain_B.log 2>&1 &

# --- chain C: tool-loop SOP + sandboxed code -----------------------------
( sh logs_gpt56/g_ucsb.sh; sh logs_gpt56/g_bigcode.sh
  echo ">>> DONE_CHAIN_C" ) > logs_gpt56/chain_C.log 2>&1 &

# --- chain D: SpreadsheetBench, freeze once then 12 chains in parallel ----
( cd "$SB" || exit 1
  sh logs_gpt56/g_sb_freeze.sh
  for arm in no_skill direct_synthesis skillopt trace2skill; do
    for r in 1 2 3; do
      sh "logs_gpt56/c_${arm}_r${r}.sh" > "logs_gpt56/chain_${arm}_r${r}.log" 2>&1 &
    done
  done
  wait
  echo ">>> DONE_CHAIN_D" ) > logs_gpt56/chain_D.log 2>&1 &

sleep 2
echo "launched. chains:"
ps -eo pid,cmd | grep -E "[g]_squad|[g]_simpleqa|[g]_ucsb|[g]_sb_freeze" | awk '{print "  pid",$1,$3}'
echo "monitor:  sh $B/logs_gpt56/status.sh"
