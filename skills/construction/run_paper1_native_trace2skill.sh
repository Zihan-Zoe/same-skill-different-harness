#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCHMARK="${1:?benchmark: amazon_aircraft or hotpot_fullwiki}"
ENDPOINT="${2:?OpenAI-compatible endpoint}"
OUT="$(realpath -m "${3:?output root}")"
WORKERS="${WORKERS:-8}"
ANALYST_WORKERS="${ANALYST_WORKERS:-8}"
MODEL="${QWEN_CHAT_MODEL:-Qwen/Qwen3.5-9B}"
TRACE="$ROOT/external/skill_evolution_methods/Trace2Skill"
GENERATION='{"temperature":0.0,"max_tokens":16384,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'

case "$BENCHMARK" in
  amazon_aircraft)
    SPLIT="$ROOT/data/amazon_sop_aircraft_train30_methodval10_harnessval10_test50"
    INITIAL="$ROOT/skills/amazon_aircraft/trace2skill_initial/SKILL.md"
    ;;
  hotpot_fullwiki)
    SPLIT="$ROOT/data/hotpotqa_paper1_train70_methodval20_harnessval15_test300/fullwiki"
    INITIAL="$ROOT/skills/hotpotqa_fullwiki/trace2skill_initial/SKILL.md"
    ;;
  simpleqa)
    SPLIT="$ROOT/data/simpleqa_paper1_train70_methodval20_harnessval15_test300"
    INITIAL="$ROOT/skills/simpleqa/trace2skill_initial/SKILL.md"
    ;;
  squad_v1_1)
    SPLIT="$ROOT/data/squad_v1_1_paper1_train70_methodval20_harnessval15_test300"
    INITIAL="$ROOT/skills/squad_v1_1/trace2skill_initial/SKILL.md"
    ;;
  bigcodebench_hard)
    SPLIT="$ROOT/data/bigcodebench_hard_train70_methodval20_harnessval15_test43"
    INITIAL="$ROOT/skills/bigcodebench_hard/trace2skill_initial/SKILL.md"
    ;;
  officeqa)
    SPLIT="$ROOT/data/officeqa_paper1_train50_methodval12_harnessval12_test172"
    INITIAL="$ROOT/benchmark_selection/envs/officeqa/skills/initial.md"
    ;;
  *) echo "unknown benchmark: $BENCHMARK" >&2; exit 2 ;;
esac

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/paper1-native-trace2skill-uv}"
export PYTHONUNBUFFERED=1
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1

python -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); p.write_text(json.dumps({"status":"running","stage":"train_rollout","benchmark":sys.argv[2],"seed":42,"test_loaded":False},indent=2)+"\n")' "$OUT/execution_status.json" "$BENCHMARK"

eval_skill() {
  local skill="$1" split="$2" destination="$3"
  if [[ ! -f "$destination/eval_summary.json" ]]; then
    uv run --no-sync python -u "$ROOT/scripts/eval_paper1_native_skill.py" \
      --benchmark "$BENCHMARK" --split-dir "$SPLIT" --split "$split" \
      --skill "$skill" --out-root "$destination" --endpoint "$ENDPOINT" --workers "$WORKERS"
  fi
}

eval_skill "$INITIAL" train "$OUT/train_initial"
uv run --no-sync python -u "$ROOT/scripts/prepare_paper1_trace2skill_logs.py" \
  --rollout-dir "$OUT/train_initial" --out-dir "$OUT/trajectory_logs"

mkdir -p "$OUT/analysis/error" "$OUT/analysis/success"
ERROR_COUNT="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["counts"]["failure"])' "$OUT/trajectory_logs/log_manifest.json")"
SUCCESS_COUNT="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["counts"]["success"])' "$OUT/trajectory_logs/log_manifest.json")"

if [[ "$ERROR_COUNT" -gt 0 && ! -f "$OUT/analysis/error/parsed_error_records.json" ]]; then
  (cd "$TRACE" && PYTHONPATH="$TRACE" uv run --project "$ROOT" --no-sync python -u "$ROOT/scripts/run_paper1_trace2skill_analysis.py" error \
    --system-prompt "$ROOT/SkillBench/prompts/paper1_native_trace2skill_error_system.md" \
    --user-prompt "$ROOT/SkillBench/prompts/paper1_native_trace2skill_error_user.md" \
    --logs_dir "$OUT/trajectory_logs" --output_dir "$OUT/analysis/error" --model "$MODEL" \
    --base_url "$ENDPOINT" --api_key local-vllm --generation_config "$GENERATION" --seed 42 --max_workers "$ANALYST_WORKERS")
elif [[ "$ERROR_COUNT" -eq 0 ]]; then
  python -c 'from pathlib import Path; Path(__import__("sys").argv[1]).write_text("[]\n")' "$OUT/analysis/error/parsed_error_records.json"
fi

if [[ "$SUCCESS_COUNT" -gt 0 && ! -f "$OUT/analysis/success/parsed_success_records.json" ]]; then
  (cd "$TRACE" && PYTHONPATH="$TRACE" uv run --project "$ROOT" --no-sync python -u "$ROOT/scripts/run_paper1_trace2skill_analysis.py" success \
    --system-prompt "$ROOT/SkillBench/prompts/paper1_native_trace2skill_success_system.md" \
    --user-prompt "$ROOT/SkillBench/prompts/paper1_native_trace2skill_success_user.md" \
    --logs_dir "$OUT/trajectory_logs" --output_dir "$OUT/analysis/success" --model "$MODEL" \
    --base_url "$ENDPOINT" --api_key local-vllm --generation_config "$GENERATION" --seed 42 --max_workers "$ANALYST_WORKERS")
elif [[ "$SUCCESS_COUNT" -eq 0 ]]; then
  python -c 'from pathlib import Path; Path(__import__("sys").argv[1]).write_text("[]\n")' "$OUT/analysis/success/parsed_success_records.json"
fi

WORKING="$OUT/evolution/working_skill"; FINAL="$OUT/evolution/final_candidate"
if [[ ! -f "$FINAL/SKILL.md" ]]; then
  mkdir -p "$WORKING" "$OUT/compatibility/skills/skill-creator/scripts"
  cp "$INITIAL" "$WORKING/SKILL.md"
  cp "$ROOT/method_comparison/pilots/trace2skill_quick_validate.py" "$OUT/compatibility/skills/skill-creator/scripts/quick_validate.py"
  (cd "$OUT/compatibility" && PYTHONPATH="$TRACE" uv run --project "$ROOT" --no-sync python -u -m skill_evolver.run_parallel_combined_skill_evolution \
    --error-json "$OUT/analysis/error/parsed_error_records.json" --success-json "$OUT/analysis/success/parsed_success_records.json" \
    --skill-dir "$WORKING" --model "$MODEL" --base-url "$ENDPOINT" --api-key local-vllm \
    --generation-config "$GENERATION" --seed 42 --temperature 0.0 --max-tokens 16384 \
    --batch-size 1 --merge-batch-size 8 --max-workers "$ANALYST_WORKERS" --max-skill-lines 500 \
    --save-intermediates --intermediates-dir "$OUT/evolution/intermediates" \
    --parse-failure-dir "$OUT/evolution/parse_failures" --patch-pipeline json \
    --changelog "$OUT/evolution/change.log" --output-dir "$FINAL")
fi

eval_skill "$INITIAL" method_val "$OUT/validation/initial"
eval_skill "$FINAL/SKILL.md" method_val "$OUT/validation/evolved"
INITIAL_SCORE="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["hard"])' "$OUT/validation/initial/eval_summary.json")"
EVOLVED_SCORE="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["hard"])' "$OUT/validation/evolved/eval_summary.json")"
mkdir -p "$OUT/frozen_candidate"
python - "$INITIAL_SCORE" "$EVOLVED_SCORE" "$INITIAL" "$FINAL/SKILL.md" "$OUT" <<'PY'
import hashlib,json,shutil,sys
from pathlib import Path
initial,evolved=float(sys.argv[1]),float(sys.argv[2]); src=Path(sys.argv[4] if evolved>initial else sys.argv[3]); out=Path(sys.argv[5])
dst=out/'frozen_candidate/final_skill.md'; shutil.copy2(src,dst)
summary={'status':'completed','method':'trace2skill','selected':'evolved' if evolved>initial else 'initial','generation_seed':42,'validation':{'initial_hard':initial,'evolved_hard':evolved,'acceptance_rule':'strictly greater'},'final_skill_sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),'test_loaded':False,'test_evaluated':False}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); (out/'execution_status.json').write_text(json.dumps({'status':'completed','stage':'completed'},indent=2)+'\n')
PY
cat "$OUT/summary.json"
