"""Publish aggregate-only development notes from saved E00/E01/E02 artifacts."""
import csv
import json
import shutil
from paper_router.code.pipeline import read, write
from paper_router.code.paths import E00_DIR, E01_DIR, E02_DIR, REPORT_DIR


def main():
    from paper_router.code.step_reports import main as step_reports
    step_reports()
    dest=REPORT_DIR/'E02/pilot'
    dest.mkdir(parents=True,exist_ok=True)
    summary=read(E02_DIR/'headroom_summary.json')
    audit=read(E00_DIR/'audit_summary.json')
    rows=list(csv.DictReader((E02_DIR/'headroom.csv').open()))
    config=read(E01_DIR/'analysis_config.json')
    runtime=read(E00_DIR/'qwen_runtime_config.json')
    write(dest/'qwen_runtime_config.json',runtime)
    write(dest/'analysis_config.json',config)
    shutil.copyfile(E02_DIR/'headroom.svg',dest/'headroom.svg')
    text=['# Qwen E00–E02: Development Analysis of Existing Main Experiments',
      '\nStatus: implementation and quality pilot complete; cost-sensitive E02 and the full provenance/feature audit are not yet complete.',
      '\n## Sources and Execution Configuration',
      'This page keeps the historical conclusions of the E02 v1 pilot; for later refinements see the [latest E02 report](../analysis.md). `paper_router/resuslts/E00/`, `E01/`, and `E02/` hold the audit, frozen splits, and results respectively.',
      '\nCommand: `UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.pipeline all`.',
      '\nNo new target-model calls, no GPU use, and no modification of the running sweep.',
      '\nConfiguration comes from the [analysis_config.json](analysis_config.json) saved in this run:',
      '\n```json\n'+json.dumps(config,indent=2,ensure_ascii=False)+'\n```',
      '\nInput: historical S4, 9 benchmark views × 8 configurations × 3 repeats, '+str(audit['records'])+' records in total; all SHA256 and task-coverage checks passed.',
      'SimpleQA uses the common Qwen grader; other benchmarks use native hard/success/exact-match. Original error scores are kept.',
      '\n## Qwen Runtime Configuration',
      '\n| Field | Confirmable scope in this run |\n|---|---|']
    text += [f'| {k} | {v} |' for k,v in runtime.items()]
    text += ['\nThe unknown values above are not filled with current defaults. [Full table](qwen_runtime_config.json). Historical temperature, budget, and tool permissions cannot be inferred as consistent from labels.',
      '\n## Splits and Isolation',
      '\n[split_counts.csv](../../../resuslts/E01/split_counts.csv) contains the actual train/validation/test counts. Splits are grouped by canonical group, SQuAD article, and Spreadsheet template; the two Hotpot views share splits.',
      'E02 reads only the train/validation files; test quality is not computed here. Historical tasks have already been analyzed by the researchers, so they cannot be called a system-wide unseen test set. Skill-development isolation and other near-duplicates still need auditing.',
      '\n## E02 Results',
      f'\nThe fixed configuration selected on the training split is **{summary["fixed_action"]}**. On {summary["validation_tasks"]} validation task views,',
      f'the macro-average reference−fixed = **{summary["macro_headroom_pp"]:.2f} pp**, 95% grouped-bootstrap CI **[{summary["task_cluster_bootstrap_95ci_pp"][0]:.2f}, {summary["task_cluster_bootstrap_95ci_pp"][1]:.2f}] pp**.',
      '\n| Benchmark | Validation tasks | Fixed % | Reference % | Delta pp |\n|---|---:|---:|---:|---:|']
    for r in rows:
        text.append(f'| {r["benchmark"]} | {r["tasks"]} | {100*float(r["fixed_quality"]):.2f} | {100*float(r["crossfit_reference_quality"]):.2f} | {float(r["headroom_pp"]):+.2f} |')
    text += ['\n![headroom](headroom.svg)',
      '\nThe reference selects the action from two repeats of the same task, evaluates on the third, and rotates; it is neither a deployable policy nor an exact oracle. CIs are conditional on the fixed selected policy and the historical repeats.',
      '\n## Interpretation and Next Decision',
      '\nThe overall interval crosses zero, so a stable overall routing gain cannot yet be claimed. FullWiki and UCSB have positive point estimates, while LiveMath/Spreadsheet/BigCode show negative differences, which are kept rather than truncated.',
      'Amazon validation has only 5 tasks and BigCode only 8, so per-benchmark results are very unstable; the split must not be adjusted after seeing results, nor favorable benchmarks cherry-picked.',
      '\nThe uniform-random configuration serves only as a diagnostic reference without cost matching. Historical token/latency records are incomplete, so full cost is marked unknown; no cost-matched mixture or cost-saving conclusion is given.',
      '\nRecommendation: continue the cost and provenance audit and add the pre-defined budget candidates before judging the full E02 headroom. If the router is pursued, start with simple development baselines only; the current results do not support investing directly in complex or adaptive routers.',
      '\nRaw values: [headroom.csv](../../../resuslts/E02/headroom.csv) · [summary](../../../resuslts/E02/headroom_summary.json) · [E00 audit](../../../resuslts/E00/audit_summary.json).',
      '\nThis run has no training, skill updates, accept/reject, epoch curves, or online improvement/regression trajectories, so those fields do not apply. No new API token usage; offline E00 timing is in audit_summary.json.',
      '\nCode and experiment protocol live in [paper_router](../../../README.md).']
    (dest/'analysis.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':
    main()
