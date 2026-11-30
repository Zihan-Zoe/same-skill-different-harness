"""Aggregate-only E02 refinement report, generated from saved audit outputs."""
import csv
import json
import shutil
from html import escape
from paper_router.code.pipeline import read, write
from paper_router.code.paths import E00_DIR, REPORT_DIR
from paper_router.code.refine_e02 import DEST


NOTE=REPORT_DIR/'E02/refinement'


def table(rows,fields):
    lines=['| '+' | '.join(fields)+' |','|'+'|'.join(['---']*len(fields))+'|']
    for r in rows:
        lines.append('| '+' | '.join(str(r.get(k,'')) for k in fields)+' |')
    return '\n'.join(lines)


def plot(rows):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="530">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<text x="20" y="28" font-size="19">Budget E02: quality reference minus training-selected fixed (pp)</text>',
         '<text x="20" y="52" font-size="13">Validation only; task-cluster 95% CI; not a cost-matched comparison</text>']
    for i,r in enumerate(rows):
        y=90+i*40
        x=lambda value:590+float(value)*4
        svg.extend([f'<text x="20" y="{y+5}" font-size="13">{escape(r["benchmark"]+" / "+r["subgroup"]+" / "+r["scope"])}</text>',
          f'<line x1="{x(r["ci_low_pp"])}" x2="{x(r["ci_high_pp"])}" y1="{y}" y2="{y}" stroke="#277da8" stroke-width="2"/>',
          f'<circle cx="{x(r["headroom_pp"])}" cy="{y}" r="4" fill="#277da8"/>',
          f'<text x="885" y="{y+5}">{float(r["headroom_pp"]):+.2f}</text>'])
    svg.append('<line x1="590" x2="590" y1="70" y2="500" stroke="#aaa"/></svg>')
    (NOTE/'budget_headroom.svg').write_text('\n'.join(svg))


def main():
    NOTE.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(E00_DIR/'qwen_runtime_config.json',NOTE/'qwen_runtime_config.json')
    mainrows=list(csv.DictReader((DEST/'main_refinement.csv').open()))
    budgets=list(csv.DictReader((DEST/'budget_headroom.csv').open()))
    coverage=read(DEST/'budget_coverage.json')
    # Per-cell file lists remain local; publish aggregate coverage/provenance only.
    public_coverage={k:v for k,v in coverage.items() if k not in ('cells','scheduler_snapshot')}
    public_coverage['cell_evidence_local']='paper_router/resuslts/E02/refinement/budget_coverage.json'
    # The filtered aggregate was migrated separately; leave frozen inputs untouched.
    if not (DEST/'budget_coverage_summary.json').exists():
        write(DEST/'budget_coverage_summary.json',public_coverage)
    coverage_rows=[dict(Benchmark=r['benchmark'],
        H1=str(sum(r['complete_cells_by_harness_budget']['H1'].values()))+'/36',
        H2=str(sum(r['complete_cells_by_harness_budget']['H2'].values()))+'/36',
        Complete=r['complete']) for r in coverage['benchmarks']]
    plot(budgets)
    def display(rows):
        return [dict(Benchmark=r['benchmark'],Group=r['subgroup'],Scope=r.get('scope','S4'),
            N=r['validation_tasks'],Fixed=r['fixed_action'],
            **{'Fixed %':f"{100*float(r['fixed_quality']):.2f}",
               'Reference %':f"{100*float(r['reference_quality']):.2f}",
               'Delta pp':f"{float(r['headroom_pp']):+.2f}",
               '95% CI':f"[{float(r['ci_low_pp']):.2f}, {float(r['ci_high_pp']):.2f}]"}) for r in rows]
    sections=['# E02 Refinement: LiveMath Stratification, Budget Candidates, and Cost Recoverability',
      '\n## Scope and Status of This Run',
      '\nThis page keeps the E02 v2 historical snapshot; for the latest three-reference analysis see the [E02 report](../analysis.md).',
      '\nDevelopment exploration carried out after the original Qwen E02 v1. Old results and train/validation/test are kept; no E03 interaction estimation, router training, or new model calls were done.',
      'This run provides within-benchmark fixed-configuration controls, LiveMath visible-choice stratification, tied-action sensitivity, and the quality headroom of the full budget matrix. Cost-sensitive E02 still defers to the cost-audit conclusions.',
      '\n## Full Harness × Budget Coverage',
      '\nFull definition: for one benchmark, H1/H2 × Low/Medium/High × four skills × three repeats, 72 cells in total; summary, result task set, and configuration are verified per cell.',
      'Available benchmarks are determined by coverage, not selected by quality. The old four benchmarks reuse H2 S9, and new H1/H2 come from the running sweep; the detailed frozen snapshot is in [budget_coverage_summary.json](../../../resuslts/E02/refinement/budget_coverage_summary.json).',
      '\nSnapshot as of '+coverage['finished_at']+'.\n\n'+table(coverage_rows,['Benchmark','H1','H2','Complete']),
      '\nValues and frozen files: [main_refinement.csv](../../../resuslts/E02/refinement/main_refinement.csv) · [budget_headroom.csv](../../../resuslts/E02/refinement/budget_headroom.csv) · [main freeze](../../../resuslts/E02/refinement/main_refinement_freeze.json) · [budget freeze](../../../resuslts/E02/refinement/budget_refinement_freeze.json).',
      '\n## E02 Configuration and Splits',
      '\n```json\n'+json.dumps(read(DEST/'budget_refinement_freeze.json'),indent=2,ensure_ascii=False)+'\n```',
      '\nCommands (repository root, existing uv environment):',
      '\n```bash\nuv run --no-sync python -m paper_router.code.budget_coverage\nuv run --no-sync python -m paper_router.code.cost_audit\nuv run --no-sync python -m paper_router.code.refine_e02 main\nuv run --no-sync python -m paper_router.code.refine_e02 budget\nuv run --no-sync python -m paper_router.code.report_refinement\n```',
      '\nNew budget candidates use a separate freeze manifest; S4 Default does not replace S9 Medium. The control compares, within the same sweep batch, the Medium-only eight actions vs all three tiers with twenty-four actions; score differences across datasets are not treated as budget effects.',
      'Fixed is selected on each benchmark\'s training split; the reference selects on two repeats, evaluates on the third, and rotates. Uniform-random expected values for each row are in the CSV and serve only as a diagnostic without cost matching.',
      'The 146 recorded LiveMath budget failures such as timeouts are kept; "complete" refers to execution coverage, not to all tasks being answered correctly.',
      'The raw reference regrets of the two action spaces cannot be subtracted directly as router-algorithm gains. Budget data come from different historical runtime sources, and the configuration-control limitation is kept.',
      '\n## LiveMath meta / non-meta',
      '\nBased only on whether the public choices contain a stronger-result meta option; correct_choice, theorem, and gold are not read. Of 124 tasks, 53 are meta and 71 non-meta; the validation split has 14/12 respectively.',
      'Stratification does not change the suite macro weights, does not re-split tasks, and does not treat the subgroups as two independent benchmarks. The fixed policies below are selected on each subgroup\'s training tasks, unlike v1 where the whole benchmark suite shared one fixed configuration.',
      '\n'+table(display([r for r in mainrows if r['benchmark']=='LiveMath']),list(display(mainrows)[0])),
      '\nThe subgroups point in different directions, but samples are very small. The reference is a finite-repeat estimate, so negative headroom does not mean the true ideal oracle is worse than fixed.',
      '\n## Budget-Expansion Quality Results',
      '\n'+table(display(budgets),list(display(budgets)[0])),
      '\n![Budget candidate headroom](budget_headroom.svg)',
      '\nCIs use a 2,000-resample seed-42 grouped bootstrap, conditional on the selected fixed policy and historical executions, and do not cover all run/training uncertainty. The multiple subgroups are exploratory analyses and are not confirmed with multiple-testing correction.',
      '\n## Reference Stability',
      '\nThe original tie rule sorts by action ID. A sensitivity analysis that "breaks ties by training-split quality first" is added; it does not change the v1 main results, and no favorable tie rule is chosen from validation scores.',
      'The LiveMath main-experiment reference changes from 55.13% under the original rule to 66.67% under the training-first rule; meta goes 47.62%→69.05% and non-meta 63.89%→61.11%. This shows that with three repeats the winner estimate is very sensitive to tie handling, so a single reference cannot be treated as an exact upper bound.',
      '\n## Cost Audit and Limitations',
      '\n[cost_audit.json](../../../resuslts/E02/refinement/cost_audit.json) and [cost_audit.csv](../../../resuslts/E02/refinement/cost_audit.csv) distinguish raw recoverable fields, partial observations, and complete ledgers. The audit does not fill unrecorded token/latency with zero and does not double count recursively.',
      'This run recovered 1,200 Amazon attempt usage records that had been missed earlier; records with returned request tokens rose from 32,808 to 34,008. 4,200 UCSB attempt wall times are recoverable; Spreadsheet/UCSB token usage is still missing.',
      'Target retries, tool time, grader cost, and system cost that have not been fully verified cannot be inferred automatically from top-level usage. Without complete comparable cost, no dollar savings, cost-matched random mixture, or end-to-end net gain is reported.',
      '\n## Qwen Runtime Configuration',
      '\n| Item | Record |\n|---|---|\n| Target | Qwen/Qwen3.5-9B |\n| Optimizer | Not called; historical frozen skills |\n| New sweep temperature / request seed | 0 / 42 |\n| New sweep thinking | chat_template_kwargs.enable_thinking=false |\n| Budget | Low 4096/3/120, Medium 16384/30/360, High 32768/60/720; tokens/turns/nominal timeout |\n| Historical S4 runtime | See qwen_runtime_config.json; missing values stay unknown |\n| Old vs new S9 comparability | See the coverage snapshot and per-cell effective_config; all historical runtimes are not assumed identical |\n| New GPU/API usage | None |',
      '\nThis run is offline statistics only: no training rounds, skill updates, gate accept/reject, or new execution-time curves. Actual consumption and configuration gaps are in the cost audit; analysis CPU time is not passed off as target-model latency.',
      '\n## Next Decision',
      '\nKeep the baseline of the full main experiment; compare budget candidates only on fully covered benchmarks. First assess the sensitivity of results to the repeat/tie rules and recoverable cost, then decide whether to move to cost-sensitive E02 or E03 targeted controls.',
      'The three-tier candidates do not generally widen the quality-reference advantage in this run: the Hotpot Context reference is unchanged, the all-tier LiveMath reference is lower, and the all-tier SQuAD headroom is zero. More candidates make finite-repeat selection harder, so this cannot be used to conclude that more budget is necessarily useless.',
      'Blocked SimpleQA/FullWiki runs cannot be treated as completed results; the full nine-benchmark budget set is not claimed complete just because the other benchmarks are.',
      '\nStatistics code: [refine_e02.py](../../../code/refine_e02.py). Per-task inputs, result paths, and private manifests are kept under [resuslts/E02/refinement/](../../../resuslts/E02/refinement/) (per-task data not committed).']
    (NOTE/'analysis.md').write_text('\n'.join(sections)+'\n')


if __name__=='__main__':
    main()
