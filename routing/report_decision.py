"""Publish the E02 three-reference tables without private task-level outcomes."""
from __future__ import annotations
import csv
import json
import shutil
from html import escape
from paper_router.code.pipeline import read, write
from paper_router.code.paths import E00_DIR, REPORT_DIR
from paper_router.code.decision_e02 import DEST

NOTE=REPORT_DIR/'E02'


def load(name):
    return list(csv.DictReader((DEST/name).open()))


def comparison_table(rows,contrasts,scope,subgroup='all'):
    selected=[r for r in rows if r['scope']==scope and r['subgroup']==subgroup and float(r['penalty'])==0]
    lines=['| Benchmark | n | Fixed Q% / resource | Random mixture Q% / resource | Shrinkage reference Q% / resource | Ref−mix pp [95% CI] | Ref−mix resource |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for b in sorted({r['benchmark'] for r in selected}):
        policies={r['policy']:r for r in selected if r['benchmark']==b}
        def value(name):
            r=policies.get(name)
            return f"{float(r['quality'])*100:.2f} / {float(r['cost']):.3f}" if r else 'Train budget infeasible'
        delta=next((c for c in contrasts if c['scope']==scope and c['benchmark']==b and c['subgroup']==subgroup
                    and float(c['penalty'])==0 and c['baseline']=='cost_matched_random'),None)
        diff=(f"{float(delta['quality_delta_pp']):+.2f} [{float(delta['quality_ci_low_pp']):.2f}, {float(delta['quality_ci_high_pp']):.2f}]"
              if delta else 'Not estimable')
        gap=f"{float(delta['cost_delta']):+.3f}" if delta else 'Not estimable'
        lines.append(f"| {b} | {policies['best_fixed']['validation_tasks']} | {value('best_fixed')} | {value('cost_matched_random')} | {value('conservative_reference')} | {diff} | {gap} |")
    return '\n'.join(lines)


def figure(contrasts):
    chosen=[c for c in contrasts if float(c['penalty'])==0 and c['subgroup']=='all'
        and c['baseline']=='cost_matched_random' and c['scope'] in ('qwen_main_tokens','cross_model_calls')]
    lo=min(-5,min(float(c['quality_ci_low_pp']) for c in chosen))-2
    hi=max(10,max(float(c['quality_ci_high_pp']) for c in chosen))+2
    x=lambda v:370+(float(v)-lo)/(hi-lo)*475
    height=110+len(chosen)*35
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="28" font-size="18">E02: shrinkage reference minus training-budget random mixture</text>',
        '<text x="20" y="49" font-size="13">Quality percentage points, grouped 95% CI; actual validation resource gaps reported separately</text>',
        f'<line x1="{x(0)}" x2="{x(0)}" y1="64" y2="{height-40}" stroke="#999"/>']
    for i,c in enumerate(chosen):
        y=85+i*35;label=('Qwen tokens' if c['scope']=='qwen_main_tokens' else '4 models / calls')+' / '+c['benchmark']
        svg.extend([f'<text x="20" y="{y+4}" font-size="13">{escape(label)}</text>',
            f'<line x1="{x(c["quality_ci_low_pp"])}" x2="{x(c["quality_ci_high_pp"])}" y1="{y}" y2="{y}" stroke="#277da8" stroke-width="2"/>',
            f'<circle cx="{x(c["quality_delta_pp"])}" cy="{y}" r="4" fill="#277da8"/>',
            f'<text x="880" y="{y+4}" font-size="13">{float(c["quality_delta_pp"]):+.2f}</text>'])
    for tick in range(int(lo//5)*5,int(hi)+1,5):
        if lo<=tick<=hi:svg.append(f'<text x="{x(tick)-8}" y="{height-15}" font-size="12">{tick}</text>')
    svg.append('</svg>');(NOTE/'reference_vs_mixture.svg').write_text('\n'.join(svg))


def main():
    NOTE.mkdir(parents=True,exist_ok=True)
    rows=load('three_references.csv')+load('additional_three_references.csv')
    contrasts=load('paired_contrasts.csv')+load('additional_paired_contrasts.csv')
    coverage=load('comparison_coverage.csv')+load('additional_comparison_coverage.csv')
    # Keep component files reproducible, and also provide one consolidated table.
    from paper_router.code.pipeline import csv_write
    csv_write(DEST/'all_three_references.csv',rows)
    csv_write(DEST/'all_paired_contrasts.csv',contrasts)
    csv_write(DEST/'all_comparison_coverage.csv',coverage)
    figure(contrasts)
    source_runtime=E00_DIR/'qwen_runtime_config.json'
    shutil.copyfile(source_runtime,NOTE/'qwen_runtime_config.json')
    # A decision is documented per scope; statistical significance alone is not
    # a router go/no-go gate, especially with small strata and partial resources.
    decisions=[]
    for c in contrasts:
        if c['subgroup']!='all' or float(c['penalty'])!=0 or c['baseline']!='cost_matched_random':continue
        dq=float(c['quality_delta_pp']);low=float(c['quality_ci_low_pp']);dc=float(c['cost_delta'])
        if dq<=0:decision='No positive point estimate yet; keep simple baselines and do not invest in a complex router on this basis'
        elif low<=0:decision='Positive point estimate but interval includes zero; do simple development baselines/noise diagnostics first'
        elif dc>0:decision='Positive quality signal but uses more resource proxy; continue simple router validation under cost constraints'
        else:decision='Positive quality signal with no increase in resource-proxy point estimate; simple router validation can be prioritized'
        sample=next(r for r in rows if r['scope']==c['scope'] and r['benchmark']==c['benchmark']
                    and r['subgroup']=='all' and float(r['penalty'])==0)
        if int(sample['validation_tasks'])<20:
            decision+='; fewer than 20 validation tasks, limited precision, cannot set investment priority on this basis'
        decisions.append(dict(scope=c['scope'],benchmark=c['benchmark'],decision=decision,
            qualification='Development exploration; CI conditional on fixed trained policies; not confirmatory; excludes online label/probe cost'))
    write(DEST/'next_decisions.json',decisions)
    write(DEST/'combined_summary.json',dict(
        base=read(DEST/'decision_summary.json'),
        comparison_groups=len(coverage),
        complete_proxy_groups=sum(r['status']=='complete_proxy_comparison' for r in coverage),
        qwen_main_benchmarks=sorted({r['benchmark'] for r in rows if r['scope'] in ('qwen_main_tokens','qwen_missing_token_calls')}),
        cross_model_benchmarks=sorted({r['benchmark'] for r in rows if r['scope']=='cross_model_calls'}),
        proxy_caveat='model calls are not dollars or comparable compute; reference label acquisition excluded'))
    text=['# E02: fixed policy, train-budget random mixture, and shrinkage reference',
      '\n## Implementation and evidence status',
      '\nImplemented a three-reference quality/resource/uncertainty comparison over the same candidate set, a fixed-prior reference rule, and a minimal cross-model configuration audit. Old E02 v1/v2 results are kept.',
      'All results are offline analyses on the development partition. "Resource" here means only historically observable tokens or call counts; it cannot be called full dollars, compute, end-to-end cost, or the gain of a deployed router.',
      '\nHistorical versions: [v1 pilot](pilot/analysis.md) · [v2 refinement](refinement/analysis.md). Full tables and machine-readable conclusions: [all_three_references.csv](../../resuslts/E02/decision/all_three_references.csv) · [combined_summary.json](../../resuslts/E02/decision/combined_summary.json) · [next_decisions.json](../../resuslts/E02/decision/next_decisions.json).',
      '\n## Common rules',
      '\n- Fixed policy: each benchmark/group maximizes Q−λC on train and is evaluated independently on validation. This fixed baseline is not forced to the reference budget; its actual cost is listed separately.',
      '- Shrinkage reference: quality/cost estimates from two repeats plus the training action mean, equivalent to a fixed prior of 2 observations, evaluated on the third repeat with rotation. The prior strength was not tuned on validation results; it is a regularized estimate and is not guaranteed to be a lower bound or unbiased.',
      '- Random mixture: budget B is the measured mean resource of the leave-one-task-out prior reference on train; using only per-action train means, find the maximum-quality mixture (at most two actions) with mean resource ≤B. The budget need not be fully spent, and the optimum may degenerate to a fixed policy.',
      '- Mixture weights are not re-tuned on validation. Actual resources may differ from the reference, and the table shows the gap explicitly; this cannot be called exact cost matching on the validation set.',
      '- The original prior-free cross-fit is kept as a sensitivity analysis, and extra λ points were pre-registered in this development config. The main table uses λ=0; all λ>0 results are in the CSV, and the most favorable point is not picked as the main conclusion.',
      '- Reference resources count only the selected action. Historical correctness labels are privileged offline supervision, not treated as a free online probe; the reference is not an executable policy.',
      '\n95% CIs are from a 2,000-resample seed42 canonical-group bootstrap; SQuAD articles are resampled together, and LiveMath repeats of the same task are kept together. Intervals are conditional on the trained policies and historical executions and do not cover all training/serving randomness; multiple sub-analyses are exploratory.',
      '\n## Qwen main experiment: 8 skill×harness configurations',
      '\nResource unit: thousands of input+output tokens of returned target requests. Unreturned usage from retries, tool costs, graders, etc. are excluded. Spreadsheet/UCSB lack a complete token proxy, so their whole-benchmark proxy comparison is paused; tasks were not dropped to manufacture a complete subset.',
      '\n'+comparison_table(rows,contrasts,'qwen_main_tokens'),
      '\nEach reference\'s own quality and resource CIs, fixed action, mixture weights and train budget are in [all_three_references.csv](../../resuslts/E02/decision/all_three_references.csv); difference CIs are in [all_paired_contrasts.csv](../../resuslts/E02/decision/all_paired_contrasts.csv).',
      '\nThe two benchmarks lacking tokens use a call-count proxy instead (different unit; not macro-averaged with the table above):',
      '\n'+comparison_table(rows,contrasts,'qwen_missing_token_calls'),
      '\n## Four models: minimal H1/H2 NoSkill set on the same tasks',
      '\nThe four models are Qwen, Sonnet 4.6, Sonnet 5 and GPT-5.6; H1/H2 NoSkill per model, 8 candidates in total. Scope: LiveMath, SQuAD, SimpleQA, plus BigCode and UCSB added after a supplementary audit. Frozen inputs, budgets and evaluator checks are in [cross_model_audit.json](../../resuslts/E02/decision/cross_model_audit.json) and the [supplementary audit](../../resuslts/E02/decision/cross_model_additional_audit.json). SimpleQA uses final scores from the shared Qwen grader.',
      'This set excludes candidates such as Qwen SkillOpt/Trace2Skill, so it cannot be claimed to beat Qwen\'s best skill configuration; it is a minimal control for model-configuration selection, not yet the full joint action set.',
      'Resource unit: returned model calls. A single call differs across models in price, generation length and compute; equal call counts are not equal cost/compute. Anomalous historical GPT inputTokens are set to unknown and excluded from token-cost comparison.',
      '\n'+comparison_table(rows,contrasts,'cross_model_calls'),
      '\nControl on the same tasks with only Qwen H1/H2 NoSkill (not all Qwen skills):',
      '\n'+comparison_table(rows,contrasts,'qwen_only_matched_calls'),
      '\nChanges from enlarging the action set cannot be counted as algorithmic improvement. Differences in each model\'s provider and actual temperature/seed support are configuration properties; results cannot be attributed entirely to model capability. Sonnet 4.6 Hotpot S0/S1 are incomplete, so Hotpot is excluded from this four-model main comparison; the Amazon v1/v2 and Spreadsheet implementation differences remain unresolved. BigCode\'s four models share historical v1, and the shared historical version is not excluded just because the current source is at v2; missing UCSB tokens do not prevent a clearly labeled call-count proxy comparison.',
      '\n## Resource-proxy comparison with full budget candidates',
      '\nCandidates are 4 skills × H1/H2 × three budget levels, 24 in total, still using the old frozen train/validation. LiveMath has complete execution coverage, but some timeout records lack full returned usage; its budget proxy comparison is paused, and the original quality analysis is kept.',
      '\n'+comparison_table(rows,contrasts,'qwen_budget_tokens'),
      '\n## LiveMath strata',
      '\nMeta/non-meta is determined only from public choices, keeping the original partition; validation has meta 14 / non-meta 12. Below, per-group fixed policies/priors are trained separately, without changing suite weights.',
      '\nQwen main experiment, Meta:\n\n'+comparison_table(rows,contrasts,'qwen_main_tokens','meta'),
      '\nQwen main experiment, Non-meta:\n\n'+comparison_table(rows,contrasts,'qwen_main_tokens','non_meta'),
      '\nCross-model strata and all sensitivity results are kept in full in the CSV. Small-sample conclusions are for development only; the test split is not changed and favorable subgroups are not selected on this basis.',
      '\n![Reference vs random mixture](reference_vs_mixture.svg)',
      '\n## Written next-step decisions',
      '\n| Scope | Benchmark | Development decision |\n|---|---|---|']
    text.extend(f"| {d['scope']} | {d['benchmark']} | {d['decision']} |" for d in decisions)
    text += ['\nThese decisions are not a uniform significance threshold and do not guarantee an online router can achieve the privileged reference. Proceed first with E04 simple baselines and E05 method design; whether to add repeats depends on whether noise affects key decisions, without rerunning everything.',
      '\n## Execution configuration and run records',
      '\n```json\n'+json.dumps(read(DEST/'decision_freeze.json'),ensure_ascii=False,indent=2)+'\n```',
      '\nCommands (existing project environment):',
      '\n```bash\nUV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.cross_model_inputs\nOPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.decision_e02\nUV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.cross_model_additional\nOPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.decision_additional\nOPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_decision\n```',
      '\n## Qwen Runtime Configuration',
      '\n| Item | This run |\n|---|---|\n| Target | Historical Qwen/Qwen3.5-9B |\n| Optimizer | Not called; historical skills frozen |\n| Inference config | Kept per source; history is not backfilled with current defaults |\n| New sweep | temperature 0, seed42, enable_thinking=false; three-level tokens/turns/timeout in the old freeze |\n| vLLM/concurrency/historical serve command | Marked unknown when the source did not fully capture it; see qwen_runtime_config.json / cross_model_audit.json |\n| GPU/API calls this run | 0; offline parsing and statistics only |\n| Analysis CPU | BLAS/OMP threads 1, bootstrap seed42 |',
      '\nThere are no training epochs, skill updates or accept/reject; the related training fields do not apply. Raw per-task data are kept in [resuslts/E02/decision/paired/](../../resuslts/E02/decision/paired/) and ignored by Git; CSV/JSON in the same directory provide summary and configuration evidence.',
      '\n[Implementation entry](../../code/decision_e02.py) · [Reference computation](../../code/decision_methods.py) · [Coverage gaps](../../resuslts/E02/decision/all_comparison_coverage.csv)']
    (NOTE/'analysis.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':main()
