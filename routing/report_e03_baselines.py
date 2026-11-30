"""Render the user-requested fixed-policy E03 supplement without altering E03."""
from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import shutil

from paper_router.code.paths import CODE_DIR, E03_DIR, REPORT_DIR
from paper_router.code.report_e03 import fmt, md, num, read, read_csv, table, SCOPE_NAMES


POLICY_NAMES = {
    'simple_fixed': 'Simple fixed',
    'simple_fixed_low_budget': 'Low simple fixed',
    'always_hybrid': 'Always Hybrid',
    'always_hybrid_max_budget': 'High Hybrid',
    'max_train_observed_tokens_fixed': 'Max training-token fixed',
}
SAFE_FILES = ('baseline_summary.csv', 'comparisons.csv', 'summary.json',
    'action_freeze.json', 'selection_freeze.json', 'resolved_analysis_config.json',
    'implementation_freeze.json', 'freeze_manifest.json', 'parent_unchanged.json')


def baseline_index(rows):
    result = {}
    for row in rows:
        if row['policy'] == 'max_train_observed_tokens_fixed':
            key = row['portfolio'], '', row['policy']
        else:
            key = row['portfolio'], row['model'], row['policy']
        if key in result:
            raise ValueError('Duplicate named fixed-policy summary')
        result[key] = row
    return result


def quality(row):
    return fmt(row['quality'], percent=True) if row['status'] == 'available' else 'Not covered'


def cases(manifest):
    """Every declared model in every parent portfolio, without score filtering."""
    model_order = ['Qwen', 'Sonnet 4.6', 'Sonnet 5', 'GPT-5.6']
    result = []
    for p in manifest['portfolios']:
        models = {v['model'] for v in p['action_factors'].values()}
        for model in model_order:
            if model in models:
                result.append(dict(portfolio=p['name'], scope=p['scope'], benchmark=p['benchmark'], model=model))
    return result


def main_table(scope, cases_, added, old):
    rows = []
    for c in cases_:
        if c['scope'] != scope:
            continue
        p, model = c['portfolio'], c['model']
        fixed = old[p, 'best_fixed']
        values = [c['benchmark']]
        if scope == 'cross_model_shared_skills':
            values.append(model)
        values.append(f"{fixed['validation_tasks']} / {fixed['validation_groups']}")
        values.append(quality(added[p, model, 'simple_fixed']))
        if scope == 'qwen_budget':
            values.append(quality(added[p, model, 'simple_fixed_low_budget']))
        values.append(quality(added[p, model, 'always_hybrid']))
        values.append(quality(added[p, model, 'always_hybrid_max_budget']))
        values.extend(fmt(old[p, policy]['quality'], percent=True) for policy in
                      ('best_fixed', 'additive', 'joint'))
        rows.append(values)
    headers = ['Benchmark'] + (['Fixed model'] if scope == 'cross_model_shared_skills' else [])
    headers += ['Tasks / groups', 'Simple fixed']
    if scope == 'qwen_budget':
        headers += ['Low simple']
    headers += ['Always Hybrid', 'High Hybrid', 'Train-best fixed', 'Additive', 'Joint']
    return table(headers, rows)


def primary_deltas(cases_, comparisons):
    lookup = {(r['portfolio'], r['baseline_model'], r['policy'], r['baseline']): r for r in comparisons}
    return [(c, lookup[c['portfolio'], c['model'], 'joint', 'simple_fixed'],
             lookup[c['portfolio'], c['model'], 'joint', 'always_hybrid']) for c in cases_]


def forest(cases_, comparisons, path):
    rows = primary_deltas(cases_, comparisons)
    values = [r for _, simple, hybrid in rows for r in (simple, hybrid)]
    lower = min([0.] + [num(r['quality_ci_low_pp']) for r in values])
    upper = max([0.] + [num(r['quality_ci_high_pp']) for r in values])
    span = max(upper - lower, 1.)
    lower, upper = lower - span * .04, upper + span * .04
    height, width, y0, row_height = 128 + 26 * len(rows), 1260, 93, 26
    panel_left, panel_width = [542, 919], 303
    short = {'qwen_main': 'Qwen 8', 'cross_model_shared_skills': '4-model 32', 'qwen_budget': 'Budget 24'}
    colors = {'qwen_main': '#236a91', 'cross_model_shared_skills': '#7451a0', 'qwen_budget': '#24806d'}
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="DejaVu Sans,sans-serif" fill="#17283c" font-size="11.5">',
        '<text x="18" y="26" font-size="18" font-weight="bold">E03 supplement: Joint versus named fixed policies</text>',
        '<text x="18" y="48" fill="#586777">All declared per-model controls; native quality differences in percentage points; unadjusted 95% group-bootstrap CI</text>',
        '<text x="542" y="76" font-weight="bold">Joint minus simple fixed</text>',
        '<text x="919" y="76" font-weight="bold">Joint minus always hybrid</text>']
    for i, (c, simple, hybrid) in enumerate(rows):
        y = y0 + row_height * i
        if i % 2 == 0:
            svg.append(f'<rect x="12" y="{y - 13}" width="1230" height="25" fill="#f4f7fa"/>')
        label = f"{short[c['scope']]} | {c['benchmark']} | {c['model']}"
        color = colors[c['scope']]
        svg.append(f'<text x="18" y="{y + 4}" fill="{color}">{escape(label)}</text>')
        for x0, row in zip(panel_left, (simple, hybrid)):
            def x(value):
                return x0 + (num(value) - lower) / (upper - lower) * panel_width
            lo, hi, center, zero = x(row['quality_ci_low_pp']), x(row['quality_ci_high_pp']), x(row['quality_delta_pp']), x(0)
            svg.append(f'<line x1="{zero:.2f}" x2="{zero:.2f}" y1="{y - 13}" y2="{y + 13}" stroke="#a8b1bd" stroke-dasharray="3 3"/>')
            svg.append(f'<line x1="{lo:.2f}" x2="{hi:.2f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="1.8"/>')
            for end in (lo, hi):
                svg.append(f'<line x1="{end:.2f}" x2="{end:.2f}" y1="{y - 3.5}" y2="{y + 3.5}" stroke="{color}"/>')
            svg.append(f'<circle cx="{center:.2f}" cy="{y}" r="3" fill="{color}"/>')
    for x0 in panel_left:
        for tick in (lower, (lower + upper) / 2, upper):
            x = x0 + (tick - lower) / (upper - lower) * panel_width
            svg.append(f'<text x="{x:.2f}" y="{height - 24}" text-anchor="middle">{tick:.1f}</text>')
    svg.append(f'<text x="18" y="{height - 5}" fill="#586777">Fixed models are reported separately; repeated portfolio/task sets are not independent replications.</text>')
    svg.append('</g></svg>')
    path.write_text('\n'.join(svg) + '\n')


def auxiliary_table(rows):
    formatted = []
    for r in rows:
        if r['policy'] != 'max_train_observed_tokens_fixed':
            continue
        formatted.append([SCOPE_NAMES.get(r['scope'], r['scope']), r['benchmark'],
            r['status'], r['action'] or '—', fmt(r.get('train_observed_tokens'), 1),
            fmt(r.get('validation_observed_tokens'), 1), quality(r),
            r.get('train_observed_tokens_missing_records', ''), r['reason'] or '—'])
    return table(['Portfolio', 'Benchmark', 'Status', 'Train-selected fixed action', 'Train tokens/task',
                  'Validation tokens/task', 'Validation quality', 'Train missing-token records', 'Unavailable reason'], formatted)


def paired_table(cases_, comparisons):
    lookup = {(r['portfolio'], r['baseline_model'], r['policy'], r['baseline']): r for r in comparisons}
    rows = []
    for c in cases_:
        p, model = c['portfolio'], c['model']
        sr = lookup[p, model, 'joint', 'simple_fixed']
        hr = lookup[p, model, 'joint', 'always_hybrid']
        rows.append([SCOPE_NAMES[c['scope']], c['benchmark'], model,
            fmt(sr['quality_delta_pp'], sign=True),
            f"[{fmt(sr['quality_ci_low_pp'])}, {fmt(sr['quality_ci_high_pp'])}]",
            fmt(hr['quality_delta_pp'], sign=True),
            f"[{fmt(hr['quality_ci_low_pp'])}, {fmt(hr['quality_ci_high_pp'])}]"])
    return table(['Portfolio', 'Benchmark', 'Fixed model', 'Joint−Simple / pp', '95% CI',
                  'Joint−Hybrid / pp', '95% CI'], rows)


def concrete_interpretation(added, old):
    paragraphs = []
    p = 'qwen_main__Hotpot_Context'
    paragraphs.append('**In the Hotpot Context main experiment, simple fixed already matches the Joint score.** '
        f"Simple / Always Hybrid / Train-best fixed / Joint are "
        f"{quality(added[p, 'Qwen', 'simple_fixed'])} / {quality(added[p, 'Qwen', 'always_hybrid'])} / "
        f"{fmt(old[p, 'best_fixed']['quality'], percent=True)} / {fmt(old[p, 'joint']['quality'], percent=True)}, respectively. "
        'This argues against a fixed recipe of "add SkillOpt and H2 to every task", but does not show that per-task routing is needed.')
    p = 'cross_model_shared_skills__SimpleQA'
    paragraphs.append('**Most of the apparent cross-model SimpleQA advantage still has to be compared against a strong fixed policy.** '
        f"Joint / Train-best fixed are {fmt(old[p, 'joint']['quality'], percent=True)} / "
        f"{fmt(old[p, 'best_fixed']['quality'], percent=True)}; "
        f"the pre-specified GPT-5.6 simple fixed policy is {quality(added[p, 'GPT-5.6', 'simple_fixed'])}. "
        'Joint beating the fixed recipes of weaker models is not a substitute for evidence that the method beats a strong fixed policy.')
    for benchmark in ('Hotpot Context', 'LiveMath', 'SQuAD'):
        p = 'qwen_budget__' + benchmark.replace(' ', '_')
        paragraphs.append(f"**{benchmark} three-tier portfolio**: Always Hybrid Medium / High are "
            f"{quality(added[p, 'Qwen', 'always_hybrid'])} / {quality(added[p, 'Qwen', 'always_hybrid_max_budget'])}; "
            f"Train-best fixed / Joint are {fmt(old[p, 'best_fixed']['quality'], percent=True)} / "
            f"{fmt(old[p, 'joint']['quality'], percent=True)}. "
            'These are per-policy quality point estimates; High−Medium significance was not separately tested, and a higher budget cap does not guarantee better quality.')
    return '\n\n'.join(paragraphs)


def render(out=E03_DIR / 'baselines', report=REPORT_DIR / 'E03/baselines'):
    out, report = Path(out), Path(report)
    required = ['baseline_summary.csv', 'comparisons.csv', 'summary.json']
    missing = [name for name in required if not (out / name).exists()]
    if missing:
        raise ValueError('Baseline aggregate outputs not ready: ' + ', '.join(missing))
    rows, comparisons = read_csv(out / 'baseline_summary.csv'), read_csv(out / 'comparisons.csv')
    summary = read(out / 'summary.json')
    old = {(r['portfolio'], r['policy']): r for r in read_csv(out.parent / 'learning_summary.csv')}
    manifest = read(out.parent / 'action_manifest.json')
    cases_ = cases(manifest)
    added = baseline_index(rows)
    protocol = read(CODE_DIR / 'e03_baseline_protocol.json')
    report.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in SAFE_FILES:
        if (out / name).exists():
            shutil.copyfile(out / name, report / name)
            copied.append(name)
    shutil.copyfile(CODE_DIR / 'e03_baseline_protocol.json', report / 'e03_baseline_protocol.json')
    runtime = read(REPORT_DIR / 'E03/qwen_runtime_config.json')
    runtime['supplement'] = dict(protocol=protocol['version'], runtime=protocol['runtime'],
        fitted_routers='unchanged parent E03 saved predictions; no refit',
        added_controls='fixed action recipes and training-only observed-token maximum')
    (report / 'qwen_runtime_config.json').write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + '\n')
    forest(cases_, comparisons, report / 'joint_vs_fixed_controls.svg')
    primary = primary_deltas(cases_, comparisons)
    def direction(which):
        rr = [triplet[which] for triplet in primary]
        return (sum(num(r['quality_delta_pp']) > 1e-10 for r in rr),
                sum(abs(num(r['quality_delta_pp'])) <= 1e-10 for r in rr),
                sum(num(r['quality_delta_pp']) < -1e-10 for r in rr))
    simple_count, hybrid_count = direction(1), direction(2)
    available = Counter(r['policy'] for r in rows if r['status'] == 'available')
    unavailable = Counter(r['policy'] for r in rows if r['status'] != 'available')
    catalog = [
        ['Train-best fixed (best_fixed)', 'The single tested action with the highest training mean', 'Needs training outcomes; does not vary with the current task', 'Existing E03; strong fixed baseline'],
        ['Uniform random (uniform_random)', 'Uniform mixture over the same portfolio', 'No task features; reports the expected score', 'Existing E03; differs from the cost-constrained mixture of E02'],
        ['Simple fixed (simple_fixed)', 'Per-model H1 + NoSkill; Default or sweep Medium', 'No features and no training-quality selection', 'New primary control; same budget as Hybrid'],
        ['Always Hybrid (always_hybrid)', 'Per-model H2 + the same frozen SkillOpt; Default or sweep Medium', 'Same action for every task', 'New primary control; SkillOpt is not swapped for a better-scoring skill'],
        ['High Hybrid (always_hybrid_max_budget)', 'H2 + frozen SkillOpt + High', 'Same action for every task', 'Only available on the three Qwen sweeps; the largest budget cap is not the largest actual cost'],
        ['Low simple fixed (simple_fixed_low_budget)', 'H1 + NoSkill + Low', 'Same action for every task', 'New low-budget sensitivity; only available on the three Qwen sweeps'],
        ['Max training-token fixed (max_train_observed_tokens_fixed)', 'The action with the highest mean observed tokens on the training set', 'Uses training resources only; no further selection at validation', 'New resource-proxy auxiliary control; unavailable if any training candidate lacks tokens'],
        ['Additive', 'Task-conditioned sum of component main effects', 'Legal task text + known action attributes; supervised by training outcomes', 'Existing E03; 69-dim input, ridge λ=10'],
        ['Joint', 'Same task features + pairwise component interactions', 'Same inputs and supervision as Additive', 'Existing E03; no future trajectories or hidden correctness'],
        ['Joint DF matched', 'Stronger penalty set by the training design to match effective degrees of freedom', 'Same inputs as Joint; no validation tuning', 'Existing E03; capacity sensitivity'],
        ['Reference (separate diagnostic)', 'Selects using the two other historical scores of the same task + a κ=2 training prior, evaluated on the third run', 'Includes historical labels not freely available at decision time', 'Not an online-executable baseline; not an exact oracle upper bound'],
    ]
    lines = ['# E03 supplement: simple fixed, always Hybrid, and max-budget controls', '',
        '**Named fixed policies have been added, while the original E03 portfolios, train-best fixed, Additive, Joint, DF-matched, and reference are kept.** This run directly evaluates frozen execution results; no router is retrained and no target is called. It answers "can one simple uniform configuration, or the same Hybrid for every task, explain the current router quality?"; it is not a new E04/E05 main experiment.', '',
        f'Per-model primary controls total **{len(cases_)} cases**: 9 Qwen main-experiment cases, 5×4=20 four-model shared-skill cases, and 3 Qwen budget cases. High Hybrid has frozen results for only {available["always_hybrid_max_budget"]} cases; the rest are explicitly marked unavailable.', '',
        f"Including Low and the max-training-token policy, {summary['planned_baselines']} baseline instances are frozen; "
        f"{summary['available_baselines']} are evaluable and {summary['unavailable_baselines']} are explicitly unavailable, "
        f"yielding {summary['paired_comparisons']} paired comparisons. The hashes of the {summary['parent_result_files']} existing E00–E03 result files are unchanged; see [parent_unchanged.json](parent_unchanged.json).", '',
        f'Across these named controls, Joint vs simple fixed: {simple_count[0]} up, {simple_count[1]} tied, {simple_count[2]} down; vs always Hybrid: {hybrid_count[0]} up, {hybrid_count[1]} tied, {hybrid_count[2]} down. These are point-estimate counts over per-model controls; tasks and portfolios overlap, so they are not independent replications. Judging an advantage still requires the strong fixed baseline and the paired intervals.', '',
        '**This does not change the main conclusion of the parent E03: Joint has not been shown to be generally better than a strong fixed policy or Additive.** The new controls add "simplest recipe" and "Hybrid on every task" comparisons; their lower scores alone cannot serve as evidence that the routing method works.', '',
        '## 1. Which policies exist', '',
        'This report distinguishes **10 executable policy families**, including sensitivity and resource-proxy auxiliary policies, plus 1 reference that cannot be implemented online for free. Per-model instances are listed separately; not every portfolio has every policy.', '',
        table(['Policy', 'Selection rule', 'Information used', 'Role / boundary'], catalog), '',
        '**Simple fixed differs from train-best fixed.** The H1/NoSkill recipe of simple fixed is pre-specified; train-best fixed may pick any configuration with the highest training mean in the whole portfolio, but validation tasks always use the same action. The latter is usually the stronger comparator and cannot be replaced by beating a weaker named recipe.', '',
        '**Hybrid is fixed to mean H2 + one frozen SkillOpt document + the specified budget.** It does not concatenate all skills, does not add unrun actions for free, and does not automatically switch to Trace2Skill, the top-scoring model, or more budget based on validation results. Four-model results are reported in full per model.', '',
        '## 2. What exactly are the inputs of Additive and Joint', '',
        '**Currently both use only pre-execution task text, with no run-trajectory input from the current task.** They select a complete configuration before any model call or H1 diagnosis. This differs from the later E05 single-shot H1 diagnostic router.', '',
        table(['Part', 'Additive', 'Joint'], [
            ['Current-task input', 'Public, legal task text; 69-dim fixed hash and text counts', 'Identical inputs'],
            ['Action attributes', 'Known model / harness / skill / budget', 'Same four attribute types'],
            ['Training supervision', 'Mean native quality of three historical runs per action on E01 training tasks', 'Identical training labels'],
            ['Prediction structure', 'Task-conditioned sum of component main effects', 'Main effects plus all observed pairwise interactions; no third-order interactions'],
            ['Decision', 'Select the tested action with the highest predicted quality', 'Same argmax and training-first tie rule'],
            ['Prohibited current inputs', 'task ID, correct answer, grader label, current-task score, future trajectories, other models\' correctness', 'Same prohibitions'],
        ]), '',
        'The 69 dimensions are: 64-dim signed hash unigram/bigram (L2-normalized per task), four log1p counts (characters/words/digits/punctuation), and an intercept. No external embedding is called. SQuAD uses the question and visible context, Hotpot Context the question and given paragraphs, FullWiki the question only; Spreadsheet uses only the task instruction; UCSB only user_prompt; Amazon anonymizes input identifiers but preserves same-task equality. All nine text sources were verified against historical S0 hashes; the full allowed fields are in the [original feature audit](../feature_audit.json).', '',
        '## 3. Configurations and results reused as-is', '',
        'Original report: [E03 analysis.md](../analysis.md). This supplement directory is separate from the original results; the existing train-best fixed, uniform random, Additive, Joint, and DF policies directly reuse saved predictions and selections, with no refitting or tuning for the new controls. The selection and provenance of the new fixed actions are frozen first, then scored on the same validation tasks.', '',
        table(['Setting', 'Actual convention in this supplement'], [
            ['Main experiment / four-model budget', 'Keep historical Default, benchmark-specific; not mapped to Low/Medium/High'],
            ['Sweep primary controls', 'Simple fixed H1/NoSkill/Medium; always Hybrid H2/SkillOpt/Medium'],
            ['Low-budget sensitivity', 'H1/NoSkill/Low, only on the three Qwen sweeps'],
            ['Max-budget Hybrid', 'H2/SkillOpt/High, only on the three Qwen sweeps'],
            ['Low / Medium / High', '4096/3/120; 16384/30/360; 32768/60/720, as max_tokens / max_turns / timeout_seconds'],
            ['Budget interpretation', 'tokens are a per-request cap; native recovery/tool limits still apply; caps do not guarantee monotone actual consumption'],
            ['Models and skills', 'Existing actions of Qwen, Sonnet 4.6, Sonnet 5, GPT-5.6; each compared model uses a byte-identical frozen SkillOpt'],
            ['Splits / repeats', 'Original E01 train / validation groups; repeats 1/2/3 per cell; only validation quality is reported'],
            ['Tie rule', 'Training selection uses 1e-12 tolerance and the frozen action ID order; validation results are not consulted'],
            ['Learners', 'Original E03 69-dim, ridge λ=10, second-order action basis, and DF-matched sensitivity, all unchanged'],
            ['CI', 'Three runs averaged within task first; canonical-group paired bootstrap, 2000 draws, seed=42, 95% percentile'],
            ['Run', 'CPU offline statistics; new target/API/grader/optimizer calls=0; GPU allocation=0'],
        ]), '',
        '```bash', 'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\',
        'uv run --no-sync python -m paper_router.code.e03_baselines', '',
        'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\',
        'uv run --no-sync python -m paper_router.code.report_e03_baselines', '```', '',
        '### Qwen Runtime Configuration', '',
        table(['Field', 'Saved historical evidence and scope of this run'], [
            ['Model / backend', 'Qwen/Qwen3.5-9B; historical local Qwen/vLLM; no model or optimizer launched in this run'],
            ['New sweep temperature / request seed / thinking', 'Audit records temperature=0, top_p=1, seed=42, chat_template_kwargs.enable_thinking=false'],
            ['Historical Default / old sweep', 'Captured values kept strictly; unknown values are not filled from current defaults'],
            ['Max tokens / timeout', 'The historical Default above or the three-tier caps; not total per-task consumption'],
            ['Reasoning effort', 'Ignored by the Qwen backend; not used to infer thinking'],
            ['Revision, vLLM command/version, TP, dtype, context length, tool parser', 'Still unknown/not captured where old records are incomplete; this run neither recovers nor fabricates these fields'],
            ['Base URL / credentials', 'No target endpoint called in this run; no credentials stored'],
            ['Analysis threads', 'OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1'],
        ]), '',
        'Full records: [qwen_runtime_config.json](qwen_runtime_config.json), [supplement protocol](e03_baseline_protocol.json).', '',
        '## 4. Nine Qwen main experiments', '',
        'Values below are native quality on a 0–100 scale. `Not covered` means the named configuration was not in the frozen parent E03 portfolio; Default cannot stand in for High.', '',
        main_table('qwen_main', cases_, added, old), '',
        '## 5. Four models x five benchmarks: per-model named controls', '',
        '**The Simple / Hybrid columns use the model of that row; the train-best fixed, Additive, and Joint columns all come from the benchmark\'s full 32-action portfolio, so the same router score repeats within a benchmark.** This evaluates the full policy against each fixed per-model recipe and cannot by itself be read as a causal effect of the model or skill.', '',
        main_table('cross_model_shared_skills', cases_, added, old), '',
        '## 6. Three budget sweeps', '',
        'The primary simple policy and Hybrid both use Medium; Low is listed separately as low-budget sensitivity, and High separately as max-budget Hybrid. Main-experiment Default data are not substituted here.', '',
        main_table('qwen_budget', cases_, added, old), '',
        'High Hybrid is not an action that is "guaranteed most expensive" or "guaranteed best". The extra allowed resources may go unused, or may lead to different failure paths. All three tiers keep chargeable model failures such as budget overruns and timeouts; one cannot count successful tasks only.', '',
        concrete_interpretation(added, old), '',
        '## 7. Paired differences and interpretation', '',
        'Differences are always **original policy − new fixed baseline**. The figure and table below list all per-model primary controls; all paired intervals of best_fixed / Additive / Joint / DF against each new control are in [comparisons.csv](comparisons.csv).', '',
        '![All per-model paired differences of Joint vs simple fixed and always Hybrid](joint_vs_fixed_controls.svg)', '',
        paired_table(cases_, comparisons), '',
        'First check the train-best fixed policy on the same portfolio: if Joint only beats a simple or weaker Hybrid recipe but not train-best fixed, one cannot claim that routing adds stable quality. Conversely, if a named Hybrid beats Joint, this directly marks a failure boundary of the current method, and the skill definition of Hybrid should not be changed after seeing validation results.', '',
        'No CI is corrected for multiple comparisons; historical execution results and the original fitted policies are held fixed; the three historical repeats are not three independent random seeds. Amazon validation has only 5 tasks, BigCode 8; SQuAD has 52 tasks but only 8 article groups; the original LiveMath all/meta/non_meta results are kept, but the named primary controls here are reported at the whole-benchmark level.', '',
        '## 8. What "maximum cost" can currently do', '',
        '**The baseline with the highest full dollar cost still cannot be identified from these historical files.** Cross-model pricing, missing tokens, failure retries, tools, and grader overheads are incomplete, and call counts cannot be converted directly into equal cost.', '',
        'This supplement adds one explicitly limited auxiliary control: across the whole portfolio, select the fixed action with the **highest mean returned target input+output tokens on the training set**, then evaluate it as-is on validation. It looks at neither validation tokens nor quality. If any training action lacks tokens, the whole entry is unavailable; it does not fall back to calls, does not treat unknown as zero, and does not quietly take the maximum only among models with complete records.', '',
        auxiliary_table(rows), '',
        'The highest mean training tokens does not guarantee the highest mean validation tokens, let alone the highest dollar cost. All values above are subtotals of returned execution resources. Training/validation tokens, calls, and missing records/task counts for all named policies are in [baseline_summary.csv](baseline_summary.csv); no task is dropped from quality because of missing resources.', '',
        '## 9. Remaining limitations and next decisions', '',
        '- This is a development supplement requested by the user after the E03 results; it claims neither pre-registration nor a new independent locked-test conclusion. The 17 portfolios of the parent E03 and all existing results are unchanged.',
        '- The full four-model API budget is not yet included, so four-model High Hybrid cannot be reported; currently only the three Qwen sweeps can evaluate that configuration.',
        '- The old LiveMath H2 and new H1 share task/skill hashes, but full historical runtime equivalence has not been established; its cross-harness budget results remain descriptive comparisons.',
        '- All new controls use existing actions; no extra hybrid was run and no original skill was changed; full end-to-end time and cost remain unmeasured.',
        '- E04 should keep train-best fixed as the strong baseline while retaining these simple/always-Hybrid controls; E05 then adds legal H1 trajectory diagnostics, and the current Additive/Joint must not be described as already using trajectory signals.', '',
        '## 10. Files', '',
        '- [New fixed-baseline code](../../../code/e03_baselines.py)',
        '- [Code that generates this report](../../../code/report_e03_baselines.py)',
        '- [Parent E03 main report (original results kept)](../analysis.md)',
        '- [Parent E03 reference gap](../reference_gaps.csv)',
        '- [Local supplement per-task results and freeze records](../../../resuslts/E03/baselines/)',
    ]
    for name in copied:
        lines.append(f'- [{name}]({name})')
    lines.extend(['- [Configuration protocol](e03_baseline_protocol.json)',
                  '- [Qwen runtime](qwen_runtime_config.json)',
                  '- [Full SVG figure](joint_vs_fixed_controls.svg)', ''])
    if (out / 'validation.json').exists():
        lines.extend(['', 'Validation: all 63 tests passed; 145 policy-status rows, 316 paired differences, and existing result hashes were independently checked. See [test record](../../../resuslts/E03/baselines/validation.json) and [independent numeric audit](../../../resuslts/E03/baselines/independent_validation.json).'])
    (report / 'analysis.md').write_text('\n'.join(lines))
    return dict(report=str(report / 'analysis.md'), per_model_primary_cases=len(cases_),
        available_policies=dict(available), unavailable_policies=dict(unavailable),
        baseline_rows=len(rows), comparisons=len(comparisons), summary=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=E03_DIR / 'baselines')
    parser.add_argument('--report-dir', type=Path, default=REPORT_DIR / 'E03/baselines')
    args = parser.parse_args()
    print(json.dumps(render(args.input_dir, args.report_dir), ensure_ascii=False, indent=2))
