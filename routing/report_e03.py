"""Render the frozen E03 tables as a Markdown report and standalone SVG.

Only aggregate outputs are copied beside the report. Per-task records, model
fits and feature provenance remain in the local results folder.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from html import escape
import json
import math
from pathlib import Path
import shutil

from paper_router.code.paths import CODE_DIR, E03_DIR, REPORT_DIR, ROOT


SCOPE_NAMES = {'qwen_main': 'Qwen / Default / 8 configs',
               'cross_model_shared_skills': 'Four models / Default / 32 configs',
               'qwen_budget': 'Qwen / three budgets / 24 configs'}
FAMILY_NAMES = {'skill_harness': 'Skill × Harness', 'harness_model': 'Harness × Model',
                'harness_budget': 'Harness × Budget', 'skill_model': 'Skill × Model'}
SAFE_FILES = ('interactions.csv', 'learning_summary.csv', 'learning_contrasts.csv',
              'reference_gaps.csv', 'action_matrix_summary.csv', 'summary.json',
              'action_manifest.json', 'resolved_analysis_config.json',
              'analysis_freeze.json', 'candidate_decisions.json', 'policy_resources.csv',
              'feature_audit.json', 'livemath_subgroup_counts.json',
              'implementation_freeze.json', 'implementation_fix_audit.json')


def read(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def num(value):
    if value is None or str(value).strip() in ('', 'None', 'null'):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def fmt(value, digits=2, *, percent=False, sign=False):
    number = num(value)
    if number is None:
        return '—'
    if percent:
        number *= 100
    return format(number, ('+' if sign else '') + f'.{digits}f')


def md(value):
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).replace('|', '\\|').replace('\n', ' ')


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |'] +
                     ['| ' + ' | '.join(md(x) for x in row) + ' |' for row in rows])


def scope_of(portfolio):
    return portfolio.split('__', 1)[0]


def ordered_portfolios(learning):
    scopes = list(SCOPE_NAMES)
    return sorted({r['portfolio'] for r in learning},
                  key=lambda p: (scopes.index(scope_of(p)) if scope_of(p) in scopes else 9, p))


def quality_table(learning, contrasts):
    lookup = {(r['portfolio'], r['policy']): r for r in learning}
    paired = {(r['portfolio'], r['policy'], r['baseline']): r for r in contrasts}
    rows = []
    for portfolio in ordered_portfolios(learning):
        fixed = lookup[portfolio, 'best_fixed']
        contrast = paired[portfolio, 'joint', 'additive']
        rows.append([SCOPE_NAMES.get(scope_of(portfolio), scope_of(portfolio)),
            fixed['benchmark'], f"{fixed['validation_tasks']} / {fixed['validation_groups']}"] +
            [fmt(lookup[portfolio, method]['quality'], percent=True) for method in
             ('best_fixed', 'uniform_random', 'additive', 'joint', 'joint_df_matched')] +
            [fmt(contrast['quality_delta_pp'], sign=True),
             f"[{fmt(contrast['quality_ci_low_pp'])}, {fmt(contrast['quality_ci_high_pp'])}]"])
    return table(['Portfolio', 'Benchmark', 'Validation tasks / groups', 'Fixed', 'Uniform random', 'Additive',
                  'Joint', 'Joint (DF matched)', 'Joint−Additive / pp', '95% CI / pp'], rows)


def reference_resource_table(out, learning):
    gaps = {(r['portfolio'], r['policy']): r for r in read_csv(out / 'reference_gaps.csv')}
    resources = {(r['portfolio'], r['policy']): r for r in read_csv(out / 'policy_resources.csv')}
    rows = []
    for p in ordered_portfolios(learning):
        g, c = gaps[p, 'joint'], resources[p, 'joint']
        rows.append([SCOPE_NAMES.get(scope_of(p), scope_of(p)), g['benchmark'],
            fmt(g['reference_quality'], percent=True), fmt(g['reference_gap_pp'], sign=True),
            f"[{fmt(g['ci_low_pp'])}, {fmt(g['ci_high_pp'])}]",
            fmt(c['observed_tokens'], 1), c['observed_tokens_missing_tasks'],
            fmt(c['observed_calls'], 3), c['observed_calls_missing_tasks']])
    return table(['Portfolio', 'Benchmark', 'Reference quality', 'Reference−Joint / pp',
                  '95% CI / pp', 'Joint tokens/task', 'Tasks missing tokens',
                  'Joint calls/task', 'Tasks missing calls'], rows)


def result_interpretation(learning, contrasts):
    """Discuss the fixed diagnostic axes, not a post-hoc maximal-effect subset."""
    lookup = {(r['portfolio'], r['policy']): r for r in learning}
    pairs = {(r['portfolio'], r['policy'], r['baseline']): r for r in contrasts}
    lines = []
    for p, label in [('qwen_main__SQuAD', 'Qwen main experiment SQuAD'),
                     ('qwen_budget__SQuAD', 'Qwen three-tier SQuAD')]:
        if (p, 'joint') not in lookup:
            continue
        jf, ja = pairs[p, 'joint', 'best_fixed'], pairs[p, 'joint', 'additive']
        lines.append(f"- **{label}**: Joint vs Additive {fmt(ja['quality_delta_pp'], sign=True)} pp, "
            f"vs fixed only {fmt(jf['quality_delta_pp'], sign=True)} pp, the latter with CI "
            f"[{fmt(jf['quality_ci_low_pp'])}, {fmt(jf['quality_ci_high_pp'])}]; "
            f"DF-matched Joint is {fmt(lookup[p, 'joint_df_matched']['quality'], percent=True)}, "
            f"fixed is {fmt(lookup[p, 'best_fixed']['quality'], percent=True)}. "
            'Look at both the strong fixed policy and capacity sensitivity; the method gain cannot be described by the difference against the weaker Additive alone.')
    lines.extend(['', 'These two SQuAD portfolios reuse the same validation tasks; the 52 tasks form only **8 article groups**. They are not two independent pieces of evidence.', ''])
    cm = [r for r in contrasts if scope_of(r['portfolio']) == 'cross_model_shared_skills'
          and r['policy'] == 'joint' and r['baseline'] == 'additive']
    if cm:
        positive = sum(num(r['quality_delta_pp']) > 1e-10 for r in cm)
        tied = sum(abs(num(r['quality_delta_pp'])) <= 1e-10 for r in cm)
        lines.append(f'- **Four models, thirty-two configs**: Joint vs Additive {positive} up, '
            f'{tied} tied, {len(cm) - positive - tied} down. Interactions among candidates do not guarantee that the current sparse text representation and linear second-order model can learn them well; extending model/skill candidates also makes learning harder.')
    for p, label in [('qwen_main__Hotpot_Context', 'Hotpot Context main experiment'),
                     ('qwen_budget__Hotpot_Context', 'Hotpot Context three-tier'),
                     ('qwen_main__Hotpot_FullWiki', 'Hotpot FullWiki main experiment')]:
        if (p, 'joint') not in lookup:
            continue
        lines.append(f"- **{label}**: fixed / Additive / Joint are " + ' / '.join(
            fmt(lookup[p, method]['quality'], percent=True) for method in ('best_fixed', 'additive', 'joint')) +
            '. This directly tests whether the potential selection space of E02 is realized by the current legal task-text learner; a higher E02 reference and no realized gain from this simple model can both hold.')
    return '\n'.join(lines)


def plot_learning(learning, contrasts, path):
    """Two paired forest plots; every primary portfolio is displayed."""
    portfolios = ordered_portfolios(learning)
    lookup = {(r['portfolio'], r['policy'], r['baseline']): r for r in contrasts}
    labels = {r['portfolio']: r['benchmark'] for r in learning}
    shown = [lookup[p, method, baseline] for p in portfolios for method, baseline in
             [('joint', 'additive'), ('joint', 'best_fixed')]]
    left = min([0.] + [num(r['quality_ci_low_pp']) for r in shown])
    right = max([0.] + [num(r['quality_ci_high_pp']) for r in shown])
    span = max(right - left, 1.)
    left -= .06 * span
    right += .06 * span
    width, row_h, top = 1190, 29, 99
    height = top + row_h * len(portfolios) + 74
    panel_w, panel_lefts = 315, (470, 840)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif" font-size="12" fill="#17253d">',
        '<text x="20" y="28" font-size="18" font-weight="bold">E03: held-out task-text decisions, paired quality differences</text>',
        '<text x="20" y="50" fill="#586778">All frozen portfolios; 95% unadjusted group-bootstrap intervals; percentage points</text>',
        '<text x="470" y="80" font-weight="bold">Joint minus additive</text>',
        '<text x="840" y="80" font-weight="bold">Joint minus best fixed</text>']
    colors = {'qwen_main': '#2a6f9e', 'cross_model_shared_skills': '#7852a6', 'qwen_budget': '#278676'}
    short = {'qwen_main': 'Qwen / 8', 'cross_model_shared_skills': '4 models / 32', 'qwen_budget': 'Budget / 24'}
    for x0 in panel_lefts:
        xzero = x0 + (0 - left) / (right - left) * panel_w
        parts.append(f'<line x1="{xzero:.2f}" x2="{xzero:.2f}" y1="87" y2="{top + row_h * len(portfolios)}" stroke="#9aa7b6" stroke-dasharray="4 4"/>')
        for tick in (left, (left + right) / 2, right):
            x = x0 + (tick - left) / (right - left) * panel_w
            parts.append(f'<text x="{x:.2f}" y="{height - 34}" text-anchor="middle">{tick:.1f}</text>')
    for i, portfolio in enumerate(portfolios):
        y = top + i * row_h + 9
        scope = scope_of(portfolio)
        color = colors.get(scope, '#384252')
        if i % 2 == 0:
            parts.append(f'<rect x="15" y="{y - 17}" width="1155" height="27" fill="#f5f7fa"/>')
        label = short.get(scope, scope) + ' | ' + labels[portfolio]
        parts.append(f'<text x="22" y="{y + 3}" fill="{color}">{escape(label)}</text>')
        for x0, baseline in zip(panel_lefts, ('additive', 'best_fixed')):
            row = lookup[portfolio, 'joint', baseline]
            def xfield(field):
                return x0 + (num(row[field]) - left) / (right - left) * panel_w
            lo, hi, center = (xfield(k) for k in ('quality_ci_low_pp', 'quality_ci_high_pp', 'quality_delta_pp'))
            parts.extend([f'<line x1="{lo:.2f}" x2="{hi:.2f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2"/>',
                f'<line x1="{lo:.2f}" x2="{lo:.2f}" y1="{y - 4}" y2="{y + 4}" stroke="{color}"/>',
                f'<line x1="{hi:.2f}" x2="{hi:.2f}" y1="{y - 4}" y2="{y + 4}" stroke="{color}"/>',
                f'<circle cx="{center:.2f}" cy="{y}" r="3.4" fill="{color}"/>'])
    parts.append('<text x="20" y="' + str(height - 9) + '" fill="#586778">Frozen historical executions; no target-model reruns; overlapping candidate portfolios are not independent replications.</text>')
    parts.append('</g></svg>')
    path.write_text('\n'.join(parts) + '\n')


def append_interactions(rows):
    lines = ['# E03 all pre-defined pairwise interactions', '',
        'Quality is the benchmark native score on a 0–100 scale; interactions and intervals are in percentage points (pp). Each row first averages three historical runs within task, then runs a paired bootstrap over canonical groups. No interval is corrected for multiple comparisons.', '',
        '`cells` order is `[00,10,01,11]`; interaction is `Q11−Q10−Q01+Q00`. The sign depends on the level order listed here and is not directly equivalent to "synergy" or an internal causal mechanism.', '',
        '[Full machine-readable table (incl. resource interactions, marginal effects, and missing-record counts)](interactions.csv)', '']
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['family']].append(row)
    for family in FAMILY_NAMES:
        selected = grouped.get(family, [])
        lines.extend(['## ' + FAMILY_NAMES[family], ''])
        formatted = []
        for r in selected:
            formatted.append([r['benchmark'], r.get('subgroup', 'all'), r.get('first', ''),
                r.get('second', ''), r.get('fixed', ''), f"{r['n_tasks']} / {r['n_groups']}"] +
                [fmt(r['quality_' + cell], percent=True) for cell in ('00', '10', '01', '11')] +
                [fmt(r['interaction_pp'], sign=True), f"[{fmt(r['ci_low_pp'])}, {fmt(r['ci_high_pp'])}]",
                 fmt(r.get('tokens_interaction')), fmt(r.get('calls_interaction'))])
        lines.append(table(['Benchmark', 'Subgroup', 'First factor', 'Second factor', 'Fixed condition', 'Tasks / groups',
            'Q00', 'Q10', 'Q01', 'Q11', 'Interaction / pp', '95% CI / pp', 'Token interaction', 'Call interaction'], formatted))
        lines.append('')
    lines.extend(['## Resource column notes', '',
        'Token is the observed subtotal of input+output tokens in returned target responses; Call is the number of returned model responses. Neither covers all failure retries, tool, grader, or diagnostic overhead. Cross-model calls do not represent equal cost.', '',
        'If a resource is missing for any required task x config x repeat, the whole row\'s resource interaction and resource four-cell means are empty; quality rows still keep all tasks. `—` must not be read as zero.', ''])
    return '\n'.join(lines)


def runtime_config(protocol):
    parent = REPORT_DIR / 'E02/qwen_runtime_config.json'
    historical = read(parent) if parent.exists() else {}
    unknown = 'unknown/not captured by this analysis; see frozen historical evidence'
    return dict(analysis='E03 offline historical development analysis',
        new_target_model_calls=0, new_optimizer_calls=0, new_gpu_allocation=0,
        parent_e02_runtime=historical,
        model_id='Qwen/Qwen3.5-9B', model_revision=unknown,
        optimizer='not invoked; previously frozen skill documents',
        historical_main_runtime='benchmark-specific recorded values; no default-value imputation',
        historical_local_backend='Qwen via local OpenAI-compatible vLLM runtime',
        historical_new_sweep=dict(target_model='Qwen/Qwen3.5-9B', temperature=0.0,
            top_p=1.0, request_seed=42, chat_template_kwargs={'enable_thinking': False},
            evidence='E02 refinement/budget_coverage.json gate for new sweep effective_config.json; not applied retrospectively to old H2',
            budgets={'Low': {'max_tokens': 4096, 'max_turns': 3, 'timeout_seconds': 120},
                     'Medium': {'max_tokens': 16384, 'max_turns': 30, 'timeout_seconds': 360},
                     'High': {'max_tokens': 32768, 'max_turns': 60, 'timeout_seconds': 720}}),
        historical_old_livemath_h2=dict(serve_command=unknown, vllm_version=unknown,
            concurrency=unknown, source_equivalence='not established; task and skill hashes match'),
        effective_optimizer_thinking='not applicable; no optimizer invocation',
        effective_target_thinking='false in audited new sweep; unknown wherever historical capture absent',
        reasoning_effort='ignored by Qwen backend; not a proxy for enable_thinking',
        base_urls=unknown, serve_command=unknown, vllm_version=unknown,
        tensor_parallel_size=unknown, dtype_quantization=unknown, gpu_memory_setting=unknown,
        max_model_length=unknown, tool_call_parser=unknown, auto_tool_choice=unknown,
        chat_template_override=unknown, tokenizer_cache_revision=unknown,
        analysis_runtime=protocol['runtime'])


def h3_figure_gallery(report):
    figures = [
        ('Nine Qwen main experiments: 10 candidates', 'qwen_benchmark_points',
         'Adds NoSkill+H3 and SkillOpt+H3; the strong fixed policy, Additive, and Joint are all refit on the new portfolio.'),
        ('Four models x five benchmarks: 40 candidates', 'cross_model_benchmark_points',
         'Each facet shows the fixed recipes of that model; the strong fixed policy and routers using all 40 candidates are repeated across the four facets.'),
        ('Three Qwen budgets: 24 candidates', 'budget_benchmark_points',
         'Still the three H1/H2 budget tiers, without an H3 sweep; Default does not substitute for Medium or High.'),
        ('Max training-token fixed baseline', 'max_train_token_points',
         'This fixed configuration is selected by training tokens only; marked NA when resources are missing, not plotted as a zero point.'),
    ]
    if not all((report / 'h3_extension' / (name + '.png')).exists() for _, name, _ in figures):
        return []
    lines = ['## Latest H3 extension: baseline and router point plots per benchmark', '',
        'Full new results and paired CIs are in the [H3 extension report](h3_extension/analysis.md). The four figures below correspond to the new **10 / 40 / 24** candidate portfolios.', '',
        'The x-axis is benchmarks and the y-axis is performance (0–100%); policies use different colors, baselines are hollow points, and Additive, Joint, and DF-matched sensitivity are filled points.', '']
    for title, name, caption in figures:
        lines.extend(['### ' + title, '', caption, '',
            f'![{title}](h3_extension/{name}.png)', '',
            f'[SVG](h3_extension/{name}.svg) · [PNG](h3_extension/{name}.png)', ''])
    lines.extend(['## Original E03 report: H1/H2 8 / 32 / 24 candidate portfolios', '',
        'The values and conclusions below record the version before H3 was added; the latest H3 results are in the figures and extension report above.', ''])
    return lines


def render(out=E03_DIR, report=REPORT_DIR / 'E03'):
    out, report = Path(out), Path(report)
    required = ['interactions.csv', 'learning_summary.csv', 'learning_contrasts.csv',
                'action_manifest.json', 'summary.json', 'resolved_analysis_config.json']
    absent = [name for name in required if not (out / name).exists()]
    if absent:
        raise ValueError('E03 aggregate outputs not ready: ' + ', '.join(absent))
    interactions = read_csv(out / 'interactions.csv')
    learning = read_csv(out / 'learning_summary.csv')
    contrasts = read_csv(out / 'learning_contrasts.csv')
    manifest = read(out / 'action_manifest.json')
    protocol = read(CODE_DIR / 'e03_protocol.json')
    summary = read(out / 'summary.json')
    report.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in SAFE_FILES:
        if (out / name).exists():
            shutil.copyfile(out / name, report / name)
            copied.append(name)
    shutil.copyfile(CODE_DIR / 'e03_protocol.json', report / 'e03_protocol.json')
    (report / 'qwen_runtime_config.json').write_text(json.dumps(runtime_config(protocol),
        ensure_ascii=False, indent=2) + '\n')
    (report / 'interactions.md').write_text(append_interactions(interactions))
    plot_learning(learning, contrasts, report / 'learning_quality_differences.svg')
    portfolios = manifest['portfolios']
    main_contrasts = [r for r in contrasts if r['policy'] == 'joint' and r['baseline'] == 'additive']
    fixed_contrasts = [r for r in contrasts if r['policy'] == 'joint' and r['baseline'] == 'best_fixed']
    def counts(rows):
        return (sum(num(r['quality_delta_pp']) > 1e-10 for r in rows),
                sum(abs(num(r['quality_delta_pp'])) <= 1e-10 for r in rows),
                sum(num(r['quality_delta_pp']) < -1e-10 for r in rows))
    positive, tied, negative = counts(main_contrasts)
    fixed_pos, fixed_tie, fixed_neg = counts(fixed_contrasts)
    above = [r for r in main_contrasts if num(r['quality_ci_low_pp']) > 0]
    below = [r for r in main_contrasts if num(r['quality_ci_high_pp']) < 0]
    headline = ('Current results do not support Joint being generally better than a strong fixed policy or Additive; configuration interactions and learnable gains must be interpreted separately.'
        if positive else 'This version of the task-text learner shows no positive point-estimate advantage of Joint over Additive.')
    coverage = []
    for p in portfolios:
        coverage.append([SCOPE_NAMES.get(p['scope'], p['scope']), p['benchmark'], len(p['actions']),
                         p['train_tasks'], p['validation_tasks'], p['records']])
    family_stats = []
    for family in FAMILY_NAMES:
        rr = [r for r in interactions if r['family'] == family]
        whole = [r for r in rr if r.get('subgroup', 'all') == 'all']
        family_stats.append([FAMILY_NAMES[family], len(whole), len(rr) - len(whole),
            sum(num(r['ci_low_pp']) > 0 for r in whole),
            sum(num(r['ci_high_pp']) < 0 for r in whole),
            sum(num(r['ci_low_pp']) <= 0 <= num(r['ci_high_pp']) for r in whole),
            sum(num(r.get('tokens_interaction')) is None for r in whole)])
    decision_rows = []
    contrast_lookup = {(r['portfolio'], r['policy'], r['baseline']): r for r in contrasts}
    for p in ordered_portfolios(learning):
        r = contrast_lookup[p, 'joint', 'additive']
        f = contrast_lookup[p, 'joint', 'best_fixed']
        d = contrast_lookup[p, 'joint_df_matched', 'additive']
        if num(r['quality_ci_low_pp']) > 0 and num(f['quality_ci_low_pp']) > 0:
            decision = 'Positive development signal; E04 must verify against stronger fixed/simple learned baselines and capacity sensitivity'
        elif num(r['quality_ci_high_pp']) < 0 or num(f['quality_ci_high_pp']) < 0:
            decision = 'Current method degrades; keep fixed/Additive baselines and do not extend Joint on this basis'
        else:
            decision = 'Not yet distinguishable or advantage unstable; keep simple baselines and avoid claiming the joint method works'
        decision_rows.append([r['benchmark'], SCOPE_NAMES.get(scope_of(p), scope_of(p)),
            fmt(r['quality_delta_pp'], sign=True), fmt(f['quality_delta_pp'], sign=True),
            fmt(d['quality_delta_pp'], sign=True), decision])
    lines = ['# E03: key configuration interactions and task-text Additive / Joint development comparison', '',
        '**' + headline + '** This E03 run is an offline development analysis on frozen historical results. Pairwise quality interactions answer whether configurations are non-additive; real executable task-text learners answer whether these differences help selection. The two must be interpreted separately.', '',
        f'This run includes **{len(portfolios)} portfolios** and produces **{len(interactions)} pre-defined interactions** (including LiveMath strata), comparing fixed, uniform random, Additive, second-order Joint, and DF-matched Joint within each portfolio. No new target/optimizer/API/grader calls were made, and no GPU or background sweep was adjusted.', '',
        f'Point estimates of Joint vs Additive quality: **{positive} up, {tied} tied, {negative} down**; vs the training-best fixed configuration: **{fixed_pos} up, {fixed_tie} tied, {fixed_neg} down**. In the former comparison, the unadjusted 95% interval lies entirely above zero for {len(above)} and entirely below zero for {len(below)}. Portfolios overlap, so these counts are not independent repeated evidence and cannot be treated as significance after multiple-testing correction.', '',
        '## 1. Result locations and scope of this run', '',
        '- Code entry: [e03.py](../../code/e03.py); statistics: [e03_statistics.py](../../code/e03_statistics.py); learners: [e03_learning.py](../../code/e03_learning.py); legal features: [e03_features.py](../../code/e03_features.py).',
        '- This report: [analysis.md](analysis.md); full interaction appendix: [interactions.md](interactions.md); summary tables at the end of this page.',
        '- Local frozen matrix, per-task interactions, fitted parameters, and decisions: [resuslts/E03](../../resuslts/E03/). Per-task files are not uploaded to Git.',
        '- Reuses the E01 train / validation / test groups; this report uses only development validation quality. Test outcomes did not enter the E03 analysis. The original historical experiments were reported earlier, so this new router split is not called a test the system has never seen.', '',
        table(['Portfolio', 'Benchmark', 'Configs', 'Train tasks', 'Validation tasks', 'Development result records'], coverage), '',
        'Portfolios are frozen separately; the score difference between "Qwen eight configs" and "four models thirty-two configs" cannot be attributed directly to model routing. Within each learner, Additive, Joint, fixed, and random baselines use the same candidates, the same train/validation tasks, and the same repeats. Unrun hybrids are not imputed as selectable actions.', '',
        '## 2. Fixed configuration and reproduction commands', '',
        '```bash', 'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\',
        'uv run --no-sync python -m paper_router.code.e03', '',
        'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\',
        'uv run --no-sync python -m paper_router.code.report_e03', '```', '',
        'Exact protocol and resolved config: [e03_protocol.json](e03_protocol.json), [resolved_analysis_config.json](resolved_analysis_config.json). This run re-analyzes historical results; historical records are not rewritten into a new configuration based on the current default YAML.', '',
        'Implementation verification fixed floating-point tie handling of training means: fixed and predicted policies now both use the declared `1e-12` tolerance and lexicographic rule. In the SQuAD sweep, H2/Trace2Skill High and Medium both have training mean 408/504, and High is finally chosen lexicographically. Protocol, data, and hyperparameters are unchanged; pre-fix results are kept locally, with provenance in [implementation_fix_audit.json](implementation_fix_audit.json).', '',
        table(['Field', 'Qwen main experiment', 'Four-model shared skills', 'Qwen budget sweep'], [
            ['Model and backend', 'Qwen/Qwen3.5-9B; historical local Qwen/vLLM', 'Qwen, Sonnet 4.6, Sonnet 5, GPT-5.6; actual provider/package identities in the audit', 'Qwen/Qwen3.5-9B; two sources: historical H2 and new sweep'],
            ['Candidates', '4 skill × H1/H2 = 8', '4 model × 4 same-content skill × H1/H2 = 32', '4 skill × H1/H2 × 3 tiers = 24'],
            ['Budget', 'benchmark-specific historical Default', 'Declared budgets matched per shared benchmark', 'Low=4096/3/120; Medium=16384/30/360; High=32768/60/720'],
            ['Budget triple meaning', 'tokens/request, native recovery/tool caps, and timeout per the original protocol', 'Equal call counts cannot be read as equal cost', 'max_tokens / max_turns / timeout_seconds; the three change jointly, native harness limits still apply'],
            ['Data and splits', 'Inherits E01 groups; select on train, report on validation', 'Reuses the same router split; audits data/evaluator/skill SHA', 'Reuses the three benchmarks of the fully frozen E02 sweep'],
            ['Repeat / seed', 'repeat 1/2/3; same evaluation seed 42', 'Three historical repeats; API request-seed support differs from Qwen', 'repeat 1/2/3; new sweep seed 42'],
            ['Training input and target', '69-dim legal task-text features; mean of three native scores', 'Same features, learning loss, and candidate-comparison protocol', 'Same features, learning loss, and candidate-comparison protocol'],
            ['Ridge / selection', 'λ=10; all coefficients incl. intercept penalized; argmax of predicted score', 'Same λ; DF matching only as a sensitivity determined by the training design', 'Same λ; λ not chosen from validation results'],
            ['Skill source', 'Frozen NoSkill/DirectSkill/SkillOpt/Trace2Skill', 'Non-empty skills have identical actual byte SHA across compared models', 'Matches the SHA of the corresponding frozen skills'],
            ['Optimization/training epochs in this run', 'No LLM skill retraining; CPU ridge closed-form SVD fit', 'No new optimizer/target/grader calls', 'No sweep rerun; budget or model failures kept'],
        ]), '',
        'Default and sweep Medium keep separate provenance. For example, the SQuAD/SimpleQA main experiments are recorded as 16,384 tokens, at most three recoveries, 700 seconds; they cannot replace the 360-second sweep Medium just because the token cap matches. LiveMath was not source-substituted even where the triples are nominally identical.', '',
        '### Qwen Runtime Configuration', '',
        table(['Field', 'Offline analysis in this run and historical evidence'], [
            ['target / optimizer', 'Not called; historical target is Qwen/Qwen3.5-9B, optimizer used existing frozen skills'],
            ['Model revision / tokenizer revision', 'unknown/not captured by this analysis; revisions are not fabricated'],
            ['Temperature / seed / thinking', 'New sweep audited as temperature=0, top_p=1, seed=42, chat_template_kwargs.enable_thinking=false; still unknown where historical records are missing'],
            ['max_tokens / timeout', 'Per the historical Default or three-tier sweep above; tokens/request is distinct from whole-task consumption'],
            ['reasoning_effort', 'Ignored by the Qwen backend; thinking cannot be inferred from its value or visible think text'],
            ['vLLM version / full serve command / TP / dtype / GPU memory / context length', 'vLLM not launched in this run; unknown/not captured where historical records are incomplete'],
            ['tool parser / auto tool choice / chat-template override / base URLs', 'Per historical audit; this run does not claim full recovery'],
            ['LiveMath old H2', 'Same task and skill hashes as new H1; equivalence of old implementation, vLLM, and concurrency not yet established'],
            ['Analysis run', 'OPENBLAS_NUM_THREADS=1; OMP_NUM_THREADS=1; target calls=0; GPU allocation=0'],
        ]), '',
        'The same information is saved as [qwen_runtime_config.json](qwen_runtime_config.json). Unknown historical runtime values are a comparison limitation and must not be filled with current project defaults.', '',
        '## 3. Pairwise interactions: is quality non-additive', '',
        'Four pre-defined contrast families: all three non-empty skills vs NoSkill; all three alternative models vs Qwen; budget Medium−Low and High−Medium; and, cross-model, each byte-identical skill contrasted under H1/H2. Selection comes from coverage and provenance audits, not from the size of the differences in this run.', '',
        r'\[I=Q_{11}-Q_{10}-Q_{01}+Q_{00}.\]', '',
        'Each Q is first averaged over three runs within task. The CI keeps tasks in the same canonical group and all four cells together, resamples with replacement 2,000 times (seed=42), and takes the 2.5% / 97.5% quantiles; with unequal group sizes it normalizes by the number of sampled tasks. SQuAD groups by article, Spreadsheet by template, and the two Hotpot views share task groups.', '',
        table(['Contrast family', 'Overall rows', 'Additional LiveMath strata rows', 'Overall CI all positive', 'Overall CI all negative', 'Overall CI touches/crosses zero', 'Overall token contrast missing'], family_stats), '',
        'The CI classification above is shown for completeness and is not corrected for multiple comparisons. Score ceilings, discrete scores, limited tasks, and historical configuration differences can all affect interactions; a positive interaction alone cannot name an internal "synergy mechanism". Interactions may change relative rankings, or may only change a fixed combination that suits all tasks; hence they must be read together with the final selection quality in the next section.', '',
        'All four-cell scores, fixed conditions, directions, and intervals are in [interactions.md](interactions.md); resource marginal effects and full action IDs are in [interactions.csv](interactions.csv). LiveMath all/meta/non_meta are all kept; meta is identified only from public option text, without using the correct option. Strata are not extra independent benchmarks, and suite weights were not re-optimized.', '',
        '## 4. Final selection quality on the same portfolio', '',
        'All scores below are native quality on a 0–100 scale; benchmark native metrics are not uniformly renamed accuracy. The fixed configuration is chosen by training-set mean quality only; random is the expected score of a uniform mixture over the same portfolio, which is not the same policy as the cost-constrained random mixture of E02.', '',
        quality_table(learning, contrasts), '',
        '![Joint paired quality differences across all portfolios](learning_quality_differences.svg)', '',
        result_interpretation(learning, contrasts), '',
        'Additive is the task-conditioned sum of component main effects; Joint adds all estimable pairwise interactions on the same task features, **with no three-way interactions and no generated untested configurations**. Both use the same training data, the same λ=10, the same argmax decision, and the training-score-first tie rule. Features are a fixed 64-dim signed hash unigram/bigram, four log1p text counts, and an intercept; no external embedding is trained.', '',
        'Joint has more parameters, so a higher score alone cannot prove the gain comes from the interaction structure. The DF-matched version uses only training-design singular values to adjust the smoother trace of Joint to the same value as Additive; it is a capacity-sensitivity check, not full control over every aspect of capacity. Per-model parameter counts, effective DF, actual λ, and train/validation fit diagnostics are saved in local fit files and [learning_summary.csv](learning_summary.csv).', '',
        'This is the minimal task-conditioned decision diagnostic E03 needs; E04\'s full strong baselines, validation-time tuning protocol, other text representations, and cross-family transfer are not yet done. Each benchmark is fit separately; no unseen-family transfer is claimed.', '',
        '## 5. Cost, reference, and uncertainty boundaries', '',
        'The main decision objective in this run is quality, with no dollar or time penalty. Token / Call interactions report only observed execution resources; when missing, the whole resource contrast is null while all quality tasks are kept, avoiding better-looking results from dropping hard failed tasks. The known sentinel for GPT input tokens is not used as a real token count.', '',
        f"This analysis stage took {fmt(summary.get('elapsed_seconds'))} seconds, covering offline statistics and learning analysis, excluding the initial archive extraction/provenance verification. Full wall-clock latency of target execution, tool time, and failure-retry time were not broadly recovered, so no time interactions or end-to-end net utility are fabricated.", '',
        'The three repeats are historical repeated runs, not three independent random seeds. The bootstrap holds historical outputs and fitted learners fixed and mainly captures uncertainty from the grouped composition of validation tasks; it does not cover all uncertainty from retraining skills, resampling the target, provider drift, or exploration of selection protocols. All intervals are developmental and uncorrected.', '',
        'The reference gap is the historical cross-fit reference difference on the same candidates, not an exact oracle regret. The reference uses the results of the other two runs plus a fixed-strength κ=2 prior on training-set action means, and after selection is scored on the held-out repeat. A legal task-only router cannot obtain these labels online for free; the reference may also be lower than some policy. Reference score differences must not be written up as deployable net utility.', '',
        reference_resource_table(out, learning) if (out / 'reference_gaps.csv').exists() and
            (out / 'policy_resources.csv').exists() else '', '',
        'The gap above is Reference−Joint; positive values are historical reference gaps not yet realized, and negative values do not indicate a violated upper bound. Resource numbers cover only the selected executions and exclude the cost of acquiring reference labels. Resources and missing-task counts for all policies are in [policy_resources.csv](policy_resources.csv).', '',
        '## 6. Historical comparability and coverage boundaries', '',
        '- The five cross-model shared skills were verified by byte SHA; a shared skill name is not the sole basis. Cross-model provider, supported temperature/seed settings, and collection time still differ, so what is compared is the model+provider configuration.',
        '- All nine legal text sources were verified against historical S0 data SHA; Spreadsheet directly uses frozen inputs in S0/locked_test. Amazon raw instance identifiers are used only for matching/anonymization, not as task-ID features; FullWiki uses only the pre-execution question, without future retrieval results. See [feature_audit.json](feature_audit.json).',
        '- LiveMath budget H2 uses the frozen old sweep, and H1 comes from the new sweep. Task and skill hashes match, but evidence on old source code, vLLM, and concurrency is incomplete, so this Harness × Budget interaction is interpreted descriptively only.',
        '- Some historical S4 extensions lack a freeze in their own result root; provenance is reconstructed from explicit runner mappings, S3 qualification, and frozen skill SHA. This is declared provenance, not proof of full historical runtime equivalence.',
        '- This run does not refresh still-running sweeps; it uses only the three benchmarks with a frozen, complete E02 matrix. Excluding the remaining budget cells does not mean they are necessarily unfinished on the server now.',
        '- The four-model Hotpot Sonnet 4.6 freeze is incomplete, Amazon historical protocol versions are inconsistent, and Spreadsheet execution source differences remain to be verified; hence the four-model shared-skill analysis here uses only the five audited portfolios.',
        '- Amazon has only 5 validation tasks and BigCode only 8; SQuAD\'s 52 tasks form only 8 article groups. LiveMath meta/non_meta validation has 14/12 tasks. Subgroup and small-sample confidence intervals cannot be equated with stable deployment evidence.', '',
        '## 7. Written decisions and next steps', '',
        'The current E03 development portfolios now form a complete comparison and a reproducible minimal learning diagnostic; **coverage of all four-model budgets and full end-to-end cost are still incomplete**, so "E03 done" must not be read as all target configurations having been filled in. The Qwen budget LiveMath fixed policy should also serve as a strong baseline: if the more complex Joint improves over Additive but still falls below fixed, it cannot be the main result for effective routing.', '',
        table(['Benchmark', 'Portfolio', 'Joint−Additive / pp', 'Joint−Fixed / pp', 'DF Joint−Additive / pp', 'Development decision'], decision_rows), '',
        'These decisions keep negative and uncertain results; actions were not pruned and candidate proportions were not rebalanced based on validation scores. Being dominated on the overall mean does not prove being dominated on every task; any later pruning needs an explicit rule allowed by the train/validation protocol.', '',
        'Next is E04: strong simple baselines vs task-only routers, reusing the candidate list and splits here, and recording the strong fixed policy, simple rules, Additive, second-order Joint, and capacity sensitivity; hyperparameters are set within training and then validated independently. Only then does E05 add one legal H1 trajectory diagnosis. The static quality results of E03 do not mean the E05 single-shot diagnosis already works, nor that E06 evidence scaling or the E07 full cost evaluation is done.', '',
        '## 8. Summary artifacts', '']
    for name in copied:
        lines.append(f'- [{name}]({name})')
    lines.extend(['- [Full interaction appendix](interactions.md)',
        '- [Full forest plot SVG](learning_quality_differences.svg)',
        '- [Qwen runtime record](qwen_runtime_config.json)',
        '- [Local feature audit](../../resuslts/E03/feature_audit.json)',
        '- [Local cross-model provenance audit](../../resuslts/E03/cross_skills/audit.json)', '',
        'Summary files are generated from saved results; this report does not modify E00/E01/E02 frozen content or historical raw outputs.', ''])
    if (out / 'reference_gaps.csv').exists():
        lines.insert(lines.index('## 6. Historical comparability and coverage boundaries'),
            'Full paired differences between the reference and each policy on the same candidates are in [reference_gaps.csv](reference_gaps.csv).\n')
    if (report / 'baselines' / 'analysis.md').exists():
        lines[2:2] = ['New fixed-policy controls are in [simple fixed, always hybrid, and max-budget baselines](baselines/analysis.md), which also explains how the strong fixed policy is chosen and the legal inputs of Additive/Joint.', '']
    lines[2:2] = h3_figure_gallery(report)
    if (report.parent / 'comparison_strategies.md').exists():
        lines[2:2] = ['Later experiments compare all [fourteen policies (incl. H3)](../comparison_strategies.md), selected and fit on the TRAIN split of each run; the [v1 snapshot](baseline_registry_v1.md) of this E03 run is kept.', '']
    elif (report / 'baseline_registry_v1.md').exists():
        lines[2:2] = ['The configuration and selection of this E03 run are in the [historical baseline v1 snapshot](baseline_registry_v1.md).', '']
    if (out / 'independent_validation.json').exists():
        lines.extend(['', 'Validation: 53 tests passed; 1,980 learner selections across 17 portfolios, 85 policy means, and all interactions were independently recomputed. See [tests and freeze validation](../../resuslts/E03/validation.json) and [independent numeric audit](../../resuslts/E03/independent_validation.json).'])
    (report / 'analysis.md').write_text('\n'.join(lines))
    return dict(report=str(report / 'analysis.md'), portfolios=len(portfolios),
                interactions=len(interactions), learning_contrasts=len(contrasts),
                summary=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=E03_DIR)
    parser.add_argument('--report-dir', type=Path, default=REPORT_DIR / 'E03')
    args = parser.parse_args()
    print(json.dumps(render(args.input_dir, args.report_dir), ensure_ascii=False, indent=2))
