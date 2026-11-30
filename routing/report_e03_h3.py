"""H3-extension report and consistent hollow/solid benchmark point figures.

SVG and high-resolution PNG are drawn from the same data and scene. Existing
E03 reports and outcomes are read only; outputs belong to h3_extension.
"""
from __future__ import annotations

import argparse
import csv
from html import escape
import json
from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont

from paper_router.code.paths import CODE_DIR, E03_DIR, REPORT_DIR
from paper_router.code.report_e03 import fmt, num, read, read_csv, table


SCOPE_NAMES = {'qwen_main': 'Qwen / Default / 10 configs',
               'cross_model_shared_skills': 'Four models / Default / 40 configs',
               'qwen_budget': 'Qwen / three budgets / 24 configs'}


COLORS = {
    'simple_fixed': '#0072B2', 'no_skill_h2': '#56B4E9', 'no_skill_h3': '#009E73',
    'always_hybrid': '#E69F00', 'always_hybrid_h3': '#D55E00',
    'best_fixed': '#616671', 'uniform_random': '#B785C2',
    'additive': '#332288', 'joint': '#AA4499', 'joint_df_matched': '#1D867D',
    'simple_fixed_low_budget': '#865C3A', 'always_hybrid_max_budget': '#A09200',
    'max_train_observed_tokens_fixed': '#C23A48',
}
LABELS = {
    'simple_fixed': 'NoSkill H1', 'no_skill_h2': 'NoSkill H2', 'no_skill_h3': 'NoSkill H3',
    'always_hybrid': 'SkillOpt H2', 'always_hybrid_h3': 'SkillOpt H3',
    'best_fixed': 'Train-best fixed', 'uniform_random': 'Uniform random',
    'additive': 'Additive', 'joint': 'Joint', 'joint_df_matched': 'Joint (DF matched)',
    'simple_fixed_low_budget': 'NoSkill H1 / Low',
    'always_hybrid_max_budget': 'SkillOpt H2 / High',
    'max_train_observed_tokens_fixed': 'Max train-token fixed',
}
ALIASES = {
    'simple_fixed': ('simple_fixed', 'simple_h1', 'no_skill_h1', 'noskill_h1'),
    'no_skill_h2': ('no_skill_h2', 'noskill_h2', 'no_skill_h2_fixed', 'simple_h2'),
    'no_skill_h3': ('no_skill_h3', 'noskill_h3', 'no_skill_h3_fixed', 'simple_h3'),
    'always_hybrid': ('always_hybrid', 'hybrid_h2', 'skillopt_h2'),
    'always_hybrid_h3': ('always_hybrid_h3', 'hybrid_h3', 'skillopt_h3'),
    'simple_fixed_low_budget': ('simple_fixed_low_budget', 'simple_low', 'no_skill_h1_low'),
    'always_hybrid_max_budget': ('always_hybrid_max_budget', 'hybrid_h2_high', 'skillopt_h2_high'),
    'max_train_observed_tokens_fixed': ('max_train_observed_tokens_fixed',),
}
ROUTERS = {'additive', 'joint', 'joint_df_matched'}
GLOBAL_POLICIES = ('best_fixed', 'uniform_random', 'additive', 'joint', 'joint_df_matched')
MAIN_POLICIES = ('simple_fixed', 'no_skill_h2', 'no_skill_h3', 'always_hybrid',
                 'always_hybrid_h3') + GLOBAL_POLICIES
BUDGET_POLICIES = ('simple_fixed', 'no_skill_h2', 'simple_fixed_low_budget',
                   'always_hybrid', 'always_hybrid_max_budget') + GLOBAL_POLICIES
MODELS = ('Qwen', 'Sonnet 4.6', 'Sonnet 5', 'GPT-5.6')
SAFE_FILES = ('learning_summary.csv', 'learning_contrasts.csv', 'baselines.csv',
    'baseline_comparisons.csv', 'interactions.csv', 'summary.json', 'action_manifest.json',
    'feature_audit.json', 'resolved_analysis_config.json', 'protocol.json',
    'resources.csv', 'policy_resources.csv', 'reference_gaps.csv',
    'implementation_freeze.json', 'input_freeze.json', 'parent_unchanged.json',
    'baseline_selection_freeze.json', 'h3_comparability.json', 'candidate_expansion.csv',
    'selection_freeze.json', 'contrast_manifest.json', 'action_matrix_summary.csv',
    'h3_fixed_contrasts.csv', 'independent_validation.json', 'validation.json')


class Canvas:
    """Minimal publication scene, emitted directly to SVG and a PNG canvas."""
    def __init__(self, width, height, scale=3):
        self.width, self.height, self.scale = width, height, scale
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                      '<rect width="100%" height="100%" fill="white"/>']
        self.image = Image.new('RGB', (round(width * scale), round(height * scale)), 'white')
        self.draw = ImageDraw.Draw(self.image)
        self.fonts = {}

    def font(self, size, bold=False):
        key = size, bold
        if key not in self.fonts:
            name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
            self.fonts[key] = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/' + name,
                                                round(size * self.scale))
        return self.fonts[key]

    def text(self, x, y, value, *, size=12, color='#253244', anchor='start', bold=False):
        value = str(value)
        self.parts.append(f'<text x="{x:.3f}" y="{y:.3f}" font-family="DejaVu Sans,sans-serif" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{"bold" if bold else "normal"}">{escape(value)}</text>')
        self.draw.text((x * self.scale, y * self.scale), value, fill=color,
                       font=self.font(size, bold), anchor={'start': 'ls', 'middle': 'ms', 'end': 'rs'}[anchor])

    def line(self, x1, y1, x2, y2, *, color='#DEE3E9', width=1):
        self.parts.append(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{color}" stroke-width="{width}"/>')
        self.draw.line(tuple(v * self.scale for v in (x1, y1, x2, y2)), fill=color,
                       width=max(1, round(width * self.scale)))

    def point(self, x, y, policy, *, radius=4.1):
        color = COLORS[policy]
        fill = color if policy in ROUTERS else 'white'
        self.parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius}" fill="{fill}" stroke="{color}" stroke-width="1.8"/>')
        self.draw.ellipse(tuple(v * self.scale for v in (x - radius, y - radius, x + radius, y + radius)),
                          fill=fill, outline=color, width=round(1.8 * self.scale))

    def save(self, stem):
        stem = Path(stem)
        stem.with_suffix('.svg').write_text('\n'.join(self.parts + ['</svg>']) + '\n')
        self.image.save(stem.with_suffix('.png'), dpi=(240, 240), optimize=True)


def wrap_benchmark(name):
    return {'Hotpot Context': ['Hotpot', 'Context'], 'Hotpot FullWiki': ['Hotpot', 'FullWiki'],
            'UCSB SOP': ['UCSB SOP'], 'Spreadsheet': ['Spreadsheet']}.get(name, [name])


def normalized_baselines(rows):
    lookup = {}
    alias = {name: canonical for canonical, names in ALIASES.items() for name in names}
    for row in rows:
        policy = alias.get(row['policy'])
        if policy is None:
            continue
        key = row['portfolio'], '' if policy == 'max_train_observed_tokens_fixed' else row['model'], policy
        if key in lookup:
            raise ValueError('Duplicate H3 baseline row: ' + repr(key))
        lookup[key] = row
    return lookup


def value_row(portfolio, model, policy, baseline, learning):
    row = learning[portfolio, policy] if policy in GLOBAL_POLICIES else baseline.get((
        portfolio, '' if policy == 'max_train_observed_tokens_fixed' else model, policy))
    if row is None or row.get('status') == 'unavailable' or num(row.get('quality')) is None:
        raise ValueError(f'Figure requires measured policy: {portfolio}/{model}/{policy}')
    return row


def panels(manifest, scope):
    return [p for p in manifest['portfolios'] if p['scope'] == scope]


def panel(canvas, entries, model, policies, baseline, learning, box, *, title='', chart='', allow_missing=()):
    left, top, right, bottom = box
    if title:
        canvas.text(left, top - 33, title, size=16, bold=True)
    canvas.text(left, top - 12, 'Performance (%)', size=11, color='#566678')
    for tick in range(0, 101, 20):
        y = bottom - tick / 100 * (bottom - top)
        canvas.line(left, y, right, y)
        canvas.text(left - 13, y + 4, tick, size=11, anchor='end', color='#536172')
    canvas.line(left, top, left, bottom, color='#687585', width=1.1)
    canvas.line(left, bottom, right, bottom, color='#687585', width=1.1)
    spacing = (right - left) / len(entries)
    dodge = min(10., spacing * .67 / max(len(policies) - 1, 1))
    points = []
    for i, item in enumerate(entries):
        center = left + spacing * (i + .5)
        for j, policy in enumerate(policies):
            if policy in allow_missing:
                raw = baseline.get((item['name'], '' if policy == 'max_train_observed_tokens_fixed' else model, policy))
                if raw is None or raw.get('status') == 'unavailable' or num(raw.get('quality')) is None:
                    canvas.text(center, bottom + 68, 'Max-token NA', size=9, anchor='middle', color=COLORS[policy])
                    points.append(dict(chart=chart, facet_model=model, portfolio=item['name'],
                        benchmark=item['benchmark'], policy=policy, label=LABELS[policy],
                        marker='not plotted: unavailable', color=COLORS[policy], quality_percent=None,
                        validation_tasks=raw.get('validation_tasks') if raw else None,
                        quality_ci_low_percent=None, quality_ci_high_percent=None,
                        policy_scope='whole candidate portfolio; missing training tokens'))
                    continue
            row = value_row(item['name'], model, policy, baseline, learning)
            q = num(row['quality']) * 100
            if not 0 <= q <= 100:
                raise ValueError('Point quality outside [0,100]')
            x = center + (j - (len(policies) - 1) / 2) * dodge
            y = bottom - q / 100 * (bottom - top)
            canvas.point(x, y, policy, radius=4.5 if policy in ROUTERS else 4.1)
            points.append(dict(chart=chart, facet_model=model, portfolio=item['name'],
                benchmark=item['benchmark'], policy=policy, label=LABELS[policy],
                marker='solid' if policy in ROUTERS else 'hollow', color=COLORS[policy],
                quality_percent=q, validation_tasks=row.get('validation_tasks'),
                quality_ci_low_percent=None if num(row.get('quality_ci_low')) is None else 100 * num(row['quality_ci_low']),
                quality_ci_high_percent=None if num(row.get('quality_ci_high')) is None else 100 * num(row['quality_ci_high']),
                policy_scope='whole candidate portfolio' if policy in GLOBAL_POLICIES else 'fixed model recipe'))
        for k, text in enumerate(wrap_benchmark(item['benchmark'])):
            canvas.text(center, bottom + 24 + 17 * k, text, size=12, anchor='middle')
    return points


def legend(canvas, policies, top, *, columns=5, left=65, right=None):
    right = canvas.width - 65 if right is None else right
    width = (right - left) / columns
    for i, policy in enumerate(policies):
        x, y = left + (i % columns) * width, top + (i // columns) * 30
        canvas.point(x, y - 4, policy)
        canvas.text(x + 13, y, LABELS[policy], size=12)


def draw_figures(manifest, baseline, learning, report):
    points = []
    qwen = panels(manifest, 'qwen_main')
    canvas = Canvas(1580, 690)
    canvas.text(36, 32, 'Qwen main portfolio with H3: 10 measured actions', size=21, bold=True)
    canvas.text(36, 58, 'Benchmarks on x; native quality on y. Fixed baselines: hollow points. Routers: solid points.', size=13, color='#596777')
    points += panel(canvas, qwen, 'Qwen', MAIN_POLICIES, baseline, learning,
                    (90, 116, 1530, 500), chart='qwen_main')
    legend(canvas, MAIN_POLICIES, 586)
    canvas.text(36, 660, 'Point estimates average three historical repeats. Horizontal offsets separate policies; no connecting lines. Paired CIs are reported in tables.', size=11, color='#596777')
    canvas.save(report / 'qwen_benchmark_points')

    cross = panels(manifest, 'cross_model_shared_skills')
    canvas = Canvas(1660, 1190)
    canvas.text(36, 32, 'Cross-model portfolio with H3: fixed controls by model', size=21, bold=True)
    canvas.text(36, 58, 'Each facet fixes the model for recipe baselines. Train-best fixed, uniform and routers use all 40 actions and repeat across facets.', size=12, color='#596777')
    for i, model in enumerate(MODELS):
        left = 80 + (i % 2) * 825
        top = 142 + (i // 2) * 438
        points += panel(canvas, cross, model, MAIN_POLICIES, baseline, learning,
                        (left, top, left + 712, top + 312), title=model, chart='cross_model_shared_skills')
    legend(canvas, MAIN_POLICIES, 1052, left=65, right=1590)
    canvas.text(36, 1155, 'Same colors in all figures. Hollow fixed / uniform controls; solid Additive, Joint and DF-matched Joint. All y axes span 0-100%.', size=12, color='#596777')
    canvas.save(report / 'cross_model_benchmark_points')

    budget = panels(manifest, 'qwen_budget')
    canvas = Canvas(1580, 690)
    canvas.text(36, 32, 'Frozen Qwen budget portfolio: 24 actions; H3 unavailable', size=21, bold=True)
    canvas.text(36, 58, 'NoSkill H1/H2 and SkillOpt H2 use Medium. Low and High controls are named explicitly; no H3 budget outcome is fabricated.', size=12, color='#596777')
    points += panel(canvas, budget, 'Qwen', BUDGET_POLICIES, baseline, learning,
                    (90, 116, 1530, 500), chart='qwen_budget')
    legend(canvas, BUDGET_POLICIES, 586)
    canvas.text(36, 660, 'These benchmark/task outcomes are unchanged from the frozen E03 sweep. Budget caps vary tokens, turns and timeout jointly.', size=12, color='#596777')
    canvas.save(report / 'budget_benchmark_points')

    # The maximum-token rule has a portfolio-wide eligibility gate. Missing
    # data are annotations beneath the axis, never a fabricated zero point.
    aux = ('max_train_observed_tokens_fixed', 'best_fixed', 'additive', 'joint')
    canvas = Canvas(1580, 1510)
    canvas.text(36, 32, 'Resource-proxy sensitivity: maximum training-token fixed policy', size=21, bold=True)
    canvas.text(36, 58, 'A training-only resource rule, not the highest dollar cost. Missing complete training usage is shown as NA, never as zero.', size=12, color='#596777')
    for i, (scope, title) in enumerate((('qwen_main', 'Qwen main: 10 actions'),
            ('cross_model_shared_skills', 'Cross-model main: 40 actions, one portfolio-wide maximum'),
            ('qwen_budget', 'Qwen frozen budget: 24 actions'))):
        top = 132 + 425 * i
        points += panel(canvas, panels(manifest, scope), 'global', aux, baseline, learning,
                        (90, top, 1530, top + 286), title=title, chart='resource_proxy_auxiliary',
                        allow_missing=('max_train_observed_tokens_fixed',))
    legend(canvas, aux, 1435, columns=4)
    canvas.text(36, 1480, 'All methods use the same portfolio. Availability requires token measurements for every training task/action/repeat.', size=12, color='#596777')
    canvas.save(report / 'max_train_token_points')
    with (report / 'point_figure_data.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(points)
    return points


def result_table(entries, models, policies, baseline, learning):
    rows = []
    for p in entries:
        for model in models:
            fixed = learning[p['name'], 'best_fixed']
            rows.append([p['benchmark'], model, f"{fixed['validation_tasks']} / {fixed['validation_groups']}"] +
                [fmt(value_row(p['name'], model, policy, baseline, learning)['quality'], percent=True)
                 for policy in policies])
    return table(['Benchmark', 'Fixed model', 'Tasks / groups'] + [LABELS[p] for p in policies], rows)


def contrast_table(learning, contrasts):
    by_key = {(r['portfolio'], r['policy'], r['baseline']): r for r in contrasts}
    rows = []
    for portfolio in dict.fromkeys(r[0] for r in learning):
        fixed = learning[portfolio, 'best_fixed']
        ja = by_key[portfolio, 'joint', 'additive']
        jf = by_key[portfolio, 'joint', 'best_fixed']
        rows.append([SCOPE_NAMES.get(portfolio.split('__')[0], portfolio.split('__')[0]), fixed['benchmark'],
            fmt(ja['quality_delta_pp'], sign=True), f"[{fmt(ja['quality_ci_low_pp'])}, {fmt(ja['quality_ci_high_pp'])}]",
            fmt(jf['quality_delta_pp'], sign=True), f"[{fmt(jf['quality_ci_low_pp'])}, {fmt(jf['quality_ci_high_pp'])}]"])
    return table(['Portfolio', 'Benchmark', 'Joint−Additive / pp', '95% CI / pp',
                  'Joint−Train-best fixed / pp', '95% CI / pp'], rows)


def resource_aux_table(baseline_rows):
    rows = []
    for r in baseline_rows:
        if r['policy'] != 'max_train_observed_tokens_fixed':
            continue
        rows.append([SCOPE_NAMES.get(r['scope'], r['scope']), r['benchmark'], r['status'],
            r.get('action') or '—', fmt(r.get('train_observed_tokens'), 1),
            fmt(r.get('validation_observed_tokens'), 1), fmt(r.get('quality'), percent=True),
            r.get('reason') or '—'])
    return table(['Portfolio', 'Benchmark', 'Status', 'Selected fixed action', 'Train tokens/task',
                  'Validation tokens/task', 'Validation quality', 'Reason'], rows)


def expansion_table(path):
    rows = read_csv(path)
    lookup = {(r['portfolio'], r['policy']): r for r in rows}
    output = []
    for p in dict.fromkeys(r['portfolio'] for r in rows):
        fixed, joint = lookup[p, 'best_fixed'], lookup[p, 'joint']
        output.append([SCOPE_NAMES.get(fixed['scope'], fixed['scope']), fixed['benchmark'],
            f"{fixed['old_actions']} → {fixed['new_actions']}",
            fmt(fixed['old_quality'], percent=True), fmt(fixed['new_quality'], percent=True),
            fmt(fixed['quality_delta_pp'], sign=True),
            fmt(joint['old_quality'], percent=True), fmt(joint['new_quality'], percent=True),
            fmt(joint['quality_delta_pp'], sign=True),
            f"[{fmt(joint['quality_ci_low_pp'])}, {fmt(joint['quality_ci_high_pp'])}]"])
    return table(['Portfolio', 'Benchmark', 'Configs', 'Old best fixed', 'New best fixed', 'Fixed change / pp',
                  'Old Joint', 'New Joint', 'Joint change / pp', 'Joint change 95% CI'], output)


def resource_reference_table(out, learning):
    resource = {(r['portfolio'], r['policy']): r for r in read_csv(out / 'resources.csv')}
    gaps = {(r['portfolio'], r['policy']): r for r in read_csv(out / 'reference_gaps.csv')}
    rows = []
    for p in dict.fromkeys(k[0] for k in learning):
        r, g = resource[p, 'joint'], gaps[p, 'joint']
        rows.append([p.split('__')[0], r['benchmark'], fmt(g['reference_quality'], percent=True),
            fmt(g['reference_gap_pp'], sign=True), f"[{fmt(g['ci_low_pp'])}, {fmt(g['ci_high_pp'])}]",
            fmt(r['observed_tokens'], 1), r['observed_tokens_missing_tasks'],
            fmt(r['observed_calls'], 3), r['observed_calls_missing_tasks']])
    return table(['Portfolio', 'Benchmark', 'Reference quality', 'Reference−Joint / pp', '95% CI',
                  'Joint tokens/task', 'Tasks missing tokens', 'Joint calls/task', 'Tasks missing calls'], rows)


def fixed_h3_appendix(rows):
    values = []
    for r in rows:
        values.append([SCOPE_NAMES.get(r['scope'], r['scope']), r['benchmark'], r['model'],
            r['skill'], f"{r['validation_tasks']} / {r['validation_groups']}",
            fmt(r['h2_quality'], percent=True), fmt(r['h3_quality'], percent=True),
            fmt(r['quality_delta_pp'], sign=True),
            f"[{fmt(r['quality_ci_low_pp'])}, {fmt(r['quality_ci_high_pp'])}]"])
    return '\n'.join(['# H3−H2: all pre-fixed same-model, same-skill contrasts', '',
        'Each row holds the model, skill, historical Default, validation tasks, and three repeats fixed, and compares the saved H3 and H2 native quality. The 58 rows are the complete pre-defined set, not filtered by quality difference.', '',
        'Intervals use a canonical-group paired bootstrap, 2,000 draws, seed=42, 95% percentile, uncorrected for multiple comparisons. The same Qwen tasks recur in the Qwen main experiment and the cross-model portfolio, so they cannot be treated as independent repeated evidence. Limitations of historical runtime and the actual UCSB replay selection mechanism are in the [main report](analysis.md).', '',
        table(['Portfolio', 'Benchmark', 'Model', 'Skill', 'Tasks / groups', 'H2', 'H3', 'H3−H2 / pp', '95% CI / pp'], values), '',
        '[Full machine-readable table](h3_fixed_contrasts.csv)', ''])


def fixed_h3_summary(rows):
    result = []
    for skill in ('no_skill', 'skillopt'):
        selected = [r for r in rows if r['skill'] == skill]
        result.append([skill, len(selected),
            sum(num(r['quality_delta_pp']) > 1e-10 for r in selected),
            sum(abs(num(r['quality_delta_pp'])) <= 1e-10 for r in selected),
            sum(num(r['quality_delta_pp']) < -1e-10 for r in selected),
            sum(num(r['quality_ci_low_pp']) > 1e-10 for r in selected),
            sum(num(r['quality_ci_high_pp']) < -1e-10 for r in selected)])
    return table(['Skill', 'Named contrasts', 'H3 point estimate up', 'Tied', 'Down', 'Uncorrected CI all positive', 'Uncorrected CI all negative'], result)


def result_interpretation(out, learning, contrasts, h3_fixed):
    """Describe the complete Qwen SkillOpt direction set and prespecified checks."""
    fixed = {(r['portfolio'], r['model'], r['skill']): r for r in h3_fixed}
    qwen = [r for r in h3_fixed if r['scope'] == 'qwen_main' and r['skill'] == 'skillopt']
    directions = []
    for label, condition in [('Up', lambda v: v > 1e-10),
                              ('Tied', lambda v: abs(v) <= 1e-10),
                              ('Down', lambda v: v < -1e-10)]:
        chosen = [r for r in qwen if condition(num(r['quality_delta_pp']))]
        directions.append(label + ': ' + ', '.join(r['benchmark'] + ' ' +
            fmt(r['quality_delta_pp'], sign=True) + ' pp' for r in chosen))
    lines = ['**The effect of H3 on the same SkillOpt recipe is not consistent.** The full directions across the nine Qwen benchmarks are: ' + '; '.join(directions) + '.']
    for benchmark in ('Hotpot Context', 'Hotpot FullWiki', 'Spreadsheet'):
        r = fixed['qwen_main__' + benchmark.replace(' ', '_'), 'Qwen', 'skillopt']
        lines.append(f"- {benchmark} SkillOpt H3−H2 is {fmt(r['quality_delta_pp'], sign=True)} pp, "
            f"95% CI [{fmt(r['quality_ci_low_pp'])}, {fmt(r['quality_ci_high_pp'])}]. "
            'This is a historical quality difference on a fixed recipe and cannot automatically be written up as a learning gain of the router.')
    p = 'qwen_main__Amazon'
    lines.append(f"**The Amazon improvement is also realized by the strong fixed policy.** After expansion, fixed / Additive / Joint are " +
        ' / '.join(fmt(learning[p, method]['quality'], percent=True) for method in ('best_fixed', 'additive', 'joint')) +
        ', with only 5 validation tasks. The improvement from selecting a better newly added fixed candidate cannot all be credited to per-task routing.')
    if (out / 'candidate_expansion.csv').exists():
        exp = {(r['portfolio'], r['policy']): r for r in read_csv(out / 'candidate_expansion.csv')}
        p = 'qwen_main__Spreadsheet'
        f, j = exp[p, 'best_fixed'], exp[p, 'joint']
        lines.append('**Spreadsheet shows that training selection and validation results can disagree.** '
            f"After adding H3, train-best fixed switches to a new candidate and validation quality drops from {fmt(f['old_quality'], percent=True)} to "
            f"{fmt(f['new_quality'], percent=True)}; Joint goes from {fmt(j['old_quality'], percent=True)} to "
            f"{fmt(j['new_quality'], percent=True)}. This can hold alongside some SkillOpt H3 recipe beating H2: "
            'training selection and router learning can still choose wrongly, and new actions do not guarantee validation gains.')
    comparison = {(r['portfolio'], r['policy'], r['baseline']): r for r in contrasts}
    cross = [r for r in contrasts if r['portfolio'].startswith('cross_model_shared_skills__')
             and r['policy'] == 'joint' and r['baseline'] == 'additive']
    positive = [r for r in cross if num(r['quality_delta_pp']) > 1e-10]
    lines.append('**The positive point estimates of four-model Joint have changed.** ' + '; '.join(
        f"{r['benchmark']} Joint−Additive is {fmt(r['quality_delta_pp'], sign=True)} pp, CI "
        f"[{fmt(r['quality_ci_low_pp'])}, {fmt(r['quality_ci_high_pp'])}]" for r in positive) +
        '. These intervals all cross zero, so a stable advantage is not yet established; the "no positive point estimate" of the old 32-action portfolio can no longer be applied to the new 40-action results.')
    p = 'qwen_main__SQuAD'
    a, f = comparison[p, 'joint', 'additive'], comparison[p, 'joint', 'best_fixed']
    lines.append('**Qwen SQuAD still requires looking at both the strong fixed policy and capacity sensitivity.** '
        f"Joint−Additive is {fmt(a['quality_delta_pp'], sign=True)} pp, but Joint−Fixed is only "
        f"{fmt(f['quality_delta_pp'], sign=True)} pp, CI [{fmt(f['quality_ci_low_pp'])}, {fmt(f['quality_ci_high_pp'])}]. "
        f"DF-matched Joint / fixed are {fmt(learning[p, 'joint_df_matched']['quality'], percent=True)} / "
        f"{fmt(learning[p, 'best_fixed']['quality'], percent=True)}; the 52 validation questions form only 8 article groups.")
    return '\n\n'.join(lines)


def render(out=E03_DIR / 'h3_extension', report=REPORT_DIR / 'E03/h3_extension'):
    out, report = Path(out), Path(report)
    required = ('learning_summary.csv', 'learning_contrasts.csv', 'baselines.csv',
                'summary.json', 'action_manifest.json')
    missing = [name for name in required if not (out / name).exists()]
    if missing:
        raise ValueError('H3 aggregate results not ready: ' + ', '.join(missing))
    learning_rows = read_csv(out / 'learning_summary.csv')
    learning = {(r['portfolio'], r['policy']): r for r in learning_rows}
    contrasts = read_csv(out / 'learning_contrasts.csv')
    baseline_rows = read_csv(out / 'baselines.csv')
    baseline = normalized_baselines(baseline_rows)
    manifest, summary = read(out / 'action_manifest.json'), read(out / 'summary.json')
    report.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in SAFE_FILES:
        if (out / name).exists():
            shutil.copyfile(out / name, report / name)
            copied.append(name)
    config_paths = [CODE_DIR / 'e03_h3_protocol.json', CODE_DIR / 'e03_h3_extension_protocol.json']
    for source in config_paths:
        if source.exists():
            shutil.copyfile(source, report / source.name)
            copied.append(source.name)
    source_audit = out / 'inputs/comparability_resource_audit.json'
    if source_audit.exists():
        shutil.copyfile(source_audit, report / 'h3_comparability_resource_audit.json')
        copied.append('h3_comparability_resource_audit.json')
    runtime = read(REPORT_DIR / 'E03/qwen_runtime_config.json')
    runtime['h3_extension'] = dict(target_calls=0, optimizer_calls=0, gpu_allocation=0,
        source='audited historical H3 NoSkill and SkillOpt execution records',
        source_audit='h3_comparability_resource_audit.json' if source_audit.exists() else 'local input audit',
        action='H2 plus one outcome-blind reflection/revision; selected execution is not free continuation',
        historical_missing_values='unknown remains unknown; old source/runtime equivalence not inferred')
    (report / 'qwen_runtime_config.json').write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + '\n')
    h3_fixed = read_csv(out / 'h3_fixed_contrasts.csv') if (out / 'h3_fixed_contrasts.csv').exists() else []
    if h3_fixed:
        (report / 'h3_fixed_effects.md').write_text(fixed_h3_appendix(h3_fixed))
    points = draw_figures(manifest, baseline, learning, report)
    ja = [r for r in contrasts if r['policy'] == 'joint' and r['baseline'] == 'additive']
    jf = [r for r in contrasts if r['policy'] == 'joint' and r['baseline'] == 'best_fixed']
    def counts(rows):
        return (sum(num(r['quality_delta_pp']) > 1e-10 for r in rows),
                sum(abs(num(r['quality_delta_pp'])) <= 1e-10 for r in rows),
                sum(num(r['quality_delta_pp']) < -1e-10 for r in rows))
    japos, jazero, janeg = counts(ja)
    jfpos, jfzero, jfneg = counts(jf)
    lines = ['# E03 H3 extension: re-evaluating candidate selection and per-benchmark point plots', '',
        '**Provenance-audited H3/NoSkill and H3/SkillOpt have been added to the main-experiment candidates, and Additive, Joint, and the strong fixed baseline are refit and re-evaluated on the same expanded portfolios.** The original E03 and the earlier fixed-baseline supplement are kept as separate versions. Untested H3/DirectSkill, H3/Trace2Skill, and H3 budget are not treated as available actions.', '',
        f"This run reads {summary.get('h3_records', 'audited')} new development H3 records across {len(manifest['portfolios'])} portfolios, "
        f"producing {summary.get('contrasts', 'saved')} interactions and {summary.get('paired_baseline_comparisons', 'saved')} paired baseline comparisons. "
        f"No new model or GPU experiments; parent result hashes unchanged status is {summary.get('parent_results_unchanged', 'see audit')}.", '',
        f'On the new portfolios, Joint vs Additive: {japos} up, {jazero} tied, {janeg} down; vs train-best fixed: {jfpos} up, {jfzero} tied, {jfneg} down. These are development point-estimate counts on overlapping portfolios and cannot be treated as independent replications or significance after multiple-testing correction.', '',
        '**The current conclusion is that H3 improves some fixed configurations but does not make Joint generally better than a strong fixed policy or Additive.** The value of new actions, training-selection noise, and the learnable gain of the router must be judged separately.', '',
        '## 1. What was added and what was unchanged', '',
        table(['Scope', 'Candidates in this run', 'Additions and limitations'], [
            ['Nine Qwen main experiments', 'Original 8 + H3/NoSkill + H3/SkillOpt = 10', 'All tasks require three repeats of the corresponding measured H3'],
            ['Four models x five shared-skill benchmarks', '10 configs per model, 40 in total', 'Not the full 48 configs of 4 model × 3 harness × 4 skill'],
            ['Three Qwen budgets', '4 skill × H1/H2 × 3 budget = 24', 'Reuses the frozen sweep; no H3, cannot be labeled H3/High'],
            ['Data and splits', 'Reuses E01 canonical groups', 'Newly extracted train/validation H3 records; locked test outcomes not opened'],
            ['Learning setup', 'Original 69-dim task-only input, ridge λ=10, same pairwise basis rule', 'Refit after candidates change; old predictions are not reused with H3 options simply appended'],
            ['Reference', 'κ=2 repeat-crossfit reference within the same new portfolio', 'Historical labels are privileged; not a deployable router or exact upper bound'],
        ]), '',
        'H3 means **H2 plus one reflection/revision that does not use gold correctness**; it is not the oracle feedback of H4. H3 here is a complete historical execution configuration, with quality and captured resources taken from that execution record; the state or results of other independent H2 runs are not treated as free continuation.', '',
        '## 2. Common rules for the point plots', '',
        'The x-axis is benchmark and the y-axis is benchmark native quality on a 0–100 scale. Each policy has a fixed color; **fixed policies and uniform random are hollow points, Additive, Joint, and DF-matched Joint are filled points**. Points within a benchmark are slightly offset horizontally so identical scores do not fully overlap; points are not connected. The plots show point estimates averaged over three historical runs; paired grouped CIs are saved separately in tables.', '',
        '**Uniform random is the analytic expected score of an equal-weight mixture over the current portfolio, not the cost-matched mixture of E02.** Its action distribution changes after H3 is added. Train-best fixed re-selects one configuration on the new portfolio by training mean and uses it fixed at validation; configurations are not chosen from validation results.', '',
        'To avoid treating a privileged reference as a deployable method, Reference is not in the main point plots; the full reference gap is listed separately.', '',
        '## 3. Nine Qwen main experiments: 10-action portfolio', '',
        '![Nine Qwen per-benchmark point plot](qwen_benchmark_points.png)', '',
        '[Vector SVG](qwen_benchmark_points.svg) · [High-resolution PNG](qwen_benchmark_points.png)', '',
        result_table(panels(manifest, 'qwen_main'), ['Qwen'], MAIN_POLICIES, baseline, learning), '',
        '## 4. Four models x five benchmarks: 40-action portfolio', '',
        '**Each subplot fixes the model only for the named baselines; train-best fixed, uniform random, Additive, and Joint use the full 40-action portfolio, so these global policies repeat across the four subplots.** This comparison answers how the full routing policy performs against each model\'s fixed recipes, and cannot be read as a causal effect of changing model weights alone.', '',
        '![Four models x five benchmarks faceted point plot](cross_model_benchmark_points.png)', '',
        '[Vector SVG](cross_model_benchmark_points.svg) · [High-resolution PNG](cross_model_benchmark_points.png)', '',
        result_table(panels(manifest, 'cross_model_shared_skills'), MODELS, MAIN_POLICIES, baseline, learning), '',
        '## 5. Three budgets: H3 not yet available', '',
        'The main NoSkill H1/H2 and SkillOpt H2 points use Medium; Low simple fixed and High H2/SkillOpt use separate colors. This is still the same frozen 24-action portfolio of the parent E03.', '',
        '![Three-budget benchmark point plot](budget_benchmark_points.png)', '',
        '[Vector SVG](budget_benchmark_points.svg) · [High-resolution PNG](budget_benchmark_points.png)', '',
        result_table(panels(manifest, 'qwen_budget'), ['Qwen'], BUDGET_POLICIES, baseline, learning), '',
        '## 6. Does Joint beat the strong fixed policy and Additive', '',
        'Adding H3 may make some fixed configuration stronger, or may change the selectable space across tasks. Only comparing retrained routers with train-best fixed on the same expanded portfolio can distinguish the two; a new Joint scoring higher than the old Joint alone does not prove a method gain.', '',
        contrast_table(learning, contrasts), '',
        result_interpretation(out, learning, contrasts, h3_fixed) if h3_fixed else '', '',
        '### Does H3 generally help the same fixed configuration', '',
        fixed_h3_summary(h3_fixed) if h3_fixed else 'Fixed H3−H2 contrasts are in the raw quality table.', '',
        'These counts fully cover the pre-defined NoSkill and SkillOpt same-model contrasts, including overlapping tasks; they are not independent success counts or significance counts after multiple testing. H3 revision can fix or break answers, so H3 cannot be presumed to always beat H2. Each H2/H3 score and paired interval is in the [full H3−H2 appendix](h3_fixed_effects.md) and [CSV](h3_fixed_contrasts.csv).', '',
        '### Same-policy changes before and after expansion', '',
        expansion_table(out / 'candidate_expansion.csv') if (out / 'candidate_expansion.csv').exists() else
            'Before/after expansion comparisons are in the saved portfolios and the separate original results.', '',
        'The budget portfolio adds no H3 and is a reference on the same frozen candidates; the main-experiment portfolio simultaneously changes the training label matrix, candidate count, and action basis. The table above does not interpret changes as pure causal H3 gains; in particular, check whether train-best fixed gets the same or a larger improvement. Full fixed-change CIs and other policy changes are in [candidate_expansion.csv](candidate_expansion.csv).', '',
        '### Max training-token fixed policy: a separate resource-proxy sensitivity', '',
        '![Per-benchmark point plot of the max training-token fixed policy](max_train_token_points.png)', '',
        '[Vector SVG](max_train_token_points.svg) · [High-resolution PNG](max_train_token_points.png)', '',
        resource_aux_table(baseline_rows), '',
        'This control selects one fixed action within the whole new portfolio by the highest mean returned input+output tokens on the training set; it uses neither validation cost nor correctness. If any training candidate lacks the required tokens, no quality point is produced for this policy and NA is marked below the axis; missing values cannot be replaced by zero, nor can the maximum be quietly taken after ignoring models with missing data. It is not the same as maximum dollar cost, maximum validation consumption, or highest quality.', '',
        '### Reference and recoverable resources', '',
        resource_reference_table(out, learning) if (out / 'resources.csv').exists() and
            (out / 'reference_gaps.csv').exists() else '', '',
        'Reference−Joint is a historical repeat-crossfit reference difference and can be negative; the cost of acquiring the labels the reference uses is not treated as a free online diagnostic. Tokens/calls are observed subtotals for the selected executions, including captured H3 prefix and revision; missing requests, tools, grader, or full wall-time are not fabricated.', '',
        'All baseline / router comparisons are in [baseline_comparisons.csv](baseline_comparisons.csv); raw results for both the new expansion and old portfolios are kept. Interactions still use within-task means over three runs and four-cell differences, and keep the LiveMath meta/non_meta strata.', '',
        '## 7. Inputs and training configuration of Additive / Joint', '',
        'The resolved statistics/learning config of this run is in [resolved_analysis_config.json](resolved_analysis_config.json); candidate and historical target-config evidence is in [action_manifest.json](action_manifest.json) and the [H3 provenance and resource audit](h3_comparability_resource_audit.json). The analysis λ and the historical target token/turn/timeout are different levels and cannot substitute for each other.', '',
        '**Both still use only legal pre-execution task text, with no current H1/H2/H3 trajectory input.** H3 here is part of the candidate output configuration, not something the router observes before choosing. Training may use historical scores of each action on train tasks; true scores of validation tasks are used only to evaluate pre-made selections.', '',
        table(['Field', 'Actual convention'], [
            ['Input', '64-dim fixed signed unigram/bigram hash, four log1p text counts, intercept; 69 dims in total'],
            ['Legal fields', 'Question, pre-execution visible context/instruction/user_prompt, etc.; task ID, gold, hidden correctness, future trajectory prohibited'],
            ['Supervision', 'Mean of three native-quality runs per action on E01 train tasks'],
            ['Additive', 'Task-conditioned sum of model/harness/skill/budget main effects'],
            ['Joint', 'Same task features plus estimable pairwise action interactions; no claim of third-order interactions or completion of untested actions'],
            ['Sparse action basis rank', 'Qwen 10 configs: Additive/Joint=6/10; four-model 40 configs: 9/28; budget 24 configs unchanged at 7/18'],
            ['Parameters and capacity', 'Task input is 69-dim for both; Joint has a larger action basis. DF matching controls only the training smoother trace and does not guarantee equal capacity in every respect'],
            ['Penalty', 'λ=10; DF-matched sensitivity determined only by the spectrum of the training design'],
            ['Selection', 'argmax of predicted quality; ties within 1e-12 tolerance broken by training mean and frozen action order'],
            ['Grouped CI', 'canonical-group paired bootstrap, 2000 draws, seed=42, 95% percentile; repeats averaged first, not resampled independently'],
            ['Computation in this run', 'CPU offline; new target/optimizer/grader/API calls=0; GPU allocation=0'],
            ['Run objective', 'Quality first; not an optimization of full dollar cost or end-to-end net utility'],
        ]), '',
        '```bash',
        'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\',
        'uv run --no-sync python -m paper_router.code.e03_h3', '',
        'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\',
        'uv run --no-sync python -m paper_router.code.report_e03_h3', '```', '',
        '### Qwen Runtime Configuration', '',
        table(['Field', 'Historical evidence and scope of this run'], [
            ['Target / optimizer', 'Historical Qwen/Qwen3.5-9B; no target or optimizer called in this run, skills kept frozen'],
            ['Default', 'Keep each benchmark\'s historical Default; not mapped to sweep Medium'],
            ['Sweep caps', 'Low=4096/3/120; Medium=16384/30/360; High=32768/60/720; max_tokens/max_turns/timeout_seconds change jointly'],
            ['New sweep temperature / request seed / thinking', 'Historical audit temperature=0, top_p=1, seed=42, enable_thinking=false; missing old H3 values are not back-inferred'],
            ['Reasoning effort', 'Ignored by the Qwen backend; cannot serve as the thinking configuration'],
            ['Model revision / vLLM / serve command / TP / dtype / context / tool parser', 'Kept as unknown/not captured where history is incomplete; this run does not establish their cross-source equivalence'],
            ['Resources', 'Only recoverable returned-response tokens/calls are used; missing values stay null, historical failures are not dropped'],
            ['H3', 'Treated as a complete, already-run candidate; its reflection/revision and initial H2 execution are not counted as free'],
        ]), '',
        'Full runtime record in [qwen_runtime_config.json](qwen_runtime_config.json). Missing resources do not block quality reporting, but cannot support a claim that H3 is cheaper than H2; the High cap is also not the "maximum real cost".', '',
        '## 8. Interpretation boundaries and next steps', '',
        '- H3 adds only NoSkill and SkillOpt; second-order interactions in the sparse portfolio can only be interpreted on actually observed four-cell sets, and missing H3/DirectSkill or H3/Trace2Skill cannot be imputed as results.',
        '- The three repeats are historical repeated runs, not three independent random seeds; CIs are conditional on frozen runs and fitted policies, do not cover all uncertainty from training, provider drift, and method selection, and are not corrected for multiple comparisons.',
        '- SQuAD has 52 validation tasks in only 8 article groups; Amazon 5 tasks, BigCode 8 tasks. LiveMath strata are kept separately but are not extra independent benchmarks.',
        '- Cross-model comparisons compare model+provider configurations; matching declared historical budgets, dataset/evaluator, and skill provenance does not mean every run detail is fully controlled. The runtime-confound limitation between the old LiveMath H2 and new H1 sweep remains.',
        '- The audited UCSB H3 implementation always selects the clean replay result; the declared wording "fall back to H2 when invalid" cannot be used to infer that such a fallback actually exists. Hence H3 quality degradation must be interpreted under the actual replay selection rule, not treated as an operation guaranteed not to be worse than H2.',
        '- Old Spreadsheet H1/H2 call counts may exceed the actually visible conversation turns on timeout paths, while H3 uses actual conversation counts; these fields are not a strictly consistent returned-call measure. The H3−H2 difference in this resource is only a historical count diagnostic and does not support claims of fewer calls or lower cost. Quality results still keep all tasks.',
        '- This run extends E03 on the existing development splits; E04 strong-baseline study, E05 single trajectory diagnosis, E06 evidence scaling, and independent locked-test validation remain future work.', '',
        '## 9. Files', '',
        '- [Code that generates this report](../../../code/report_e03_h3.py)',
        '- [Independent numeric validation code](../../../code/validate_e03_h3.py)',
        '- [Parent E03 main report](../analysis.md)',
        '- [Earlier simple fixed / always Hybrid supplement](../baselines/analysis.md)',
        '- [Local frozen H3 extension results](../../../resuslts/E03/h3_extension/)',
        '- [Machine-readable point-plot data](point_figure_data.csv)',
        '- [Qwen runtime](qwen_runtime_config.json)',
    ]
    for name in copied:
        lines.append(f'- [{name}]({name})')
    lines.append('')
    if (report.parent.parent / 'comparison_strategies.md').exists():
        lines[2:2] = ['Later experiments compare all [fourteen policies (incl. H3)](../../comparison_strategies.md), selected and fit on the TRAIN split of each run; the [v1 snapshot](../baseline_registry_v1.md) of this E03 run is kept.', '']
    elif (report.parent / 'baseline_registry_v1.md').exists():
        lines[2:2] = ['The configuration and selection of this E03 run are in the [historical baseline v1 snapshot](../baseline_registry_v1.md).', '']
    (report / 'analysis.md').write_text('\n'.join(lines))
    return dict(report=str(report / 'analysis.md'), plotted_points=sum(p['quality_percent'] is not None for p in points),
                point_records_including_unavailable=len(points),
                portfolios=len(manifest['portfolios']), summary=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=E03_DIR / 'h3_extension')
    parser.add_argument('--report-dir', type=Path, default=REPORT_DIR / 'E03/h3_extension')
    args = parser.parse_args()
    print(json.dumps(render(args.input_dir, args.report_dir), ensure_ascii=False, indent=2))
