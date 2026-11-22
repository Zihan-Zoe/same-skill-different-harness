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


SCOPE_NAMES = {'qwen_main': 'Qwen / Default / 10 配置',
               'cross_model_shared_skills': '四模型 / Default / 40 配置',
               'qwen_budget': 'Qwen / 三档预算 / 24 配置'}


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
    return table(['Benchmark', '固定模型', '任务 / 组'] + [LABELS[p] for p in policies], rows)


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
    return table(['候选集合', 'Benchmark', 'Joint−Additive / pp', '95% CI / pp',
                  'Joint−训练最佳固定 / pp', '95% CI / pp'], rows)


def resource_aux_table(baseline_rows):
    rows = []
    for r in baseline_rows:
        if r['policy'] != 'max_train_observed_tokens_fixed':
            continue
        rows.append([SCOPE_NAMES.get(r['scope'], r['scope']), r['benchmark'], r['status'],
            r.get('action') or '—', fmt(r.get('train_observed_tokens'), 1),
            fmt(r.get('validation_observed_tokens'), 1), fmt(r.get('quality'), percent=True),
            r.get('reason') or '—'])
    return table(['候选集合', 'Benchmark', '状态', '选择的固定 action', '训练 tokens/任务',
                  '验证 tokens/任务', '验证质量', '原因'], rows)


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
    return table(['候选集合', 'Benchmark', '配置数', '旧最佳固定', '新最佳固定', '固定变化 / pp',
                  '旧 Joint', '新 Joint', 'Joint 变化 / pp', 'Joint 变化 95% CI'], output)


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
    return table(['候选集合', 'Benchmark', 'Reference 质量', 'Reference−Joint / pp', '95% CI',
                  'Joint tokens/任务', '缺 token 任务', 'Joint calls/任务', '缺 call 任务'], rows)


def fixed_h3_appendix(rows):
    values = []
    for r in rows:
        values.append([SCOPE_NAMES.get(r['scope'], r['scope']), r['benchmark'], r['model'],
            r['skill'], f"{r['validation_tasks']} / {r['validation_groups']}",
            fmt(r['h2_quality'], percent=True), fmt(r['h3_quality'], percent=True),
            fmt(r['quality_delta_pp'], sign=True),
            f"[{fmt(r['quality_ci_low_pp'])}, {fmt(r['quality_ci_high_pp'])}]"])
    return '\n'.join(['# H3−H2：全部预先固定的同模型、同 skill 对照', '',
        '每行保持模型、skill、historical Default、验证任务及三次 repeats 不变，比较已保存的 H3 和 H2 原生质量。58 条是完整预定义集合，不按质量差筛选。', '',
        '区间使用 canonical group 配对 bootstrap，2,000 次、seed=42、95% percentile，未经多重比较校正。Qwen 主实验与跨模型集合中的相同 Qwen 任务重复出现，不能把它们当作独立重复证据。历史 runtime 和 UCSB 实际 replay 选择机制限制见 [主报告](analysis.md)。', '',
        table(['候选集合', 'Benchmark', '模型', 'Skill', '任务 / 组', 'H2', 'H3', 'H3−H2 / pp', '95% CI / pp'], values), '',
        '[机器可读完整表](h3_fixed_contrasts.csv)', ''])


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
    return table(['Skill', '具名对照条数', 'H3 点估计提高', '持平', '降低', '未校正 CI 全正', '未校正 CI 全负'], result)


def result_interpretation(out, learning, contrasts, h3_fixed):
    """Describe the complete Qwen SkillOpt direction set and prespecified checks."""
    fixed = {(r['portfolio'], r['model'], r['skill']): r for r in h3_fixed}
    qwen = [r for r in h3_fixed if r['scope'] == 'qwen_main' and r['skill'] == 'skillopt']
    directions = []
    for label, condition in [('提高', lambda v: v > 1e-10),
                              ('持平', lambda v: abs(v) <= 1e-10),
                              ('降低', lambda v: v < -1e-10)]:
        chosen = [r for r in qwen if condition(num(r['quality_delta_pp']))]
        directions.append(label + '：' + '、'.join(r['benchmark'] + ' ' +
            fmt(r['quality_delta_pp'], sign=True) + ' pp' for r in chosen))
    lines = ['**H3 对同一 SkillOpt 配方的作用并不一致。** Qwen 九项的完整方向为：' + '；'.join(directions) + '。']
    for benchmark in ('Hotpot Context', 'Hotpot FullWiki', 'Spreadsheet'):
        r = fixed['qwen_main__' + benchmark.replace(' ', '_'), 'Qwen', 'skillopt']
        lines.append(f"- {benchmark} 的 SkillOpt H3−H2 为 {fmt(r['quality_delta_pp'], sign=True)} pp，"
            f"95% CI [{fmt(r['quality_ci_low_pp'])}, {fmt(r['quality_ci_high_pp'])}]。"
            '这是固定配方上的历史质量差，不能自动写成 router 的学习收益。')
    p = 'qwen_main__Amazon'
    lines.append(f"**Amazon 的改善也被强固定策略实现。** 扩展后固定 / Additive / Joint 为 " +
        ' / '.join(fmt(learning[p, method]['quality'], percent=True) for method in ('best_fixed', 'additive', 'joint')) +
        '，且仅有 5 个验证任务。不能把选择了更好的新增固定候选带来的改善全部归功于逐题路由。')
    if (out / 'candidate_expansion.csv').exists():
        exp = {(r['portfolio'], r['policy']): r for r in read_csv(out / 'candidate_expansion.csv')}
        p = 'qwen_main__Spreadsheet'
        f, j = exp[p, 'best_fixed'], exp[p, 'joint']
        lines.append('**Spreadsheet 展示了训练选择与验证结果可能不一致。** '
            f"训练最佳固定加入 H3 后改选新的候选，验证质量从 {fmt(f['old_quality'], percent=True)} 降至 "
            f"{fmt(f['new_quality'], percent=True)}；Joint 从 {fmt(j['old_quality'], percent=True)} 变为 "
            f"{fmt(j['new_quality'], percent=True)}。这与某个 SkillOpt H3 配方优于 H2 可以同时成立："
            '训练选择和 router 学习仍可能选错，新增 action 不保证验证收益。')
    comparison = {(r['portfolio'], r['policy'], r['baseline']): r for r in contrasts}
    cross = [r for r in contrasts if r['portfolio'].startswith('cross_model_shared_skills__')
             and r['policy'] == 'joint' and r['baseline'] == 'additive']
    positive = [r for r in cross if num(r['quality_delta_pp']) > 1e-10]
    lines.append('**四模型 Joint 的正向点估计发生了变化。** ' + '；'.join(
        f"{r['benchmark']} 的 Joint−Additive 为 {fmt(r['quality_delta_pp'], sign=True)} pp，CI "
        f"[{fmt(r['quality_ci_low_pp'])}, {fmt(r['quality_ci_high_pp'])}]" for r in positive) +
        '。这些区间均跨过零，当前还不足以确立稳定优势；旧 32-action 集合的“没有正向点估计”不能继续套用到新 40-action 结果。')
    p = 'qwen_main__SQuAD'
    a, f = comparison[p, 'joint', 'additive'], comparison[p, 'joint', 'best_fixed']
    lines.append('**Qwen SQuAD 仍需要同时看强固定和容量敏感性。** '
        f"Joint−Additive 为 {fmt(a['quality_delta_pp'], sign=True)} pp，但 Joint−固定仅 "
        f"{fmt(f['quality_delta_pp'], sign=True)} pp，CI [{fmt(f['quality_ci_low_pp'])}, {fmt(f['quality_ci_high_pp'])}]。"
        f"DF 匹配 Joint / 固定为 {fmt(learning[p, 'joint_df_matched']['quality'], percent=True)} / "
        f"{fmt(learning[p, 'best_fixed']['quality'], percent=True)}；52 个验证问题只有 8 个文章组。")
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
    lines = ['# E03 H3 扩展：重新评估候选选择与逐 benchmark 点图', '',
        '**已把有来源审计的 H3/NoSkill 与 H3/SkillOpt 纳入主实验候选，并在扩展后的相同候选集合上重新拟合、评估 Additive、Joint 与强固定基线。** 原 E03 与之前固定 baseline 补充保持为独立版本。本次不把未测 H3/DirectSkill、H3/Trace2Skill 或 H3 budget 当作可用 action。', '',
        f"本次读取 {summary.get('h3_records', '已审计')} 条新增开发 H3 记录，共 {len(manifest['portfolios'])} 个候选集合，"
        f"生成 {summary.get('contrasts', '已保存')} 条交互与 {summary.get('paired_baseline_comparisons', '已保存')} 条基线配对比较。"
        f"没有新增模型或 GPU 实验；父结果哈希保持状态为 {summary.get('parent_results_unchanged', '见审计')}。", '',
        f'新集合的 Joint 相对 Additive：{japos} 项提高、{jazero} 项持平、{janeg} 项降低；相对训练最佳固定：{jfpos} 项提高、{jfzero} 项持平、{jfneg} 项降低。这些是重叠候选集合上的开发点估计计数，不能当作独立重复验证或多重校正后的显著性结论。', '',
        '**当前结论是 H3 能改善部分固定配置，但没有使 Joint 普遍优于强固定或 Additive。** 新增动作的价值、训练选择噪声和 router 的可学习收益需要分别判断。', '',
        '## 1. 新增了什么，哪些没有变化', '',
        table(['范围', '本次候选', '新增与限制'], [
            ['Qwen 九项主实验', '原 8 + H3/NoSkill + H3/SkillOpt = 10', '所有任务都要求对应已测 H3 的三个 repeats'],
            ['四模型五项共同 skill', '每模型 10 配置，共 40', '不是完整 4 model × 3 harness × 4 skill 的 48 配置'],
            ['Qwen 三项 budget', '4 skill × H1/H2 × 3 budget = 24', '沿用冻结 sweep；不含 H3，不能标成 H3/High'],
            ['数据与分区', '沿用 E01 canonical groups', '新提取 train/validation 的 H3 记录；不打开 locked test outcome'],
            ['学习设置', '原 69 维 task-only 输入、ridge λ=10、同一 pairwise basis 规则', '候选改变后重新拟合；不能沿用旧预测后直接添加 H3 选项'],
            ['Reference', '相同新集合内的 κ=2 repeat-crossfit 参照', '历史标签有特权，不是可部署 router 或精确上界'],
        ]), '',
        'H3 的语义是 **H2 加一次不使用 gold correctness 的 reflection/revision**；它不是 H4 的 oracle feedback。这里的 H3 是一个完整历史执行配置，从该执行记录取得质量与已捕获资源；不会把其他独立 H2 运行的状态或结果当作免费 continuation。', '',
        '## 2. 点图的统一规则', '',
        '横轴是 benchmark，纵轴是 benchmark 原生质量百分制（0–100）。每个策略使用固定颜色；**固定策略与均匀随机是空心点，Additive、Joint、DF 匹配 Joint 是实心点**。同一 benchmark 内做小幅横向错位，避免相同分数完全重叠；不连接点。图中是三次历史执行平均后的点估计，配对分组 CI 单独保存在表格中。', '',
        '**Uniform random 是当前候选集合上等权混合的解析期望分数，不是 E02 的成本匹配混合。** 加入 H3 后它的动作分布也随之改变。Train-best fixed 则在新集合中重新依据训练均分选出一个配置，验证阶段固定使用，不依据验证结果选配置。', '',
        '为了避免把特权参照当成部署方法，Reference 不放进主点图，完整 reference gap 另列。', '',
        '## 3. Qwen 九项主实验：10-action 集合', '',
        '![Qwen 九项逐 benchmark 点图](qwen_benchmark_points.png)', '',
        '[矢量 SVG](qwen_benchmark_points.svg) · [高分辨率 PNG](qwen_benchmark_points.png)', '',
        result_table(panels(manifest, 'qwen_main'), ['Qwen'], MAIN_POLICIES, baseline, learning), '',
        '## 4. 四模型五项：40-action 集合', '',
        '**每个子图只固定具名 baseline 的模型；训练最佳固定、均匀随机、Additive 与 Joint 使用整个 40-action 集合，因此这些全局策略在四个子图重复显示。** 这种比较回答整套路由策略相对各模型固定配方的表现，不能解释成只有模型权重改变的因果效应。', '',
        '![四模型五项逐 benchmark 分面点图](cross_model_benchmark_points.png)', '',
        '[矢量 SVG](cross_model_benchmark_points.svg) · [高分辨率 PNG](cross_model_benchmark_points.png)', '',
        result_table(panels(manifest, 'cross_model_shared_skills'), MODELS, MAIN_POLICIES, baseline, learning), '',
        '## 5. 三项 budget：H3 尚不可用', '',
        'NoSkill H1/H2 与 SkillOpt H2 主点使用 Medium；Low 简单固定和 High H2/SkillOpt 另用独立颜色。这里仍是父 E03 冻结的同一 24-action 集合。', '',
        '![三项预算 benchmark 点图](budget_benchmark_points.png)', '',
        '[矢量 SVG](budget_benchmark_points.svg) · [高分辨率 PNG](budget_benchmark_points.png)', '',
        result_table(panels(manifest, 'qwen_budget'), ['Qwen'], BUDGET_POLICIES, baseline, learning), '',
        '## 6. Joint 是否超过强固定与 Additive', '',
        '新增 H3 可能让某个固定配置更强，也可能改变任务间的可选择空间。只有在相同扩展集合上比较重新训练的 router 和训练最佳固定，才能区分这两种情况；不能仅凭新 Joint 比旧 Joint 高就证明方法收益。', '',
        contrast_table(learning, contrasts), '',
        result_interpretation(out, learning, contrasts, h3_fixed) if h3_fixed else '', '',
        '### H3 对同一个固定配置是否普遍有帮助', '',
        fixed_h3_summary(h3_fixed) if h3_fixed else '固定 H3−H2 对照见原始质量表。', '',
        '这些统计完整覆盖预定义的 NoSkill 与 SkillOpt 同模型对照，包含重叠任务；不是独立成功次数或多重检验后的显著性计数。H3 的 revision 可以改对也可以改错，不能预设 H3 总是优于 H2。每条 H2/H3 分数与配对区间见 [完整 H3−H2 附表](h3_fixed_effects.md) 和 [CSV](h3_fixed_contrasts.csv)。', '',
        '### 扩展前后的同策略变化', '',
        expansion_table(out / 'candidate_expansion.csv') if (out / 'candidate_expansion.csv').exists() else
            '扩展前后比较见保存的候选集合与独立原结果。', '',
        '预算集合未新增 H3，是同一冻结候选的参照；主实验集合同时改变训练标签矩阵、候选数和 action basis。上表不把变化解释成纯 H3 因果收益，尤其要对照训练最佳固定是否也得到相同或更大的改善。完整固定变化 CI 与其他策略变化见 [candidate_expansion.csv](candidate_expansion.csv)。', '',
        '### 最大训练 token 的固定策略：单独的资源代理敏感性', '',
        '![训练 token 最大固定策略的逐 benchmark 点图](max_train_token_points.png)', '',
        '[矢量 SVG](max_train_token_points.svg) · [高分辨率 PNG](max_train_token_points.png)', '',
        resource_aux_table(baseline_rows), '',
        '该控制在整个新候选集合内，以训练集已返回 input+output token 均值最大选择一个固定 action；没有使用验证费用或正确性。任何训练候选的必要 token 缺失，就不生成该策略的质量点，图下标注 NA；不能用零代替缺失，也不能忽略资料缺失的模型后偷偷取最大。它不等于最大美元费用、最大验证消费或最高质量。', '',
        '### Reference 与可恢复资源', '',
        resource_reference_table(out, learning) if (out / 'resources.csv').exists() and
            (out / 'reference_gaps.csv').exists() else '', '',
        'Reference−Joint 是历史 repeat-crossfit 参照差，可以为负；没有把 reference 所使用标签的获取成本当作免费的在线诊断。Tokens/calls 是所选执行的观测小计，捕获到的 H3 prefix 与 revision 计入；缺少的请求、工具、grader 或完整 wall-time 不补造。', '',
        '全部 baseline / router 对照见 [baseline_comparisons.csv](baseline_comparisons.csv)；新扩展和旧集合的原始结果均保留。交互仍使用任务内三次均分及四格差分，并保留 LiveMath meta/non_meta 分层。', '',
        '## 7. Additive / Joint 的输入与训练配置', '',
        '本次统计/学习的解析配置见 [resolved_analysis_config.json](resolved_analysis_config.json)；候选与历史 target 配置证据见 [action_manifest.json](action_manifest.json) 和 [H3 来源与资源审计](h3_comparability_resource_audit.json)。分析 λ 与历史 target token/turn/timeout 是不同层级，不能互相代替。', '',
        '**两者仍仅使用执行前合法任务文本，没有当前 H1/H2/H3 轨迹输入。** H3 在这里是候选输出配置的一部分，不是 router 先观察 H3 结果再做选择。训练可以使用 train 任务各 action 的历史得分；验证任务的真实得分只用于评估预先作出的选择。', '',
        table(['字段', '实际约定'], [
            ['输入', '64 维固定 signed unigram/bigram hash、四个 log1p 文本计数、截距，共 69 维'],
            ['合法字段', '问题、执行前可见 context/instruction/user_prompt 等；禁止 task ID、gold、hidden correctness、future trajectory'],
            ['监督', 'E01 train 任务每 action 三次原生质量的平均值'],
            ['Additive', '任务条件下的 model/harness/skill/budget 主效应相加'],
            ['Joint', '相同任务特征加可估计二因素 action 交互；不主张三阶交互或补全未测 action'],
            ['稀疏 action basis 秩', 'Qwen 10 配置：Additive/Joint=6/10；四模型 40 配置：9/28；预算 24 配置沿用 7/18'],
            ['参数与容量', '任务输入同为 69 维；Joint 的 action basis 更大。DF 匹配只控制训练 smoother trace，不保证容量所有方面相同'],
            ['惩罚', 'λ=10；DF 匹配敏感性仅由训练设计的 spectrum 决定'],
            ['选择', '预测质量 argmax；1e-12 容差平分按训练均分及冻结 action 顺序'],
            ['分组 CI', 'canonical group 配对 bootstrap 2000 次、seed=42、95% percentile；先平均 repeats，不独立重采样 repeat'],
            ['本次计算', 'CPU 离线；新增 target/optimizer/grader/API 调用=0；GPU 分配=0'],
            ['运行目标', '质量优先；不是完整美元成本或端到端净效用优化'],
        ]), '',
        '```bash',
        'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\',
        'uv run --no-sync python -m paper_router.code.e03_h3', '',
        'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\',
        'uv run --no-sync python -m paper_router.code.report_e03_h3', '```', '',
        '### Qwen Runtime Configuration', '',
        table(['字段', '历史证据和本次范围'], [
            ['Target / optimizer', '历史 Qwen/Qwen3.5-9B；本次不调用 target 或 optimizer，skill 保持冻结'],
            ['Default', '保留各 benchmark historical Default；不映射为 sweep Medium'],
            ['Sweep caps', 'Low=4096/3/120；Medium=16384/30/360；High=32768/60/720，max_tokens/max_turns/timeout_seconds 联合改变'],
            ['新 sweep 温度 / request seed / thinking', '历史审计 temperature=0、top_p=1、seed=42、enable_thinking=false；不反推旧 H3 缺失值'],
            ['Reasoning effort', 'Qwen backend 忽略；不能当作 thinking 配置'],
            ['Model revision / vLLM / serve command / TP / dtype / context / tool parser', '历史不完整处保持 unknown/not captured；本次不建立它们跨来源等同'],
            ['资源', '只使用可恢复的返回响应 tokens/calls；缺失保持 null，历史失败不删除'],
            ['H3', '作为已运行的完整候选；不把其 reflection/revision 或初始 H2 执行记为免费'],
        ]), '',
        '完整 runtime 记录见 [qwen_runtime_config.json](qwen_runtime_config.json)。资源缺失并不阻止质量报告，但不能据此主张 H3 比 H2 更省钱；High cap 也不是“最大真实费用”。', '',
        '## 8. 解释边界与下一步', '',
        '- H3 只补 NoSkill 与 SkillOpt；稀疏候选中的二阶交互只能在实际观测四格上解释，不能把缺失 H3/DirectSkill 或 H3/Trace2Skill 推算成结果。',
        '- 三个 repeats 是历史重复执行，并非三个独立随机 seed；CI 条件于冻结运行与拟合策略，未覆盖所有训练、provider 漂移和方法选择的不确定性，也未作多重比较校正。',
        '- SQuAD 52 个验证任务仅 8 个文章组；Amazon 5 题、BigCode 8 题。LiveMath 分层分别保留，但不是额外独立 benchmark。',
        '- 跨模型比较的是 model+provider 配置；历史声明预算、dataset/evaluator 与 skill 来源相符，不等于所有运行细节完全受控。LiveMath 旧 H2 与新 H1 sweep 的 runtime 混杂限制仍保留。',
        '- UCSB 的已审计 H3 实现总是选择 clean replay 的结果，不能按声明中“无效时回退 H2”的文字推断实际存在该 fallback。因此 H3 质量退化必须按实际 replay 选择规则解释，而不能把它当作保证不劣于 H2 的操作。',
        '- Spreadsheet 旧 H1/H2 调用计数在 timeout 路径可能高于实际可见对话次数，H3 使用实际 conversation 计数；这些字段不是严格一致的 returned-call 口径。H3−H2 的该资源差只作历史计数诊断，不据此主张减少调用或成本。质量结果仍保留全部任务。',
        '- 这次使用现有开发分区扩展 E03；E04 的强基线研究、E05 的一次轨迹诊断、E06 evidence scaling 与独立 locked-test 验证仍属于后续工作。', '',
        '## 9. 文件', '',
        '- [本次报告生成代码](../../../code/report_e03_h3.py)',
        '- [独立数值验证代码](../../../code/validate_e03_h3.py)',
        '- [父 E03 主报告](../analysis.md)',
        '- [之前简单固定 / 总是 Hybrid 补充](../baselines/analysis.md)',
        '- [本地 H3 扩展冻结结果](../../../resuslts/E03/h3_extension/)',
        '- [点图机器可读数据](point_figure_data.csv)',
        '- [Qwen runtime](qwen_runtime_config.json)',
    ]
    for name in copied:
        lines.append(f'- [{name}]({name})')
    lines.append('')
    if (report.parent.parent / 'comparison_strategies.md').exists():
        lines[2:2] = ['后续实验比较全部 [十四项策略（含 H3）](../../comparison_strategies.md)，按当次 TRAIN 选择和拟合；本次 E03 的 [v1 快照](../baseline_registry_v1.md) 保留。', '']
    elif (report.parent / 'baseline_registry_v1.md').exists():
        lines[2:2] = ['本次 E03 的配置与选择见 [历史 baseline v1 快照](../baseline_registry_v1.md)。', '']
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
