"""Render E04 aggregate quality/resource evidence without touching E03.

The report retains the fourteen-row strategy roster, explicit unavailability,
all named model recipes, and LiveMath strata. No raw examples or predictions
are published. Figures use a deterministic Pillow/SVG scene, matching E03.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import shutil

from paper_router.code.paths import CODE_DIR, ROOT, RESULTS_DIR, REPORT_DIR
from paper_router.code.report_e03 import read, read_csv, num, fmt, table
from paper_router.code.report_e03_h3 import Canvas


MODELS = ('Qwen', 'Sonnet 4.6', 'Sonnet 5', 'GPT-5.6')
SCOPES = ('qwen_main', 'cross_model_shared_skills', 'qwen_budget')
SCOPE_NAMES = {'qwen_main': 'Qwen 主实验（10 actions）',
               'cross_model_shared_skills': '四模型共同候选（40 actions）',
               'qwen_budget': 'Qwen 三档预算（24 actions）'}
SCOPE_ENGLISH = {'qwen_main': 'Qwen main: 10 actions',
                 'cross_model_shared_skills': 'Cross-model: 40 actions',
                 'qwen_budget': 'Qwen budget: 24 actions'}
LABELS = {
    'simple_fixed': 'NoSkill H1', 'no_skill_h2': 'NoSkill H2', 'no_skill_h3': 'NoSkill H3',
    'always_hybrid': 'SkillOpt H2', 'skillopt_h3': 'SkillOpt H3',
    'best_fixed': 'Train-best fixed', 'best_fixed_h1_h2': 'Train-best H1/H2',
    'uniform_random': 'Uniform random', 'additive': 'Additive', 'joint': 'Joint',
    'joint_df_matched': 'Joint (DF matched)', 'generic_task_only': 'Generic task-only RBF',
    'length_rule': 'Length rule', 'model_only': 'Model-only', 'harness_only': 'Harness-only',
    'budget_only': 'Budget-only', 'no_hybrid': 'No hybrid',
    'benchmark_level': 'Benchmark-level (=Train-best)',
    'simple_fixed_low_budget': 'NoSkill H1 / Low',
    'always_hybrid_max_budget': 'SkillOpt H2 / High',
    'max_train_observed_tokens_fixed': 'Max train-token fixed',
}
COLORS = {
    'simple_fixed': '#0072B2', 'no_skill_h2': '#56B4E9', 'no_skill_h3': '#009E73',
    'always_hybrid': '#E69F00', 'skillopt_h3': '#D55E00',
    'best_fixed': '#616671', 'best_fixed_h1_h2': '#354F52',
    'uniform_random': '#B785C2', 'additive': '#332288', 'joint': '#AA4499',
    'joint_df_matched': '#1D867D', 'generic_task_only': '#882255',
    'length_rule': '#806C39', 'model_only': '#4467A5', 'harness_only': '#8A6EB0',
    'budget_only': '#758F31', 'no_hybrid': '#C86481',
    'simple_fixed_low_budget': '#865C3A', 'always_hybrid_max_budget': '#A09200',
    'max_train_observed_tokens_fixed': '#C23A48',
}
SOLID = {'additive', 'joint', 'joint_df_matched', 'generic_task_only',
         'model_only', 'harness_only', 'budget_only', 'no_hybrid'}
MAIN = ('simple_fixed', 'no_skill_h2', 'no_skill_h3', 'always_hybrid', 'skillopt_h3',
        'best_fixed', 'best_fixed_h1_h2', 'uniform_random', 'additive', 'joint',
        'joint_df_matched', 'generic_task_only')
BUDGET = ('simple_fixed', 'no_skill_h2', 'simple_fixed_low_budget', 'always_hybrid',
          'always_hybrid_max_budget', 'best_fixed', 'best_fixed_h1_h2', 'uniform_random',
          'additive', 'joint', 'joint_df_matched', 'generic_task_only')
RESTRICTED = ('best_fixed', 'generic_task_only', 'length_rule', 'model_only',
              'harness_only', 'budget_only', 'no_hybrid', 'joint')
SAFE_CSV = ('policy_summary.csv', 'comparisons.csv', 'availability.csv',
            'action_distribution.csv', 'resource_summary.csv', 'resource_comparisons.csv',
            'macro_summary.csv', 'local_runtime.csv', 'decisions.csv')
ALIASES = {'always_hybrid_h3': 'skillopt_h3', 'generic_task_only_rbf': 'generic_task_only',
           'generic_rbf': 'generic_task_only'}


class E04Canvas(Canvas):
    def point(self, x, y, policy, *, radius=4.1):
        color = COLORS[policy]
        fill = color if policy in SOLID else 'white'
        self.parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius}" fill="{fill}" stroke="{color}" stroke-width="1.8"/>')
        self.draw.ellipse(tuple(v * self.scale for v in (x - radius, y - radius, x + radius, y + radius)),
                          fill=fill, outline=color, width=round(1.8 * self.scale))


def normalized(rows):
    for original in rows:
        row = dict(original)
        for field in ('policy', 'baseline'):
            if field in row:
                row[field] = ALIASES.get(row[field], row[field])
        row.setdefault('subgroup', 'all')
        row['subgroup'] = row['subgroup'] or 'all'
        yield row


def is_available(row):
    return row is not None and row.get('status') not in ('unavailable', 'missing', 'not_available') and num(row.get('quality')) is not None


def policy_row(rows, portfolio, policy, model='', subgroup='all'):
    found = [r for r in rows if r['portfolio'] == portfolio and r['policy'] == policy and r['subgroup'] == subgroup]
    matching = [r for r in found if r.get('model', '') == model]
    global_rows = [r for r in found if r.get('model', '') in ('', 'all', 'portfolio')]
    if len(matching) == 1:
        return matching[0]
    if len(global_rows) == 1:
        return global_rows[0]
    if len(found) == 1:
        return found[0]
    if found:
        raise ValueError('Ambiguous aggregate policy/model row')
    return None


def portfolio_list(rows, scope):
    unique = {(r['portfolio'], r['benchmark']) for r in rows if r['scope'] == scope and r['subgroup'] == 'all'}
    return [dict(portfolio=p, benchmark=b) for p, b in sorted(unique, key=lambda v: (v[1], v[0]))]


def panel(canvas, entries, rows, model, policies, box, *, title='', chart=''):
    left, top, right, bottom = box
    canvas.text(left, top - 25, title, size=16, bold=True)
    canvas.text(left, top - 7, 'Native quality (%)', size=10, color='#596777')
    for tick in range(0, 101, 20):
        y = bottom - tick / 100 * (bottom - top)
        canvas.line(left, y, right, y)
        canvas.text(left - 12, y + 4, tick, size=11, anchor='end')
    canvas.line(left, top, left, bottom, color='#687585')
    canvas.line(left, bottom, right, bottom, color='#687585')
    points = []
    spacing = (right - left) / len(entries)
    dodge = min(9., spacing * .7 / max(len(policies) - 1, 1))
    for i, item in enumerate(entries):
        center = left + spacing * (i + .5)
        missing = []
        for j, policy in enumerate(policies):
            row = policy_row(rows, item['portfolio'], policy, model)
            available = is_available(row)
            value = 100 * num(row['quality']) if available else None
            if available:
                if not 0 <= value <= 100:
                    raise ValueError('Quality must be a native [0,1] aggregate before rendering')
                x = center + (j - (len(policies) - 1) / 2) * dodge
                canvas.point(x, bottom - value / 100 * (bottom - top), policy,
                             radius=4.4 if policy in SOLID else 4.)
            else:
                missing.append(policy)
            points.append(dict(chart=chart, facet_model=model, portfolio=item['portfolio'],
                               benchmark=item['benchmark'], policy=policy, quality_percent=value,
                               marker='solid' if policy in SOLID else 'hollow', color=COLORS[policy],
                               status='available' if available else 'unavailable',
                               reason='' if available else (row.get('reason', '') if row else 'row_missing')))
        labels = {'Hotpot Context': ['Hotpot', 'Context'], 'Hotpot FullWiki': ['Hotpot', 'FullWiki']}.get(item['benchmark'], [item['benchmark']])
        for line, label in enumerate(labels):
            canvas.text(center, bottom + 24 + line * 16, label, size=11, anchor='middle')
        if missing:
            canvas.text(center, bottom + 60, f'NA: {len(missing)} policies', size=9, anchor='middle', color='#697482')
    return points


def legend(canvas, policies, y, columns=4):
    for i, policy in enumerate(policies):
        x = 50 + (i % columns) * (canvas.width - 80) / columns
        top = y + (i // columns) * 28
        canvas.point(x, top - 4, policy)
        canvas.text(x + 13, top, LABELS[policy], size=11)


def figures(rows, report):
    points = []
    for scope, filename, policies in (('qwen_main', 'qwen_benchmark_points', MAIN),
                                     ('qwen_budget', 'budget_benchmark_points', BUDGET)):
        canvas = E04Canvas(1650, 720)
        canvas.text(35, 34, 'E04 task-only routing - ' + SCOPE_ENGLISH[scope], size=21, bold=True)
        canvas.text(35, 59, 'Hollow: fixed / uniform controls. Solid: fitted routers. Three historical repeats; paired uncertainty in tables.', size=12)
        points += panel(canvas, portfolio_list(rows, scope), rows, 'Qwen', policies,
                        (85, 125, 1600, 495), chart=scope)
        legend(canvas, policies, 594)
        canvas.text(35, 703, 'Default is not sweep Medium. Missing policies are not plotted as zero; full roster availability is reported separately.', size=11)
        canvas.save(report / filename)
    canvas = E04Canvas(1700, 1260)
    canvas.text(35, 34, 'E04 cross-model routing: 40 actions', size=22, bold=True)
    canvas.text(35, 61, 'Named fixed recipes use the facet model; full-portfolio learned/fixed/random policies repeat across all four facets.', size=12)
    entries = portfolio_list(rows, 'cross_model_shared_skills')
    for i, model in enumerate(MODELS):
        left, top = 80 + (i % 2) * 845, 140 + (i // 2) * 465
        points += panel(canvas, entries, rows, model, MAIN, (left, top, left + 720, top + 325),
                        title=model, chart='cross_model_shared_skills')
    legend(canvas, MAIN, 1135)
    canvas.text(35, 1242, 'Repeated global policy points are the same evaluation, not four independent results. Axes show native quality from 0 to 100%.', size=11)
    canvas.save(report / 'cross_model_benchmark_points')
    canvas = E04Canvas(1650, 1700)
    canvas.text(35, 35, 'E04 restricted-action and simple-rule controls', size=22, bold=True)
    canvas.text(35, 61, 'Restrictions change the candidate set. Their differences do not isolate a same-action-space learning advantage.', size=12)
    for i, scope in enumerate(SCOPES):
        top = 136 + i * 465
        points += panel(canvas, portfolio_list(rows, scope), rows, '', RESTRICTED,
                        (85, top, 1600, top + 322), title=SCOPE_ENGLISH[scope], chart=scope + '_restricted')
    legend(canvas, RESTRICTED, 1574)
    canvas.save(report / 'restricted_action_points')
    fields = list(points[0])
    with (report / 'point_figure_data.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(points)
    return points


def quality_interval(row):
    if num(row.get('quality_ci_low')) is None:
        return '—'
    return '[' + fmt(row['quality_ci_low'], percent=True) + ', ' + fmt(row['quality_ci_high'], percent=True) + ']'


def delta_interval(row):
    if row is None:
        return '—'
    return f"{fmt(row.get('quality_delta_pp'), sign=True)} [{fmt(row.get('quality_ci_low_pp'))}, {fmt(row.get('quality_ci_high_pp'))}]"


def baseline_contrast(comparisons, row):
    candidates = [c for c in comparisons if c['portfolio'] == row['portfolio'] and c['subgroup'] == row['subgroup']
                  and c['policy'] == row['policy'] and c['baseline'] == 'best_fixed']
    matching = [c for c in candidates if c.get('model', '') == row.get('model', '')]
    if len(matching) == 1:
        return matching[0]
    return candidates[0] if len(candidates) == 1 else None


def full_tables(rows, comparisons, report, order):
    lines = ['# E04 完整策略表', '', '质量与 CI 均为百分制；Δ 是相对同集合 TRAIN-best fixed 的配对百分点差。不可用结果保留原因，不填零。', '']
    for scope in SCOPES:
        for p in portfolio_list(rows, scope):
            lines += [f"## {SCOPE_NAMES[scope]} · {p['benchmark']}", '']
            groups = ['all', 'meta', 'non_meta'] if p['benchmark'] == 'LiveMath' else ['all']
            for subgroup in groups:
                chosen = [r for r in rows if r['portfolio'] == p['portfolio'] and r['subgroup'] == subgroup
                          and not r['policy'].startswith(('token_utility_', 'train_cost_matched_random_'))]
                if not chosen:
                    raise ValueError('Expected full benchmark/LiveMath stratum policy table is missing')
                chosen.sort(key=lambda r: (order.get(r['policy'], 999), r['policy'], r.get('model', '')))
                lines += [f'### {subgroup}', '', table(
                    ['策略', '固定模型 / 范围', '状态', 'Train 质量', '验证质量 [95% CI]', 'Δ TRAIN-best / pp [95% CI]',
                     '验证任务 / 组', '验证使用 actions', '常数 action / 不可用原因'],
                    [[LABELS.get(r['policy'], r['policy']), r.get('model') or '整个候选集合', r.get('status', 'available'),
                      fmt(r.get('train_quality'), percent=True), fmt(r.get('quality'), percent=True) + ' ' + quality_interval(r),
                      delta_interval(baseline_contrast(comparisons, r)),
                      str(r.get('validation_tasks', '—')) + ' / ' + str(r.get('validation_groups', '—')),
                      r.get('unique_validation_actions', '—'),
                      r.get('constant_action') or r.get('reason') or '—'] for r in chosen]), '']
    (report / 'policy_tables.md').write_text('\n'.join(lines).rstrip() + '\n')


def true(value):
    return value is True or str(value).lower() == 'true'


def resource_report(source, rows, report):
    path = source / 'resource_summary.csv'
    if not path.exists():
        return None
    resources = list(normalized(read_csv(path)))
    lines = ['# E04 资源代理：全部预设 λ 与训练成本匹配混合', '',
        '资源为历史返回 target tokens/任务，不是美元。只有共同候选的全部验证任务/actions/repeats具有token时才进入同集合资源图；训练不完整的策略仍标 unavailable。TRAIN匹配并不保证validation同成本。', '']
    for scope in SCOPES:
        for p in portfolio_list(rows, scope):
            for subgroup in (('all', 'meta', 'non_meta') if p['benchmark'] == 'LiveMath' else ('all',)):
                chosen = [r for r in resources if r['portfolio'] == p['portfolio'] and r['subgroup'] == subgroup]
                lines += [f"## {SCOPE_NAMES[scope]} · {p['benchmark']} · {subgroup}", '', table(
                    ['策略', 'λ', '状态 / 原因', '共同候选token完整', '质量 / %', '实际 tokens/任务',
                     'TRAIN匹配目标', '验证tokens−TRAIN目标', '预测 tokens/任务'],
                    [[('Task-only token utility' if r['policy'].startswith('token_utility_') else 'TRAIN匹配静态混合'),
                      r.get('utility_lambda'), r.get('status', '') + ('; ' + r['reason'] if r.get('reason') else ''),
                      r.get('same_candidate_validation_tokens_complete'), fmt(r.get('quality'), percent=True),
                      fmt(r.get('observed_tokens'), 1), fmt(r.get('train_target_tokens'), 1),
                      fmt(r.get('validation_cost_minus_train_target'), 1, sign=True), fmt(r.get('predicted_mean_tokens'), 1)]
                     for r in chosen]), '']
    (report / 'resource_tables.md').write_text('\n'.join(lines).rstrip() + '\n')
    allrows = [r for r in resources if r['subgroup'] == 'all']
    eligible = {r['portfolio'] for r in allrows if true(r.get('resource_frontier_eligible'))}
    entries = [dict(portfolio=p, scope=next(r['scope'] for r in allrows if r['portfolio'] == p),
                    benchmark=next(r['benchmark'] for r in allrows if r['portfolio'] == p)) for p in sorted(eligible)]
    if not entries:
        return dict(eligible_portfolios=0, total_portfolios=17, plotted_points=0)
    height = 150 + math.ceil(len(entries) / 3) * 355 + 100
    canvas = E04Canvas(1650, height)
    canvas.text(35, 34, 'E04 observed-token trade-offs: complete common candidate matrices only', size=21, bold=True)
    canvas.text(35, 60, 'Solid: task-only utility router. Hollow: TRAIN-cost-matched static mixture. Both shown at actual validation tokens.', size=12)
    palette = {0.: '#0072B2', .01: '#009E73', .03: '#E69F00', .1: '#D55E00', .3: '#882255', 1.: '#332288'}
    points = []
    for i, entry in enumerate(entries):
        left, top = 80 + (i % 3) * 540, 135 + (i // 3) * 355
        right, bottom = left + 430, top + 228
        group = [r for r in allrows if r['portfolio'] == entry['portfolio'] and true(r.get('resource_frontier_eligible'))]
        max_x = max(num(r['observed_tokens']) for r in group) * 1.08
        max_x = max(max_x, 1.)
        canvas.text(left, top - 33, entry['benchmark'] + ' / ' + ('sweep' if entry['scope'] == 'qwen_budget' else 'main'), size=15, bold=True)
        canvas.text(left, top - 12, 'Native quality (%)', size=10)
        for tick in (0, 25, 50, 75, 100):
            y = bottom - tick / 100 * (bottom - top)
            canvas.line(left, y, right, y)
            canvas.text(left - 10, y + 4, tick, size=10, anchor='end')
        for tick in range(5):
            x = left + tick / 4 * (right - left)
            canvas.text(x, bottom + 21, f'{max_x * tick / 4:,.0f}', size=10, anchor='middle')
        canvas.text((left + right) / 2, bottom + 43, 'Observed target tokens / task', size=11, anchor='middle')
        canvas.line(left, top, left, bottom, color='#687585')
        canvas.line(left, bottom, right, bottom, color='#687585')
        for row in sorted(group, key=lambda r: (r['policy'].startswith('token_utility_'), num(r['utility_lambda']))):
            penalty = num(row['utility_lambda'])
            color = palette[penalty]
            solid = row['policy'].startswith('token_utility_')
            x = left + num(row['observed_tokens']) / max_x * (right - left)
            y = bottom - num(row['quality']) * (bottom - top)
            radius = 4.5 if solid else 5.7
            fill = color if solid else 'white'
            canvas.parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius}" fill="{fill}" stroke="{color}" stroke-width="1.6"/>')
            canvas.draw.ellipse(tuple(v * canvas.scale for v in (x-radius, y-radius, x+radius, y+radius)),
                                fill=fill, outline=color, width=round(1.6 * canvas.scale))
            points.append(dict(portfolio=entry['portfolio'], policy=row['policy'], utility_lambda=penalty,
                               observed_tokens=num(row['observed_tokens']), quality=num(row['quality']),
                               marker='solid' if solid else 'hollow', color=color))
        unavailable = sum(not true(r.get('resource_frontier_eligible')) for r in allrows if r['portfolio'] == entry['portfolio'])
        if unavailable:
            canvas.text(left, bottom + 66, f'{unavailable} policy points unavailable; see resource table', size=10, color='#697482')
    legend_y = height - 75
    for i, (penalty, color) in enumerate(palette.items()):
        canvas.text(70 + i * 245, legend_y, f'lambda = {penalty:g}', size=13, color=color, bold=True)
    canvas.text(35, height - 33, 'All predeclared lambdas are reported; no validation-selected operating point. No line implies monotonic gains. Missing matrices are listed as unavailable.', size=11)
    canvas.save(report / 'token_quality_points')
    with (report / 'token_figure_data.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(points[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(points)
    return dict(eligible_portfolios=len(entries), total_portfolios=17, plotted_points=len(points))


def availability_table(availability, rows, required, report):
    families = defaultdict(set)
    for row in availability:
        policy = row.get('policy') or row.get('strategy') or row.get('family') or row.get('strategy_id')
        if policy:
            families[row['portfolio']].add(ALIASES.get(policy, policy))
    # The detailed summary is also an explicit availability table when every
    # family has a row, including policies with no measured cells.
    for row in rows:
        if row['subgroup'] == 'all':
            families[row['portfolio']].add(row['policy'])
    for portfolio in {r['portfolio'] for r in rows}:
        if set(required) - families[portfolio]:
            raise ValueError('A required strategy family is absent from the availability report')
    lines = ['# E04 比较名单可用性', '', '全部 14 个既定策略族保留。不同模型的具名配方分别计数；缺少 H3 sweep 或必要训练 token 的策略保持不可用。', '']
    for scope in SCOPES:
        lines += [f'## {SCOPE_NAMES[scope]}', '', table(
            ['Benchmark', '策略族', '模型行数', '有质量', '不可用 / 原因'],
            [[p['benchmark'], LABELS.get(policy, policy), len(rs), sum(is_available(r) for r in rs),
              '; '.join(sorted({r.get('reason') or r.get('status', 'unavailable') for r in rs if not is_available(r)})) or '—']
             for p in portfolio_list(rows, scope) for policy in required
             for rs in [[r for r in rows if r['portfolio'] == p['portfolio'] and r['policy'] == policy and r['subgroup'] == 'all']]]), '']
    (report / 'availability.md').write_text('\n'.join(lines).rstrip() + '\n')


def public_json(value):
    """Only aggregate metadata may be copied to the report directory."""
    forbidden = {'task_id', 'task_ids', 'canonical_group', 'canonical_groups', 'prompt', 'gold', 'answer', 'legal_text'}
    if isinstance(value, dict):
        if set(value) & forbidden:
            raise ValueError('Input metadata contains per-task/private fields; publish a safe projection first')
        for child in value.values():
            public_json(child)
    elif isinstance(value, list):
        for child in value:
            public_json(child)
    return value


def macro_table(rows, report):
    """Equal benchmark weight within a scope; never average only available wins."""
    results = []
    for scope in SCOPES:
        expected = {p['benchmark'] for p in portfolio_list(rows, scope)}
        chosen = [r for r in rows if r['scope'] == scope and r['subgroup'] == 'all']
        for policy, model in sorted({(r['policy'], r.get('model', '')) for r in chosen}):
            group = [r for r in chosen if r['policy'] == policy and r.get('model', '') == model]
            available = [r for r in group if is_available(r)]
            complete = {r['benchmark'] for r in available} == expected and len(available) == len(expected)
            families = defaultdict(list)
            for r in available:
                family = 'Hotpot' if r['benchmark'] in ('Hotpot Context', 'Hotpot FullWiki') else r['benchmark']
                families[family].append(num(r['quality']))
            results.append(dict(scope=scope, policy=policy, model=model,
                benchmarks=len(expected), available_benchmarks=len(available),
                macro_quality_percent=100 * sum(num(r['quality']) for r in available) / len(expected) if complete else None,
                family_macro_quality_percent=100 * sum(sum(v) / len(v) for v in families.values()) / len(families) if complete else None,
                families=len(families) if complete else None,
                status='available' if complete else 'unavailable_incomplete_benchmark_coverage'))
    with (report / 'macro_quality.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(results[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    primary = ('best_fixed', 'additive', 'joint', 'joint_df_matched', 'generic_task_only', 'length_rule')
    return table(['范围', '策略', 'Benchmark覆盖', 'Benchmark宏平均 / %', 'Family宏平均 / %'],
                 [[SCOPE_NAMES[r['scope']], LABELS.get(r['policy'], r['policy']),
                   f"{r['available_benchmarks']}/{r['benchmarks']}", fmt(r['macro_quality_percent']), fmt(r['family_macro_quality_percent'])]
                  for r in results if r['policy'] in primary])


def generate(source=RESULTS_DIR / 'E04', report=REPORT_DIR / 'E04', note_date='20260909'):
    source, report = Path(source), Path(report)
    report.mkdir(parents=True, exist_ok=True)
    rows = list(normalized(read_csv(source / 'policy_summary.csv')))
    comparisons = list(normalized(read_csv(source / 'comparisons.csv')))
    availability = read_csv(source / 'availability.csv')
    roster = read(CODE_DIR / 'comparison_strategies_v2.json')
    required = [r['id'] for r in roster['strategies']]
    if len(required) != 14:
        raise ValueError('Unexpected comparison roster version')
    if len({r['portfolio'] for r in rows if r['subgroup'] == 'all'}) != 17:
        raise ValueError('The E04 report expects the frozen seventeen portfolios')
    availability_table(availability, rows, required, report)
    order = {p: i for i, p in enumerate(required + ['generic_task_only', 'length_rule', 'model_only', 'harness_only', 'budget_only', 'no_hybrid'])}
    full_tables(rows, comparisons, report, order)
    points = figures(rows, report)
    macro = macro_table(rows, report)
    resource_info = resource_report(source, rows, report)
    for name in SAFE_CSV:
        if (source / name).exists():
            shutil.copyfile(source / name, report / name)
    metadata = {}
    for name in ('summary.json', 'resolved_analysis_config.json', 'config.json', 'e04_protocol.json', 'input_audit.json', 'implementation_freeze.json', 'parent_unchanged.json', 'learning_validation.json', 'resource_validation.json', 'implementation_fix_audit.json'):
        if (source / name).exists():
            value = public_json(read(source / name))
            (report / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
            metadata[name] = value
    if not metadata:
        raise ValueError('Resolved E04 configuration and audit metadata are required')
    baseline_rows = [r for r in comparisons if r['subgroup'] == 'all' and r['baseline'] == 'best_fixed'
                     and r['policy'] in ('generic_task_only', 'additive', 'joint', 'joint_df_matched', 'length_rule')]
    counts = []
    for policy in ('generic_task_only', 'additive', 'joint', 'joint_df_matched', 'length_rule'):
        values = [num(r['quality_delta_pp']) for r in baseline_rows if r['policy'] == policy]
        values = [v for v in values if v is not None]
        counts.append([LABELS[policy], len(values), sum(v > 1e-10 for v in values),
                       sum(abs(v) <= 1e-10 for v in values), sum(v < -1e-10 for v in values)])
    constant_rows = [r for r in rows if r['subgroup'] == 'all' and r['policy'] in SOLID | {'length_rule'} and is_available(r)
                     and num(r.get('unique_validation_actions')) == 1]
    runtime = dict(target='Qwen/Qwen3.5-9B historical outputs', optimizer='not called in E04',
        new_target_calls=0, new_grader_calls=0, gpu_count=0,
        historical_default='Benchmark-specific archived Default; never relabeled as sweep Medium.',
        sweep_caps={'Low': [4096, 3, 120], 'Medium': [16384, 30, 360], 'High': [32768, 60, 720]},
        cap_units=['max_tokens', 'max_turns', 'timeout_seconds'],
        newly_declared_sweep_settings={'temperature': 0, 'top_p': 1, 'request_seed': 42, 'enable_thinking': False},
        historical_temperature_example={'run': 'livemath_non_meta20_repeat2_qwen35_20260620_030520',
            'temperature': 0.7, 'scope': 'This specific historical run only; not a blanket claim about the reused H2 sweep.'},
        historical_sweep_warning='Each source follows its saved configuration. Uncaptured historical H2 runtime fields remain unknown; neither temperature 0.0 nor 0.7 may be assigned uniformly.',
        unknown_historical_runtime='Uncaptured Default/vLLM/revision/serve flags remain unknown; E04 does not establish equivalence.',
        resources='Observed returned-response subtotals only; missing usage remains null; no complete dollar or online latency result.')
    (report / 'qwen_runtime_config.json').write_text(json.dumps(runtime, indent=2, ensure_ascii=False) + '\n')
    primary = [r for r in baseline_rows if r['policy'] == 'generic_task_only']
    positive_ci = sum(num(r['quality_ci_low_pp']) > 0 for r in primary)
    negative_ci = sum(num(r['quality_ci_high_pp']) < 0 for r in primary)
    generic_constant = sum(r['policy'] == 'generic_task_only' for r in constant_rows)
    runtime_rows = read_csv(source / 'local_runtime.csv') if (source / 'local_runtime.csv').exists() else []
    local_total = sum(num(r['local_all_policy_prediction_seconds']) for r in runtime_rows)
    run_summary = metadata.get('summary.json', {})
    lines = ['# E04｜Task-only router 与完整强基线', '',
        '**本次完成 E04 的离线质量阶段：在冻结历史候选与 E01 train/validation 分区上比较任务文本路由、完整固定策略和限制动作空间基线。** 完整货币成本、真实在线决策延迟与独立 locked-test 验证尚未完成；这些结果不能写成已部署的净收益。', '',
        f'**主要结果：Generic task-only 相对 TRAIN-best fixed 的 {len(primary)} 个同集合比较中，{positive_ci} 个95%区间全正、{negative_ci} 个全负；{generic_constant} 个集合在验证任务上只选择同一个action。** 当前没有稳定超过强固定的证据；应保留这个结果进入E05，而不是继续挑有利设置把E04做成正收益。区间未经多重比较校正。', '',
        f'覆盖 17 个候选集合：Qwen 九项主实验各 10 actions，四模型五项共同集合各 40 actions，Qwen 三项预算各 24 actions。完整保留14个既定比较策略族，另加入 generic task-only、长度规则与四种动作限制。已保存 {len(rows)} 行含分层/不可用状态的策略结果；没有新增 target、grader 或 GPU 实验。', '',
        '## 1. 先看可部署选择的开发结果', '',
        table(['策略', '与 TRAIN-best 比较数', '点估计提高', '持平', '降低'], counts), '',
        '这些计数来自重叠的候选集合，仅描述开发点估计，不能当作独立成功次数、跨家族泛化或经过多重校正的显著性证据。每个策略和 TRAIN-best 都在当前候选集合上重新拟合/选择，冻结后才评估验证分区。', '',
        '### 按候选范围分别做 benchmark 等权宏平均', '', macro, '',
        'Benchmark宏平均在每个范围内各benchmark权重相同，避免题数较多的集合支配均值；Family宏平均先把两个Hotpot视图平均为一个家族，因此Qwen主实验是8个家族。不同原生评分的平均只作描述，不合并成跨范围总分。必要benchmark缺失时不对可用子集偷偷取平均。这里只报告宏平均点估计，不把各benchmark CI简单平均成宏平均CI；完整逐模型宏平均见 [macro_quality.csv](macro_quality.csv)。', '',
        '### Generic 相对强固定的主要配对比较', '',
        table(['候选集合', 'Benchmark', 'Δ TRAIN-best / pp [95% CI]'],
              [[SCOPE_NAMES[r['scope']], r['benchmark'], delta_interval(r)] for r in primary]), '',
        '其余学习策略相对TRAIN-best及全部固定控制的区间在 [完整策略表](policy_tables.md) 和 [comparisons.csv](comparisons.csv) 中保留。负向结果约束的是当前文本表示、训练规模、拟合规则与候选集合，不能据此证明所有task-only或轨迹路由都无效。', '',
        '## 2. 逐 benchmark 点图', '',
        '纵轴统一为原生质量百分制；相同策略保持固定颜色。固定策略与均匀随机为空心，Additive/Joint/容量匹配/Generic 等拟合 router 为实心。每个点先平均同任务三个历史 repeats，再对任务求均值；水平错位只用于避免重叠。区间保存在完整表，缺失值不画成零。', '',
        '### Qwen 九项主实验', '', '![Qwen 主实验](qwen_benchmark_points.png)', '',
        '[矢量 SVG](qwen_benchmark_points.svg)', '',
        '### 四模型五项共同集合', '',
        '每个子图仅固定具名 recipe baseline 的模型；完整集合 TRAIN-best、Uniform 与学习 router 使用全部40个候选，因此在四个子图重复显示。这是同一个全模型策略评估，不能计成四份独立结果。', '',
        '![跨模型比较](cross_model_benchmark_points.png)', '', '[矢量 SVG](cross_model_benchmark_points.svg)', '',
        '### Qwen 三档预算', '',
        '常规固定 recipe 使用 Medium，Low 简单固定和 High H2/SkillOpt 单独列出。H3 sweep 尚无结果，不能用 Default 替代，也不能标作 H3/High。此集合没有 H3 时，完整 TRAIN-best 与 H1/H2-only TRAIN-best 可以完全重合；这是重叠控制。', '',
        '![预算比较](budget_benchmark_points.png)', '', '[矢量 SVG](budget_benchmark_points.svg)', '',
        '### 简单规则与限制动作空间', '',
        '![限制动作比较](restricted_action_points.png)', '', '[矢量 SVG](restricted_action_points.svg)', '',
        '锚点固定为 Qwen / NoSkill / H1 /（主实验Default、sweep Medium）。model-only、harness-only、budget-only分别只改变对应一项。no_hybrid在本次协议中精确定义为“相对锚点最多改变一项”的候选子集；它允许只改变harness的NoSkill H3，不等于排除一切H3。限制改变了可选动作集合，与完整router的差异不能直接归因于学习算法。', '',
        '## 3. 完整名单、LiveMath 分层与常数选择', '',
        '[完整逐 benchmark 策略表](policy_tables.md) 包含全部14策略族、新增控制、每个模型固定配方、Train质量、验证质量/CI、相对TRAIN-best差异及验证选择动作数。', '',
        '[逐族可用性表](availability.md) 保留 unavailable 和原因；[原始可用性 CSV](availability.csv) 便于复核。均匀随机是当前集合等权混合的解析期望，不是 E02 的成本匹配随机混合。特权 repeat-crossfit reference 不属于可部署策略，也不替代这14个比较。', '',
        '另保留 benchmark-level 对照：在已知benchmark条件下使用TRAIN-best固定action，因此与完整TRAIN-best显式重合，不是新增独立证据。历史reference可见 [E03 H3 reference gaps](../E03/h3_extension/reference_gaps.csv)，本次没有把它重新包装为E04部署baseline。', '',
        'LiveMath 的 meta/non_meta 使用相同冻结策略分别汇报，不在各分层重新挑参数或固定动作；分层不增加独立 benchmark 数。', '',
        f'本次有 {len(constant_rows)} 条学习策略在验证集只选择一个 action。该现象说明实际输出退化为常数选择，不能只因方法名叫 router 就主张已经实现任务级适应；验证常数不一定意味着训练规则本身全局常数。', '',
        table(['范围', 'Benchmark', '策略', '验证唯一 action', '质量'],
              [[SCOPE_NAMES[r['scope']], r['benchmark'], LABELS[r['policy']], r.get('constant_action') or '见 action_distribution.csv', fmt(r['quality'], percent=True)] for r in constant_rows]), '',
        '## 4. 资源结果及缺失项', '',
        '已返回 target-response token/call 是执行资源代理，不是完整美元成本。H3 包括其自身 prefix、reflection/revision/replay，不能把另一条独立 H2 运行当作免费前缀。GPT input-token sentinel 不是有效测量；UCSB/Spreadsheet 等缺失 token 保持 null。', '',
        '最大训练 token 固定策略要求完整候选集合所有必要训练 token 都可用；否则显式 unavailable，不忽略缺测模型后偷偷取最大。成本不能仅看所选配置的已返回 token：线上文本处理、路由、诊断、重试、工具与评分等开销仍需完整核算。', '',
        '资源敏感性只在TRAIN及validation完整候选矩阵都有token的集合进行，不按结果挑complete-case任务。成本模型回归log1p(tokens)，在TRAIN内部groupCV按log-MSE选择参数；质量−λ×预测token/训练均值策略报告预先列出的全部λ={0,0.01,0.03,0.1,0.3,1}，不按验证表现选λ。每档静态混合用TRAIN OOF所选实际token均值匹配最多两个actions、最大化TRAIN均分后冻结；验证资源可能失配，不能称已实现验证同成本。', '',
        '9个完整资源集合的54个utility策略均可用，静态匹配混合有50个可行、4个不可行。不可行的是Qwen主LiveMath λ=1、Qwen主SimpleQA λ=0.3/1、Qwen budget Hotpot Context λ=0.3：对应TRAIN目标超出固定action成本能组成的范围。这4项不是数据缺失，保留NA，不把目标截断到最近的可行成本。', '',
        ('[资源汇总](resource_summary.csv) · [资源配对比较](resource_comparisons.csv)' if (source / 'resource_summary.csv').exists() and (source / 'resource_comparisons.csv').exists()
         else '资源汇总接口尚未提供完整输出；本报告不把占位或缺失字段解释为完整成本结果。'), '',
        (f"共同候选token完整且可绘图：{resource_info['eligible_portfolios']}/17个集合。[全部λ与匹配偏差表](resource_tables.md)。" if resource_info else ''), '',
        ('![质量与实际token代理](token_quality_points.png)' if resource_info and resource_info['plotted_points'] else ''), '',
        ('[矢量 SVG](token_quality_points.svg) · [绘图数值](token_figure_data.csv)' if resource_info and resource_info['plotted_points'] else ''), '',
        '图在每个λ的实际validation token位置分别显示router与静态混合，不连接成单调曲线；相同数值可能重叠，但全部预设点保留在CSV。成本模型把预测log token变换回原尺度，不保证是无偏的条件token均值，因此必须同时检查实际token与训练匹配目标的偏差。', '',
        f"E04整个离线入口耗时 {fmt(run_summary.get('elapsed_seconds'), 2)} 秒；已保存的各集合全部策略批量预测/诊断合计 {fmt(local_total, 3)} 秒。这些批处理时间包含TRAIN诊断，不是单个router线上请求延迟，也没有包含target执行。[逐集合本地计时](local_runtime.csv)。", '',
        '## 5. 解析配置与验证协议', '',
        '输入是决策前合法任务文本。router 已知 benchmark/portfolio 条件，只在当前合法候选中选择；本次没有当前H1/H2/H3轨迹输入，也没有跨家族迁移实验。训练监督为当前TRAIN各action的历史平均原生分数。', '',
        table(['字段', '实际协议'], [
            ['分区', '沿用 E01 canonical group；仅 train/validation；不打开新的 locked-test outcomes'],
            ['固定策略', '当前 TRAIN 均分重新选择完整/H1H2受限最佳；验证阶段不再换动作'],
            ['Additive / Joint', '同任务文本特征与候选；λ=10；Joint加入可观测二因素交互'],
            ['Joint 容量敏感性', '仅用TRAIN设计匹配有效自由度；不代表所有容量方面完全相同'],
            ['Generic task-only', '同一文本特征；RBF多输出质量回归，不使用action因素分解；仅TRAIN内部group CV选λ，最终TRAIN拟合后冻结'],
            ['内部CV', 'canonical groups排序后seed42打乱，最多5折；每折的均值offset、标准化、非零两两平方距离median bandwidth只用折内TRAIN'],
            ['Generic λ选择', '候选0.1/1/10/100；按TRAIN内部OOF所选动作实际quality均值选择；1e-12内同分取较大λ'],
            ['长度规则', 'constant与字符长度25/50/75%分位stump；minleaf=5；无合法split时constant；同分先constant再分位顺序'],
            ['受限控制', '固定合法action mask内独立CV/拟合；单action是可运行degenerate，空mask不可用；轴anchor见本次协议'],
            ['CI', '任务内先平均repeats；canonical group配对bootstrap；见保存的种子/次数'],
            ['验证用途', '评估冻结策略；不用于选择固定动作、阈值、核参数或拟合权重'],
            ['历史重复', '三个历史repeat不等于三个独立随机seed；CI不覆盖全部拟合/协议选择不确定性'],
            ['调用与硬件', 'CPU离线分析；新增target/grader/API调用与GPU使用均为0'],
        ]), '',
        '本次保存的配置与审计文件：' + ' · '.join(f'[{name}]({name})' for name in metadata), '',
        '```bash', 'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache \\',
        'uv run --no-sync python -m paper_router.code.e04', '',
        'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e04', '```', '',
        '已经存在的E04结果不会被分析入口覆盖；新训练数据或候选空间应新建实验版本。', '',
        '### 可运行 task_router', '',
        '入口只根据合法任务文本返回已冻结action及执行规格，不发起target模型调用。直接文本输入由调用者保证只包含决策前合法内容；`--task-json`使用benchmark对应的allowlist提取文本。', '',
        '```bash', 'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.task_router --list-portfolios', '',
        'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.task_router \\',
        '  --portfolio qwen_main__LiveMath --policy generic_task_only --text "Compute 2 + 2."', '```', '',
        '### Qwen Runtime Configuration', '',
        table(['字段', '历史证据 / 当前范围'], [
            ['模型', 'Qwen/Qwen3.5-9B 历史输出；本次不调用target或optimizer'],
            ['Default', '保留各benchmark历史Default；不重写为sweep Medium'],
            ['三档caps', 'Low 4096/3/120；Medium 16384/30/360；High 32768/60/720（tokens/turns/seconds）'],
            ['新sweep声明（非全部历史来源）', 'temperature=0、top_p=1、request seed=42、enable_thinking=false；不能套用于所有旧H2'],
            ['LiveMath历史温度', '已知livemath_non_meta20_repeat2_qwen35_20260620_030520使用0.7；仅指该运行，不泛化给全部旧H2 sweep'],
            ['旧H2未捕获项', '本次各来源以保存配置为准；未捕获源码/vLLM/并发等保持unknown，不能统一声明temperature=0.0或0.7'],
            ['未知运行字段', '旧Default环境、模型revision、vLLM/serve完整参数未捕获处保持unknown；不由reasoning_effort推断thinking'],
            ['成本', '已观测返回响应资源小计；缺失为null，不是美元或端到端延迟'],
        ]), '', '[机器可读 runtime 说明](qwen_runtime_config.json)', '',
        '## 6. 独立验证与解释边界', '',
        'E04新增的32项相关测试通过（学习11、资源11、pipeline 10）。[独立学习核验](learning_validation.json) 对保存模型中的153个策略执行选择重放，核对494个策略质量向量、656个均值/CI及7,641个配对差异/CI；415份历史E00–E03结果文件未改动。这里是实现和数值复核，不是新的独立任务评估。', '',
        ('[独立资源核验](resource_validation.json) 已保存，资源可用性、预设λ、训练匹配和实际验证开销依照其审计范围复核。' if 'resource_validation.json' in metadata
         else '独立资源核验尚在进行；最终审计保存到 `paper_router/resuslts/E04/resource_validation.json`，在其完成前不称该项已经通过。'), '',
        '[报告生成核对](report_validation.json) 单独验证图点、策略名单、宏平均及公开文件范围；不替代上述模型重放和统计审计。', '',
        ('[实现修正与结果保留审计](implementation_fix_audit.json) 提供版本追踪，模型选择及观测质量保持一致。' if 'implementation_fix_audit.json' in metadata else ''), '',
        '- Amazon 只有5个验证任务，BigCode只有8个；SQuAD虽然有52题，但只有8个文章组，CI仍受小组数限制。',
        '- 相同历史输入重复用于E02/E03/E04开发，验证结果不是独立新test，也不支持开发选择过程之外的无偏确认。',
        '- Generic的λ由TRAIN内部OOF得分选择；所选λ对应OOF得分也受选择影响，不是无偏nested-CV性能估计。Generic非线性容量不同于线性Additive/Joint，不能把差异只归因于交互结构。',
        '- 跨模型结论比较model+provider配置；相同skill SHA和dataset/evaluator审计不等于所有历史runtime细节完全受控。',
        '- 不要求收益显著为正才保留一个基线；没有超过强固定或只输出常数动作，本身就是E04应报告的结果。',
        '- 下一步进入E05：一次H1执行后，仅使用决策时合法可见且不含gold/evaluator反馈的诊断信号，并计入诊断、路由、后续执行的真实开销。',
        '- 对E04还未完成的完整货币成本、在线延迟、公开方法复现与独立确认，应继续标为待完成；本报告不把这些项目改写成已经测量。', '',
        '结果目录：`paper_router/resuslts/E04/`；公开报告：`paper_router/report/E04/`；[报告生成代码](../../code/report_e04.py)。E03历史结果保持原样。', '']
    (report / 'analysis.md').write_text('\n'.join(lines).rstrip() + '\n')
    note = ROOT / 'paper_router/report/dated' / note_date / 'paper_router_e04_analysis.md'
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text('# E04 离线质量阶段\n\n完整分析、逐benchmark图、14项比较名单和配置见 [E04报告](../../../report/E04/analysis.md)。\n\n'
        '[Qwen点图](../../../report/E04/qwen_benchmark_points.svg) · [四模型点图](../../../report/E04/cross_model_benchmark_points.svg) · [预算点图](../../../report/E04/budget_benchmark_points.svg)。\n\n'
        '沿用冻结E01开发分区，新增API/GPU调用为0；质量阶段完成，完整货币成本、在线延迟与独立locked-test确认仍待完成。下一步E05合法单次H1诊断。\n')
    print(json.dumps(dict(report=str(report / 'analysis.md'), note=str(note),
                         policies=len(rows), figure_points=len(points), required_families=len(required)), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=RESULTS_DIR / 'E04')
    parser.add_argument('--report', type=Path, default=REPORT_DIR / 'E04')
    parser.add_argument('--note-date', default='20260909')
    args = parser.parse_args()
    generate(args.source, args.report, args.note_date)
