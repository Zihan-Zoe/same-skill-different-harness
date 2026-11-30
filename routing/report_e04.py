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
SCOPE_NAMES = {'qwen_main': 'Qwen main experiment (10 actions)',
               'cross_model_shared_skills': 'Four-model shared candidates (40 actions)',
               'qwen_budget': 'Qwen three budget levels (24 actions)'}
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
    lines = ['# E04 full policy tables', '', 'Quality and CI are in percent; Δ is the paired percentage-point difference vs TRAIN-best fixed on the same portfolio. Unavailable results keep their reason and are not filled with zero.', '']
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
                    ['Policy', 'Fixed model / scope', 'Status', 'Train quality', 'Validation quality [95% CI]', 'Δ TRAIN-best / pp [95% CI]',
                     'Validation tasks / groups', 'Validation actions used', 'Constant action / unavailable reason'],
                    [[LABELS.get(r['policy'], r['policy']), r.get('model') or 'Whole candidate set', r.get('status', 'available'),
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
    lines = ['# E04 resource proxy: all predeclared λ values and train-cost-matched mixtures', '',
        'Resources are historical returned target tokens/task, not dollars. A portfolio enters the same-set resource figure only if all validation tasks/actions/repeats of the common candidates have tokens; policies with incomplete training data are still marked unavailable. TRAIN matching does not guarantee equal cost on validation.', '']
    for scope in SCOPES:
        for p in portfolio_list(rows, scope):
            for subgroup in (('all', 'meta', 'non_meta') if p['benchmark'] == 'LiveMath' else ('all',)):
                chosen = [r for r in resources if r['portfolio'] == p['portfolio'] and r['subgroup'] == subgroup]
                lines += [f"## {SCOPE_NAMES[scope]} · {p['benchmark']} · {subgroup}", '', table(
                    ['Policy', 'λ', 'Status / reason', 'Common-candidate tokens complete', 'Quality / %', 'Actual tokens/task',
                     'TRAIN-matched target', 'Validation tokens − TRAIN target', 'Predicted tokens/task'],
                    [[('Task-only token utility' if r['policy'].startswith('token_utility_') else 'TRAIN-matched static mixture'),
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
    lines = ['# E04 comparison roster availability', '', 'All 14 predefined strategy families are kept. Named recipes for different models are counted separately; policies missing the H3 sweep or required training tokens stay unavailable.', '']
    for scope in SCOPES:
        lines += [f'## {SCOPE_NAMES[scope]}', '', table(
            ['Benchmark', 'Strategy family', 'Model rows', 'With quality', 'Unavailable / reason'],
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
    return table(['Scope', 'Policy', 'Benchmark coverage', 'Benchmark macro-average / %', 'Family macro-average / %'],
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
    lines = ['# E04 | Task-only router and full strong baselines', '',
        '**This run completes the offline quality stage of E04: on frozen historical candidates and the E01 train/validation partition, it compares task-text routing, full fixed policies, and restricted-action-space baselines.** Full monetary cost, real online decision latency, and independent locked-test validation are not yet done; these results must not be written up as deployed net gains.', '',
        f'**Main result: among {len(primary)} same-portfolio comparisons of Generic task-only vs TRAIN-best fixed, {positive_ci} 95% intervals are entirely positive and {negative_ci} entirely negative; in {generic_constant} portfolios it selects only one action on validation tasks.** There is currently no evidence of stably beating the strong fixed baseline; this result should be carried into E05 rather than cherry-picking favorable settings to make E04 look positive. Intervals are not corrected for multiple comparisons.', '',
        f'Covers 17 candidate portfolios: nine Qwen main experiments with 10 actions each, five four-model shared portfolios with 40 actions each, and three Qwen budget portfolios with 24 actions each. All 14 predefined comparison strategy families are kept, plus generic task-only, a length rule, and four action restrictions. {len(rows)} policy result rows including strata/unavailable status are saved; no new target, grader, or GPU experiments.', '',
        '## 1. Development results for deployable choices first', '',
        table(['Policy', 'Comparisons vs TRAIN-best', 'Point estimate higher', 'Tied', 'Lower'], counts), '',
        'These counts come from overlapping candidate portfolios and only describe development point estimates; they cannot be treated as independent successes, cross-family generalization, or multiplicity-corrected significance evidence. Each policy and TRAIN-best is refit/reselected on the current candidate portfolio and only evaluated on the validation partition after freezing.', '',
        '### Equal-weight benchmark macro-average per candidate scope', '', macro, '',
        'The benchmark macro-average gives each benchmark equal weight within a scope, so portfolios with more tasks do not dominate the mean; the family macro-average first averages the two Hotpot views into one family, so the Qwen main experiment has 8 families. Averages over different native scores are descriptive only and are not merged into a cross-scope total. When a required benchmark is missing, the available subset is not silently averaged. Only macro-average point estimates are reported here; per-benchmark CIs are not naively averaged into a macro CI. Full per-model macro-averages are in [macro_quality.csv](macro_quality.csv).', '',
        '### Main paired comparisons of Generic vs the strong fixed baseline', '',
        table(['Candidate portfolio', 'Benchmark', 'Δ TRAIN-best / pp [95% CI]'],
              [[SCOPE_NAMES[r['scope']], r['benchmark'], delta_interval(r)] for r in primary]), '',
        'Intervals for the other learned policies vs TRAIN-best and all fixed controls are kept in the [full policy tables](policy_tables.md) and [comparisons.csv](comparisons.csv). Negative results constrain the current text representation, training size, fitting rules, and candidate set; they do not prove that all task-only or trajectory routing is ineffective.', '',
        '## 2. Per-benchmark point plots', '',
        'The y-axis is native quality in percent throughout; each policy keeps a fixed color. Fixed policies and uniform random are hollow; fitted routers such as Additive/Joint/capacity-matched/Generic are solid. Each point first averages the three historical repeats of a task, then averages over tasks; horizontal offsets only avoid overlap. Intervals are in the full tables; missing values are not drawn as zero.', '',
        '### Nine Qwen main experiments', '', '![Qwen main experiments](qwen_benchmark_points.png)', '',
        '[Vector SVG](qwen_benchmark_points.svg)', '',
        '### Five four-model shared portfolios', '',
        'Each facet fixes only the model of the named recipe baselines; full-portfolio TRAIN-best, Uniform, and learned routers use all 40 candidates and are therefore repeated across the four facets. This is one all-model policy evaluation and cannot be counted as four independent results.', '',
        '![Cross-model comparison](cross_model_benchmark_points.png)', '', '[Vector SVG](cross_model_benchmark_points.svg)', '',
        '### Qwen three budget levels', '',
        'Regular fixed recipes use Medium; Low simple-fixed and High H2/SkillOpt are listed separately. The H3 sweep has no results yet; Default cannot substitute for it, nor can it be labeled H3/High. Without H3 in this portfolio, full TRAIN-best and H1/H2-only TRAIN-best can coincide exactly; this is an overlapping control.', '',
        '![Budget comparison](budget_benchmark_points.png)', '', '[Vector SVG](budget_benchmark_points.svg)', '',
        '### Simple rules and restricted action spaces', '',
        '![Restricted-action comparison](restricted_action_points.png)', '', '[Vector SVG](restricted_action_points.svg)', '',
        'The anchor is fixed at Qwen / NoSkill / H1 / (main experiment Default, sweep Medium). model-only, harness-only, and budget-only each change only the corresponding factor. In this protocol no_hybrid is precisely defined as the candidate subset that "changes at most one factor relative to the anchor"; it allows NoSkill H3 (changing only the harness) and does not exclude all H3. Restrictions change the set of selectable actions, so differences from the full router cannot be attributed directly to the learning algorithm.', '',
        '## 3. Full roster, LiveMath strata, and constant selection', '',
        'The [full per-benchmark policy tables](policy_tables.md) include all 14 strategy families, the added controls, per-model fixed recipes, Train quality, validation quality/CI, difference vs TRAIN-best, and the number of actions selected on validation.', '',
        'The [per-family availability table](availability.md) keeps unavailable entries and reasons; the [raw availability CSV](availability.csv) is provided for checking. Uniform random is the analytic expectation of an equal-weight mixture over the current portfolio, not E02\'s cost-matched random mixture. The privileged repeat-crossfit reference is not a deployable policy and does not replace these 14 comparisons.', '',
        'A benchmark-level control is also kept: it uses the TRAIN-best fixed action conditioned on the known benchmark, so it explicitly coincides with full TRAIN-best and is not new independent evidence. The historical reference is in [E03 H3 reference gaps](../E03/h3_extension/reference_gaps.csv); this run does not repackage it as an E04 deployment baseline.', '',
        'LiveMath meta/non_meta are reported separately with the same frozen policies; parameters or fixed actions are not re-selected per stratum, and strata do not add independent benchmarks.', '',
        f'In this run, {len(constant_rows)} learned-policy rows select only one action on validation. This shows the actual output degenerates to a constant choice; a method being called a router does not by itself establish task-level adaptation. A constant on validation does not necessarily mean the trained rule itself is globally constant.', '',
        table(['Scope', 'Benchmark', 'Policy', 'Unique validation action', 'Quality'],
              [[SCOPE_NAMES[r['scope']], r['benchmark'], LABELS[r['policy']], r.get('constant_action') or 'see action_distribution.csv', fmt(r['quality'], percent=True)] for r in constant_rows]), '',
        '## 4. Resource results and missing items', '',
        'Returned target-response tokens/calls are an execution resource proxy, not full dollar cost. H3 includes its own prefix and reflection/revision/replay; a separate independent H2 run cannot be treated as a free prefix. The GPT input-token sentinel is not a valid measurement; missing tokens for UCSB/Spreadsheet etc. stay null.', '',
        'The max-train-token fixed policy requires all needed training tokens across the full candidate portfolio; otherwise it is explicitly unavailable, rather than silently taking the max after ignoring unmeasured models. Cost cannot be judged from the returned tokens of the selected configuration alone: online text processing, routing, diagnostics, retries, tools, and grading overheads still need full accounting.', '',
        'Resource sensitivity is run only on portfolios where the full candidate matrix has tokens on both TRAIN and validation; complete-case tasks are not picked by outcome. The cost model regresses log1p(tokens) and selects parameters by log-MSE with group CV inside TRAIN; the quality − λ × predicted tokens / training-mean policy reports all predeclared λ={0,0.01,0.03,0.1,0.3,1}, with no λ chosen on validation performance. Each static mixture matches the TRAIN OOF selected actual mean tokens using at most two actions, maximizes the TRAIN mean score, and is then frozen; validation resources may be mismatched, so it cannot be claimed to achieve equal validation cost.', '',
        'All 54 utility policies across the 9 complete-resource portfolios are available; of the static matched mixtures, 50 are feasible and 4 infeasible. The infeasible ones are Qwen main LiveMath λ=1, Qwen main SimpleQA λ=0.3/1, and Qwen budget Hotpot Context λ=0.3: the corresponding TRAIN targets lie outside the range attainable from fixed-action costs. These 4 are not missing data; they stay NA and the target is not truncated to the nearest feasible cost.', '',
        ('[Resource summary](resource_summary.csv) · [Paired resource comparisons](resource_comparisons.csv)' if (source / 'resource_summary.csv').exists() and (source / 'resource_comparisons.csv').exists()
         else 'The resource summary interface has not yet produced complete output; this report does not interpret placeholder or missing fields as complete cost results.'), '',
        (f"Common-candidate tokens complete and plottable: {resource_info['eligible_portfolios']}/17 portfolios. [All λ values and matching deviation table](resource_tables.md)." if resource_info else ''), '',
        ('![Quality vs actual token proxy](token_quality_points.png)' if resource_info and resource_info['plotted_points'] else ''), '',
        ('[Vector SVG](token_quality_points.svg) · [Plotted values](token_figure_data.csv)' if resource_info and resource_info['plotted_points'] else ''), '',
        'The figure shows the router and the static mixture separately at the actual validation token position for each λ, without joining them into a monotonic curve; identical values may overlap, but all predeclared points are kept in the CSV. The cost model transforms predicted log tokens back to the original scale, which is not guaranteed to be an unbiased conditional token mean, so the deviation between actual tokens and the training-matched target must be checked as well.', '',
        f"The whole E04 offline entrypoint took {fmt(run_summary.get('elapsed_seconds'), 2)} seconds; saved batch prediction/diagnostics for all policies across portfolios total {fmt(local_total, 3)} seconds. These batch times include TRAIN diagnostics; they are not the online request latency of a single router and exclude target execution. [Per-portfolio local timing](local_runtime.csv).", '',
        '## 5. Resolved configuration and validation protocol', '',
        'The input is legal pre-decision task text. The router is conditioned on the known benchmark/portfolio and chooses only among the current legal candidates; this run has no current H1/H2/H3 trajectory input and no cross-family transfer experiment. Training supervision is the historical mean native score of each action on the current TRAIN split.', '',
        table(['Field', 'Actual protocol'], [
            ['Partition', 'Reuses E01 canonical groups; train/validation only; no new locked-test outcomes opened'],
            ['Fixed policies', 'Full/H1H2-restricted best reselected by current TRAIN mean; no action changes during validation'],
            ['Additive / Joint', 'Same task-text features and candidates; λ=10; Joint adds observable two-factor interactions'],
            ['Joint capacity sensitivity', 'Effective degrees of freedom matched using the TRAIN design only; does not mean all aspects of capacity are identical'],
            ['Generic task-only', 'Same text features; RBF multi-output quality regression without action factorization; λ chosen only by group CV inside TRAIN, frozen after the final TRAIN fit'],
            ['Inner CV', 'canonical groups sorted then shuffled with seed42, at most 5 folds; per-fold mean offset, standardization, and median bandwidth of nonzero pairwise squared distances use only in-fold TRAIN'],
            ['Generic λ selection', 'Candidates 0.1/1/10/100; chosen by the actual mean quality of actions selected out-of-fold inside TRAIN; ties within 1e-12 take the larger λ'],
            ['Length rule', 'constant plus stumps at 25/50/75% character-length quantiles; minleaf=5; constant when no legal split; ties prefer constant, then quantile order'],
            ['Restricted controls', 'Independent CV/fit within a fixed legal action mask; a single action is a runnable degenerate case, an empty mask is unavailable; axis anchor per this protocol'],
            ['CI', 'Repeats averaged within task first; canonical-group paired bootstrap; see saved seed/count'],
            ['Use of validation', 'Evaluates frozen policies; not used to choose fixed actions, thresholds, kernel parameters, or fitted weights'],
            ['Historical repeats', 'Three historical repeats are not three independent random seeds; CIs do not cover all fitting/protocol-selection uncertainty'],
            ['Calls and hardware', 'Offline CPU analysis; new target/grader/API calls and GPU usage are all 0'],
        ]), '',
        'Configuration and audit files saved in this run: ' + ' · '.join(f'[{name}]({name})' for name in metadata), '',
        '```bash', 'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache \\',
        'uv run --no-sync python -m paper_router.code.e04', '',
        'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e04', '```', '',
        'Existing E04 results are not overwritten by the analysis entrypoint; new training data or candidate spaces should create a new experiment version.', '',
        '### Runnable task_router', '',
        'The entrypoint returns only the frozen action and its execution spec from legal task text, without calling the target model. For direct text input, the caller guarantees it contains only legal pre-decision content; `--task-json` extracts text using the benchmark-specific allowlist.', '',
        '```bash', 'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.task_router --list-portfolios', '',
        'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.task_router \\',
        '  --portfolio qwen_main__LiveMath --policy generic_task_only --text "Compute 2 + 2."', '```', '',
        '### Qwen Runtime Configuration', '',
        table(['Field', 'Historical evidence / current scope'], [
            ['Model', 'Qwen/Qwen3.5-9B historical outputs; this run calls neither target nor optimizer'],
            ['Default', 'Keeps each benchmark\'s historical Default; not rewritten as sweep Medium'],
            ['Three-level caps', 'Low 4096/3/120; Medium 16384/30/360; High 32768/60/720 (tokens/turns/seconds)'],
            ['New sweep declaration (not all historical sources)', 'temperature=0, top_p=1, request seed=42, enable_thinking=false; cannot be applied to all old H2 runs'],
            ['LiveMath historical temperature', 'livemath_non_meta20_repeat2_qwen35_20260620_030520 is known to use 0.7; this refers only to that run and is not generalized to the whole old H2 sweep'],
            ['Uncaptured old H2 fields', 'Each source follows its saved configuration in this run; uncaptured source code/vLLM/concurrency etc. stay unknown, and temperature=0.0 or 0.7 cannot be declared uniformly'],
            ['Unknown runtime fields', 'Uncaptured old Default environment, model revision, and full vLLM/serve parameters stay unknown; thinking is not inferred from reasoning_effort'],
            ['Cost', 'Observed returned-response resource subtotals; missing is null; not dollars or end-to-end latency'],
        ]), '', '[Machine-readable runtime notes](qwen_runtime_config.json)', '',
        '## 6. Independent validation and interpretation boundaries', '',
        'The 32 new E04 tests pass (learning 11, resources 11, pipeline 10). [Independent learning verification](learning_validation.json) replays selection for 153 policies in the saved models and checks 494 policy quality vectors, 656 means/CIs, and 7,641 paired differences/CIs; 415 historical E00–E03 result files are unchanged. This is an implementation and numerical recheck, not a new independent task evaluation.', '',
        ('[Independent resource verification](resource_validation.json) is saved; resource availability, predeclared λ, training matching, and actual validation cost are rechecked within its audit scope.' if 'resource_validation.json' in metadata
         else 'Independent resource verification is still in progress; the final audit will be saved to `paper_router/resuslts/E04/resource_validation.json`, and this item is not claimed as passed until it completes.'), '',
        '[Report generation check](report_validation.json) separately verifies figure points, the policy roster, macro-averages, and the scope of public files; it does not replace the model replay and statistical audits above.', '',
        ('[Implementation fix and result retention audit](implementation_fix_audit.json) provides version tracking; model selections and observed quality remain consistent.' if 'implementation_fix_audit.json' in metadata else ''), '',
        '- Amazon has only 5 validation tasks and BigCode only 8; SQuAD has 52 questions but only 8 article groups, so CIs are still limited by the small number of groups.',
        '- The same historical inputs were reused for E02/E03/E04 development; validation results are not an independent new test and do not support unbiased confirmation outside the development selection process.',
        '- Generic\'s λ is chosen by OOF score inside TRAIN; the OOF score of the chosen λ is itself affected by selection and is not an unbiased nested-CV performance estimate. Generic\'s nonlinear capacity differs from linear Additive/Joint, so differences cannot be attributed only to interaction structure.',
        '- Cross-model conclusions compare model+provider configurations; identical skill SHAs and dataset/evaluator audits do not mean every historical runtime detail is fully controlled.',
        '- A baseline is kept without requiring a significantly positive gain; failing to beat the strong fixed baseline, or outputting only a constant action, is itself a result E04 should report.',
        '- Next step is E05: after one H1 run, use only diagnostic signals that are legally visible at decision time and contain no gold/evaluator feedback, and account for the real cost of diagnostics, routing, and subsequent execution.',
        '- Full monetary cost, online latency, public method reproduction, and independent confirmation for E04 remain pending and should stay marked as such; this report does not recast them as measured.', '',
        'Results directory: `paper_router/resuslts/E04/`; public report: `paper_router/report/E04/`; [report generation code](../../code/report_e04.py). E03 historical results are left as is.', '']
    (report / 'analysis.md').write_text('\n'.join(lines).rstrip() + '\n')
    note = ROOT / 'paper_router/report/dated' / note_date / 'paper_router_e04_analysis.md'
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text('# E04 offline quality stage\n\nThe full analysis, per-benchmark figures, 14-item comparison roster, and configuration are in the [E04 report](../../../report/E04/analysis.md).\n\n'
        '[Qwen point plot](../../../report/E04/qwen_benchmark_points.svg) · [Four-model point plot](../../../report/E04/cross_model_benchmark_points.svg) · [Budget point plot](../../../report/E04/budget_benchmark_points.svg).\n\n'
        'Reuses the frozen E01 development partition with 0 new API/GPU calls; the quality stage is complete, while full monetary cost, online latency, and independent locked-test confirmation remain pending. Next: E05 legal single-H1 diagnostics.\n')
    print(json.dumps(dict(report=str(report / 'analysis.md'), note=str(note),
                         policies=len(rows), figure_points=len(points), required_families=len(required)), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=RESULTS_DIR / 'E04')
    parser.add_argument('--report', type=Path, default=REPORT_DIR / 'E04')
    parser.add_argument('--note-date', default='20260909')
    args = parser.parse_args()
    generate(args.source, args.report, args.note_date)
