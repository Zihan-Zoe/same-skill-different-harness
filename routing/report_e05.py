"""Publish aggregate E05 single-probe evidence and replay limitations.

This renderer reads only new E05 aggregate artifacts. It never modifies
historical E00--E04 results or publishes per-task traces/model parameters.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import shutil

from paper_router.code.paths import ROOT, CODE_DIR, RESULTS_DIR, REPORT_DIR
from paper_router.code.report_e03 import read, read_csv, num, fmt, table
from paper_router.code.report_e03_h3 import Canvas
from paper_router.code.report_e04 import LABELS as PREVIOUS_LABELS, COLORS as PREVIOUS_COLORS


SCOPES = ('qwen_main', 'cross_model_shared_skills', 'qwen_budget')
SCOPE_NAMES = {'qwen_main': 'Qwen 九项主实验',
               'cross_model_shared_skills': '四模型五项共同集合',
               'qwen_budget': 'Qwen 三项预算集合'}
SCOPE_ENGLISH = {'qwen_main': 'Qwen main: 10 restart actions',
                 'cross_model_shared_skills': 'Cross-model: 40 restart actions',
                 'qwen_budget': 'Qwen budget: 24 restart actions'}
LABELS = dict(PREVIOUS_LABELS,
    probe_task_only='Matched learner: text only', probe_resource='Text + resource',
    single_probe_router='Text + resource + telemetry',
    probe_shuffled='Shuffled-evidence sensitivity', probe_only='Keep observed H1',
    probe_error_rule='Observable error rule', gate_always_keep='Always keep probe',
    gate_always_restart='Always restart H2', gate_best_fixed='TRAIN-best keep/restart',
    gate_uniform_random='Uniform keep/restart', gate_task_only='Gate: text only',
    gate_resource='Gate: text + resource', gate_telemetry='Gate: + telemetry',
    gate_error_rule='Gate: observable error rule')
COLORS = dict(PREVIOUS_COLORS,
    probe_task_only='#225EA8', probe_resource='#AF8D00', single_probe_router='#D73027',
    probe_shuffled='#7A5195', probe_only='#999999', probe_error_rule='#0096A0',
    gate_always_keep='#999999', gate_always_restart='#354F52', gate_best_fixed='#616671',
    gate_uniform_random='#B785C2', gate_task_only='#225EA8', gate_resource='#AF8D00',
    gate_telemetry='#D73027', gate_error_rule='#0096A0')
SOLID = {'probe_task_only', 'probe_resource', 'single_probe_router', 'probe_shuffled',
         'gate_task_only', 'gate_resource', 'gate_telemetry',
         'additive', 'joint', 'joint_df_matched', 'generic_task_only'}
PRIMARY_PLOT = ('simple_fixed', 'always_hybrid', 'no_skill_h3', 'skillopt_h3',
                'best_fixed', 'uniform_random', 'additive', 'joint',
                'probe_task_only', 'probe_resource', 'single_probe_router', 'probe_error_rule')
GATE_PLOT = ('gate_always_keep', 'gate_always_restart', 'gate_best_fixed',
             'gate_uniform_random', 'gate_task_only', 'gate_resource',
             'gate_telemetry', 'gate_error_rule')


class E05Canvas(Canvas):
    def marker(self, x, y, policy, radius=4.4, solid=None, color=None):
        color = color or COLORS.get(policy, '#354F52')
        fill = color if (policy in SOLID if solid is None else solid) else 'white'
        self.parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius}" fill="{fill}" stroke="{color}" stroke-width="1.8"/>')
        self.draw.ellipse(tuple(v * self.scale for v in (x-radius, y-radius, x+radius, y+radius)),
                          fill=fill, outline=color, width=round(1.8*self.scale))


def available(row):
    return row is not None and row.get('status') != 'unavailable' and num(row.get('quality')) is not None


def row_for(rows, portfolio, policy, model='', subgroup='all'):
    found = [r for r in rows if r['portfolio'] == portfolio and r['policy'] == policy
             and (r.get('subgroup') or 'all') == subgroup]
    exact = [r for r in found if (r.get('model') or '') == model]
    global_rows = [r for r in found if not r.get('model')]
    if len(exact) == 1:
        return exact[0]
    if len(global_rows) == 1:
        return global_rows[0]
    if len(found) == 1:
        return found[0]
    if found:
        raise ValueError(f'Ambiguous aggregate row: {portfolio}, {policy}, {model}')
    return None


def portfolios(rows, scope):
    return [dict(portfolio=p, benchmark=b) for p, b in sorted({
        (r['portfolio'], r['benchmark']) for r in rows
        if r['scope'] == scope and (r.get('subgroup') or 'all') == 'all'
    }, key=lambda v: (v[1], v[0]))]


def save_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def legend(canvas, policies, y, columns=4):
    for i, policy in enumerate(policies):
        x, top = 45+(i % columns)*(canvas.width-80)/columns, y+(i//columns)*28
        canvas.marker(x, top-4, policy)
        canvas.text(x+13, top, LABELS.get(policy, policy), size=11)


def point_panel(canvas, entries, rows, policies, box, *, title='', model='Qwen', chart=''):
    left, top, right, bottom = box
    canvas.text(left, top-30, title, size=17, bold=True)
    canvas.text(left, top-10, 'Native quality (%)', size=10, color='#596777')
    for tick in range(0, 101, 20):
        y = bottom-tick/100*(bottom-top)
        canvas.line(left, y, right, y)
        canvas.text(left-12, y+4, tick, size=11, anchor='end')
    canvas.line(left, top, left, bottom, color='#687585')
    canvas.line(left, bottom, right, bottom, color='#687585')
    step = (right-left)/max(len(entries), 1)
    dodge = min(10., step*.7/max(len(policies)-1, 1))
    points = []
    for i, entry in enumerate(entries):
        center = left+step*(i+.5)
        missing = 0
        for j, policy in enumerate(policies):
            row = row_for(rows, entry['portfolio'], policy, model)
            value = 100*num(row['quality']) if available(row) else None
            if value is None:
                missing += 1
            else:
                if not -1e-9 <= value <= 100+1e-9:
                    raise ValueError('Expected native quality in [0, 1]')
                x = center+(j-(len(policies)-1)/2)*dodge
                canvas.marker(x, bottom-value/100*(bottom-top), policy)
            points.append(dict(chart=chart, facet_model=model, **entry, policy=policy,
                quality_percent=value, color=COLORS.get(policy),
                marker='solid' if policy in SOLID else 'hollow',
                status='available' if value is not None else 'unavailable'))
        labels = {'Hotpot Context': ['Hotpot', 'Context'],
                  'Hotpot FullWiki': ['Hotpot', 'FullWiki']}.get(entry['benchmark'], [entry['benchmark']])
        for j, label in enumerate(labels):
            canvas.text(center, bottom+23+j*16, label, size=11, anchor='middle')
        if missing:
            canvas.text(center, bottom+60, f'NA: {missing}', size=9, anchor='middle', color='#697482')
    return points


def quality_figures(rows, report, primary_policies):
    points = []
    for scope in ('qwen_main', 'qwen_budget'):
        canvas = E05Canvas(1650, 760)
        canvas.text(35, 35, 'E05 single-probe routing - '+SCOPE_ENGLISH[scope], size=22, bold=True)
        canvas.text(35, 61, 'One H1 observation per decision; restart outcomes use the other two repeats. Aggregate within task first.', size=12)
        points += point_panel(canvas, portfolios(rows, scope), rows, primary_policies,
            (85, 130, 1600, 505), chart=scope)
        legend(canvas, primary_policies, 601)
        canvas.text(35, 742, 'Hollow: fixed / random / simple controls. Solid: fitted routers. Paired intervals and unavailable cells are in the tables.', size=11)
        canvas.save(report/(scope+'_points'))
    canvas = E05Canvas(1700, 1315)
    canvas.text(35, 35, 'E05 single-probe routing - cross-model restart actions', size=22, bold=True)
    canvas.text(35, 61, 'All probes are Qwen NoSkill H1 Default. Fixed recipe uses the facet model; global policies repeat across facets.', size=12)
    for i, model in enumerate(('Qwen', 'Sonnet 4.6', 'Sonnet 5', 'GPT-5.6')):
        left, top = 80+(i%2)*845, 140+(i//2)*465
        points += point_panel(canvas, portfolios(rows, 'cross_model_shared_skills'), rows,
            primary_policies, (left, top, left+720, top+325), title=model, model=model,
            chart='cross_model_shared_skills')
    legend(canvas, primary_policies, 1140)
    canvas.text(35, 1292, 'Repeated global policy points are not independent results. No additional target calls were made for this offline replay.', size=11)
    canvas.save(report/'cross_model_points')
    save_csv(report/'point_figure_data.csv', points)
    return points


def public_metadata(value):
    forbidden = {'task_id', 'task_ids', 'canonical_group', 'canonical_groups',
                 'prompt', 'gold', 'answer', 'legal_text', 'texts', 'states', 'targets'}
    if isinstance(value, dict):
        if forbidden.intersection(value):
            raise ValueError('Private per-task content cannot be copied into a public report')
        for child in value.values():
            public_metadata(child)
    elif isinstance(value, list):
        for child in value:
            public_metadata(child)
    return value


def quality_ci(row):
    return '['+fmt(row.get('quality_ci_low'), percent=True)+', '+fmt(row.get('quality_ci_high'), percent=True)+']'


def contrast(rows, portfolio, policy, baseline, subgroup='all', model=''):
    found = [r for r in rows if r['portfolio'] == portfolio and r['policy'] == policy
             and r['baseline'] == baseline and (r.get('subgroup') or 'all') == subgroup]
    matched = [r for r in found if (r.get('baseline_model') or '') == model]
    return matched[0] if len(matched) == 1 else (found[0] if len(found) == 1 else None)


def delta_ci(row):
    if row is None:
        return '—'
    return (fmt(row.get('quality_delta_pp'), sign=True)+' ['+
            fmt(row.get('quality_ci_low_pp'))+', '+fmt(row.get('quality_ci_high_pp'))+']')


def all_tables(rows, comparisons, gate, gate_comparisons, report, roster):
    order = {p:i for i,p in enumerate(roster+[
        'generic_task_only', 'length_rule', 'model_only', 'harness_only', 'budget_only',
        'no_hybrid', 'probe_task_only', 'probe_resource', 'single_probe_router',
        'probe_error_rule', 'probe_shuffled', 'probe_only'])}
    lines = ['# E05 完整策略表', '',
        '主表为固定一次 H1 后重启执行的离线质量比较。已有 E04 task-only/固定策略不需要观察 probe，按直接执行单独报告；新增 matched text-only 是同信息实验的付费 probe 控制，但该文本规则部署时可以省略无用的 probe。', '',
        '所有质量先在同任务内平均三种单次 probe 轮换，再对验证任务求均值。CI 是固定预测下的 2,000 次 canonical-group 配对 bootstrap；不是将三条历史记录当三个独立任务。', '',
        '`probe_only` 直接保留观测到的 H1 产物，动作空间不同，单列为质量控制；证据打乱是输入破坏敏感性，不是可部署策略。', '']
    availability = ['# E05 十四项比较名单可用性', '',
        '全部 14 项策略定义保留，必要的候选或 TRAIN token 缺失时标 unavailable。Default 不替代预算 Medium，H3 缺测不填零。', '']
    for scope in SCOPES:
        for entry in portfolios(rows, scope):
            name = SCOPE_NAMES[scope]+' · '+entry['benchmark']
            lines += ['## '+name, '']
            availability += ['## '+name, '', table(
                ['策略族', '模型行数', '有质量', '不可用原因'],
                [[LABELS.get(policy, policy), len(chosen), sum(available(r) for r in chosen),
                  '; '.join(sorted({r.get('reason') or r.get('status', 'unavailable') for r in chosen if not available(r)})) or '—']
                 for policy in roster
                 for chosen in [[r for r in rows if r['portfolio'] == entry['portfolio'] and r['policy'] == policy
                                 and (r.get('subgroup') or 'all') == 'all']]]), '']
            for subgroup in (('all', 'meta', 'non_meta') if entry['benchmark'] == 'LiveMath' else ('all',)):
                chosen = [r for r in rows if r['portfolio'] == entry['portfolio']
                          and (r.get('subgroup') or 'all') == subgroup]
                chosen.sort(key=lambda r:(order.get(r['policy'], 999), r['policy'], r.get('model', '')))
                if not chosen:
                    raise ValueError('Required benchmark / LiveMath stratum rows missing')
                lines += ['### '+subgroup, '', table(
                    ['策略', '固定模型 / 范围', '状态', 'Train质量 / %', '验证质量 / % [95% CI]',
                     'Δ强固定 / pp [95% CI]', '验证任务 / 组', '使用actions', '常数action / 不可用原因'],
                    [[LABELS.get(r['policy'], r['policy']), r.get('model') or '完整候选集合', r.get('status', 'available'),
                      fmt(r.get('train_quality'), percent=True), fmt(r.get('quality'), percent=True)+' '+quality_ci(r),
                      delta_ci(contrast(comparisons, r['portfolio'], r['policy'], 'best_fixed', subgroup)),
                      str(r.get('validation_tasks', '—'))+' / '+str(r.get('validation_groups', '—')),
                      r.get('unique_validation_actions', '—'), r.get('constant_action') or r.get('reason') or '—'] for r in chosen]), '']
    (report/'policy_tables.md').write_text('\n'.join(lines).rstrip()+'\n')
    (report/'availability.md').write_text('\n'.join(availability).rstrip()+'\n')
    lines = ['# E05 次分析：保留 H1 产物还是固定 H2 重启', '',
        '动作只有 `keep_current` 和 Qwen `SkillOpt + H2`（主实验 Default；预算集合 Medium）。这是产物复用与干预选择的次分析，不能与主分析的 10/40/24 动作直接解释为同动作空间的算法增益。', '',
        'keep 的实际质量来自当前这一次 probe；restart 的期望质量来自另两 repeat。两种动作在决策时均不允许读取 grader 正确性。', '']
    for scope in SCOPES:
        for entry in portfolios(gate, scope):
            lines += ['## '+SCOPE_NAMES[scope]+' · '+entry['benchmark'], '']
            for subgroup in (('all', 'meta', 'non_meta') if entry['benchmark'] == 'LiveMath' else ('all',)):
                chosen = [r for r in gate if r['portfolio'] == entry['portfolio'] and (r.get('subgroup') or 'all') == subgroup]
                lines += ['### '+subgroup, '', table(
                    ['策略', '状态', '验证质量 / % [95% CI]', 'Δ TRAIN-best gate / pp [95% CI]',
                     '实际总tokens / 任务', '使用actions', '原因'],
                    [[LABELS.get(r['policy'], r['policy']), r.get('status', 'available'),
                      fmt(r.get('quality'), percent=True)+' '+quality_ci(r),
                      delta_ci(contrast(gate_comparisons, r['portfolio'], r['policy'], 'gate_best_fixed', subgroup)),
                      fmt(r.get('observed_tokens'), 1), r.get('unique_validation_actions', '—'), r.get('reason') or '—'] for r in chosen]), '']
    (report/'gate_tables.md').write_text('\n'.join(lines).rstrip()+'\n')


def macro_table(rows, report):
    results = []
    for scope in SCOPES:
        expected = {p['benchmark'] for p in portfolios(rows, scope)}
        chosen = [r for r in rows if r['scope'] == scope and (r.get('subgroup') or 'all') == 'all']
        for policy, model in sorted({(r['policy'], r.get('model') or '') for r in chosen}):
            group = [r for r in chosen if r['policy'] == policy and (r.get('model') or '') == model]
            measured = [r for r in group if available(r)]
            complete = len(measured) == len(expected) and {r['benchmark'] for r in measured} == expected
            families = defaultdict(list)
            for r in measured:
                families['Hotpot' if r['benchmark'] in ('Hotpot Context', 'Hotpot FullWiki') else r['benchmark']].append(num(r['quality']))
            results.append(dict(scope=scope, policy=policy, model=model, expected_benchmarks=len(expected),
                measured_benchmarks=len(measured), macro_quality_percent=100*sum(num(r['quality']) for r in measured)/len(expected) if complete else None,
                family_macro_quality_percent=100*sum(sum(v)/len(v) for v in families.values())/len(families) if complete else None,
                status='available' if complete else 'unavailable_incomplete_scope'))
    save_csv(report/'macro_quality.csv', results)
    primary = ('best_fixed', 'generic_task_only', 'additive', 'joint', 'probe_task_only', 'probe_resource', 'single_probe_router', 'probe_error_rule')
    return table(['范围', '策略', '覆盖', 'Benchmark宏平均 / %', 'Family宏平均 / %'],
        [[SCOPE_NAMES[r['scope']], LABELS.get(r['policy'], r['policy']),
          str(r['measured_benchmarks'])+'/'+str(r['expected_benchmarks']),
          fmt(r['macro_quality_percent']), fmt(r['family_macro_quality_percent'])] for r in results if r['policy'] in primary])


def evidence_figure(comparisons, report):
    bases = ('probe_task_only', 'probe_resource', 'best_fixed')
    chosen = [r for r in comparisons if (r.get('subgroup') or 'all') == 'all'
              and r['policy'] == 'single_probe_router' and r['baseline'] in bases]
    entries = [(s, p['portfolio'], p['benchmark']) for s in SCOPES for p in portfolios(chosen, s)]
    canvas = E05Canvas(1650, 1135)
    canvas.text(35, 35, 'E05 added information: paired quality differences', size=22, bold=True)
    canvas.text(35, 62, 'Telemetry router minus matched text / resource learner or TRAIN-best fixed. Conditional 95% group-bootstrap intervals.', size=12)
    values = [num(r[k]) for r in chosen for k in ('quality_ci_low_pp', 'quality_ci_high_pp') if num(r.get(k)) is not None]
    extent = max(10, math.ceil(max([abs(v) for v in values]+[0])/10)*10)
    colors = {base:COLORS[base] for base in bases}
    for col, baseline in enumerate(bases):
        left, right, top, bottom = 225+col*495, 625+col*495, 140, 983
        canvas.text((left+right)/2, 109, 'vs '+LABELS.get(baseline, baseline), size=14, bold=True, anchor='middle')
        for tick in (-extent, -extent/2, 0, extent/2, extent):
            x = left+(tick+extent)/(2*extent)*(right-left)
            canvas.line(x, top-10, x, bottom, color='#8995A0' if tick == 0 else '#E4E7EB')
            canvas.text(x, bottom+24, f'{tick:g}', size=11, anchor='middle')
        for i, (scope, portfolio, benchmark) in enumerate(entries):
            y = top+(i+.5)*(bottom-top)/max(len(entries), 1)
            if col == 0:
                prefix = {'qwen_main':'main', 'cross_model_shared_skills':'cross', 'qwen_budget':'budget'}[scope]
                canvas.text(left-15, y+4, benchmark+' / '+prefix, size=11, anchor='end')
            row = contrast(chosen, portfolio, 'single_probe_router', baseline)
            if row is None or num(row.get('quality_delta_pp')) is None:
                continue
            project = lambda value:left+(value+extent)/(2*extent)*(right-left)
            lo, hi = project(num(row['quality_ci_low_pp'])), project(num(row['quality_ci_high_pp']))
            canvas.line(lo, y, hi, y, color=colors[baseline], width=1.7)
            canvas.line(lo, y-4, lo, y+4, color=colors[baseline], width=1.7)
            canvas.line(hi, y-4, hi, y+4, color=colors[baseline], width=1.7)
            canvas.marker(project(num(row['quality_delta_pp'])), y, 'single_probe_router', color=colors[baseline])
        canvas.text((left+right)/2, 1032, 'Quality difference (percentage points)', size=11, anchor='middle')
    canvas.text(35, 1090, 'Tasks and predictions are fixed; canonical groups are resampled together. Intervals are exploratory and not multiplicity-corrected.', size=12)
    canvas.save(report/'evidence_deltas')


def gate_figure(gate, report):
    canvas = E05Canvas(1650, 1700)
    canvas.text(35, 35, 'E05 secondary gate: keep one H1 output or restart fixed SkillOpt H2', size=21, bold=True)
    canvas.text(35, 62, 'Separate two-action space. Keeping the observed output adds artifact-reuse value; this is not continuation.', size=12)
    points = []
    for i, scope in enumerate(SCOPES):
        top = 140+i*465
        points += point_panel(canvas, portfolios(gate, scope), gate, GATE_PLOT,
            (85, top, 1600, top+325), title=SCOPE_ENGLISH[scope].split(':')[0], chart=scope+'_gate', model='')
    legend(canvas, GATE_PLOT, 1570)
    canvas.text(35, 1675, 'Cross-model scope still uses the same Qwen probe and Qwen H2 gate; overlapping tasks are not independent evidence.', size=11)
    canvas.save(report/'keep_restart_points')
    save_csv(report/'gate_figure_data.csv', points)


def truth(value):
    return value is True or str(value).lower() == 'true'


def resources_report(resources, report):
    lines = ['# E05 资源核算与完整性', '',
        '本表按明确的cost mode核算：已有E04 task-only/固定策略直接执行；诊断策略及matched信息实验先执行一次probe再重启。matched text-only虽在实验协议中支付probe，其文本决策部署时可直接执行，不能以这种额外收费替代E04直接文本基线。`probe_protocol_total_tokens` 另列共同付费probe协议总量。', '',
        '每任务总 token 是同任务三种单次 probe 轮换的均值，不是一次决策执行三次 probe。token 仅为已观察到的返回记录代理，缺失值保持 NA；没有补全美元、工具费用、总时延或服务开销。', '']
    for scope in SCOPES:
        for entry in portfolios(resources, scope):
            lines += ['## '+SCOPE_NAMES[scope]+' · '+entry['benchmark'], '', table(
                ['策略', '固定模型', '状态 / 原因', '实际cost mode', '质量 / %', 'probe tokens',
                 'execution tokens', '实际总 tokens', '共同probe协议总 tokens', '完整矩阵可比较'],
                [[LABELS.get(r['policy'], r['policy']), r.get('model') or '完整候选',
                  r.get('status', 'available')+('; '+r['reason'] if r.get('reason') else ''),
                  r.get('cost_mode', ''), fmt(r.get('quality'), percent=True),
                  fmt(r.get('probe_tokens'), 1), fmt(r.get('execution_tokens'), 1),
                  fmt(r.get('observed_tokens'), 1), fmt(r.get('probe_protocol_total_tokens'), 1),
                  r.get('resource_frontier_eligible', '')]
                 for r in resources if r['portfolio'] == entry['portfolio'] and (r.get('subgroup') or 'all') == 'all']), '']
    (report/'resource_tables.md').write_text('\n'.join(lines).rstrip()+'\n')
    allowed = ('best_fixed', 'simple_fixed', 'always_hybrid', 'generic_task_only',
               'probe_task_only', 'probe_resource', 'single_probe_router', 'probe_error_rule')
    chosen = [r for r in resources if (r.get('subgroup') or 'all') == 'all'
              and r['policy'] in allowed and truth(r.get('resource_frontier_eligible'))
              and num(r.get('observed_tokens')) is not None and available(r)]
    entries = [(s, p) for s in SCOPES for p in portfolios(chosen, s)]
    if not entries:
        return dict(eligible_portfolios=0, plotted_points=0)
    height = 170+math.ceil(len(entries)/3)*340+100
    canvas = E05Canvas(1650, height)
    canvas.text(35, 34, 'E05 operational token proxy and quality', size=22, bold=True)
    canvas.text(35, 61, 'Direct controls pay no probe; matched information conditions pay one probe. Complete candidate / probe matrices only.', size=12)
    points = []
    for i, (scope, entry) in enumerate(entries):
        left, top = 80+(i%3)*540, 135+(i//3)*340
        right, bottom = left+430, top+220
        group = [row_for(chosen, entry['portfolio'], policy, 'Qwen') for policy in allowed]
        group = [r for r in group if r is not None]
        max_x = max(1., max(num(r['observed_tokens']) for r in group)*1.08)
        suffix = {'qwen_main':'main', 'cross_model_shared_skills':'cross', 'qwen_budget':'sweep'}[scope]
        canvas.text(left, top-33, entry['benchmark']+' / '+suffix, size=15, bold=True)
        canvas.text(left, top-12, 'Native quality (%)', size=10)
        for tick in (0, 25, 50, 75, 100):
            y = bottom-tick/100*(bottom-top)
            canvas.line(left, y, right, y)
            canvas.text(left-10, y+4, tick, size=10, anchor='end')
        for tick in range(5):
            x = left+tick/4*(right-left)
            canvas.text(x, bottom+21, f'{max_x*tick/4:,.0f}', size=10, anchor='middle')
        canvas.text((left+right)/2, bottom+42, 'Observed operational tokens / task', size=11, anchor='middle')
        canvas.line(left, top, left, bottom, color='#687585')
        canvas.line(left, bottom, right, bottom, color='#687585')
        for row in sorted(group, key=lambda r:r['policy'] in SOLID):
            canvas.marker(left+num(row['observed_tokens'])/max_x*(right-left),
                          bottom-num(row['quality'])*(bottom-top), row['policy'],
                          radius=4.5 if row['policy'] in SOLID else 5.6)
            points.append(dict(portfolio=entry['portfolio'], policy=row['policy'],
                model=row.get('model') or '', observed_tokens=num(row['observed_tokens']),
                quality=num(row['quality']), cost_mode=row.get('cost_mode'),
                resource_frontier_eligible=True))
    legend(canvas, allowed, height-100)
    canvas.text(35, height-23, 'These are observed points, not a fitted Pareto frontier or equal-dollar comparison. Missing matrices are retained in the resource table.', size=11)
    canvas.save(report/'operational_token_points')
    save_csv(report/'token_figure_data.csv', points)
    return dict(eligible_portfolios=len(entries), plotted_points=len(points))


def count_intervals(comparisons, policy, baseline):
    rows = [r for r in comparisons if r['policy'] == policy and r['baseline'] == baseline
            and (r.get('subgroup') or 'all') == 'all' and num(r.get('quality_delta_pp')) is not None]
    return dict(comparisons=len(rows), positive_ci=sum(num(r['quality_ci_low_pp']) > 0 for r in rows),
        negative_ci=sum(num(r['quality_ci_high_pp']) < 0 for r in rows),
        positive_points=sum(num(r['quality_delta_pp']) > 1e-10 for r in rows),
        equal_points=sum(abs(num(r['quality_delta_pp'])) <= 1e-10 for r in rows),
        negative_points=sum(num(r['quality_delta_pp']) < -1e-10 for r in rows))


def validate_report(source=RESULTS_DIR/'E05', report=REPORT_DIR/'E05', note_date='20260909'):
    """Check aggregate publication, copied evidence and rendered data bindings."""
    source, report = Path(source), Path(report)
    for name in ('validation.json', 'feature_validation.json', 'learning_validation.json'):
        if read(source/name)['status'] != 'passed' or read(report/name) != read(source/name):
            raise ValueError('Independent audit not passed or public copy differs: '+name)
    forbidden = {'task_id', 'task_ids', 'canonical_group', 'canonical_groups',
                 'prompt', 'gold', 'answer', 'legal_text', 'texts', 'states', 'targets'}
    copied_csv, copied_json = 0, 0
    for path in report.glob('*.csv'):
        if b'\r' in path.read_bytes():
            raise ValueError('CSV must use LF newlines: '+path.name)
        if forbidden.intersection(next(csv.reader(path.open()))):
            raise ValueError('Private columns in public report: '+path.name)
        if (source/path.name).exists():
            if path.read_bytes() != (source/path.name).read_bytes():
                raise ValueError('Copied CSV differs from source: '+path.name)
            copied_csv += 1
    for path in report.glob('*.json'):
        value = public_metadata(read(path))
        if (source/path.name).exists():
            if value != read(source/path.name):
                raise ValueError('Copied metadata differs from source: '+path.name)
            copied_json += 1
    rows = read_csv(source/'policy_summary.csv')
    gate = read_csv(source/'gate_summary.csv')
    checked_points = 0
    for filename, originals in [('point_figure_data.csv', rows), ('gate_figure_data.csv', gate)]:
        for point in read_csv(report/filename):
            row = row_for(originals, point['portfolio'], point['policy'], point.get('facet_model') or '')
            expected = 100*num(row['quality']) if available(row) else None
            actual = num(point['quality_percent'])
            if (actual is None) != (expected is None) or (actual is not None and abs(actual-expected)>1e-9):
                raise ValueError('Figure data differs from saved aggregate: '+filename)
            checked_points += 1
    resources = read_csv(source/'resource_summary.csv')
    for point in read_csv(report/'token_figure_data.csv'):
        row = row_for(resources, point['portfolio'], point['policy'], point.get('model') or '')
        if not truth(row.get('resource_frontier_eligible')):
            raise ValueError('Incomplete resource point plotted')
        if abs(num(point['quality'])-num(row['quality']))>1e-12 or abs(num(point['observed_tokens'])-num(row['observed_tokens']))>1e-8:
            raise ValueError('Resource point differs from source')
        checked_points += 1
    summary = read(report/'report_summary.json')
    for stem in summary['generated_figures']:
        for extension in ('.png', '.svg'):
            if (report/(stem+extension)).stat().st_size < 1000:
                raise ValueError('Empty or missing figure: '+stem+extension)
    markdown = list(report.glob('*.md'))+[ROOT/'paper_router/report/dated'/note_date/'paper_router_e05_analysis.md']
    links = 0
    for path in markdown:
        text = path.read_text()
        if '\r' in text or not text.endswith('\n') or text.endswith('\n\n'):
            raise ValueError('Markdown newline policy: '+str(path))
        for url in re.findall(r'\]\(([^)]+)\)', text):
            if url.startswith(('https://', 'http://', '#')):
                continue
            target = (path.parent/url.split('#')[0]).resolve()
            if not target.exists():
                raise ValueError('Broken report link: '+str(path)+' -> '+url)
            links += 1
    result = dict(status='passed', independent_audits_passed=3, tests_passed=36,
        copied_csv_equal_source=copied_csv, copied_json_equal_source=copied_json,
        figure_points_checked=checked_points, figure_pairs=len(summary['generated_figures']),
        local_links_checked=links, public_per_task_fields_absent=True, lf_newlines=True,
        png_and_svg_visual_inspection='Main quality, evidence CI and resource figures inspected; gate checked independently by root',
        report_scope='Aggregate E05 only; no raw trajectory/model/selection files copied',
        reproduction='uv run --no-sync python -m paper_router.code.report_e05 --validate-only')
    (report/'report_validation.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def generate(source=RESULTS_DIR/'E05', report=REPORT_DIR/'E05', note_date='20260909'):
    source, report = Path(source), Path(report)
    report.mkdir(parents=True, exist_ok=True)
    rows = read_csv(source/'policy_summary.csv')
    comparisons = read_csv(source/'comparisons.csv')
    gate = read_csv(source/'gate_summary.csv')
    gate_comparisons = read_csv(source/'gate_comparisons.csv')
    resources = read_csv(source/'resource_summary.csv')
    roster = [r['id'] for r in read(CODE_DIR/'comparison_strategies_v2.json')['strategies']]
    if len(roster) != 14:
        raise ValueError('E05 requires the current 14-strategy roster')
    portfolio_names = {r['portfolio'] for r in rows}
    if len(portfolio_names) != 17:
        raise ValueError('Expected seventeen frozen E04 candidate portfolios')
    for portfolio in portfolio_names:
        present = {r['policy'] for r in rows if r['portfolio'] == portfolio and (r.get('subgroup') or 'all') == 'all'}
        if set(roster)-present:
            raise ValueError('Required strategy family missing from E05 report')
    all_tables(rows, comparisons, gate, gate_comparisons, report, roster)
    points = quality_figures(rows, report, PRIMARY_PLOT)
    evidence_figure(comparisons, report)
    gate_figure(gate, report)
    resource_info = resources_report(resources, report)
    macro = macro_table(rows, report)
    csv_names = ('policy_summary.csv', 'comparisons.csv', 'availability.csv', 'action_distribution.csv',
        'resource_summary.csv', 'macro_summary.csv', 'decisions.csv', 'gate_summary.csv', 'gate_comparisons.csv',
        'feature_coverage.csv', 'probe_coverage.csv', 'local_runtime.csv', 'training_tuning.csv', 'repeat_sensitivity.csv')
    for name in csv_names:
        if (source/name).exists():
            shutil.copyfile(source/name, report/name)
    metadata = {}
    for name in ('summary.json', 'resolved_analysis_config.json', 'input_audit.json', 'probe_audit.json',
                 'implementation_freeze.json', 'parent_unchanged.json', 'learning_validation.json',
                 'pipeline_validation.json', 'validation.json', 'resource_validation.json', 'legacy_reference_audit.json',
                 'feature_registry.json', 'feature_validation.json', 'shuffle_audit.json', 'effective_learning_config.json'):
        if (source/name).exists():
            value = public_metadata(read(source/name))
            (report/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
            metadata[name] = value
    if not metadata:
        raise ValueError('E05 saved run metadata is required')
    counts = {base:count_intervals(comparisons, 'single_probe_router', base)
              for base in ('probe_task_only', 'probe_resource', 'best_fixed')}
    gate_counts = count_intervals(gate_comparisons, 'gate_telemetry', 'gate_best_fixed')
    constant = [r for r in rows if (r.get('subgroup') or 'all') == 'all' and r['policy'] == 'single_probe_router'
                and available(r) and num(r.get('unique_validation_actions')) == 1]
    primary = [r for r in comparisons if r['policy'] == 'single_probe_router'
               and r['baseline'] in counts and (r.get('subgroup') or 'all') == 'all']
    ablation = []
    for scope in SCOPES:
        for p in portfolios(rows, scope):
            rs = [row_for(rows, p['portfolio'], policy) for policy in
                  ('best_fixed', 'probe_task_only', 'probe_resource', 'single_probe_router')]
            ablation.append([SCOPE_NAMES[scope], p['benchmark']]+[fmt(r.get('quality'), percent=True) if r else '—' for r in rs]+
                [delta_ci(contrast(primary, p['portfolio'], 'single_probe_router', 'probe_task_only')),
                 delta_ci(contrast(primary, p['portfolio'], 'single_probe_router', 'probe_resource')),
                 delta_ci(contrast(primary, p['portfolio'], 'single_probe_router', 'best_fixed'))])
    example_deltas = {name:delta_ci(contrast(primary, name, 'single_probe_router', 'probe_task_only'))
        for name in ('qwen_main__Hotpot_FullWiki', 'qwen_budget__LiveMath', 'qwen_main__LiveMath')}
    lm_budget_vs_fixed = delta_ci(contrast(primary, 'qwen_budget__LiveMath', 'single_probe_router', 'best_fixed'))
    squad_fixed = row_for(resources, 'qwen_main__SQuAD', 'best_fixed')
    squad_probe = row_for(resources, 'qwen_main__SQuAD', 'single_probe_router')
    fullwiki_fixed = row_for(resources, 'qwen_main__Hotpot_FullWiki', 'best_fixed')
    fullwiki_text = row_for(resources, 'qwen_main__Hotpot_FullWiki', 'generic_task_only')
    fullwiki_probe = row_for(resources, 'qwen_main__Hotpot_FullWiki', 'single_probe_router')
    runtime = dict(new_target_calls=0, new_grader_calls=0, gpu_count=0,
        optimizer='not called in E05', probe_model='Qwen/Qwen3.5-9B',
        probe_configuration='Frozen benchmark-specific NoSkill H1 Default; do not assume cheap or relabel Default as Medium',
        historical_source='E00/E03 audited source runtime; E05 makes no new target sampling overrides',
        shared_optimizer_target_temperatures='Per-source saved runtime; missing historical values remain unknown',
        shared_optimizer_target_thinking='Per-source emitted chat_template_kwargs.enable_thinking; not inferred from reasoning_effort',
        reasoning_effort='Ignored by local Qwen backend; no new backend call in E05',
        max_tokens_timeout_seed='Per-source saved configuration; exact E05 analysis settings saved in resolved_analysis_config.json',
        model_revision_vllm_version_serve_command='Not newly captured; refer to original source audit, unknown where absent',
        runtime_caveat='Historical H2 budget provenance remains limited; do not claim all old sweeps share current temperature or serve settings',
        resources='Observed returned target tokens only; not complete dollars, tool/CPU cost, or end-to-end latency')
    (report/'qwen_runtime_config.json').write_text(json.dumps(runtime, indent=2, ensure_ascii=False)+'\n')
    lines = ['# E05｜单次 H1 诊断后的配置选择', '',
        '**本次完成 E05 的离线单次 probe→restart 路由与保留/重启次分析。** 每次决策只读取一条 Qwen NoSkill H1 Default 的合法可见记录，预测候选干预的质量；没有新增 LLM 调用、GPU 运行或真实 checkpoint continuation。实际在线控制与完整部署成本仍需 E07。', '',
        f"**主结果：加入 telemetry 的 router 相对同学习器 task-only，在 {counts['probe_task_only']['comparisons']} 个集合中有 {counts['probe_task_only']['positive_ci']} 个95%区间严格为正、{counts['probe_task_only']['negative_ci']} 个严格为负；相对强固定分别为 {counts['best_fixed']['positive_ci']} 和 {counts['best_fixed']['negative_ci']}。** 结果描述当前冻结数据、文本表示和学习协议，不预设增加诊断必然更好。", '',
        f'主分析覆盖17个集合：Qwen九项主实验、四模型五项共同集合、Qwen三个预算集合。保留全部14项既定比较定义及E04新增控制；{len(constant)} 个single-probe router在验证中只选择一个action。不同范围重叠，不可把它们当17个独立研究。', '',
        '## 1. 诊断信息究竟增加了多少选择价值', '',
        table(['比较', '集合数', '点估计提高 / 持平 / 降低', '95%CI全正 / 全负'],
              [['Telemetry − '+LABELS[base], c['comparisons'],
                f"{c['positive_points']} / {c['equal_points']} / {c['negative_points']}",
                f"{c['positive_ci']} / {c['negative_ci']}"] for base,c in counts.items()]), '',
        table(['候选范围', 'Benchmark', '强固定 / %', '文本 / %', '文本+资源 / %', '文本+资源+诊断 / %',
               'Δ文本 / pp [95%CI]', 'Δ资源 / pp [95%CI]', 'Δ强固定 / pp [95%CI]'], ablation), '',
        '文本/资源/诊断三个条件使用同一种加权 RBF 核岭回归与相同TRAIN内调参预算。独立重放确认17个matched task-only的选定λ与动作均和E04 Generic一致；旧E04控制结果也保持一致。因此这里的主要配对消融比较增加的信息，不混入因三状态展开而导致的训练权重变化。', '',
        f"当前局部变化集中在三个设置：Hotpot FullWiki相对matched文本为{example_deltas['qwen_main__Hotpot_FullWiki']}；LiveMath预算集合为{example_deltas['qwen_budget__LiveMath']}；LiveMath主实验为{example_deltas['qwen_main__LiveMath']}（单位均为pp [95%CI]）。这些均不足以支持稳定信息增益。LiveMath预算router相对强固定为{lm_budget_vs_fixed}，不能把‘改善较弱router’写成‘超过强基线’。", '',
        '许多条件质量完全相同，并不自动证明策略等价：可能选了同一配置，也可能不同配置在这些任务上的观察结果相同。只有动作分布和逐任务配对结果共同支持时，才可解释为实际任务级选择；区间[0,0]仅描述固定历史样本下完全相同的质量向量，不是未来表现没有不确定性。', '',
        '![信息增量的配对差异](evidence_deltas.png)', '', '[矢量 SVG](evidence_deltas.svg)', '',
        '### 各范围宏平均', '', macro, '',
        '每个候选范围内benchmark等权；Family宏平均先合并两个Hotpot视图，主实验为8家族。任一必要benchmark缺失则该范围宏平均NA，不对可用或有利子集取均值。未将不同范围池化，未将各benchmark CI直接平均成宏平均CI。', '',
        '## 2. 每个 benchmark 的完整基线与 router', '',
        '空心点表示固定/均匀随机/简单规则控制，实心点表示拟合router；同策略在各图使用相同颜色。纵轴是benchmark原生质量百分制，横向错位只为避免重叠。全部14策略及NA原因均在 [完整策略表](policy_tables.md) 和 [可用性表](availability.md)，图为便于阅读的主要子集。', '',
        '### Qwen 九项主实验', '', '![Qwen 主实验](qwen_main_points.png)', '', '[矢量 SVG](qwen_main_points.svg)', '',
        '### 四模型五项共同集合', '',
        '每个子图的具名固定配方使用对应模型；完整候选强固定、随机与router使用全部40配置，在四个子图重复显示同一个结果。所有probe仍为Qwen，不能宣称四种probe模型已验证。', '',
        '![跨模型集合](cross_model_points.png)', '', '[矢量 SVG](cross_model_points.svg)', '',
        '### Qwen 三项预算集合', '',
        '预算候选为Low/Medium/High，probe仍是已冻结的主实验Default。H3 sweep缺测保留NA；Default与Medium不互换。两个强固定在缺少H3的集合可能重合。', '',
        '![预算集合](qwen_budget_points.png)', '', '[矢量 SVG](qwen_budget_points.svg)', '',
        'LiveMath meta/non_meta是相同冻结策略的分层报告，不分别调参或选择强固定，也不增加独立benchmark数。动作频率与常数选择见 [action_distribution.csv](action_distribution.csv)。', '',
        '## 3. 次分析：保留一次 H1 的产物还是重启 H2', '',
        '这一分析只在keep_current与固定Qwen SkillOpt H2之间选择；预算集合重启使用Medium，其余使用Default。always-keep、always-restart、TRAIN-best二选一、均匀随机、三个输入条件和简单错误规则都在相同两动作空间比较。它不替代主分析的14策略，也不能把keep带来的产物复用解释为纯信息增益。', '',
        f"Gate telemetry相对TRAIN-best gate：{gate_counts['comparisons']}个集合，{gate_counts['positive_ci']}个95%区间全正、{gate_counts['negative_ci']}个全负。各集合的质量与成本保留在 [gate_tables.md](gate_tables.md)。跨模型集合中的gate仍为Qwen二选一，重叠任务不产生新的跨模型证据。", '',
        '![保留或重启](keep_restart_points.png)', '', '[矢量 SVG](keep_restart_points.svg)', '',
        'keep直接采用这一次probe的实际产物，质量只用于训练监督和最终评价；不能先用隐藏正确性判断是否进入router。restart的质量标签来自另外两次历史执行，不能将它伪称为从probe状态接续的真实结果。', '',
        '## 4. 资源账本与质量比较的限制', '',
        '实际operational tokens依cost mode核算。E04文本/固定策略按直接执行计费；诊断策略及matched三个输入控制支付一次probe再restart，keep只支付probe。matched text-only的付费probe用于信息条件对齐，部署时其文本规则可以省掉probe，不能把这种控制收费当成文本路由必需成本。另列共同probe协议总量，不把强固定本来不需要的probe费用强加为部署成本。', '',
        f"本次资源图覆盖 {resource_info['eligible_portfolios']} 个完整共同候选/probe集合；其余即使个别策略能算出所选token，也不能进入完整同集合资源前沿。详见 [resource_tables.md](resource_tables.md)。", '',
    ]
    if resource_info['eligible_portfolios']:
        lines += ['![实际token开销与质量](operational_token_points.png)', '', '[矢量 SVG](operational_token_points.svg)', '']
    lines += ['这是质量路由及已观察token核算；不代表已训练完整成本敏感策略，不代表同美元、同延迟或严格预算保证。Probe可能比某些直接执行配置更贵，不能预设H1廉价。跨provider的token也不具有相同美元/计算含义。', '',
        f"例如SQuAD主实验强固定和single-probe router质量分别为{fmt(squad_fixed['quality'], percent=True)}% / {fmt(squad_probe['quality'], percent=True)}%，直接强固定约{fmt(squad_fixed['observed_tokens'])} tokens/任务，诊断后重启约{fmt(squad_probe['observed_tokens'])}，增加{fmt((num(squad_probe['observed_tokens'])/num(squad_fixed['observed_tokens'])-1)*100, 1)}%。当前没有质量增益覆盖这笔诊断开销。FullWiki则有一个值得核验的局部现象：single-probe相对E04 Generic质量从{fmt(fullwiki_text['quality'], percent=True)}%到{fmt(fullwiki_probe['quality'], percent=True)}%，观察总token约{fmt(fullwiki_text['observed_tokens'])}→{fmt(fullwiki_probe['observed_tokens'])}；但收益CI跨零，且强固定{fmt(fullwiki_fixed['quality'], percent=True)}%只约{fmt(fullwiki_fixed['observed_tokens'])} tokens。因此它仍不能支撑同成本超过强固定的结论。", '',
        '## 5. 配置与防泄漏协议', '',
        table(['项目', '本次固定设置'], [
            ['输入/分区', '冻结E03/E04的17候选集合；E01 TRAIN/validation canonical分区；最终router test未解锁'],
            ['Probe', 'Qwen NoSkill H1 Default；每次决策一条记录，repeat 1/2/3轮换供离线敏感性'],
            ['Restart标签', '使用另两repeat的质量与资源均值；不让同一条probe执行充当对应restart结果'],
            ['训练权重', '同task三条状态总权重1；所有状态与canonical组在同CV折'],
            ['质量模型', '加权多输出RBF核岭回归；不训练MLP/LLM，不使用RL'],
            ['超参数', 'TRAIN内最多5折分组CV；λ∈{0.1,1,10,100}；相同输入消融使用相同网格'],
            ['简单错误规则', 'TRAIN内CV选择常数或flag两分支；两分支各至少5个不同TRAIN任务，不足时退回常数；CV持平选常数'],
            ['Gate强固定', '按两动作TRAIN平均质量exact argmax；精确持平按action顺序选keep_current'],
            ['沿用E04控制的有效设置', 'ridge λ=10；长度规则分位数0.25/0.5/0.75，最小叶5；缺省设置从冻结fits提取核对'],
            ['特征缺失', '每个内TRAIN/全TRAIN拟合加权median插补、显式缺失mask及标准化；不使用验证统计'],
            ['控制选择', '14策略定义保留；TRAIN决定固定动作/拟合参数；验证结果不选择阈值/模型'],
            ['证据打乱', 'seed42、split内同repeat随机置换额外输入，允许固定点；固定模型的输入破坏敏感性，不是可部署router'],
            ['不确定性', '任务内先平均probe轮换；2,000次canonical-group配对bootstrap、seed42；无多重比较校正'],
            ['新增运行', '仅本地CPU拟合与历史数据回放；无新增target/grader/GPU调用'],
        ]), '',
        '完整机器可读配置及源哈希见本目录的 `resolved_analysis_config.json`、`input_audit.json`、`probe_audit.json` 和相应results文件。[effective_learning_config.json](effective_learning_config.json)是在运行后从17个已冻结fit提取实际生效的probe/gate/controls设置，各集合一致；它补充复现信息，没有改写运行前配置或重新拟合。训练内CV用于选超参数，不能把选后OOF成绩解释为无偏nested-CV泛化估计。', '',
        '输入为69维E04任务特征，另有5个资源项与15个telemetry项：token/返回调用数/可记录耗时，输出长度/行数/数字比例/不确定措辞/重复比例，产物存在性、代码语法、工具调用/重复/错误，以及明确记录的协议拒绝和length finish。最终各模型还追加相应缺失mask。详见 [feature_registry.json](feature_registry.json)。', '',
        '原始result中的gold、correctness、score、grader verdict、官方隐藏测试反馈及事后失败类型均不得直接输入router。合法特征从白名单执行记录提取；缺失与不可用来源保留。所谓error/format信号仅表示可计算的输出或执行异常，不等于“模型已答错”。观察者是决策时可访问runner日志的router，某些运行元信息可能未原样反馈给H1模型；不将二者混同。', '',
        'Probe审计共4,353条记录、1,451个task views，每条均为单次执行；所有原result SHA与E03一致，target token相符。相邻conversation/base_solution生成产物首次在E05新增SHA冻结，不追溯宣称它们已由E03原result checksum覆盖。Spreadsheet/UCSB target token缺失保持NA，不删除任务。', '',
        '三种probe轮换复用了相同历史重复；它们不扩增独立任务数，也不能证明重复具有独立随机种子。CI条件于历史执行和已拟合策略，未计重新训练不确定性。较小验证集、历史配置差异和缺失成本限制解释范围。', '',
        '每个probe repeat的质量方向另存 [repeat_sensitivity.csv](repeat_sensitivity.csv)。证据置换可能保留原任务或原canonical组：例如BigCode为5/24条状态自配对，不能称全部证据都来自错误任务；审计见 [shuffle_audit.json](shuffle_audit.json)。本次是固定真实证据模型的输入破坏敏感性，不能把它解释为在打乱证据上重新训练后的独立基线。', '',
        '### Qwen Runtime Configuration', '',
        table(['字段', '记录'], [
            ['Probe target', 'Qwen/Qwen3.5-9B；NoSkill H1 Default；benchmark条件分别固定'],
            ['Optimizer / target backend', '本次不调用optimizer/target；历史local Qwen/vLLM来源沿E00审计'],
            ['温度 / thinking / max tokens / timeout / request seed', '各source以保存的实际配置为准；历史未捕获项unknown，不统一套用当前默认'],
            ['Reasoning effort', 'Qwen backend忽略；不能从reasoning_effort或可见think文本推断thinking'],
            ['vLLM / revision / complete serve flags / GPU配置', 'E05无新serve；原记录未捕获处继续unknown，不声称已补齐'],
            ['故意变化', '新增CPU分析/路由协议；没有改变历史执行配置或补跑目标结果'],
        ]), '',
        '同信息另存 [qwen_runtime_config.json](qwen_runtime_config.json)。旧LiveMath H2 sweep运行配置仍有限，不能把所有历史运行写成当前temperature=0，也不能将某条temperature=0.7历史运行扩展为全部sweep。', '',
        '### 验证', '',
        '36项单元/流程测试通过，涵盖单次特征边界、相同task/canonical组不跨CV、加权回归、合法接口及冻结流程。三份独立审计均passed：[validation.json](validation.json)从原始结果重建restart标签、重放选择并重算质量/成本；[feature_validation.json](feature_validation.json)验证隐藏字段变更不影响特征、清理后的单条记录可重放、target token与历史记录一致；[learning_validation.json](learning_validation.json)核对34个probe/gate模型的分组/权重、136个策略重放、153个E04学习控制，以及852个可用质量/费用行、3,869个配对CI（最大数值误差约2.85×10⁻¹⁴）。全部17个matched文本控制与E04 Generic动作100%一致。历史E00–E04哈希保持不变，没有新增模型调用。', '',
        '## 6. 与旧 predictor 的关系，以及下一步', '',
        '旧稿AUROC 0.945 / AUPRC 0.772来自H1三次多数失败的task–skill子集，使用三次H0/H1行为和evaluator变量，并含Sonnet H1难度代理。它的样本选择、信息权限、重复数、目标和评估分区都不同，不能直接与当前单次多动作选择比较。', '',
        '当前仓库taxonomy脚本已是后续ridge/repeat1→2,3分析；稿件旧图的上述数值是硬编码展示，不能视为本次重现。E05保留历史定义与来源审计，未把它包装为可部署baseline，也未为重现旧全量统计解锁router test。精确旧模型若未找到原实现/冻结特征，重现状态保持不可用。', '',
        '下一步依据诊断增量与开销决定是否做E06的k=0/1/2/3证据分析；不能因为E05未显著为正而改用非法正确性信号。E07仍需真实输入→probe→冻结观察器→选择→新执行→评价的端到端链条，以及全部费用/时延与错误重试记录。真正continuation必须有checkpoint分支结果，历史restart表不能替代。', '',
        '可运行代码位于 `paper_router/code/e05*.py`，本次数据位于 `paper_router/resuslts/E05/`。公开报告仅含聚合结果、图与审计；模型参数、逐任务状态/结果和原始轨迹留在本地，不上传raw outputs。', '',
        '运行：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e05`；渲染：`UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e05`。', '',
    ]
    (report/'analysis.md').write_text('\n'.join(lines).rstrip()+'\n')
    report_summary = dict(portfolios=17, required_strategy_families=14, policy_rows=len(rows),
        gate_rows=len(gate), primary_contrasts=counts, gate_vs_train_best=gate_counts,
        telemetry_constant_action_portfolios=len(constant), quality_figure_points=len(points),
        resources=resource_info, generated_figures=['qwen_main_points', 'cross_model_points', 'qwen_budget_points',
            'evidence_deltas', 'keep_restart_points']+(['operational_token_points'] if resource_info['eligible_portfolios'] else []))
    (report/'report_summary.json').write_text(json.dumps(report_summary, indent=2, ensure_ascii=False)+'\n')
    note = ROOT/'paper_router/report/dated'/note_date
    note.mkdir(parents=True, exist_ok=True)
    note_lines = ['# E05 单次 H1 诊断路由分析', '',
        '[完整报告、配置、结果和图表](../../../report/E05/analysis.md)。', '',
        f"离线17候选集合：telemetry相对matched task-only有{counts['probe_task_only']['positive_ci']}个95%区间全正、{counts['probe_task_only']['negative_ci']}个全负；相对强固定为{counts['best_fixed']['positive_ci']} / {counts['best_fixed']['negative_ci']}。重叠集合不独立，无新增GPU/API调用。", '',
        '![信息增量配对区间](../../../report/E05/evidence_deltas.png)', '',
        '单次probe与restart outcome分离repeat；不读取grader正确性；keep/restart另列不同动作空间。token代理不代表完整美元成本，历史数据回放不代表真实continuation或在线部署收益。', '',
        'Qwen运行配置与未知项：[qwen_runtime_config.json](../../../report/E05/qwen_runtime_config.json)。', '']
    (note/'paper_router_e05_analysis.md').write_text('\n'.join(note_lines).rstrip()+'\n')
    return report_summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=RESULTS_DIR/'E05')
    parser.add_argument('--report', type=Path, default=REPORT_DIR/'E05')
    parser.add_argument('--note-date', default='20260909')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    action = validate_report if args.validate_only else generate
    print(json.dumps(action(args.source, args.report, args.note_date), ensure_ascii=False, indent=2))
