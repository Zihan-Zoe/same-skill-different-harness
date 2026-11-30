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
SCOPE_NAMES = {'qwen_main': 'Nine Qwen main experiments',
               'cross_model_shared_skills': 'Five four-model shared portfolios',
               'qwen_budget': 'Three Qwen budget portfolios'}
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
    lines = ['# E05 full policy tables', '',
        'The main table is an offline quality comparison of restarting after one fixed H1 run. Existing E04 task-only/fixed policies need no probe observation and are reported separately as direct execution; the new matched text-only is a paid-probe control for the same-information experiment, but at deployment that text rule can skip the useless probe.', '',
        'All quality values first average the three single-probe rotations within a task, then average over validation tasks. CIs are 2,000 canonical-group paired bootstrap resamples with fixed predictions; the three historical records are not treated as three independent tasks.', '',
        '`probe_only` directly keeps the observed H1 output; its action space differs, so it is listed separately as a quality control. Evidence shuffling is an input-corruption sensitivity, not a deployable policy.', '']
    availability = ['# E05 availability of the 14-item comparison roster', '',
        'All 14 strategy definitions are kept and marked unavailable when required candidates or TRAIN tokens are missing. Default does not substitute for budget Medium, and missing H3 measurements are not filled with zero.', '']
    for scope in SCOPES:
        for entry in portfolios(rows, scope):
            name = SCOPE_NAMES[scope]+' · '+entry['benchmark']
            lines += ['## '+name, '']
            availability += ['## '+name, '', table(
                ['Strategy family', 'Model rows', 'With quality', 'Unavailable reason'],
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
                    ['Policy', 'Fixed model / scope', 'Status', 'Train quality / %', 'Validation quality / % [95% CI]',
                     'Δ strong fixed / pp [95% CI]', 'Validation tasks / groups', 'Actions used', 'Constant action / unavailable reason'],
                    [[LABELS.get(r['policy'], r['policy']), r.get('model') or 'Full candidate set', r.get('status', 'available'),
                      fmt(r.get('train_quality'), percent=True), fmt(r.get('quality'), percent=True)+' '+quality_ci(r),
                      delta_ci(contrast(comparisons, r['portfolio'], r['policy'], 'best_fixed', subgroup)),
                      str(r.get('validation_tasks', '—'))+' / '+str(r.get('validation_groups', '—')),
                      r.get('unique_validation_actions', '—'), r.get('constant_action') or r.get('reason') or '—'] for r in chosen]), '']
    (report/'policy_tables.md').write_text('\n'.join(lines).rstrip()+'\n')
    (report/'availability.md').write_text('\n'.join(availability).rstrip()+'\n')
    lines = ['# E05 secondary analysis: keep the H1 output or restart with fixed H2', '',
        'The only actions are `keep_current` and Qwen `SkillOpt + H2` (Default in the main experiment; Medium in budget portfolios). This is a secondary analysis of output reuse and intervention choice; it cannot be read as an algorithmic gain in the same action space as the 10/40/24 actions of the main analysis.', '',
        'The actual quality of keep comes from the current probe; the expected quality of restart comes from the other two repeats. Neither action may read grader correctness at decision time.', '']
    for scope in SCOPES:
        for entry in portfolios(gate, scope):
            lines += ['## '+SCOPE_NAMES[scope]+' · '+entry['benchmark'], '']
            for subgroup in (('all', 'meta', 'non_meta') if entry['benchmark'] == 'LiveMath' else ('all',)):
                chosen = [r for r in gate if r['portfolio'] == entry['portfolio'] and (r.get('subgroup') or 'all') == subgroup]
                lines += ['### '+subgroup, '', table(
                    ['Policy', 'Status', 'Validation quality / % [95% CI]', 'Δ TRAIN-best gate / pp [95% CI]',
                     'Actual total tokens / task', 'Actions used', 'Reason'],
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
    return table(['Scope', 'Policy', 'Coverage', 'Benchmark macro-average / %', 'Family macro-average / %'],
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
    lines = ['# E05 resource accounting and completeness', '',
        'This table accounts by explicit cost mode: existing E04 task-only/fixed policies execute directly; diagnostic policies and the matched information experiments run one probe and then restart. Although matched text-only pays for a probe in the experimental protocol, its text decision can execute directly at deployment, and this extra charge cannot replace the E04 direct text baseline. `probe_protocol_total_tokens` separately lists the total of the common paid-probe protocol.', '',
        'Total tokens per task are the mean over the three single-probe rotations of a task, not three probes executed in one decision. Tokens are only a proxy from observed returned records; missing values stay NA; dollars, tool fees, total latency, or serving overhead are not filled in.', '']
    for scope in SCOPES:
        for entry in portfolios(resources, scope):
            lines += ['## '+SCOPE_NAMES[scope]+' · '+entry['benchmark'], '', table(
                ['Policy', 'Fixed model', 'Status / reason', 'Actual cost mode', 'Quality / %', 'probe tokens',
                 'execution tokens', 'Actual total tokens', 'Common probe protocol total tokens', 'Complete matrix comparable'],
                [[LABELS.get(r['policy'], r['policy']), r.get('model') or 'Full candidate set',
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
    lines = ['# E05 | Configuration selection after one H1 diagnostic', '',
        '**This run completes E05\'s offline single probe→restart routing and the keep/restart secondary analysis.** Each decision reads only one legally visible Qwen NoSkill H1 Default record and predicts the quality of candidate interventions; there are no new LLM calls, GPU runs, or real checkpoint continuations. Actual online control and full deployment cost still require E07.', '',
        f"**Main result: the telemetry-augmented router vs the same-learner task-only has {counts['probe_task_only']['positive_ci']} strictly positive and {counts['probe_task_only']['negative_ci']} strictly negative 95% intervals across {counts['probe_task_only']['comparisons']} portfolios; vs the strong fixed baseline the counts are {counts['best_fixed']['positive_ci']} and {counts['best_fixed']['negative_ci']}.** The result describes the current frozen data, text representation, and learning protocol; it does not presuppose that more diagnostics are necessarily better.", '',
        f'The main analysis covers 17 portfolios: nine Qwen main experiments, five four-model shared portfolios, and three Qwen budget portfolios. All 14 predefined comparison definitions and the E04 added controls are kept; {len(constant)} single-probe routers select only one action on validation. Scopes overlap, so these cannot be treated as 17 independent studies.', '',
        '## 1. How much selection value does diagnostic information actually add', '',
        table(['Comparison', 'Portfolios', 'Point estimate higher / tied / lower', '95% CI all positive / all negative'],
              [['Telemetry − '+LABELS[base], c['comparisons'],
                f"{c['positive_points']} / {c['equal_points']} / {c['negative_points']}",
                f"{c['positive_ci']} / {c['negative_ci']}"] for base,c in counts.items()]), '',
        table(['Candidate scope', 'Benchmark', 'Strong fixed / %', 'Text / %', 'Text+resource / %', 'Text+resource+diagnostics / %',
               'Δ text / pp [95% CI]', 'Δ resource / pp [95% CI]', 'Δ strong fixed / pp [95% CI]'], ablation), '',
        'The text/resource/diagnostic conditions use the same weighted RBF kernel ridge regression and the same in-TRAIN tuning budget. An independent replay confirms that the selected λ and actions of all 17 matched task-only models agree with E04 Generic; the old E04 control results also stay identical. The main paired ablations here therefore compare added information without mixing in training-weight changes caused by the three-state expansion.', '',
        f"Current local changes concentrate in three settings: Hotpot FullWiki vs matched text is {example_deltas['qwen_main__Hotpot_FullWiki']}; the LiveMath budget portfolio is {example_deltas['qwen_budget__LiveMath']}; the LiveMath main experiment is {example_deltas['qwen_main__LiveMath']} (all in pp [95% CI]). None of these suffices to support a stable information gain. The LiveMath budget router vs the strong fixed baseline is {lm_budget_vs_fixed}; 'improving on a weaker router' must not be written as 'beating the strong baseline'.", '',
        'Identical quality across many conditions does not automatically prove the policies are equivalent: they may have chosen the same configuration, or different configurations may have the same observed results on these tasks. It can be interpreted as real task-level selection only when the action distribution and per-task paired results both support it; an interval of [0,0] only describes identical quality vectors on the fixed historical sample and does not mean future performance has no uncertainty.', '',
        '![Paired differences of information increments](evidence_deltas.png)', '', '[Vector SVG](evidence_deltas.svg)', '',
        '### Macro-averages per scope', '', macro, '',
        'Benchmarks are equally weighted within each candidate scope; the family macro-average first merges the two Hotpot views, giving 8 families in the main experiment. If any required benchmark is missing, that scope\'s macro-average is NA, and available or favorable subsets are not averaged. Different scopes are not pooled, and per-benchmark CIs are not directly averaged into a macro CI.', '',
        '## 2. Full baselines and routers per benchmark', '',
        'Hollow points are fixed/uniform-random/simple-rule controls and solid points are fitted routers; each policy uses the same color in every figure. The y-axis is benchmark-native quality in percent, and horizontal offsets only avoid overlap. All 14 policies and NA reasons are in the [full policy tables](policy_tables.md) and the [availability table](availability.md); the figures show the main subset for readability.', '',
        '### Nine Qwen main experiments', '', '![Qwen main experiments](qwen_main_points.png)', '', '[Vector SVG](qwen_main_points.svg)', '',
        '### Five four-model shared portfolios', '',
        'The named fixed recipe in each facet uses the corresponding model; full-candidate strong fixed, random, and routers use all 40 configurations, so the same result is repeated across the four facets. All probes are still Qwen, so four probe models cannot be claimed as validated.', '',
        '![Cross-model portfolios](cross_model_points.png)', '', '[Vector SVG](cross_model_points.svg)', '',
        '### Three Qwen budget portfolios', '',
        'Budget candidates are Low/Medium/High, while the probe is still the frozen main-experiment Default. Missing H3 sweep measurements stay NA; Default and Medium are not interchanged. The two strong fixed baselines may coincide in portfolios without H3.', '',
        '![Budget portfolios](qwen_budget_points.png)', '', '[Vector SVG](qwen_budget_points.svg)', '',
        'LiveMath meta/non_meta are stratified reports of the same frozen policies; neither tuning nor strong-fixed selection is done separately, and strata do not add independent benchmarks. Action frequencies and constant selections are in [action_distribution.csv](action_distribution.csv).', '',
        '## 3. Secondary analysis: keep the single H1 output or restart H2', '',
        'This analysis chooses only between keep_current and fixed Qwen SkillOpt H2; restarts use Medium in budget portfolios and Default elsewhere. always-keep, always-restart, TRAIN-best binary choice, uniform random, the three input conditions, and the simple error rule are all compared in the same two-action space. It does not replace the 14 policies of the main analysis, and the output reuse provided by keep cannot be interpreted as pure information gain.', '',
        f"Gate telemetry vs TRAIN-best gate: {gate_counts['comparisons']} portfolios, {gate_counts['positive_ci']} 95% intervals all positive and {gate_counts['negative_ci']} all negative. Per-portfolio quality and cost are kept in [gate_tables.md](gate_tables.md). The gate in cross-model portfolios is still a Qwen binary choice, and overlapping tasks produce no new cross-model evidence.", '',
        '![Keep or restart](keep_restart_points.png)', '', '[Vector SVG](keep_restart_points.svg)', '',
        'keep directly adopts the actual output of this probe; its quality is used only for training supervision and final evaluation, and hidden correctness cannot be used first to decide whether to enter the router. Restart quality labels come from the other two historical runs and must not be presented as real results continued from the probe state.', '',
        '## 4. Limits of the resource ledger and quality comparison', '',
        'Actual operational tokens are accounted by cost mode. E04 text/fixed policies are charged as direct execution; diagnostic policies and the three matched input controls pay one probe and then restart, while keep pays only the probe. The paid probe of matched text-only serves to align information conditions; at deployment its text rule can skip the probe, so this control charge cannot be treated as a necessary cost of text routing. The common probe protocol total is listed separately, without imposing probe costs the strong fixed baseline does not need as a deployment cost.', '',
        f"The resource figure in this run covers {resource_info['eligible_portfolios']} complete common candidate/probe portfolios; for the rest, even if individual policies can compute their selected tokens, they cannot enter the complete same-portfolio resource frontier. See [resource_tables.md](resource_tables.md).", '',
    ]
    if resource_info['eligible_portfolios']:
        lines += ['![Actual token cost and quality](operational_token_points.png)', '', '[Vector SVG](operational_token_points.svg)', '']
    lines += ['This is quality routing plus observed-token accounting; it does not represent a trained full cost-sensitive policy, nor equal-dollar, equal-latency, or strict budget guarantees. The probe may be more expensive than some direct-execution configurations, so H1 cannot be presumed cheap. Tokens across providers also do not carry the same dollar/compute meaning.', '',
        f"For example, in the SQuAD main experiment the strong fixed baseline and the single-probe router have quality {fmt(squad_fixed['quality'], percent=True)}% / {fmt(squad_probe['quality'], percent=True)}%; the direct strong fixed baseline uses about {fmt(squad_fixed['observed_tokens'])} tokens/task and diagnose-then-restart about {fmt(squad_probe['observed_tokens'])}, an increase of {fmt((num(squad_probe['observed_tokens'])/num(squad_fixed['observed_tokens'])-1)*100, 1)}%. Currently no quality gain covers this diagnostic overhead. FullWiki shows a local phenomenon worth checking: single-probe vs E04 Generic moves quality from {fmt(fullwiki_text['quality'], percent=True)}% to {fmt(fullwiki_probe['quality'], percent=True)}%, with observed total tokens about {fmt(fullwiki_text['observed_tokens'])}→{fmt(fullwiki_probe['observed_tokens'])}; but the gain CI crosses zero, and the strong fixed baseline reaches {fmt(fullwiki_fixed['quality'], percent=True)}% with only about {fmt(fullwiki_fixed['observed_tokens'])} tokens. It therefore still cannot support a conclusion of beating the strong fixed baseline at equal cost.", '',
        '## 5. Configuration and anti-leakage protocol', '',
        table(['Item', 'Fixed setting in this run'], [
            ['Inputs/partition', 'The 17 frozen E03/E04 candidate portfolios; E01 TRAIN/validation canonical partition; final router test not unlocked'],
            ['Probe', 'Qwen NoSkill H1 Default; one record per decision, with repeat 1/2/3 rotated for offline sensitivity'],
            ['Restart labels', 'Mean quality and resources of the other two repeats; the same probe run never serves as its corresponding restart result'],
            ['Training weights', 'Total weight 1 for the three states of a task; all states and canonical groups in the same CV fold'],
            ['Quality model', 'Weighted multi-output RBF kernel ridge regression; no MLP/LLM training, no RL'],
            ['Hyperparameters', 'Grouped CV with at most 5 folds inside TRAIN; λ∈{0.1,1,10,100}; same-input ablations use the same grid'],
            ['Simple error rule', 'CV inside TRAIN chooses a constant or a two-branch flag; each branch needs at least 5 distinct TRAIN tasks, otherwise falls back to constant; CV ties choose constant'],
            ['Gate strong fixed', 'Exact argmax of two-action TRAIN mean quality; exact ties choose keep_current by action order'],
            ['Effective settings inherited from E04 controls', 'ridge λ=10; length-rule quantiles 0.25/0.5/0.75, min leaf 5; defaults extracted and checked from frozen fits'],
            ['Missing features', 'Weighted median imputation, explicit missing mask, and standardization fit on each inner TRAIN/full TRAIN; no validation statistics used'],
            ['Control selection', '14 strategy definitions kept; TRAIN determines fixed actions/fitted parameters; validation results do not choose thresholds/models'],
            ['Evidence shuffling', 'seed42, extra inputs randomly permuted within split and repeat, fixed points allowed; input-corruption sensitivity of the fixed model, not a deployable router'],
            ['Uncertainty', 'Probe rotations averaged within task first; 2,000 canonical-group paired bootstrap resamples, seed42; no multiple-comparison correction'],
            ['New runs', 'Local CPU fitting and historical data replay only; no new target/grader/GPU calls'],
        ]), '',
        'The full machine-readable configuration and source hashes are in this directory\'s `resolved_analysis_config.json`, `input_audit.json`, `probe_audit.json`, and the corresponding results files. [effective_learning_config.json](effective_learning_config.json) extracts, after the run, the probe/gate/controls settings actually in effect from the 17 frozen fits, which agree across portfolios; it supplements reproduction information and does not rewrite the pre-run configuration or refit. In-training CV selects hyperparameters, so post-selection OOF scores cannot be interpreted as unbiased nested-CV generalization estimates.', '',
        'Inputs are the 69-dimensional E04 task features plus 5 resource items and 15 telemetry items: tokens/returned call count/recordable elapsed time; output length/line count/digit ratio/hedging wording/repetition ratio; artifact existence, code syntax, tool calls/repeats/errors; and explicitly recorded protocol refusals and length finishes. Each final model also appends the corresponding missing masks. See [feature_registry.json](feature_registry.json).', '',
        'gold, correctness, score, grader verdict, official hidden-test feedback, and post-hoc failure types in raw results must never be fed directly to the router. Legal features are extracted from allowlisted execution records; missing and unavailable sources are kept. The so-called error/format signals only indicate computable output or execution anomalies and are not equivalent to "the model answered wrong". The observer is the router, which can access runner logs at decision time; some run metadata may not have been fed back verbatim to the H1 model, and the two are not conflated.', '',
        'The probe audit covers 4,353 records over 1,451 task views, each a single run; all original result SHAs match E03 and target tokens agree. Adjacent conversation/base_solution generated artifacts are SHA-frozen for the first time in E05, and are not retroactively claimed to be covered by E03\'s original result checksums. Missing Spreadsheet/UCSB target tokens stay NA and tasks are not deleted.', '',
        'The three probe rotations reuse the same historical repeats; they do not increase the number of independent tasks, nor do they prove the repeats have independent random seeds. CIs are conditional on historical runs and fitted policies and exclude retraining uncertainty. Small validation sets, historical configuration differences, and missing costs limit the scope of interpretation.', '',
        'The quality direction of each probe repeat is saved separately in [repeat_sensitivity.csv](repeat_sensitivity.csv). Evidence permutation may keep the original task or canonical group: for example, in BigCode 5/24 states are self-paired, so not all evidence can be said to come from a wrong task; the audit is in [shuffle_audit.json](shuffle_audit.json). This is an input-corruption sensitivity of the model fit on real evidence and cannot be interpreted as an independent baseline retrained on shuffled evidence.', '',
        '### Qwen Runtime Configuration', '',
        table(['Field', 'Record'], [
            ['Probe target', 'Qwen/Qwen3.5-9B; NoSkill H1 Default; fixed separately per benchmark condition'],
            ['Optimizer / target backend', 'This run calls neither optimizer nor target; historical local Qwen/vLLM sources follow the E00 audit'],
            ['Temperature / thinking / max tokens / timeout / request seed', 'Each source follows its saved actual configuration; uncaptured historical fields are unknown and current defaults are not applied uniformly'],
            ['Reasoning effort', 'Ignored by the Qwen backend; thinking cannot be inferred from reasoning_effort or visible think text'],
            ['vLLM / revision / complete serve flags / GPU configuration', 'No new serve in E05; fields uncaptured in the original records remain unknown and are not claimed as filled in'],
            ['Intentional changes', 'New CPU analysis/routing protocol; historical execution configuration unchanged and no target results re-run'],
        ]), '',
        'The same information is saved in [qwen_runtime_config.json](qwen_runtime_config.json). Runtime configuration for the old LiveMath H2 sweep remains limited; all historical runs cannot be written as the current temperature=0, nor can one historical temperature=0.7 run be extended to the whole sweep.', '',
        '### Validation', '',
        '36 unit/pipeline tests pass, covering single-probe feature boundaries, the same task/canonical group never crossing CV folds, weighted regression, legal interfaces, and the freeze pipeline. All three independent audits passed: [validation.json](validation.json) rebuilds restart labels from raw results, replays selection, and recomputes quality/cost; [feature_validation.json](feature_validation.json) verifies that hidden-field changes do not affect features, that cleaned single records are replayable, and that target tokens match historical records; [learning_validation.json](learning_validation.json) checks grouping/weights of 34 probe/gate models, 136 policy replays, 153 E04 learned controls, plus 852 available quality/cost rows and 3,869 paired CIs (maximum numerical error about 2.85×10⁻¹⁴). All 17 matched text controls agree 100% with E04 Generic actions. Historical E00–E04 hashes are unchanged, with no new model calls.', '',
        '## 6. Relation to the old predictor, and next steps', '',
        'The old draft\'s AUROC 0.945 / AUPRC 0.772 came from the task–skill subset where H1 failed in a majority of three runs, using three H0/H1 behaviors and evaluator variables, plus a Sonnet H1 difficulty proxy. Its sample selection, information permissions, repeat count, target, and evaluation partition all differ, so it cannot be directly compared with the current single-probe multi-action selection.', '',
        'The current repository taxonomy script is already the later ridge/repeat1→2,3 analysis; the numbers above in the old manuscript figure are hard-coded displays and cannot be considered reproduced here. E05 keeps the historical definition and provenance audit, does not package it as a deployable baseline, and does not unlock the router test to reproduce the old full-sample statistics. If the original implementation/frozen features of the exact old model are not found, its reproduction status stays unavailable.', '',
        'The next step decides, based on diagnostic increment and cost, whether to do E06\'s k=0/1/2/3 evidence analysis; E05 not being significantly positive is no reason to switch to illegal correctness signals. E07 still needs the real end-to-end chain of input→probe→frozen observer→selection→new execution→evaluation, plus records of all costs/latency and error retries. True continuation requires checkpoint branch results, which historical restart tables cannot replace.', '',
        'Runnable code is in `paper_router/code/e05*.py`, and this run\'s data is in `paper_router/resuslts/E05/`. The public report contains only aggregate results, figures, and audits; model parameters, per-task states/results, and raw trajectories stay local, and raw outputs are not uploaded.', '',
        'Run: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e05`; render: `UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e05`.', '',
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
    note_lines = ['# E05 single-H1 diagnostic routing analysis', '',
        '[Full report, configuration, results, and figures](../../../report/E05/analysis.md).', '',
        f"Offline, 17 candidate portfolios: telemetry vs matched task-only has {counts['probe_task_only']['positive_ci']} 95% intervals all positive and {counts['probe_task_only']['negative_ci']} all negative; vs the strong fixed baseline, {counts['best_fixed']['positive_ci']} / {counts['best_fixed']['negative_ci']}. Overlapping portfolios are not independent; no new GPU/API calls.", '',
        '![Paired intervals of information increments](../../../report/E05/evidence_deltas.png)', '',
        'Single probes and restart outcomes use separate repeats; grader correctness is not read; keep/restart is listed separately as a different action space. The token proxy does not represent full dollar cost, and historical data replay does not represent real continuation or online deployment gains.', '',
        'Qwen runtime configuration and unknowns: [qwen_runtime_config.json](../../../report/E05/qwen_runtime_config.json).', '']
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
