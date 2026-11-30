"""Aggregate-only E06 evidence-scaling reports and deterministic figures.

No historical outputs, raw trajectories, fitted predictors, or selections
are modified or copied by this renderer. Missing data remains unavailable.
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
from paper_router.code.report_e04 import LABELS as OLD_LABELS, COLORS as OLD_COLORS
from paper_router.code.report_e05 import public_metadata, save_csv, truth


SCOPES = ('qwen_main', 'cross_model_shared_skills', 'qwen_budget')
SCOPE_NAMES = {'qwen_main':'Nine Qwen main experiments / 9 actions',
    'cross_model_shared_skills':'Five four-model shared portfolios / 39 actions',
    'qwen_budget':'Three Qwen budget portfolios / 24 actions'}
SCOPE_ENGLISH = {'qwen_main':'Qwen main / 9 actions',
    'cross_model_shared_skills':'Cross-model / 39 actions',
    'qwen_budget':'Qwen budget / 24 actions'}
LABELS = dict(OLD_LABELS, evidence_shared='Shared evidence router',
    evidence_separate='Separate fit at each k', evidence_shuffled='Shuffled evidence sensitivity')
COLORS = dict(OLD_COLORS, evidence_shared='#D73027', evidence_separate='#225EA8',
    evidence_shuffled='#7A5195')
SOLID = {'evidence_shared', 'evidence_separate', 'evidence_shuffled',
         'generic_task_only', 'additive', 'joint', 'joint_df_matched'}
MAIN_POLICIES = ('best_fixed','uniform_random','generic_task_only','joint','evidence_shared','evidence_separate')


class E06Canvas(Canvas):
    def marker(self, x, y, policy, *, radius=4.3, color=None, solid=None):
        color = color or COLORS.get(policy, '#687585')
        fill = color if (policy in SOLID if solid is None else solid) else 'white'
        self.parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius}" fill="{fill}" stroke="{color}" stroke-width="1.7"/>')
        self.draw.ellipse(tuple(v*self.scale for v in (x-radius,y-radius,x+radius,y+radius)),
                          fill=fill, outline=color, width=round(1.7*self.scale))


def is_available(row):
    return row is not None and row.get('status') != 'unavailable' and num(row.get('quality')) is not None


def get_row(rows, portfolio, policy, k, *, model='', subgroup='all'):
    eligible = [r for r in rows if r['portfolio']==portfolio and r['policy']==policy
        and (r.get('subgroup') or 'all')==subgroup]
    found = [r for r in eligible if num(r.get('k'))==k]
    # A direct policy is stored once with no k. Its flat plotted reference
    # does not represent four executions or forced acquisition of probes.
    if not found:
        found = [r for r in eligible if num(r.get('k')) is None]
    exact = [r for r in found if (r.get('model') or '')==model]
    global_rows = [r for r in found if not r.get('model')]
    if len(exact)==1:
        return exact[0]
    if len(global_rows)==1:
        return global_rows[0]
    if len(found)==1:
        return found[0]
    if found:
        raise ValueError('Ambiguous E06 policy row: '+str((portfolio,policy,k,model,subgroup)))
    return None


def portfolio_list(rows, scope=None):
    entries = {(r['portfolio'],r['scope'],r['benchmark']) for r in rows
        if (scope is None or r['scope']==scope) and (r.get('subgroup') or 'all')=='all'}
    return [dict(portfolio=p,scope=s,benchmark=b) for p,s,b in
            sorted(entries,key=lambda v:(SCOPES.index(v[1]),v[2],v[0]))]


def normalized(rows):
    result=[]
    for original in rows:
        row=dict(original)
        row.setdefault('observed_tokens',row.get('actual_total_tokens'))
        row.setdefault('execution_tokens',row.get('restart_tokens'))
        row.setdefault('forced_k_protocol_total_tokens',row.get('forced_k_protocol_tokens'))
        result.append(row)
    return result


def legend(canvas, policies, y, columns=3):
    for i, policy in enumerate(policies):
        x=45+(i%columns)*(canvas.width-80)/columns; top=y+(i//columns)*28
        canvas.line(x-7,top-4,x+7,top-4,color=COLORS.get(policy,'#687585'))
        canvas.marker(x,top-4,policy)
        canvas.text(x+15,top,LABELS.get(policy,policy),size=11)


def line_panel(canvas, entries, box, *, title, ylabel, ylim, series, ks=(0,1,2,3),
               show_ci=False, zero_line=False, xlabel='Number of observed H1 probes, k'):
    """Draw caller-resolved curves; each item stores a nullable y and CI."""
    left,top,right,bottom=box;low,high=ylim
    project=lambda value:bottom-(value-low)/(high-low)*(bottom-top)
    canvas.text(left,top-33,title,size=15,bold=True)
    canvas.text(left,top-12,ylabel,size=10,color='#596777')
    for tick in range(5):
        value=low+(high-low)*tick/4;y=project(value)
        canvas.line(left,y,right,y)
        label=f'{value:,.0f}' if high-low>=10 else f'{value:.2f}'
        canvas.text(left-10,y+4,label,size=10,anchor='end')
    if zero_line and low<=0<=high:
        canvas.line(left,project(0),right,project(0),color='#8894A0',width=1.4)
    canvas.line(left,top,left,bottom,color='#687585')
    canvas.line(left,bottom,right,bottom,color='#687585')
    xpos={k:left+(i+.35)/(len(ks)-.3)*(right-left) for i,k in enumerate(ks)}
    for k in ks:
        canvas.text(xpos[k],bottom+21,k,size=11,anchor='middle')
    canvas.text((left+right)/2,bottom+42,xlabel,size=11,anchor='middle')
    for policy, values in series:
        previous=None
        for k in ks:
            row=values.get(k);value=None if row is None else row.get('value')
            if value is None:
                previous=None;continue
            x,y=xpos[k],project(value)
            if previous:
                canvas.line(previous[0],previous[1],x,y,color=COLORS.get(policy,'#687585'),width=1.6)
            if show_ci and row.get('lo') is not None and row.get('hi') is not None:
                yl,yh=project(row['lo']),project(row['hi'])
                canvas.line(x,yl,x,yh,color=COLORS.get(policy,'#687585'))
                canvas.line(x-3,yl,x+3,yl,color=COLORS.get(policy,'#687585'))
                canvas.line(x-3,yh,x+3,yh,color=COLORS.get(policy,'#687585'))
            canvas.marker(x,y,policy)
            previous=x,y


def quality_figures(rows, report, policies):
    points=[];stems=[]
    for scope in SCOPES:
        entries=portfolio_list(rows,scope);height=150+math.ceil(len(entries)/3)*340+105
        canvas=E06Canvas(1650,height)
        canvas.text(35,35,'E06 evidence scaling - '+SCOPE_ENGLISH[scope],size=22,bold=True)
        canvas.text(35,62,'Same restart actions at every k. Six nested orderings are averaged within each task, not treated as independent trials.',size=12)
        for i,entry in enumerate(entries):
            left,top=80+(i%3)*540,135+(i//3)*340
            series=[]
            for policy in policies:
                values={}
                for k in range(4):
                    row=get_row(rows,entry['portfolio'],policy,k)
                    value=100*num(row['quality']) if is_available(row) else None
                    values[k]=dict(value=value)
                    points.append(dict(chart=scope,**entry,policy=policy,k=k,quality_percent=value,
                        status='available' if value is not None else 'unavailable',
                        color=COLORS.get(policy),marker='solid' if policy in SOLID else 'hollow'))
                series.append((policy,values))
            line_panel(canvas,entry,(left,top,left+430,top+220),title=entry['benchmark'],
                       ylabel='Native quality (%)',ylim=(0,100),series=series)
        legend(canvas,policies,height-95)
        canvas.text(35,height-23,'Hollow fixed / uniform controls; solid learned routers. Missing recipes remain unavailable. Paired uncertainty is reported separately.',size=11)
        stem=scope+'_quality_vs_k';canvas.save(report/stem);stems.append(stem)
    save_csv(report/'quality_figure_data.csv',points)
    return stems,points


def quality_ci(row):
    return '['+fmt(row.get('quality_ci_low'),percent=True)+', '+fmt(row.get('quality_ci_high'),percent=True)+']'


def full_tables(rows, report, required):
    order={p:i for i,p in enumerate(required+['generic_task_only','length_rule','model_only',
        'harness_only','budget_only','no_hybrid','evidence_shared','evidence_separate','evidence_shuffled'])}
    lines=['# E06 all policies and evidence count', '',
        'All quality values first average the six nested orderings within a task, then average over tasks; subsets/orderings of the same task are not treated as new independent tasks. Each k uses the same 9/39/24 action space.', '',
        'Fixed/old text controls need no probe in practice; copying their quality to every k is an explicit reference for the same policy, not a new independent rollout. Named recipes for each model are listed separately.', '']
    availability=['# E06 availability of the 14-item comparison roster', '',
        'The exact Qwen NoSkill H1 Default is removed as a restart candidate so that the probe and the final execution source are separated. That recipe stays NA among the main/cross-model main candidates; NoSkill H1 of other models and budget Low/Medium/High are kept according to actual availability.', '',
        'A missing H3 sweep and missing required TRAIN tokens are still unavailable. Strategy definitions are kept; all TRAIN-derived fixed policies and learners are reselected/refit on this candidate set.', '']
    for entry in portfolio_list(rows):
        name=SCOPE_NAMES[entry['scope']]+' · '+entry['benchmark']
        lines+=['## '+name,'']
        for subgroup in (('all','meta','non_meta') if entry['benchmark']=='LiveMath' else ('all',)):
            chosen=[r for r in rows if r['portfolio']==entry['portfolio'] and (r.get('subgroup') or 'all')==subgroup]
            chosen.sort(key=lambda r:(order.get(r['policy'],999),r['policy'],r.get('model') or '',num(r.get('k')) or 0))
            if not chosen:
                raise ValueError('Missing required benchmark/stratum: '+name+' '+subgroup)
            lines+=['### '+subgroup,'',table(
                ['Policy','Fixed model / scope','k','Status','TRAIN quality / %','Validation quality / % [95% CI]',
                 'Quality regret / pp','Validation tasks / groups','Actions used','Actual total tokens','Common probe protocol tokens','Unavailable reason / constant action'],
                [[LABELS.get(r['policy'],r['policy']),r.get('model') or 'Full candidate set',r.get('k'),r.get('status','available'),
                  fmt(r.get('train_quality'),percent=True),fmt(r.get('quality'),percent=True)+' '+quality_ci(r),
                  fmt(r.get('quality_regret'),percent=True),
                  str(r.get('validation_tasks','—'))+' / '+str(r.get('validation_groups','—')),
                  r.get('unique_validation_actions','—'),fmt(r.get('observed_tokens'),1),
                  fmt(r.get('forced_k_protocol_total_tokens',r.get('probe_protocol_total_tokens')),1),
                  r.get('reason') or r.get('constant_action') or '—'] for r in chosen]),'']
        availability+=['## '+name,'',table(['Strategy family','Fixed model','k=0/1/2/3 quality available','Unavailable reason'],[
            [LABELS.get(policy,policy),model or 'Full candidate set',
             ' / '.join('✓' if is_available(get_row(rows,entry['portfolio'],policy,k,model=model)) else 'NA' for k in range(4)),
             '; '.join(sorted({r.get('reason') or r.get('status','unavailable') for r in choices if not is_available(r)})) or '—']
            for policy in required
            for model in sorted({r.get('model') or '' for r in rows if r['portfolio']==entry['portfolio'] and r['policy']==policy})
            for choices in [[r for r in rows if r['portfolio']==entry['portfolio'] and r['policy']==policy
                             and (r.get('model') or '')==model and (r.get('subgroup') or 'all')=='all']]]),'']
    (report/'policy_tables.md').write_text('\n'.join(lines).rstrip()+'\n')
    (report/'availability.md').write_text('\n'.join(availability).rstrip()+'\n')


def macro_report(rows, report):
    values=[]
    for scope in SCOPES:
        expected={p['benchmark'] for p in portfolio_list(rows,scope)}
        group=[r for r in rows if r['scope']==scope and (r.get('subgroup') or 'all')=='all']
        for policy,model in sorted({(r['policy'],r.get('model') or '') for r in group}):
            for k in range(4):
                selected=[r for r in group if r['policy']==policy and (r.get('model') or '')==model
                          and num(r.get('k')) in (None,k)]
                available=[r for r in selected if is_available(r)]
                complete=len(available)==len(expected) and {r['benchmark'] for r in available}==expected
                family=defaultdict(list)
                for row in available:
                    family['Hotpot' if row['benchmark'] in ('Hotpot Context','Hotpot FullWiki') else row['benchmark']].append(num(row['quality']))
                values.append(dict(scope=scope,policy=policy,model=model,k=k,benchmarks_available=len(available),
                    benchmarks_required=len(expected),complete_scope=complete,
                    macro_quality_percent=100*sum(num(r['quality']) for r in available)/len(expected) if complete else None,
                    family_macro_quality_percent=100*sum(sum(v)/len(v) for v in family.values())/len(family) if complete else None))
    save_csv(report/'macro_quality.csv',values)
    return table(['Scope','Policy','k=0 / %','k=1 / %','k=2 / %','k=3 / %'],[
        [SCOPE_NAMES[scope],LABELS[policy]]+[fmt(next(r for r in values if r['scope']==scope and r['policy']==policy
            and not r['model'] and r['k']==k)['macro_quality_percent']) for k in range(4)]
        for scope in SCOPES for policy in MAIN_POLICIES])


def token_figure(rows, report):
    policies=('best_fixed','generic_task_only','evidence_shared','evidence_separate')
    eligible=[]
    for entry in portfolio_list(rows):
        chosen=[get_row(rows,entry['portfolio'],policy,k) for policy in policies for k in range(4)]
        if all(row is not None and truth(row.get('resource_frontier_eligible'))
               and num(row.get('observed_tokens')) is not None for row in chosen):
            eligible.append(entry)
    if not eligible:
        return None,[]
    height=150+math.ceil(len(eligible)/3)*340+105;canvas=E06Canvas(1650,height)
    canvas.text(35,35,'E06 actual observed-token proxy vs evidence count',size=22,bold=True)
    canvas.text(35,62,'Evidence routers pay actual cumulative probe tokens plus restarted action. Direct fixed/text controls do not pay probe.',size=12)
    points=[]
    for i,entry in enumerate(eligible):
        left,top=80+(i%3)*540,135+(i//3)*340;series=[];max_y=1.
        for policy in policies:
            values={}
            for k in range(4):
                row=get_row(rows,entry['portfolio'],policy,k);value=num(row['observed_tokens']);max_y=max(max_y,value)
                values[k]=dict(value=value)
                points.append(dict(**entry,policy=policy,k=k,observed_tokens=value,
                    probe_tokens=num(row.get('probe_tokens')),execution_tokens=num(row.get('execution_tokens')),
                    cost_mode=row.get('cost_mode'),resource_frontier_eligible=True))
            series.append((policy,values))
        suffix={'qwen_main':'main','cross_model_shared_skills':'cross','qwen_budget':'budget'}[entry['scope']]
        line_panel(canvas,entry,(left,top,left+430,top+220),title=entry['benchmark']+' / '+suffix,
            ylabel='Observed target tokens / task',ylim=(0,max_y*1.08),series=series)
    legend(canvas,policies,height-95)
    canvas.text(35,height-23,'Only complete common candidate/probe matrices are plotted. Tokens are not dollars, latency or a guaranteed total budget.',size=11)
    stem='operational_tokens_vs_k';canvas.save(report/stem);save_csv(report/'token_figure_data.csv',points)
    return stem,points


def paired_figure(records, report, stem, *, title, subtitle, columns):
    """Plot normalized aggregate {contrast, mean, lo, hi} records by portfolio."""
    entries=portfolio_list(records)
    height=205+len(entries)*48;canvas=E06Canvas(1720,height)
    canvas.text(35,35,title,size=22,bold=True)
    canvas.text(35,62,subtitle,size=12)
    bounds=[abs(value) for r in records for value in (r['lo'],r['hi']) if value is not None]
    extent=max(5.,math.ceil(max(bounds or [0])/5)*5.)
    start=225;column_width=(1685-start)/len(columns)
    colors=['#D73027','#225EA8','#117733','#7A5195']
    for col,(key,label) in enumerate(columns):
        left=start+col*column_width;right=left+column_width-60;top=140;bottom=height-90
        canvas.text((left+right)/2,110,label,size=14,bold=True,anchor='middle')
        project=lambda x:left+(x+extent)/(2*extent)*(right-left)
        for tick in (-extent,-extent/2,0,extent/2,extent):
            x=project(tick)
            canvas.line(x,top-10,x,bottom,color='#8995A0' if tick==0 else '#E4E7EB')
            canvas.text(x,bottom+23,f'{tick:g}',size=10,anchor='middle')
        for i,entry in enumerate(entries):
            y=top+(i+.5)*(bottom-top)/len(entries)
            if col==0:
                suffix={'qwen_main':'main','cross_model_shared_skills':'cross','qwen_budget':'budget'}[entry['scope']]
                canvas.text(left-15,y+4,entry['benchmark']+' / '+suffix,size=11,anchor='end')
            matches=[r for r in records if r['portfolio']==entry['portfolio'] and r['contrast']==key]
            if len(matches)!=1:
                raise ValueError('Expected one paired contrast per portfolio/column')
            row=matches[0]
            if row['mean'] is None:
                canvas.text((left+right)/2,y+4,'NA',size=10,anchor='middle');continue
            xlo,xhi=project(row['lo']),project(row['hi'])
            color=colors[col%len(colors)]
            canvas.line(xlo,y,xhi,y,color=color,width=1.6)
            canvas.line(xlo,y-4,xlo,y+4,color=color,width=1.6)
            canvas.line(xhi,y-4,xhi,y+4,color=color,width=1.6)
            canvas.marker(project(row['mean']),y,'evidence_shared',color=color)
        canvas.text((left+right)/2,bottom+47,'Quality difference (percentage points)',size=10,anchor='middle')
    canvas.text(35,height-22,'Task means and canonical-group paired bootstrap; fixed historical outcomes/fits. Intervals are exploratory and not multiplicity-corrected.',size=11)
    canvas.save(report/stem);save_csv(report/(stem+'_data.csv'),records)
    return stem


def stability_figure(records, report):
    """Normalized deterministic adjacent-action agreement, never success rate."""
    entries=portfolio_list(records);height=150+math.ceil(len(entries)/3)*340+105
    canvas=E06Canvas(1650,height)
    canvas.text(35,35,'E06 nested action stability',size=22,bold=True)
    canvas.text(35,62,'Same task and same nested ordering: P(action at k-1 equals action at k). Stability is not correctness or utility.',size=12)
    policies=('evidence_shared','evidence_separate');points=[]
    for i,entry in enumerate(entries):
        left,top=80+(i%3)*540,135+(i//3)*340;series=[]
        for policy in policies:
            values={}
            for k in (1,2,3):
                matches=[r for r in records if r['portfolio']==entry['portfolio'] and r['policy']==policy and r['k']==k]
                if len(matches)!=1:
                    raise ValueError('Expected one stability row per policy/portfolio/adjacent k')
                row=matches[0];values[k]=dict(value=None if row['mean'] is None else 100*row['mean'],
                    lo=None if row['lo'] is None else 100*row['lo'],hi=None if row['hi'] is None else 100*row['hi'])
                points.append(row)
            series.append((policy,values))
        suffix={'qwen_main':'main','cross_model_shared_skills':'cross','qwen_budget':'budget'}[entry['scope']]
        line_panel(canvas,entry,(left,top,left+430,top+220),title=entry['benchmark']+' / '+suffix,
            ylabel='Adjacent action agreement (%)',ylim=(0,100),series=series,ks=(1,2,3),show_ci=True,
            xlabel='New probe count, k (comparison: k-1 to k)')
    legend(canvas,policies,height-82)
    canvas.text(35,height-23,'Six nested permutations are averaged within task. Separate-fit changes include retraining effects. Random-choice coupling is not assumed.',size=11)
    stem='nested_action_stability';canvas.save(report/stem);save_csv(report/'stability_figure_data.csv',points)
    return stem


def common_config_tables():
    return table(['Item','E05','E06 (this run)'],[
        ['Fixed probe','Qwen NoSkill H1 Default','Same; the 3 historical repeats are not assumed statistically independent'],
        ['Observations per decision','1','k=0/1/2/3'],
        ['Main/cross-model/budget action counts','10 / 40 / 24','9 / 39 / 24; exact probe configuration removed from main/cross portfolios'],
        ['Restart supervision','Mean of the other 2 runs, excluding the current probe repeat','Mean of the 3 historical repeats of a different configuration'],
        ['Fitting','Three single-input ablations','One RBF shared across k; plus 4 per-k fits as sensitivity'],
        ['Task weights','Total weight 1 over 3 probe states','Total weight 1 over 8 subsets; weight 1/4 per k, split equally among subsets within k'],
        ['Input representation','69-dim text + 20 single-probe resource/diagnostic','135-dim: text 69, k/3, 20 items of mean/std/available fraction, 5 cumulative resources'],
        ['Evaluation view','3 single-probe rotations','Nested prefixes of 6 fixed orderings; task mean first, then group bootstrap'],
        ['Output reuse','None in main analysis; separate keep/restart gate','Pure-diagnostic main analysis has no keep, voting, or hidden best-of-k'],
        ['Old controls','TRAIN reselect/refit','Reselected/refit on TRAIN with the reduced action set; old selected configurations are not reused'],
    ])


def utility_figure(records,report):
    """Normalized complete-token rows for every predeclared utility lambda."""
    selected=[r for r in records if r['policy']=='evidence_shared' and r['utility'] is not None]
    if not selected:
        return None,[]
    lambdas=(0.,.01,.03,.1,.3,1.)
    palette=('#0072B2','#009E73','#AF8D00','#D73027','#882255','#332288')
    ids=[]
    for value,color in zip(lambdas,palette):
        policy='utility_lambda_'+str(value).replace('.','p');ids.append(policy)
        LABELS[policy]='lambda = '+f'{value:g}';COLORS[policy]=color;SOLID.add(policy)
    entries=portfolio_list(selected);height=150+math.ceil(len(entries)/3)*340+105
    canvas=E06Canvas(1650,height)
    canvas.text(35,35,'E06 token-proxy utility: all predeclared penalties',size=22,bold=True)
    canvas.text(35,62,'Shared quality-trained router; utility = quality - lambda * operational tokens / frozen TRAIN token scale.',size=12)
    points=[]
    for i,entry in enumerate(entries):
        left,top=80+(i%3)*540,135+(i//3)*340;series=[];values_all=[]
        for value,policy in zip(lambdas,ids):
            values={}
            for k in range(4):
                matches=[r for r in selected if r['portfolio']==entry['portfolio'] and r['lambda']==value and r['k']==k]
                if len(matches)!=1:
                    raise ValueError('Missing predeclared utility penalty / k row')
                row=matches[0];values[k]=dict(value=row['utility']);values_all.append(row['utility']);points.append(row)
            series.append((policy,values))
        low=min(values_all);high=max(values_all);span=max(high-low,.2)
        low=math.floor((low-.08*span)*10)/10;high=math.ceil((high+.08*span)*10)/10
        suffix={'qwen_main':'main','cross_model_shared_skills':'cross','qwen_budget':'budget'}[entry['scope']]
        line_panel(canvas,entry,(left,top,left+430,top+220),title=entry['benchmark']+' / '+suffix,
            ylabel='Quality minus normalized token penalty',ylim=(low,high),series=series,zero_line=True)
    legend(canvas,ids,height-95)
    canvas.text(35,height-23,'All lambdas are reported; no validation-selected k or penalty. This is a resource-proxy sensitivity, not dollar savings or an optimized utility policy.',size=11)
    stem='token_proxy_utility_vs_k';canvas.save(report/stem);save_csv(report/'utility_figure_data.csv',points)
    return stem,points


def resource_tables(rows,utilities,report):
    lines=['# E06 resources and all predeclared proxy utilities', '',
        'The actual cost mode is kept separate from the forced same-k probe protocol: direct baselines need no probe execution, while evidence policies use the real cumulative cost of k probes plus the selected restart execution. Only complete-token portfolios can be compared on the full resource frontier; missing values are not filled with zero.', '',
        'All six λ values are fixed in advance, and the TRAIN token scale is fixed. This evaluates the token-proxy utility of quality-trained policies; λ/k are not chosen on validation results, and no dollar-cost-optimal policy is trained.', '']
    for entry in portfolio_list(rows):
        lines+=['## '+SCOPE_NAMES[entry['scope']]+' · '+entry['benchmark'],'',table(
            ['Policy','Model','k','Status','Quality / %','probe tokens','restart tokens','Actual total tokens','Common probe protocol tokens','Complete matrix'],
            [[LABELS.get(r['policy'],r['policy']),r.get('model') or 'All',r.get('k'),r.get('status','available'),
              fmt(r.get('quality'),percent=True),fmt(r.get('probe_tokens'),1),fmt(r.get('execution_tokens'),1),
              fmt(r.get('observed_tokens'),1),fmt(r.get('forced_k_protocol_total_tokens',r.get('probe_protocol_total_tokens')),1),
              r.get('resource_frontier_eligible','')]
             for r in rows if r['portfolio']==entry['portfolio'] and (r.get('subgroup') or 'all')=='all'
             and r['policy'] in ('best_fixed','generic_task_only','evidence_shared','evidence_separate','evidence_shuffled')]),'']
        group=[r for r in utilities if r['portfolio']==entry['portfolio'] and r['policy'] in ('best_fixed','generic_task_only','evidence_shared','evidence_separate')]
        if group:
            lines+=[table(['Policy','λ','k=0 utility','k=1 utility','k=2 utility','k=3 utility'],[
                [LABELS.get(policy,policy),penalty]+[fmt(next((r['utility'] for r in group if r['policy']==policy and r['lambda']==penalty and r['k']==k),None),4) for k in range(4)]
                for policy in ('best_fixed','generic_task_only','evidence_shared','evidence_separate')
                for penalty in (0.,.01,.03,.1,.3,1.)]),'']
            lines += [table(['Shared router λ','k','Post-probe selection regret','Total regret incl. probe','Difference: probe penalty'],[
                [r['lambda'],r['k'],fmt(r.get('postprobe_selection_regret'),4),fmt(r.get('total_direct_oracle_regret'),4),
                 fmt(num(r['total_direct_oracle_regret'])-num(r['postprobe_selection_regret']),4)
                 if num(r.get('total_direct_oracle_regret')) is not None and num(r.get('postprobe_selection_regret')) is not None else '—']
                for r in group if r['policy']=='evidence_shared']),'']
        else:
            lines+=['This portfolio has no complete same-candidate token utility results; kept as NA.','']
    (report/'resource_tables.md').write_text('\n'.join(lines).rstrip()+'\n')


def report_interpretation(rows, marginal_records, model_records, utility_records):
    def counts(records):
        values=[r for r in records if r.get('mean') is not None]
        return dict(n=len(values),positive_ci=sum(r['lo']>0 for r in values),
                    negative_ci=sum(r['hi']<0 for r in values),
                    positive_points=sum(r['mean']>1e-10 for r in values),
                    negative_points=sum(r['mean']<-1e-10 for r in values))
    margins={transition:counts([r for r in marginal_records if r['contrast']==transition])
             for transition in ('0_to_1','1_to_2','2_to_3')}
    models={k:counts([r for r in model_records if r['contrast']==str(k)]) for k in range(4)}
    total=counts(marginal_records)
    repeated_points=[]
    for entry in portfolio_list(rows):
        qualities=[get_row(rows,entry['portfolio'],'evidence_shared',k) for k in range(4)]
        if all(is_available(r) for r in qualities):
            repeated_points.append(dict(portfolio=entry['portfolio'],
                quality_equal_all_k=max(num(r['quality']) for r in qualities)-min(num(r['quality']) for r in qualities)<1e-12))
    return dict(marginal=total,marginal_by_transition=margins,shared_vs_separate=models,
                quality_equal_across_all_k=sum(r['quality_equal_all_k'] for r in repeated_points),
                complete_quality_portfolios=len(repeated_points),
                complete_utility_portfolios=len({r['portfolio'] for r in utility_records if r['utility'] is not None}))


def prose_protocol():
    return [
        '## Protocol, configuration, and conclusion boundaries','',common_config_tables(),'',
        'E05 and E06 differ in candidate sets, supervision repeat means, and learning protocols, so score differences across steps cannot be taken as the causal effect of adding probes. The E06 shared model stays fixed across k=0/1/2/3, and only adjacent-k contrasts on the same task/ordering are the evidence increment in this run. The per-k curves include the effects of retraining, retuning, and four parameter sets, and are marked separately as sensitivity.','',
        'Shared training covers the 8 unique subsets of each task uniformly, with weight 1/[4·C(3,k)]. Each k has total weight 1/4 and each task total weight 1; this is equivalent to exact masking integration over uniform k and uniform subsets within that k. The 1/3/3/1 imbalance in subset counts is not mistaken for task weights. Within each per-k model, subsets are weighted uniformly with total task weight 1.','',
        'All in-TRAIN standardization, missing-value imputation, missing masks, kernel bandwidths, and grouped-CV selection of λ∈{0.1,1,10,100} are done within the training partition; outer validation is used only to evaluate frozen policies. Post-tuning OOF scores are development diagnostics, not unbiased nested-CV estimates. Execution models such as Qwen take no part in a second LLM inference for online configuration decisions; the selector is a local weighted RBF kernel ridge regression.','',
        'The 135-dimensional aggregate contains only: the frozen 69-dim text features, k/3, the transformed mean/population standard deviation/available fraction of 20 legal single-probe fields over the observations so far, and log1p of 5 cumulative raw resource sums. At k=0 the evidence mean/std are missing, the observed fraction is 0, and the real cumulative probe cost is 0; for k>0 missing resources do not become 0. No gold, grader correctness, other unselected probes, or future action results are used as features.','',
        'The three probes are separately saved historical repeats and are not guaranteed to be statistically independent random samples. Isolated configurations/different files/independent execution sources for the same task are not the same as independent noise; the same seed and historical temperature/serving conditions can induce correlation. The six orderings are just nested-prefix views of the same three records; k=0 and k=3 repeat the same state six times and add no sample size.','',
        'Each task first averages the six orderings, followed by 2,000 paired percentile bootstrap resamples by E01 canonical group, seed42. SQuAD articles, Spreadsheet task groups, and shared Hotpot identities stay grouped. CIs are conditional on these historical results and fitted parameters and exclude retraining uncertainty; tests across benchmarks/k/λ have no multiple-comparison correction. LiveMath meta/non_meta are reported separately with the same frozen model, without separate k selection or fitting.','',
        'Action stability is P(a_k=a_{k+1}) on the same task and ordering, not accuracy. Consistently choosing wrong can also give 100%. The adjacent-action coupling of a random policy is not uniquely determined by its uniform marginal, so this run does not treat any arbitrary random-sampling coupling as observed stability.','',
        '## How to interpret cost and reference','',
        'Total tokens of a diagnostic policy = the sum of the k probes actually selected + the three-run historical mean of the final restart action. Direct strong-fixed/text policies need no probe in practice; the extra cost of forcibly acquiring and discarding evidence at the same k is listed separately and is not a mandatory deployment cost. Mean probe tokens growing linearly in k after uniformly enumerating subsets is an arithmetic result, not the discovery of a power law, and does not assume every probe costs the same.','',
        'The resource frontier requires complete TRAIN/validation action and probe tokens for all candidates; even if a policy avoids the missing items, the whole candidate portfolio is not thereby called complete. Tokens are a proxy from returned target records, not dollars, total latency, or GPU time; uncaptured tool/failed-retry/routing overheads still need real accounting in E07.','',
        'Proxy utility reports Q−λ·C/scale for all predeclared λ∈{0,.01,.03,.1,.3,1}, with scale defined only by complete-candidate TRAIN tokens. The evidence router in the figure is trained on quality and does not become a cost-optimal method just because utility curves are drawn. Picking the most favorable λ or k after looking at validation cannot be reported as an independently valid result.','',
        'The oracle of the per-task max over three-repeat mean quality is an optimistic and noisy evaluation reference and must not be accessed at deployment. Quality regret equals that reference minus the selected quality; it is algebraically tied to the quality curve and cannot be counted as separate independent evidence. The utility reference uses the probe-free max_a[Q_a−λ·C_a/scale]; postprobe_selection_regret only deducts the utility of the selected restart action, while total_direct_oracle_regret also deducts the probe cost already paid, and their difference is exactly the probe penalty. Post-probe action-selection regret must not be treated as a net gain that already includes diagnostic overhead.','',
        'Same-budget direct retries, voting, and answer selection stay unavailable without a legal benchmark execution/selection rule. hidden best-of-k cannot be used to fill in a baseline; the pure-information main analysis does not reuse probe outputs and creates no continuation. Output reuse and a real controller each need their own fair action space and cost protocol.','',
        '## Qwen Runtime Configuration','',
        table(['Field','Record'],[
            ['Probe model/configuration','Qwen/Qwen3.5-9B; NoSkill H1 Default; all k share the same historical recipe'],
            ['Target/optimizer backend','CPU analysis only in this run; historical Qwen local/vLLM and cross-model sources follow the E00–E05 audits'],
            ['Temperature/thinking/max tokens/timeout/seed','Saved actual values per source; old missing fields are unknown and current uniform defaults are not applied'],
            ['Reasoning effort','Ignored by the local Qwen backend; enable_thinking cannot be inferred from reasoning_effort or think text'],
            ['vLLM/revision/serve/GPU configuration','No new serve or target calls in this run; uncaptured historical fields remain unknown'],
            ['Analysis randomness','TRAIN/split follow 42; CV5; bootstrap 2000, seed42; 6 fixed repeat orderings'],
            ['Intentional changes','Removed the exact probe final action; k aggregation, shared/per-k learning, and token-proxy analysis; historical runs unchanged'],
        ]),'',
        'Exact analysis settings are in `resolved_analysis_config.json` and `effective_learning_config.json` (explicitly labeled post-run extraction if extracted after saving); unknown Qwen runtime fields from the same sources are saved separately in [qwen_runtime_config.json](qwen_runtime_config.json). Historical LiveMath sweep configuration records are limited; they cannot be uniformly written as the current temperature=0, nor can one temperature=0.7 run be generalized to all sources.','',
    ]


def choose_csv(source,names):
    found=[source/name for name in names if (source/name).exists()]
    if not found:
        raise FileNotFoundError('Required E06 aggregate: '+', '.join(names))
    rows=read_csv(found[0])
    if any(read_csv(path)!=rows for path in found[1:]):
        raise ValueError('Ambiguous aggregate aliases: '+str(found))
    return found[0].name,rows


def regret_frontier_figures(rows, report):
    """Observed-reference regret and descriptive quality/token frontier."""
    entries = portfolio_list(rows)
    height = 255 + math.ceil(len(entries)/3)*340
    canvas = E06Canvas(1650, height)
    canvas.text(35,35,'E06 observed-reference quality regret',size=22,bold=True)
    canvas.text(35,62,'Per-task maximum of three-repeat means minus selected quality; optimistic evaluation reference, not deployable oracle.',size=12)
    policies = ('best_fixed','evidence_shared','evidence_separate')
    points = []
    for i, entry in enumerate(entries):
        left, top = 80+(i%3)*540,135+(i//3)*340
        series = []
        for policy in policies:
            values = {}
            for k in range(4):
                row = get_row(rows, entry['portfolio'], policy, k)
                value = num(row.get('quality_regret'))
                values[k] = dict(value=None if value is None else 100*value)
                points.append(dict(**entry,policy=policy,k=k,quality_regret=value))
            series.append((policy,values))
        line_panel(canvas,entry,(left,top,left+430,top+220),
            title=entry['benchmark']+' / '+entry['scope'].replace('cross_model_shared_skills','cross'),
            ylabel='Observed-reference quality regret (pp)',ylim=(0,100),series=series)
    legend(canvas,policies,height-80)
    canvas.save(report/'quality_regret_vs_k')
    save_csv(report/'regret_figure_data.csv',points)

    complete = [entry for entry in entries if truth(get_row(rows,entry['portfolio'],'evidence_shared',0).get('resource_frontier_eligible'))]
    height = 255 + math.ceil(len(complete)/3)*340
    canvas = E06Canvas(1650,height)
    canvas.text(35,35,'E06 observed quality - token frontier',size=22,bold=True)
    canvas.text(35,62,'Descriptive heldout points only. Direct controls pay no probes; evidence points pay k probes plus restart. No heldout policy selection.',size=12)
    points = []
    for i,entry in enumerate(complete):
        selected = [r for r in rows if r['portfolio']==entry['portfolio'] and (r.get('subgroup') or 'all')=='all'
                    and is_available(r) and not truth(r.get('diagnostic_only')) and num(r.get('observed_tokens')) is not None]
        left,top=80+(i%3)*540,135+(i//3)*340;right,bottom=left+430,top+220
        maximum=max(num(r['observed_tokens']) for r in selected)*1.08 or 1
        xp=lambda x:left+x/maximum*(right-left)
        yp=lambda y:bottom-y*(bottom-top)
        canvas.text(left,top-25,entry['benchmark']+' / '+entry['scope'].replace('cross_model_shared_skills','cross'),size=14,bold=True)
        for tick in range(5):
            y=tick/4;canvas.line(left,yp(y),right,yp(y))
            canvas.text(left-8,yp(y)+4,str(round(y*100)),size=10,anchor='end')
            x=maximum*tick/4;canvas.text(xp(x),bottom+20,f'{x/1000:.1f}k',size=10,anchor='middle')
        canvas.line(left,top,left,bottom);canvas.line(left,bottom,right,bottom)
        canvas.text(left,top-8,'Native quality (%)',size=10)
        canvas.text((left+right)/2,bottom+40,'Observed total target tokens / task',size=11,anchor='middle')
        frontier=[]
        for row in selected:
            x,y=num(row['observed_tokens']),num(row['quality'])
            dominated=any(num(other['observed_tokens'])<=x and num(other['quality'])>=y
                and (num(other['observed_tokens'])<x or num(other['quality'])>y) for other in selected)
            points.append(dict(**entry,policy=row['policy'],model=row.get('model',''),k=row.get('k',''),
                total_tokens=x,quality=y,observed_nondominated=not dominated))
            if not dominated:frontier.append((x,y))
            evidence=row['policy'].startswith('evidence_')
            canvas.marker(xp(x),yp(y),row['policy'],radius=3.5,
                          color=COLORS.get(row['policy'],'#A0A0A0') if evidence else '#9A9A9A',solid=evidence)
            if row['policy']=='evidence_shared':
                canvas.text(xp(x)+5,yp(y)-5,'k='+str(row['k']),size=9,color=COLORS['evidence_shared'])
        front=sorted(set(frontier))
        for a,b in zip(front,front[1:]):canvas.line(xp(a[0]),yp(a[1]),xp(b[0]),yp(b[1]),color='#333333')
    canvas.text(35,height-55,'Black segments join observed nondominated points; they do not define a tuned or guaranteed equal-budget deployment policy.',size=12)
    canvas.text(35,height-25,'Red: shared evidence router. Blue: separate fit at each k. Gray hollow: direct controls. k labels annotate the red shared policy.',size=12)
    canvas.save(report/'observed_token_frontier')
    save_csv(report/'frontier_figure_data.csv',points)
    return ['quality_regret_vs_k','observed_token_frontier']


def normalize_diagnostics(marginals,comparisons,stability,utilities):
    def meta(row):
        return {name:row[name] for name in ('portfolio','scope','benchmark')}
    margins=[dict(**meta(r),policy=r['policy'],contrast=f"{int(num(r['k_from']))}_to_{int(num(r['k_to']))}",
        mean=num(r['quality_delta_pp']),lo=num(r['quality_ci_low_pp']),hi=num(r['quality_ci_high_pp']),
        k_from=int(num(r['k_from'])),k_to=int(num(r['k_to']))) for r in marginals
        if r['policy']=='evidence_shared' and (r.get('subgroup') or 'all')=='all']
    models=[]
    for row in comparisons:
        if (row.get('subgroup') or 'all')!='all':
            continue
        if row['policy']=='evidence_separate' and row['baseline']=='evidence_shared':
            models.append(dict(**meta(row),contrast=str(int(num(row['k']))),
                mean=-num(row['quality_delta_pp']),lo=-num(row['quality_ci_high_pp']),hi=-num(row['quality_ci_low_pp']),
                source_direction='Negated saved separate-minus-shared contrast'))
        elif row['policy']=='evidence_shared' and row['baseline']=='evidence_separate':
            models.append(dict(**meta(row),contrast=str(int(num(row['k']))),mean=num(row['quality_delta_pp']),
                lo=num(row['quality_ci_low_pp']),hi=num(row['quality_ci_high_pp']),source_direction='Saved shared-minus-separate contrast'))
    stable=[dict(**meta(r),policy=r['policy'],k=int(num(r['k_to'])),mean=num(r['stability']),
        lo=num(r['stability_ci_low']),hi=num(r['stability_ci_high']),
        changed_prefix_fraction=num(r['changed_prefix_fraction']),
        quality_delta_on_changed_prefixes_pp=num(r.get('quality_delta_on_changed_prefixes_pp'))) for r in stability
        if r['policy'] in ('evidence_shared','evidence_separate') and (r.get('subgroup') or 'all')=='all']
    utility=[]
    for row in utilities:
        if (row.get('subgroup') or 'all')!='all' or row.get('model'):
            continue
        for k in ([int(num(row['k']))] if num(row.get('k')) is not None else range(4)):
            utility.append(dict(**meta(row),policy=row['policy'],k=k,**{'lambda':num(row['utility_lambda'])},
                utility=num(row['utility']),lo=num(row['utility_ci_low']),hi=num(row['utility_ci_high']),
                postprobe_selection_regret=num(row.get('postprobe_selection_regret')),
                total_direct_oracle_regret=num(row.get('total_direct_oracle_regret')),
                token_scale=num(row.get('token_scale')),status=row['status'],reason=row.get('reason',''),
                direct_flat_reference=num(row.get('k')) is None))
    return margins,models,stable,utility


def generate(source=RESULTS_DIR/'E06',report=REPORT_DIR/'E06',note_date='20260909'):
    source,report=Path(source),Path(report)
    summary=read(source/'summary.json')
    report.mkdir(parents=True,exist_ok=True)
    bindings={}
    for field,names in {
        'policies':('evidence_scaling.csv','policy_summary.csv'),
        'comparisons':('comparisons.csv','paired_comparisons.csv'),
        'marginal':('evidence_marginals.csv','marginal_evidence.csv','marginal.csv','marginal_deltas.csv'),
        'stability':('action_stability.csv','stability.csv'),
        'utility':('utility_scaling.csv','utility_summary.csv','utility.csv'),
    }.items():
        name,values=choose_csv(source,names);bindings[field]=dict(filename=name,rows=values)
    rows=normalized(bindings['policies']['rows'])
    comparisons=bindings['comparisons']['rows']
    margins,models,stable,utilities=normalize_diagnostics(bindings['marginal']['rows'],comparisons,
        bindings['stability']['rows'],bindings['utility']['rows'])
    roster=[r['id'] for r in read(CODE_DIR/'comparison_strategies_v2.json')['strategies']]
    if len(roster)!=14 or len(portfolio_list(rows))!=17:
        raise ValueError('E06 report requires seventeen portfolios and fourteen strategy families')
    for entry in portfolio_list(rows):
        current=[r for r in rows if r['portfolio']==entry['portfolio']]
        if set(roster)-{r['policy'] for r in current}:
            raise ValueError('Required comparison family omitted')
        if {num(r['k']) for r in current if r['policy']=='evidence_shared'}!={0,1,2,3}:
            raise ValueError('Shared evidence curve missing k')
    full_tables(rows,report,roster)
    macro=macro_report(rows,report)
    stems,quality_points=quality_figures(rows,report,MAIN_POLICIES)
    stems += regret_frontier_figures(rows,report)
    stems.append(paired_figure(margins,report,'marginal_quality',
        title='E06 marginal value of one more H1 observation',
        subtitle='One frozen shared predictor; paired quality change on the same task and nested ordering.',
        columns=[('0_to_1','k: 0 to 1'),('1_to_2','k: 1 to 2'),('2_to_3','k: 2 to 3')]))
    stems.append(paired_figure(models,report,'shared_vs_separate',
        title='E06 shared minus separate-fit router at the same k',
        subtitle='Positive: shared model better. Separate models are refitted at each k; this contrast includes training effects.',
        columns=[(str(k),'k = '+str(k)) for k in range(4)]))
    stems.append(stability_figure(stable,report))
    token_stem,token_points=token_figure(rows,report)
    if token_stem:stems.append(token_stem)
    utility_stem,utility_points=utility_figure(utilities,report)
    if utility_stem:stems.append(utility_stem)
    resource_tables(rows,utilities,report)
    safe_csv={v['filename'] for v in bindings.values()}|{
        'availability.csv','action_distribution.csv','cost_controls.csv','utility_marginal.csv',
        'utility_marginals.csv','marginal_utility.csv','macro_summary.csv','decisions.csv','local_runtime.csv','training_tuning.csv'}
    for name in sorted(safe_csv):
        if (source/name).exists():
            shutil.copyfile(source/name,report/name)
    metadata={}
    for name in ('summary.json','resolved_analysis_config.json','input_audit.json','probe_audit.json',
                 'feature_schema.json','implementation_freeze.json','parent_unchanged.json',
                 'validation.json','learning_validation.json','feature_validation.json',
                 'effective_learning_config.json','source_validation.json','shuffle_audit.json'):
        if (source/name).exists():
            value=public_metadata(read(source/name));metadata[name]=value
            (report/name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    conclusions=report_interpretation(rows,margins,models,utilities)
    marginal=conclusions['marginal'];by_step=conclusions['marginal_by_transition']
    cumulative=[r for r in comparisons if r['policy']=='evidence_shared' and num(r.get('k'))==3
        and r['baseline']=='evidence_shared' and num(r.get('baseline_k'))==0
        and (r.get('subgroup') or 'all')=='all']
    cumulative_positive=sum(num(r['quality_ci_low_pp'])>0 for r in cumulative)
    cumulative_negative=sum(num(r['quality_ci_high_pp'])<0 for r in cumulative)
    conclusions['k3_vs_k0']=dict(comparisons=len(cumulative),positive_ci=cumulative_positive,negative_ci=cumulative_negative)
    decision=('There is currently no stable incremental evidence supporting a general increase in probes or a direct move to the more complex E09 policy. Keep k=0/1 as strong controls for real-execution validation; any targeted extension must first freeze tasks/candidates and the cost protocol.'
              if marginal['positive_ci']==0 and cumulative_positive==0 else
              'There are local positive historical increments, but they must be checked one by one against full token cost, scope overlap, and multiple-comparison limits. Only carry pre-specified local conditions into E07; this does not justify generally increasing probes or claiming support for E09 adaptive diagnostics.')
    lines=['# E06 | Diagnostic evidence count k=0/1/2/3','',
        '**This run completes the pure-diagnostic evidence-count analysis on frozen historical records: a single shared selector reads 0–3 H1 records on the same candidate set and then chooses a different configuration to restart.** It also keeps the per-k retraining sensitivity, the 14-policy roster, cost/utility on the complete-token subset, and action stability. There are no new GPU/API runs, and no real continuation or full dollar-cost conclusions.','',
        f"**Shared router k=3 vs k=0: among {len(cumulative)} portfolios, {cumulative_positive} 95% intervals are strictly positive and {cumulative_negative} strictly negative.** Across 17 portfolios x 3 adjacent-k contrasts, {marginal['positive_ci']} intervals are all positive and {marginal['negative_ci']} all negative; in {conclusions['quality_equal_across_all_k']} portfolios the quality point estimates are identical across all four k. Comparisons reuse tasks and candidate scopes overlap, so they cannot be counted as independent successes. Four k points do not support a universal scaling/power law.",'',
        '## Results and judgment','',table(['Added observation','Same-portfolio comparisons','Point estimate higher / lower','95% CI all positive / all negative'],[
            [transition.replace('_to_',' → '),values['n'],f"{values['positive_points']} / {values['negative_points']}",
             f"{values['positive_ci']} / {values['negative_ci']}"] for transition,values in by_step.items()]),'',
        decision,'',
        table(['Scope','Benchmark','Shared k=0 / %','Shared k=3 / %','k3−k0 / pp [95% CI]'],[
            [SCOPE_NAMES[r['scope']],r['benchmark'],
             fmt(get_row(rows,r['portfolio'],'evidence_shared',0)['quality'],percent=True),
             fmt(get_row(rows,r['portfolio'],'evidence_shared',3)['quality'],percent=True),
             fmt(r['quality_delta_pp'],sign=True)+' ['+fmt(r['quality_ci_low_pp'])+', '+fmt(r['quality_ci_high_pp'])+']']
            for r in cumulative]),'',
        'The shared model stays unchanged across k. Adjacent Δ reflects how new information changes the final configuration choice under these historical inputs; it can improve, stay the same, or degrade. A higher predictive AUROC alone is not equated with higher task quality.','',
        '![Paired quality difference from one more diagnostic](marginal_quality.png)','','[Vector SVG](marginal_quality.svg)','',
        '### Equal-weight benchmark macro-average per scope','',macro,'',
        'Macro-averages are not pooled across scopes. The family macro-average is saved separately in [macro_quality.csv](macro_quality.csv), where the two Hotpot views are first merged into one family; if a required benchmark is missing, the corresponding macro-average is NA. Per-benchmark CIs are not averaged into a macro CI here.','',
        '## Quality vs k per benchmark','',
        'In each panel the x-axis is the number of observations k and the y-axis is native quality in percent. Solid markers are learned routers, hollow markers fixed/random controls. The flat horizontal line of a direct fixed or text policy is a repeated reference for the same frozen policy; no extra probe was run for it, and it is not four independent rollouts.','',
    ]
    for scope in SCOPES:
        stem=scope+'_quality_vs_k'
        lines+=['### '+SCOPE_NAMES[scope],'',f'![{SCOPE_NAMES[scope]}]({stem}.png)','',f'[Vector SVG]({stem}.svg)','']
    lines+=['The [full policy tables](policy_tables.md) keep all 14 definitions, named model recipes, TRAIN/validation quality, quality regret, action counts, and LiveMath meta/non_meta strata; the [availability table](availability.md) explains the NAs after removing the probe configuration and missing budget/resource data. Restricted-action-space controls change the candidate set and are not directly interpreted as algorithmic differences within the same action space.','',
        '## Shared model vs separate training','',
        'The shared model learns all k jointly; the per-k sensitivity trains four different models. The latter has more independent parameter/hyperparameter choices, so its advantage cannot be directly described as "the added diagnostics themselves are more informative". Positive values in the figure mean the shared model has higher quality; all results are kept, and the better version is not chosen as the main method based on validation.','',
        '![Shared minus separate training](shared_vs_separate.png)','','[Vector SVG](shared_vs_separate.svg)','',
        '## Are action changes valuable','',
        '![Nested action stability](nested_action_stability.png)','','[Vector SVG](nested_action_stability.svg)','',
        f"The raw [{bindings['stability']['filename']}]({bindings['stability']['filename']}) records both the changed-prefix fraction and the quality difference for those changes; the difference conditional on a change is descriptive only and must not be misreported as an average effect over all tasks. When final quality does not increase, higher stability by itself does not support routing being beneficial.",'',
        '## Token cost and all predeclared utilities','',
        f"The complete-token figure covers {conclusions['complete_utility_portfolios']} candidate portfolios. For each k, probe cost is accumulated over the records actually selected, and restart cost comes from the historical results of the selected different configuration. The full ledger and both regrets are in [resource_tables.md](resource_tables.md); missing items stay NA.",'',
    ]
    if token_stem:
        lines += [f'![Actual total tokens vs k]({token_stem}.png)','',f'[Vector SVG]({token_stem}.svg)','']
    if utility_stem:
        lines += [f'![Token-proxy utility for all λ]({utility_stem}.png)','',f'[Vector SVG]({utility_stem}.svg)','']
    lines+=prose_protocol()
    lines += ['## Regret and observed resource frontier','',
        '![Quality gap to reference](quality_regret_vs_k.png)','',
        'Quality regret and selected quality are computed against the same optimistic reference; it is not a second piece of evidence independent of quality.','',
        '![Observed token frontier](observed_token_frontier.png)','',
        'Black lines only join nondominated points observed on this validation set, to describe trade-offs; they are not used to choose a deployment policy or guarantee equal-budget gains. Gray markers are direct controls; colored evidence policies include probe cost.','']
    lines+=['## Storage locations and next steps','',
        'Code: `paper_router/code/e06*.py`; raw new analysis artifacts: `paper_router/resuslts/E06/`; this directory publishes only aggregate tables, configuration audits, and figures, and does not upload per-task inputs/selections/model parameters or raw outputs. The final router test stays locked.','',
        decision,'',
        'E07 needs to actually pay the full cost of probes, routing, switching/restarting, validation, errors, and retries; if answer reuse is allowed, legal keep/voting controls should be added separately. True checkpoint continuation requires actual branch samples. The current E06 cannot replace this online evidence, nor does it automatically support increasing to k=5/8 or training RL.','',
        'Run: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e06`. Render: `UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e06`.','']
    (report/'analysis.md').write_text('\n'.join(lines).rstrip()+'\n')
    runtime=dict(probe_model='Qwen/Qwen3.5-9B',probe='NoSkill H1 Default',saved_records_per_task=3,
        stochastic_independence_assumed=False,target_calls=0,grader_calls=0,gpu_count=0,
        optimizer='not called',historical_runtime='Per-source E00-E05 saved runtime; absent values remain unknown',
        temperatures_thinking_max_tokens_timeouts_seeds='No new target override; do not assign current defaults uniformly to old records',
        vllm_model_revision_serve_flags='No new server; use original captured evidence or unknown',
        resource_scope='Returned target token/call subtotal; no dollars, full retries/tools/CPU/latency cost',
        execution_mode='Offline expected restart at distinct action; no continuation and no probe-answer reuse')
    (report/'qwen_runtime_config.json').write_text(json.dumps(runtime,indent=2,ensure_ascii=False)+'\n')
    report_summary=dict(portfolios=17,required_strategy_families=14,policy_rows=len(rows),
        source_bindings={key:value['filename'] for key,value in bindings.items()},
        conclusions=conclusions,figure_pairs=stems,quality_points=len(quality_points),
        token_points=len(token_points),utility_points=len(utility_points),new_target_calls=0,gpu_count=0)
    (report/'report_summary.json').write_text(json.dumps(report_summary,indent=2,ensure_ascii=False)+'\n')
    note=ROOT/'paper_router/report/dated'/note_date;note.mkdir(parents=True,exist_ok=True)
    note_lines=['# E06 diagnostic evidence count analysis','',
        '[Full report and configuration](../../../report/E06/analysis.md).','',
        f"17 candidate portfolios x 3 adjacent-k contrasts: {marginal['positive_ci']} 95% intervals all positive and {marginal['negative_ci']} all negative; {conclusions['complete_utility_portfolios']} portfolios have a complete token-proxy analysis. Historical repeats and nested orderings are not new independent tasks; no new GPU/API calls.",'',
        '![Adjacent diagnostic quality difference](../../../report/E06/marginal_quality.png)','',decision,'',
        'Qwen runtime unknowns: [qwen_runtime_config.json](../../../report/E06/qwen_runtime_config.json).','']
    (note/'paper_router_e06_analysis.md').write_text('\n'.join(note_lines).rstrip()+'\n')
    return report_summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=RESULTS_DIR/'E06')
    parser.add_argument('--report',type=Path,default=REPORT_DIR/'E06')
    parser.add_argument('--note-date',default='20260909')
    args=parser.parse_args()
    print(json.dumps(generate(args.source,args.report,args.note_date),indent=2,ensure_ascii=False))
