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
SCOPE_NAMES = {'qwen_main':'Qwen 九项主实验 / 9 actions',
    'cross_model_shared_skills':'四模型五项共同集合 / 39 actions',
    'qwen_budget':'Qwen 三项预算 / 24 actions'}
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
    lines=['# E06 全部策略与证据数量', '',
        '全部质量按同任务六种nested排列先均值，再对任务均值；相同task的子集/排列不当作新增独立任务。每个k采用相同9/39/24动作空间。', '',
        '固定/旧文本控制实际不需要probe；复制其质量到各k是相同策略的明确参考，不是新增独立rollout。每个模型的具名recipe分列。', '']
    availability=['# E06 十四项比较名单可用性', '',
        '删除精确Qwen NoSkill H1 Default作为restart候选，用于使probe与最终执行源分离。该recipe在主实验/跨模型主候选中保持NA；其他模型NoSkill H1、预算Low/Medium/High按真实可用性保留。', '',
        '缺失H3 sweep和必要TRAIN token仍是unavailable。策略定义保留；所有TRAIN-derived固定策略与学习器在本次候选集重选/重拟合。', '']
    for entry in portfolio_list(rows):
        name=SCOPE_NAMES[entry['scope']]+' · '+entry['benchmark']
        lines+=['## '+name,'']
        for subgroup in (('all','meta','non_meta') if entry['benchmark']=='LiveMath' else ('all',)):
            chosen=[r for r in rows if r['portfolio']==entry['portfolio'] and (r.get('subgroup') or 'all')==subgroup]
            chosen.sort(key=lambda r:(order.get(r['policy'],999),r['policy'],r.get('model') or '',num(r.get('k')) or 0))
            if not chosen:
                raise ValueError('Missing required benchmark/stratum: '+name+' '+subgroup)
            lines+=['### '+subgroup,'',table(
                ['策略','固定模型 / 范围','k','状态','TRAIN质量 / %','验证质量 / % [95% CI]',
                 'Quality regret / pp','验证任务 / 组','所用actions','实际总tokens','共同probe协议tokens','不可用原因 / 常数action'],
                [[LABELS.get(r['policy'],r['policy']),r.get('model') or '完整候选',r.get('k'),r.get('status','available'),
                  fmt(r.get('train_quality'),percent=True),fmt(r.get('quality'),percent=True)+' '+quality_ci(r),
                  fmt(r.get('quality_regret'),percent=True),
                  str(r.get('validation_tasks','—'))+' / '+str(r.get('validation_groups','—')),
                  r.get('unique_validation_actions','—'),fmt(r.get('observed_tokens'),1),
                  fmt(r.get('forced_k_protocol_total_tokens',r.get('probe_protocol_total_tokens')),1),
                  r.get('reason') or r.get('constant_action') or '—'] for r in chosen]),'']
        availability+=['## '+name,'',table(['策略族','固定模型','k=0/1/2/3质量可用','不可用原因'],[
            [LABELS.get(policy,policy),model or '完整候选',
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
    return table(['范围','策略','k=0 / %','k=1 / %','k=2 / %','k=3 / %'],[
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
    return table(['项目','E05','本次E06'],[
        ['固定probe','Qwen NoSkill H1 Default','相同；3条历史重复不假定统计独立'],
        ['每次观察数','1','k=0/1/2/3'],
        ['主/跨模型/预算动作数','10 / 40 / 24','9 / 39 / 24；主/跨集合删除精确probe配置'],
        ['Restart监督','排除当前probe repeat、其余2次均值','不同配置的3次历史repeat均值'],
        ['拟合','三个单次输入消融','一个跨k共享RBF；另做4个per-k拟合敏感性'],
        ['任务权重','3条probe状态总权重1','8子集总权重1；每k权重1/4，k内子集均分'],
        ['输入表示','69维文本＋20单次资源/诊断','135维：文本69、k/3、20项mean/std/可用比例、5项累计资源'],
        ['评价视图','3种单次轮换','6个固定排列的嵌套前缀；先任务均值再组bootstrap'],
        ['输出复用','主分析无；另有keep/restart gate','纯诊断主分析无keep、投票或hidden best-of-k'],
        ['旧控制','TRAIN重选/重拟合','在缩减后动作集重新TRAIN选择/拟合，不能沿用旧选中配置'],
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
    lines=['# E06 资源与全部预设代理效用', '',
        '实际开销模式与同k强制probe协议分开：direct基线不需要执行probe，evidence策略使用真实k条probe累计量加被选restart执行。仅完整token集合可比较完整资源前沿；缺失不填零。', '',
        '所有六个λ均预先固定；TRAIN token尺度固定。这里评价质量训练策略的token代理效用，并未按验证结果挑λ/k，也未训练一个美元成本最优策略。', '']
    for entry in portfolio_list(rows):
        lines+=['## '+SCOPE_NAMES[entry['scope']]+' · '+entry['benchmark'],'',table(
            ['策略','模型','k','状态','质量 / %','probe tokens','restart tokens','实际总tokens','共同probe协议tokens','完整矩阵'],
            [[LABELS.get(r['policy'],r['policy']),r.get('model') or '全部',r.get('k'),r.get('status','available'),
              fmt(r.get('quality'),percent=True),fmt(r.get('probe_tokens'),1),fmt(r.get('execution_tokens'),1),
              fmt(r.get('observed_tokens'),1),fmt(r.get('forced_k_protocol_total_tokens',r.get('probe_protocol_total_tokens')),1),
              r.get('resource_frontier_eligible','')]
             for r in rows if r['portfolio']==entry['portfolio'] and (r.get('subgroup') or 'all')=='all'
             and r['policy'] in ('best_fixed','generic_task_only','evidence_shared','evidence_separate','evidence_shuffled')]),'']
        group=[r for r in utilities if r['portfolio']==entry['portfolio'] and r['policy'] in ('best_fixed','generic_task_only','evidence_shared','evidence_separate')]
        if group:
            lines+=[table(['策略','λ','k=0 utility','k=1 utility','k=2 utility','k=3 utility'],[
                [LABELS.get(policy,policy),penalty]+[fmt(next((r['utility'] for r in group if r['policy']==policy and r['lambda']==penalty and r['k']==k),None),4) for k in range(4)]
                for policy in ('best_fixed','generic_task_only','evidence_shared','evidence_separate')
                for penalty in (0.,.01,.03,.1,.3,1.)]),'']
            lines += [table(['Shared router λ','k','后续选择regret','含probe总regret','两者差：probe penalty'],[
                [r['lambda'],r['k'],fmt(r.get('postprobe_selection_regret'),4),fmt(r.get('total_direct_oracle_regret'),4),
                 fmt(num(r['total_direct_oracle_regret'])-num(r['postprobe_selection_regret']),4)
                 if num(r.get('total_direct_oracle_regret')) is not None and num(r.get('postprobe_selection_regret')) is not None else '—']
                for r in group if r['policy']=='evidence_shared']),'']
        else:
            lines+=['该集合没有完整的同候选token效用结果，保持NA。','']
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
        '## 协议、配置与结论边界','',common_config_tables(),'',
        'E05与E06的候选集合、监督repeat均值和学习协议不同，所以不能把跨步骤的成绩差当成增加probe数量的因果效应。E06共享模型在整个k=0/1/2/3过程中保持固定，同一个任务/排列的相邻k对比才是本次证据增量。per-k曲线包含重新训练、重新调参和四套参数的影响，单独标记为敏感性。','',
        '共享训练对每task均匀覆盖8个唯一子集，其权重为1/[4·C(3,k)]。每个k总权重1/4、每个任务总权重1；等价于对均匀k与该k均匀子集做精确遮蔽积分。没有将1/3/3/1子集数不平衡误当任务权重。每个per-k模型内按其子集均匀、任务总权重1。','',
        '全部TRAIN内标准化、缺失值插补、缺失mask、核带宽和λ∈{0.1,1,10,100}的分组CV选择都在训练分区内完成，外层validation只用于冻结策略评价。调参后的OOF成绩是开发诊断，不是无偏nested-CV估计。Qwen等执行模型不会参与在线配置决策的第二次LLM推理；选择器是本地加权RBF核岭回归。','',
        '135维聚合只包含：冻结文本69维、k/3、20个合法单次字段在已有观察中的变换后均值/总体标准差/可用比例，以及5项累计原始资源和的log1p。k=0的证据均值/标准差缺失，observed fraction为0、真实累计probe成本为0；k>0缺失资源不变成0。没有gold、grader正确性、其它未选择probe或未来action结果作为特征。','',
        '三条probe是分别保存的历史重复，不保证是统计独立的随机样本。隔离配置/不同文件/相同任务的独立执行源不等于独立噪声；同seed和历史温度/服务条件可造成相关。六种排列只是同三条记录的嵌套前缀视图，k=0和k=3重复同一状态六次，不增加样本量。','',
        '每题先平均六排列，之后按E01 canonical group做2,000次配对percentile bootstrap，seed42。SQuAD文章、Spreadsheet任务组和共享Hotpot身份保持分组。CI条件于这些历史结果和已拟合参数，不包括重新训练不确定性；多benchmark/k/λ检验没有多重比较校正。LiveMath meta/non_meta使用同一冻结模型单独报告，不分别择k或拟合。','',
        '动作稳定性是同任务同排列的P(a_k=a_{k+1})，不是准确率。稳定地选错也可得到100%。随机策略的相邻动作耦合并不由其边缘均匀分布唯一决定，本次不会把任意随机抽样耦合当观测稳定性。','',
        '## 成本与reference如何解释','',
        '诊断策略总token = 实际所选k条probe消耗之和 + 最终restart动作的三次历史均值。direct强固定/文本策略实际不需要probe；相同k强制获得并丢弃证据的额外成本另列，不能作为部署时必付费用。均匀遍历子集后probe token均值随k线性是算术结果，不是发现了power law，也不假定各条probe同价。','',
        '资源前沿要求同候选所有TRAIN/validation动作与probe token完整；即使某个策略避开缺失项，也不因此把整个候选集合称为完整。token是返回target记录的代理，不是美元、总时延或GPU时间，未捕获的工具/失败重试/路由开销仍须E07真实核算。','',
        '代理效用对全部预设λ∈{0,.01,.03,.1,.3,1}报告Q−λ·C/scale，scale只由TRAIN完整候选token定义。图中evidence router按质量训练，不因画了效用曲线就变成成本最优方法。不能看validation以后挑最有利λ或k作为独立有效结果。','',
        '逐题max三repeat平均quality的oracle是乐观且有噪声的评价reference，禁止部署时访问。质量regret等于该reference减所选质量，与质量曲线是代数关联，不能计成另一份独立证据。效用reference采用不需要probe的max_a[Q_a−λ·C_a/scale]；postprobe_selection_regret只扣所选restart动作的效用，total_direct_oracle_regret还扣已付probe成本，二者之差恰为probe penalty。不能把后续动作选择regret当成已经包含诊断开销的净收益。','',
        '同预算直接重试、投票、答案选择若没有合法benchmark执行/选择规则则保持不可用。不能用hidden best-of-k补成baseline；纯信息主分析不复用probe产物，也没有制造continuation。输出复用与真实controller需要各自公平的动作空间与费用协议。','',
        '## Qwen Runtime Configuration','',
        table(['字段','记录'],[
            ['Probe模型/配置','Qwen/Qwen3.5-9B；NoSkill H1 Default；全部k共用相同历史recipe'],
            ['目标/optimizer backend','本次只做CPU分析；历史Qwen local/vLLM与跨模型来源沿E00–E05审计'],
            ['温度/thinking/max tokens/timeout/seed','逐source采用保存的实际值；旧缺失项unknown，不套用当前统一默认'],
            ['Reasoning effort','local Qwen backend忽略；不能由reasoning_effort或think文本反推enable_thinking'],
            ['vLLM/revision/serve/GPU配置','本次没有新serve或target调用；历史未捕获项继续unknown'],
            ['分析随机性','TRAIN/split沿42；CV5；bootstrap2000、seed42；6个固定repeat排列'],
            ['故意变化','删除精确probe final action、k聚合、shared/per-k学习与token代理分析；未改历史执行'],
        ]),'',
        '精确分析设置见 `resolved_analysis_config.json` 与 `effective_learning_config.json`（若保存后补提取时明确标为post-run extraction）；同源未知Qwen运行项另存 [qwen_runtime_config.json](qwen_runtime_config.json)。历史LiveMath sweep配置记录有限，不能统一写成当前temperature=0，也不能把某一temperature=0.7运行推广到全部来源。','',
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
    decision=('目前没有支持普遍增加probe或直接进入更复杂E09策略的稳定增量证据。保持k=0/1作为实际执行验证的强控制；任何定向扩展都先冻结任务/候选与成本协议。'
              if marginal['positive_ci']==0 and cumulative_positive==0 else
              '存在局部正向历史增量，但应结合完整token开销、范围重叠和多重比较限制逐项核验。仅把预先限定的局部条件带入E07；不能据此普遍增加probe或宣称E09自适应诊断已获支持。')
    lines=['# E06｜诊断证据数量 k=0/1/2/3','',
        '**本次完成基于冻结历史记录的纯诊断证据数量分析：一次共享选择器在相同候选集合上读取0–3条H1记录，再选择不同配置重启。** 同时保留per-k重新训练敏感性、14策略名单、完整token子集的成本/效用与动作稳定性。没有新增GPU/API执行，也没有真实continuation或完整美元成本结论。','',
        f"**共享router的k=3相对k=0：{len(cumulative)}个集合中{cumulative_positive}个95%区间严格为正、{cumulative_negative}个严格为负。** 17集合×3个相邻k对比中，{marginal['positive_ci']}个区间全正、{marginal['negative_ci']}个全负；{conclusions['quality_equal_across_all_k']}个集合的质量点估计在四个k完全相同。各比较重用任务且候选范围重叠，不能作为独立成功次数。四个k点不支持普适scaling/power law。",'',
        '## 结果与判断','',table(['增加观察','同集合比较数','点估计提高 / 降低','95%CI全正 / 全负'],[
            [transition.replace('_to_',' → '),values['n'],f"{values['positive_points']} / {values['negative_points']}",
             f"{values['positive_ci']} / {values['negative_ci']}"] for transition,values in by_step.items()]),'',
        decision,'',
        table(['范围','Benchmark','Shared k=0 / %','Shared k=3 / %','k3−k0 / pp [95% CI]'],[
            [SCOPE_NAMES[r['scope']],r['benchmark'],
             fmt(get_row(rows,r['portfolio'],'evidence_shared',0)['quality'],percent=True),
             fmt(get_row(rows,r['portfolio'],'evidence_shared',3)['quality'],percent=True),
             fmt(r['quality_delta_pp'],sign=True)+' ['+fmt(r['quality_ci_low_pp'])+', '+fmt(r['quality_ci_high_pp'])+']']
            for r in cumulative]),'',
        '共享模型跨k保持不变。相邻Δ反映这些历史输入下新增信息怎样改变最终配置选择，既可能改善，也可能无变化或退化；不是仅把预测AUROC变高等同为任务质量提高。','',
        '![新增一次诊断的配对质量差](marginal_quality.png)','','[矢量 SVG](marginal_quality.svg)','',
        '### 每个范围的benchmark等权宏平均','',macro,'',
        '宏平均不跨范围池化。Family宏平均另存 [macro_quality.csv](macro_quality.csv)，其中两个Hotpot视图先合成一族；缺少必要benchmark则对应宏平均NA。这里不把各benchmark CI平均成宏平均CI。','',
        '## 各benchmark的quality与k','',
        '每个小图横轴为观察条数k，纵轴为原生质量百分制。实心为学习router、空心为固定/随机控制。直接固定或文本策略的横向平线是同一冻结策略的重复参考，未为它额外执行probe，也不是四次独立rollout。','',
    ]
    for scope in SCOPES:
        stem=scope+'_quality_vs_k'
        lines+=['### '+SCOPE_NAMES[scope],'',f'![{SCOPE_NAMES[scope]}]({stem}.png)','',f'[矢量 SVG]({stem}.svg)','']
    lines+=['[完整策略表](policy_tables.md)保留全部14定义、具名模型recipe、TRAIN/validation质量、quality regret、动作数与LiveMath meta/non_meta分层；[可用性表](availability.md)解释删除probe配置及缺失budget/resource后的NA。限制动作空间对照改变候选集合，不直接解释为同动作空间的算法差异。','',
        '## 共享模型与分别训练','',
        '共享模型同时学习所有k；per-k敏感性训练四个不同模型。后者有更多独立参数/超参数选择，因此优势不能直接说成“新增诊断本身更有信息”。图中正数表示共享模型质量较高；所有结果保留，不依据validation择较好的版本作为主方法。','',
        '![共享减分别训练](shared_vs_separate.png)','','[矢量 SVG](shared_vs_separate.svg)','',
        '## 动作变化是否有价值','',
        '![嵌套动作稳定性](nested_action_stability.png)','','[矢量 SVG](nested_action_stability.svg)','',
        f"原始 [{bindings['stability']['filename']}]({bindings['stability']['filename']})同时记录changed-prefix比例与这些变化对应的质量差；条件于发生变化的差只作描述，不将其误写成对所有任务的平均效果。最终质量没有增加时，稳定性增加本身不支持路由有益。",'',
        '## Token成本与全部预设效用','',
        f"完整token图覆盖{conclusions['complete_utility_portfolios']}个候选集合。每个k按真实选择的记录累加probe开销，重启成本由所选不同配置的历史结果提供。完整账本与两种regret见 [resource_tables.md](resource_tables.md)；缺失项保持NA。",'',
    ]
    if token_stem:
        lines += [f'![实际总token随k变化]({token_stem}.png)','',f'[矢量 SVG]({token_stem}.svg)','']
    if utility_stem:
        lines += [f'![全部λ的token代理效用]({utility_stem}.png)','',f'[矢量 SVG]({utility_stem}.svg)','']
    lines+=prose_protocol()
    lines += ['## Regret 与观测资源前沿','',
        '![质量reference差](quality_regret_vs_k.png)','',
        '质量regret与所选质量相对同一个乐观reference计算；不是独立于质量的第二份证据。','',
        '![观测token前沿](observed_token_frontier.png)','',
        '黑线仅连接本次验证集上观测到的非支配点，用于描述取舍，不据此选择部署策略或保证同预算收益。灰色为直接控制；有色证据策略包含probe开销。','']
    lines+=['## 保存位置与下一步','',
        '代码：`paper_router/code/e06*.py`；原始新分析产物：`paper_router/resuslts/E06/`；本目录只发布聚合表、配置审计与图，不上传逐题输入/选择/模型参数或raw outputs。最终router test继续锁定。','',
        decision,'',
        'E07需要实际支付probe、路由、切换/重启、验证、错误和重试的完整成本；若允许答案复用，应单独加入合法keep/投票等对照。真正checkpoint continuation必须有实际分支样本。当前E06无法替代这些在线证据，也不自动支持增加k=5/8或训练RL。','',
        '运行：`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.e06`。渲染：`UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_e06`。','']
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
    note_lines=['# E06 诊断证据数量分析','',
        '[完整报告与配置](../../../report/E06/analysis.md)。','',
        f"17个候选集合×3个相邻k对比：{marginal['positive_ci']}个95%区间全正、{marginal['negative_ci']}个全负；{conclusions['complete_utility_portfolios']}集合具完整token代理分析。历史重复与nested排列不是独立新任务，无新增GPU/API调用。",'',
        '![相邻诊断质量差](../../../report/E06/marginal_quality.png)','',decision,'',
        'Qwen runtime未知项：[qwen_runtime_config.json](../../../report/E06/qwen_runtime_config.json)。','']
    (note/'paper_router_e06_analysis.md').write_text('\n'.join(note_lines).rstrip()+'\n')
    return report_summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=RESULTS_DIR/'E06')
    parser.add_argument('--report',type=Path,default=REPORT_DIR/'E06')
    parser.add_argument('--note-date',default='20260909')
    args=parser.parse_args()
    print(json.dumps(generate(args.source,args.report,args.note_date),indent=2,ensure_ascii=False))
