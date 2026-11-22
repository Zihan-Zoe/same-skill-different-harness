"""E10 action-landscape decomposition over the frozen E09 nine-action DEV set.

This is a descriptive, outcome-aware diagnostic.  It never trains a deployable
router and never opens protected TEST outcomes.  NoSkill/H1/Default is used only
as an external reference for the 4x2 interaction grid; it is not added to the
nine-action Oracle set.
"""
from __future__ import annotations

from collections import Counter
import os
import time

import numpy as np

from paper_router.code import e08 as e
from paper_router.code.e03_inputs import read_gz
from paper_router.code.e03_statistics import paired_difference
from paper_router.code.e06_inputs import PROBE_ACTION


VERSION='action_landscape_v1'
D=e.io.RESULTS_DIR/'E10'/VERSION
R=e.ROOT/'paper_router/report/E10'/VERSION
DATED=e.ROOT/'paper_router/report/dated/20260911'
PARENT=e.io.RESULTS_DIR/'E09/trajectory_rbf_scaling_v1'
SKILLS=('no_skill','direct_synthesis','skillopt','trace2skill')
HARNESSES=('H1','H2')
HIGH_ACTIONS=('Qwen|H2|skillopt|High','Qwen|H2|trace2skill|High')
REFERENCE='Qwen|H2|trace2skill|Default'
COMMAND=('OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
         'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache '
         'MPLCONFIGDIR=/tmp/paper-router-mpl uv run --no-sync python '
         '-m paper_router.code.e10_action_landscape_v1')


def serial(value):
    if isinstance(value,np.ndarray):return serial(value.tolist())
    if isinstance(value,dict):return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serial(v) for v in value]
    if isinstance(value,(np.integer,np.bool_)):return value.item()
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    return value


def save(path,value):e.io.save(path,serial(value))


def action(harness,skill,budget='Default'):
    return f'Qwen|{harness}|{skill}|{budget}'


def floats(value):
    return np.asarray([[np.nan if x is None else float(x) for x in row] for row in value],float)


def raw_inputs(benchmarks):
    rows=read_gz(e.io.RESULTS_DIR/'E03/core_records.jsonl.gz')
    rows=[r for r in rows if r['benchmark'] in benchmarks and r['split']=='validation'
          and r['regime']=='main_Default' and r['model']=='Qwen'
          and r['harness'] in HARNESSES and r['skill'] in SKILLS]
    lookup={}
    for row in rows:
        key=(row['benchmark'],row['task_id'],row['action'],row['repeat'])
        if key in lookup:raise ValueError('Duplicate raw Default execution: '+str(key))
        lookup[key]=row
    return rows,lookup


def task_ids(vector):
    benchmark=vector['benchmark'];prefix=benchmark+'::'
    if any(not t.startswith(prefix) for t in vector['tasks']):raise ValueError('Task prefix mismatch')
    return [t[len(prefix):] for t in vector['tasks']]


def external_probe(vector,lookup):
    b=vector['benchmark'];tasks=task_ids(vector);values=[]
    for i,task in enumerate(tasks):
        rr=[lookup[b,task,PROBE_ACTION,r] for r in (1,2,3)]
        if any(row['canonical_group']!=vector['groups'][i] for row in rr):
            raise ValueError('External probe canonical group mismatch')
        values.append(np.mean([row['score'] for row in rr]))
    return np.asarray(values,float)


def qvector(vector,lookup,actions,requested):
    if requested in actions:
        return np.asarray(vector['candidate_quality'],float)[:,actions.index(requested)]
    if requested==PROBE_ACTION:return external_probe(vector,lookup)
    raise KeyError(requested)


def performance_matrices(vectors,lookup,actions):
    rows=[]
    for v in vectors:
        b=v['benchmark']
        for budget in ('Default','High'):
            for skill in SKILLS:
                for harness in HARNESSES:
                    a=action(harness,skill,budget)
                    available=a in actions or (a==PROBE_ACTION and budget=='Default')
                    q=qvector(v,lookup,actions,a) if available else None
                    rows.append(dict(benchmark=b,budget=budget,skill=skill,harness=harness,
                        action=a,availability=('external_reference' if a==PROBE_ACTION else
                            'nine_action_candidate' if available else 'unavailable'),
                        tasks=len(q) if q is not None else 0,
                        performance=None if q is None else 100*float(q.mean())))
    # Benchmark-equal macro preserves missing cells instead of changing denominator silently.
    for budget in ('Default','High'):
        for skill in SKILLS:
            for harness in HARNESSES:
                cells=[r for r in rows if r['budget']==budget and r['skill']==skill
                       and r['harness']==harness and r['benchmark']!='Benchmark-equal macro']
                values=[r['performance'] for r in cells]
                rows.append(dict(benchmark='Benchmark-equal macro',budget=budget,skill=skill,
                    harness=harness,action=action(harness,skill,budget),
                    availability=('available_all_benchmarks' if all(x is not None for x in values)
                                  else 'unavailable'),tasks=sum(r['tasks'] for r in cells),
                    performance=float(np.mean(values)) if all(x is not None for x in values) else None))
    return rows


def transition_rows(vectors,lookup):
    rows=[];private=[]
    for v in vectors:
        b=v['benchmark'];tasks=task_ids(v);groups=v['groups']
        for skill in SKILLS:
            h1,h2=action('H1',skill),action('H2',skill)
            transitions=[];task_delta=[]
            for task in tasks:
                one=[]
                for repeat in (1,2,3):
                    left=float(lookup[b,task,h1,repeat]['score']);right=float(lookup[b,task,h2,repeat]['score'])
                    if left not in (0.,1.) or right not in (0.,1.):
                        raise ValueError('Transition matrix requires binary execution scores: '+b)
                    transitions.append((left,right));one.append(right-left)
                task_delta.append(float(np.mean(one)))
            n=len(transitions);counts=Counter(('1->1' if x==y==1 else '0->0' if x==y==0
                else '0->1' if x==0 else '1->0') for x,y in transitions)
            stat=paired_difference(100*np.asarray(task_delta),groups)
            row=dict(benchmark=b,skill=skill,tasks=len(tasks),executions=n,
                rescue_pct=100*counts['0->1']/n,preserve_pct=100*counts['1->1']/n,
                regression_pct=100*counts['1->0']/n,stay_fail_pct=100*counts['0->0']/n,
                net_pp=100*(counts['0->1']-counts['1->0'])/n,
                paired_delta_pp=stat['mean'],ci_low_pp=stat['ci_low'],ci_high_pp=stat['ci_high'])
            if abs(sum(row[k] for k in ('rescue_pct','preserve_pct','regression_pct','stay_fail_pct'))-100)>1e-9:
                raise AssertionError('Transition rates do not close')
            rows.append(row);private.append(dict(benchmark=b,skill=skill,tasks=tasks,groups=groups,
                task_delta=task_delta,execution_pairs=transitions))
    for skill in SKILLS:
        cells=[r for r in rows if r['skill']==skill and r['benchmark']!='Benchmark-equal macro']
        means=np.asarray([r['net_pp'] for r in cells]);stat=paired_difference(means,[r['benchmark'] for r in cells])
        rows.append(dict(benchmark='Benchmark-equal macro',skill=skill,
            tasks=sum(r['tasks'] for r in cells),executions=sum(r['executions'] for r in cells),
            **{k:float(np.mean([r[k] for r in cells])) for k in
               ('rescue_pct','preserve_pct','regression_pct','stay_fail_pct')},
            net_pp=float(means.mean()),paired_delta_pp=stat['mean'],
            ci_low_pp=stat['ci_low'],ci_high_pp=stat['ci_high']))
    return rows,private


def interaction_rows(vectors,lookup,actions):
    rows=[];private=[]
    for v in vectors:
        b=v['benchmark'];groups=v['groups']
        q00=qvector(v,lookup,actions,PROBE_ACTION);q01=qvector(v,lookup,actions,action('H2','no_skill'))
        for skill in ('direct_synthesis','skillopt','trace2skill'):
            q10=qvector(v,lookup,actions,action('H1',skill));q11=qvector(v,lookup,actions,action('H2',skill))
            residual=q11-q10-q01+q00;stat=paired_difference(100*residual,groups)
            rows.append(dict(benchmark=b,skill=skill,tasks=len(residual),
                no_skill_h1=100*float(q00.mean()),no_skill_h2=100*float(q01.mean()),
                skill_h1=100*float(q10.mean()),skill_h2=100*float(q11.mean()),
                interaction_pp=stat['mean'],ci_low_pp=stat['ci_low'],ci_high_pp=stat['ci_high']))
            private.append(dict(benchmark=b,skill=skill,groups=groups,residual=residual))
    for skill in ('direct_synthesis','skillopt','trace2skill'):
        cells=[r for r in rows if r['skill']==skill and r['benchmark']!='Benchmark-equal macro']
        values=[r['interaction_pp'] for r in cells];stat=paired_difference(values,[r['benchmark'] for r in cells])
        rows.append(dict(benchmark='Benchmark-equal macro',skill=skill,
            tasks=sum(r['tasks'] for r in cells),
            **{k:float(np.mean([r[k] for r in cells])) for k in
               ('no_skill_h1','no_skill_h2','skill_h1','skill_h2')},
            interaction_pp=stat['mean'],ci_low_pp=stat['ci_low'],ci_high_pp=stat['ci_high']))
    return rows,private


def oracle_subsets(actions):
    definitions={
      'Fixed reference':[REFERENCE],
      'Skill-only Oracle':[action('H2',s) for s in SKILLS],
      'Harness-only Oracle':[action(h,'trace2skill') for h in HARNESSES],
      'Budget-only Oracle':[action('H2','trace2skill',b) for b in ('Default','High')],
      'Skill×Harness Oracle':[a for a in actions if a.endswith('|Default')],
      'Full Oracle':list(actions),
    }
    for name,subset in definitions.items():
        if len(subset)!=len(set(subset)) or not set(subset)<=set(actions):raise ValueError(name+' invalid subset')
    if len(definitions['Skill×Harness Oracle'])!=7 or len(definitions['Full Oracle'])!=9:
        raise ValueError('Restricted Oracle action cardinality changed')
    return definitions


def oracle_rows(vectors,actions,stronger_high):
    definitions=oracle_subsets(actions);rows=[];contrasts=[];private=[]
    for v in vectors:
        b=v['benchmark'];y=np.asarray(v['candidate_quality'],float);cost=floats(v['estimated_candidate_tokens'])
        groups=v['groups'];n=len(y);quality={};choices={};costs={}
        for name,subset in definitions.items():
            ids=np.asarray([actions.index(a) for a in subset]);local=y[:,ids].argmax(axis=1);choice=ids[local]
            quality[name]=y[np.arange(n),choice];choices[name]=choice;costs[name]=cost[np.arange(n),choice]
        quality['RBF-k0']=np.asarray(v['quality']['RBF-k0'],float)
        choices['RBF-k0']=np.asarray(v['choices']['RBF-k0'],int).reshape(n,6)[:,0]
        costs['RBF-k0']=np.asarray(v['restart_tokens']['RBF-k0'],float)
        for label,a in (('SkillOpt H2 High',HIGH_ACTIONS[0]),('Trace2Skill H2 High',HIGH_ACTIONS[1])):
            j=actions.index(a);quality[label]=y[:,j];choices[label]=np.full(n,j);costs[label]=cost[:,j]
        report_order=['RBF-k0','SkillOpt H2 High','Trace2Skill H2 High']+list(definitions)
        for name in report_order:
            c=costs[name];known=np.isfinite(c)
            rows.append(dict(benchmark=b,policy=name,tasks=n,performance=100*float(quality[name].mean()),
                selected_action_tokens=float(c.mean()) if known.all() else None,
                known_cost_tasks=int(known.sum()),action_counts=dict(Counter(actions[int(j)] for j in choices[name]))))
            for baseline in ('Fixed reference','RBF-k0',stronger_high):
                contrasts.append(dict(benchmark=b,policy=name,baseline=baseline,metric='performance_pp',
                    **paired_difference(100*(quality[name]-quality[baseline]),groups)))
        private.append(dict(benchmark=b,tasks=v['tasks'],groups=groups,quality=quality,choices=choices,costs=costs))
    # Benchmark-equal macro is the primary suite aggregation.
    base_rows=list(rows);benchmarks=[v['benchmark'] for v in vectors]
    order=['RBF-k0','SkillOpt H2 High','Trace2Skill H2 High']+list(definitions)
    for name in order:
        cells=[r for r in base_rows if r['policy']==name]
        rows.append(dict(benchmark='Benchmark-equal macro',policy=name,
            tasks=sum(r['tasks'] for r in cells),performance=float(np.mean([r['performance'] for r in cells])),
            selected_action_tokens=None,known_cost_tasks=sum(r['known_cost_tasks'] for r in cells),
            action_counts=dict(sum((Counter(r['action_counts']) for r in cells),Counter()))))
        for baseline in ('Fixed reference','RBF-k0',stronger_high):
            delta=[]
            for b in benchmarks:
                p=next(r['performance'] for r in base_rows if r['benchmark']==b and r['policy']==name)
                q=next(r['performance'] for r in base_rows if r['benchmark']==b and r['policy']==baseline)
                delta.append(p-q)
            contrasts.append(dict(benchmark='Benchmark-equal macro',policy=name,baseline=baseline,
                metric='performance_pp',**paired_difference(delta,benchmarks)))
    return rows,contrasts,private,definitions


def run():
    if (D/'summary.json').exists():raise RuntimeError('Completed immutable result; use a new version')
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ.get(name)!='1':raise RuntimeError(name+' must equal 1')
    started=time.time();D.mkdir(parents=True,exist_ok=True);R.mkdir(parents=True,exist_ok=True);DATED.mkdir(parents=True,exist_ok=True)
    summary09=e.io.read(PARENT/'summary.json');benchmarks=summary09['benchmarks'];stronger=summary09['stronger_fixed_high_policy']
    manifest=e.io.read(PARENT/'candidate_manifest.json');actions=manifest['actions']
    if len(actions)!=9 or PROBE_ACTION in actions:raise ValueError('E09 candidate contract changed')
    vectors=e.io.read(PARENT/'private/vectors.json');vectors=sorted(vectors,key=lambda v:benchmarks.index(v['benchmark']))
    raw,lookup=raw_inputs(benchmarks)
    # Verify complete 4 skill x 2 harness x 3 repeat Default grid for all target tasks.
    expected=sum(len(task_ids(v))*len(SKILLS)*len(HARNESSES)*3 for v in vectors)
    if len(raw)!=expected:raise ValueError(f'Default raw grid incomplete: {len(raw)} != {expected}')
    for v in vectors:
        b=v['benchmark'];tasks=task_ids(v)
        for i,t in enumerate(tasks):
            for a in [x for x in actions if x.endswith('|Default')]:
                q=np.mean([lookup[b,t,a,r]['score'] for r in (1,2,3)])
                if abs(q-float(v['candidate_quality'][i][actions.index(a)]))>1e-12:
                    raise ValueError('E09 candidate quality does not replay raw Default data')
    protocol=dict(version=VERSION,command=COMMAND,date='2026-09-11',seed=42,bootstrap_seed=42,
      bootstrap_samples=2000,scope='Six E09-eligible Qwen DEV benchmarks; nine restart actions; three historical repeats.',
      performance_matrix='4 skills x H1/H2. Default complete using seven candidates plus external NoSkill/H1 probe; High separate and missing cells explicit.',
      transitions='Same task, repeat, skill and Default budget; binary 0/1 execution outcomes; task-group paired CI.',
      interaction='Difference-in-differences relative to NoSkill and H1 at Default; task-level repeat means; canonical-group bootstrap.',
      restricted_oracle='Fixed predeclared subsets over the same nine actions; task-level max of three-repeat action means; lexical manifest-order ties.',
      cost='Selected-action execution token proxy with E09 max-fill sensitivity. Oracle search is not costed; Oracle is undeployable.',
      final_TEST_evaluated=False,new_model_calls=0,gpu_count=0)
    save(D/'protocol.json',protocol);save(D/'source_manifest.json',dict(
      parent_summary_sha256=e.io.sha((PARENT/'summary.json').read_bytes()),
      parent_candidate_sha256=e.io.sha((PARENT/'candidate_manifest.json').read_bytes()),
      parent_vectors_sha256=e.io.sha((PARENT/'private/vectors.json').read_bytes()),
      core_records_sha256=e.io.sha((e.io.RESULTS_DIR/'E03/core_records.jsonl.gz').read_bytes()),
      protected_TEST_read=False,raw_default_rows=len(raw)))
    pm=performance_matrices(vectors,lookup,actions)
    transitions,transition_private=transition_rows(vectors,lookup)
    interactions,interaction_private=interaction_rows(vectors,lookup,actions)
    oracles,contrasts,oracle_private,definitions=oracle_rows(vectors,actions,stronger)
    save(D/'performance_matrix.json',pm);save(D/'recovery_regression.json',transitions)
    save(D/'interaction_residual.json',interactions);save(D/'restricted_oracle.json',oracles)
    save(D/'contrasts.json',contrasts);save(D/'oracle_definitions.json',definitions)
    save(D/'private/vectors.json',dict(transitions=transition_private,
        interactions=interaction_private,oracles=oracle_private))
    save(D/'qwen_runtime_config.json',e.io.read(PARENT/'qwen_runtime_config.json'))
    save(D/'availability.json',dict(default_matrix='complete 4x2 using external probe reference',
      high_matrix='Only SkillOpt/H2 and Trace2Skill/H2 observed; all other High cells unavailable',
      transition='Complete Default H1/H2 for four skills',interaction='Three non-reference skills at Default',
      oracles='All five predeclared restricted/full sets complete in quality; token coverage reported separately'))
    macro={r['policy']:r['performance'] for r in oracles if r['benchmark']=='Benchmark-equal macro'}
    full_gap=macro['Full Oracle']-macro['RBF-k0']
    headroom={name:dict(performance=macro[name],delta_vs_rbf_pp=macro[name]-macro['RBF-k0'],
      fraction_of_full_observed_gap=((macro[name]-macro['RBF-k0'])/full_gap if full_gap>0 else None))
      for name in definitions}
    result=dict(status='completed_offline_DEV',benchmarks=benchmarks,actions=9,
      stronger_fixed_high=stronger,macro_performance=macro,observed_full_gap_pp=full_gap,
      restricted_headroom=headroom,elapsed_seconds=time.time()-started,new_model_calls=0,
      gpu_count=0,final_TEST_evaluated=False)
    save(D/'summary.json',result);report(result,pm,transitions,interactions,oracles,contrasts,definitions)
    internal_validate(result,pm,transitions,interactions,oracles);print(serial(result),flush=True)


def fmt(x):return 'NA' if x is None else f'{x:.2f}'


def report(summary,pm,transitions,interactions,oracles,contrasts,definitions):
    benches=summary['benchmarks'];macro='Benchmark-equal macro'
    out=['# E10：Action Landscape Decomposition','',
      '本实验使用 E09 的六项 Qwen DEV、九个 restart actions 和三次历史执行，离线拆解 action-selection headroom。没有新增模型调用或 GPU 运行，最终 TEST 未读取。结果是 outcome-aware 机制诊断；Restricted Oracle 均不可部署。','',
      '## 先读：四项问题的结果','',
      '### A. 原始 Skill × Harness performance（benchmark 等权，Default）','',
      '| Skill | H1 | H2 | H2−H1 |','|---|---:|---:|---:|']
    cells={(r['skill'],r['harness']):r for r in pm if r['benchmark']=='Benchmark-equal macro' and r['budget']=='Default'}
    for s in SKILLS:
        h1=cells[s,'H1']['performance'];h2=cells[s,'H2']['performance']
        out.append(f'| {s} | {h1:.2f} | {h2:.2f} | {h2-h1:+.2f} |')
    out += ['', '**直接回答：H2 不是对几乎所有 skill、所有 benchmark 都好。** 宏平均四个 skill 的 H2−H1 都非负，但 24 个 benchmark×skill 配对中有 6 个为负：LiveMath 的 Direct/SkillOpt/Trace2Skill 分别为 −5.13/−5.13/−10.26 pp，SQuAD 的 Direct 为 −1.28 pp，SimpleQA 的 Direct/Trace2Skill 均为 −0.52 pp。','',
      '### B. Recovery / Regression（benchmark 等权，Default）','',
      '| Skill | Rescue 0→1 | Preserve 1→1 | Regression 1→0 | Stay fail 0→0 | Net [95% CI] |',
      '|---|---:|---:|---:|---:|---:|']
    macro_transition={r['skill']:r for r in transitions if r['benchmark']=='Benchmark-equal macro'}
    for s in SKILLS:
        r=macro_transition[s];out.append(f"| {s} | {r['rescue_pct']:.2f} | {r['preserve_pct']:.2f} | {r['regression_pct']:.2f} | {r['stay_fail_pct']:.2f} | {r['net_pp']:+.2f} [{r['ci_low_pp']:+.2f}, {r['ci_high_pp']:+.2f}] |")
    out += ['', 'NoSkill 的宏平均 net 为正主要由 SQuAD 驱动；Trace2Skill 在 SQuAD 明显受益、在 LiveMath 明显回归。因而 H2 rescuability 有预测信号，与“几乎总选 H2”或“trajectory 能解决九动作排序”不是同一个结论。','',
      '### C. Skill × H2 interaction residual（benchmark 等权，Default）','',
      '| Skill | Interaction [95% CI], pp | 解释 |','|---|---:|---|']
    macro_interaction={r['skill']:r for r in interactions if r['benchmark']=='Benchmark-equal macro'}
    for s in ('direct_synthesis','skillopt','trace2skill'):
        r=macro_interaction[s];out.append(f"| {s} | {r['interaction_pp']:+.2f} [{r['ci_low_pp']:+.2f}, {r['ci_high_pp']:+.2f}] | 宏平均区间包含 0 |")
    out += ['', '没有总体 synergy 证据，但 interaction 强烈依赖 benchmark：Hotpot FullWiki 的 Direct/SkillOpt 为正，SQuAD 三个 skill 均为负。SQuAD 的负 residual 表示 H2 对 NoSkill 的增益更大，并不表示 Skill+H2 的绝对质量一定低。','',
      '### D. Restricted Oracle decomposition（benchmark 等权）','',
      '| 策略或事后参照 | Performance | Δ vs fixed reference | Δ vs RBF-k0 |',
      '|---|---:|---:|---:|']
    quick={r['policy']:r for r in oracles if r['benchmark']=='Benchmark-equal macro'}
    fixed=quick['Fixed reference']['performance'];rbf=quick['RBF-k0']['performance']
    for name in ('RBF-k0','Fixed reference','Skill-only Oracle','Harness-only Oracle','Budget-only Oracle','Skill×Harness Oracle','Full Oracle'):
        p=quick[name]['performance'];out.append(f'| {name} | {p:.2f} | {p-fixed:+.2f} | {p-rbf:+.2f} |')
    out += ['', '`Full−RBF = 10.35 pp`，其中固定 Trace2Skill-H2-Default 本身先贡献 0.85 pp；相对这个 fixed reference，剩余 observed selection headroom 是 9.50 pp。Skill-only Oracle 已取得其中 7.67 pp，Skill×Harness 只再增加 0.51 pp，加入 High 后 Full 再增加 1.31 pp。', '',
      '**因此实际结果与“主要由 skill×harness interaction 驱动”的假设不同：主要 opportunity 是固定 H2/Default 下逐题选择 skill。** Harness 和 budget 有额外空间，但 restricted Oracle 相互重叠，不能相加。','',
      '### 当前矩阵的覆盖边界','',
      '| 维度 | 当前可比覆盖 | 处理 |','|---|---|---|',
      '| Model | Qwen | Sonnet 4.6/5、GPT-5.6 未进入这个九动作共同集合 |',
      '| Default | H1/H2 × 4 skills | NoSkill-H1 是外部 probe reference，其余七格是候选 |',
      '| High | H2 × SkillOpt/Trace2Skill | 其他 High 格明确 unavailable |',
      '| H0/H3 | 不在九动作集合 | 不补零、不用其他历史配置替代；若加入需新建候选版本 |','',
      '## 1. Skill × Harness performance matrix','',
      '`NoSkill + H1 + Default` 只作为外部 reference 补足 Default 4×2 网格，不进入九动作 Oracle。High 单独成表；缺失格不以 Default 代替。','']
    for b in benches+[macro]:
        out += [f'### {b} — Default', '', '| Skill | H1 | H2 |','|---|---:|---:|']
        for s in SKILLS:
            cells={(r['skill'],r['harness']):r for r in pm if r['benchmark']==b and r['budget']=='Default'}
            out.append(f"| {s} | {fmt(cells[s,'H1']['performance'])}{'†' if s=='no_skill' else ''} | {fmt(cells[s,'H2']['performance'])} |")
        out.append('')
    out += ['† 外部固定 probe reference。','', '### High budget availability','',
      '| Benchmark | SkillOpt H2 High | Trace2Skill H2 High | Other High cells |','|---|---:|---:|---|']
    for b in benches+[macro]:
        get=lambda s:next(r['performance'] for r in pm if r['benchmark']==b and r['budget']=='High' and r['skill']==s and r['harness']=='H2')
        out.append(f'| {b} | {fmt(get("skillopt"))} | {fmt(get("trace2skill"))} | unavailable |')
    out += ['', '## 2. H1→H2 recovery / regression（Default）','',
      '| Benchmark | Skill | Rescue 0→1 | Preserve 1→1 | Regression 1→0 | Stay fail 0→0 | Net [95% CI] |',
      '|---|---|---:|---:|---:|---:|---:|']
    for r in transitions:
        out.append(f"| {r['benchmark']} | {r['skill']} | {r['rescue_pct']:.2f} | {r['preserve_pct']:.2f} | {r['regression_pct']:.2f} | {r['stay_fail_pct']:.2f} | {r['net_pp']:+.2f} [{r['ci_low_pp']:+.2f}, {r['ci_high_pp']:+.2f}] |")
    out += ['', '每一格按同 task、同 repeat 配对。Net 等于 rescue−regression，也等于二元执行得分的 H2−H1 平均变化；CI 以 canonical task group 为单位，宏平均 CI 对六个 benchmark 重采样。','',
      '## 3. Skill × H2 interaction residual（Default）','',
      '| Benchmark | Skill | NoSkill H1 | NoSkill H2 | Skill H1 | Skill H2 | Interaction [95% CI], pp |',
      '|---|---|---:|---:|---:|---:|---:|']
    for r in interactions:
        out.append(f"| {r['benchmark']} | {r['skill']} | {r['no_skill_h1']:.2f} | {r['no_skill_h2']:.2f} | {r['skill_h1']:.2f} | {r['skill_h2']:.2f} | {r['interaction_pp']:+.2f} [{r['ci_low_pp']:+.2f}, {r['ci_high_pp']:+.2f}] |")
    out += ['', '正 residual 表示该 skill 与 H2 相对 NoSkill/H1 reference 有 synergy；负值表示 antagonism。它不是因果结论，因为 skill 和历史运行配置并非本实验中新随机化。','',
      '## 4. Restricted Oracle decomposition','',
      '| Policy / Oracle | Actions | Macro performance | Δ vs fixed reference | Δ vs RBF-k0 | Fraction of 10.35 pp observed gap |',
      '|---|---:|---:|---:|---:|---:|']
    macro_rows={r['policy']:r for r in oracles if r['benchmark']==macro};rbf=macro_rows['RBF-k0']['performance'];full=macro_rows['Full Oracle']['performance'];gap=full-rbf
    fixed=macro_rows['Fixed reference']['performance']
    order=['RBF-k0','SkillOpt H2 High','Trace2Skill H2 High']+list(definitions)
    for name in order:
        n='—' if name not in definitions else str(len(definitions[name]));p=macro_rows[name]['performance'];frac=(p-rbf)/gap if gap else None
        out.append(f'| {name} | {n} | {p:.2f} | {p-fixed:+.2f} | {p-rbf:+.2f} | {"—" if name not in definitions else f"{100*frac:.1f}%"} |')
    out += ['', '### Per benchmark Oracle performance','',
      '| Benchmark | Fixed ref | Skill-only | Harness-only | Budget-only | Skill×Harness | Full | RBF-k0 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for b in benches:
        by={r['policy']:r for r in oracles if r['benchmark']==b}
        names=['Fixed reference','Skill-only Oracle','Harness-only Oracle','Budget-only Oracle','Skill×Harness Oracle','Full Oracle','RBF-k0']
        out.append('| '+b+' | '+' | '.join(fmt(by[n]['performance']) for n in names)+' |')
    out += ['', '### Selected-action token proxy（不含 Oracle 搜索）','',
      '| Benchmark | Fixed ref | Skill-only | Harness-only | Budget-only | Skill×Harness | Full |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for b in benches:
        by={r['policy']:r for r in oracles if r['benchmark']==b};names=['Fixed reference','Skill-only Oracle','Harness-only Oracle','Budget-only Oracle','Skill×Harness Oracle','Full Oracle']
        out.append('| '+b+' | '+' | '.join(fmt(by[n]['selected_action_tokens']) for n in names)+' |')
    out += ['', 'Restricted Oracle 增益互相重叠，表中的 fraction 只是“该候选子集自身覆盖多少 Full-vs-RBF observed gap”的诊断，不能相加。Full Oracle 的 10.35 pp 还包含有限三次执行下逐题取最大产生的 winner’s curse。Oracle token 仅计事后所选动作，不计穷举候选的成本；动作分布和配对区间见机器结果。','',
      '## 5. 结论与后续决策','']
    out += [f"- Full nine-action Oracle 为 **{full:.2f}%**，RBF-k0 为 **{rbf:.2f}%**，observed gap 为 **{gap:.2f} pp**。",
      f"- 可部署的固定 `Trace2Skill + H2 + Default` 已有 **{fixed:.2f}%**，比 RBF-k0 高 **{fixed-rbf:+.2f} pp**；任何后续 Router 必须同时超过这个固定基线。",
      f"- **Skill-only Oracle 为 {macro_rows['Skill-only Oracle']['performance']:.2f}%**，比 fixed reference 高 {macro_rows['Skill-only Oracle']['performance']-fixed:+.2f} pp，已覆盖 RBF-to-Full observed gap 的 {100*summary['restricted_headroom']['Skill-only Oracle']['fraction_of_full_observed_gap']:.1f}%。",
      f"- Skill×Harness Oracle 为 {macro_rows['Skill×Harness Oracle']['performance']:.2f}%，只比 Skill-only 多 {macro_rows['Skill×Harness Oracle']['performance']-macro_rows['Skill-only Oracle']['performance']:+.2f} pp；Full 再增加 High budget 后多 {full-macro_rows['Skill×Harness Oracle']['performance']:+.2f} pp。主要 opportunity 是逐题 skill 选择，复杂 harness interaction 的额外 observed headroom 较小。",
      '- H2 并非普遍有利：例如 LiveMath 三个非 NoSkill skill 的 H1→H2 net 都为负，而 SQuAD 的 NoSkill/Trace2Skill 明显为正。漂亮的 H2-rescue AUROC 不能直接推出九动作 policy value。',
      '- **E11 暂缓。** 先冻结 E10 的矩阵口径、Restricted Oracle 子集与解释；作者确认后再决定是否启动 decision-oriented Router，不在当前整理阶段增加 trajectory、恢复 Static/Adaptive selector 或新增训练。','',
      '## 6. 配置、成本和复现','',f'命令：`{COMMAND}`。','',
      '- 数据：E09 六项合格 DEV；每个 Default task×action 使用三次历史执行。High 复用 E09 审计数据。',
      '- 统计：canonical-group paired bootstrap=2,000，seed=42；宏平均对六个 benchmark 等权。',
      '- Oracle tie：E09 manifest 顺序中的第一个最大值，不按成本打破平局。',
      '- token：完整所选执行链的历史代理；High 上下文超限沿用 E09 max-fill sensitivity；不是美元成本。',
      '- Qwen：Qwen/Qwen3.5-9B；无新调用。历史 runtime 未捕获项保持 unknown，详见 `qwen_runtime_config.json`。','']
    make_figures(pm,transitions,interactions,oracles,benches)
    out += ['![Default skill-harness performance](skill_harness_performance.svg)','',
            '![Recovery and regression](recovery_regression.svg)','',
            '![Interaction residual](interaction_residual.svg)','',
            '![Restricted Oracle performance](restricted_oracle.svg)','']
    text='\n'.join(out);(R/'analysis.md').write_text(text)
    (DATED/'paper_router_e10_action_landscape_v1.md').write_text(text.replace(
      '(skill_harness_performance.svg)','(paper_router_e10_skill_harness_performance.svg)').replace(
      '(recovery_regression.svg)','(paper_router_e10_recovery_regression.svg)').replace(
      '(interaction_residual.svg)','(paper_router_e10_interaction_residual.svg)').replace(
      '(restricted_oracle.svg)','(paper_router_e10_restricted_oracle.svg)'))
    for src,name in [('skill_harness_performance.svg','paper_router_e10_skill_harness_performance.svg'),
      ('recovery_regression.svg','paper_router_e10_recovery_regression.svg'),
      ('interaction_residual.svg','paper_router_e10_interaction_residual.svg'),
      ('restricted_oracle.svg','paper_router_e10_restricted_oracle.svg')]:
        (DATED/name).write_bytes((R/src).read_bytes())


def make_figures(pm,transitions,interactions,oracles,benches):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    fig,axes=plt.subplots(2,3,figsize=(13,7));
    for ax,b in zip(axes.ravel(),benches):
        z=np.asarray([[next(r['performance'] for r in pm if r['benchmark']==b and r['budget']=='Default' and r['skill']==s and r['harness']==h) for h in HARNESSES] for s in SKILLS])
        im=ax.imshow(z,vmin=0,vmax=100,cmap='viridis');ax.set_title(b);ax.set_xticks(range(2),HARNESSES);ax.set_yticks(range(4),SKILLS,fontsize=8)
        for i in range(4):
            for j in range(2):ax.text(j,i,f'{z[i,j]:.1f}',ha='center',va='center',color='white' if z[i,j]<65 else 'black',fontsize=8)
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Performance (%)',shrink=.8);fig.savefig(R/'skill_harness_performance.svg',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharey=True)
    colors=['#2ca02c','#1f77b4','#d62728','#7f7f7f'];keys=['rescue_pct','preserve_pct','regression_pct','stay_fail_pct']
    for ax,b in zip(axes.ravel(),benches):
        bottom=np.zeros(4)
        for key,color in zip(keys,colors):
            vals=[next(r[key] for r in transitions if r['benchmark']==b and r['skill']==s) for s in SKILLS]
            ax.bar(range(4),vals,bottom=bottom,label=key.replace('_pct',''),color=color);bottom+=vals
        ax.set_title(b);ax.set_xticks(range(4),['No','Direct','SkillOpt','Trace'],rotation=25,ha='right',fontsize=8);ax.set_ylim(0,100)
    axes[0,0].legend(fontsize=7);fig.supylabel('Execution pairs (%)');fig.tight_layout();fig.savefig(R/'recovery_regression.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5));skills=('direct_synthesis','skillopt','trace2skill');offsets=(-.22,0,.22)
    for s,off in zip(skills,offsets):
        rr=[next(r for r in interactions if r['benchmark']==b and r['skill']==s) for b in benches]
        ax.errorbar(np.arange(len(benches))+off,[r['interaction_pp'] for r in rr],
          yerr=[[r['interaction_pp']-r['ci_low_pp'] for r in rr],[r['ci_high_pp']-r['interaction_pp'] for r in rr]],fmt='o',capsize=2,label=s)
    ax.axhline(0,color='black',lw=1);ax.set_xticks(range(len(benches)),benches,rotation=20,ha='right');ax.set_ylabel('Interaction residual (pp)');ax.legend();ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(R/'interaction_residual.svg');plt.close(fig)
    names=['Fixed reference','Skill-only Oracle','Harness-only Oracle','Budget-only Oracle','Skill×Harness Oracle','Full Oracle','RBF-k0']
    fig,ax=plt.subplots(figsize=(12,5.5));markers=['o','s','^','D','P','X','v']
    for name,m in zip(names,markers):
        ax.scatter(range(len(benches)),[next(r['performance'] for r in oracles if r['benchmark']==b and r['policy']==name) for b in benches],label=name,marker=m,s=50)
    ax.set_xticks(range(len(benches)),benches,rotation=20,ha='right');ax.set_ylabel('Performance (%)');ax.grid(axis='y',alpha=.25);ax.legend(ncol=4,fontsize=8);fig.tight_layout();fig.savefig(R/'restricted_oracle.svg');plt.close(fig)
    for path in R.glob('*.svg'):path.write_text('\n'.join(x.rstrip() for x in path.read_text().splitlines())+'\n')


def internal_validate(summary,pm,transitions,interactions,oracles):
    assert len(pm)==(len(summary['benchmarks'])+1)*2*len(SKILLS)*len(HARNESSES)
    assert len(transitions)==(len(summary['benchmarks'])+1)*len(SKILLS)
    assert len(interactions)==(len(summary['benchmarks'])+1)*3
    assert len(oracles)==(len(summary['benchmarks'])+1)*9
    for r in transitions:
        assert abs(sum(r[k] for k in ('rescue_pct','preserve_pct','regression_pct','stay_fail_pct'))-100)<1e-8
        assert abs(r['net_pp']-r['paired_delta_pp'])<1e-8
    save(D/'internal_validation.json',dict(status='passed',matrix_rows=len(pm),transition_rows=len(transitions),
      interaction_rows=len(interactions),oracle_rows=len(oracles),final_TEST_evaluated=False,new_model_calls=0))


def refresh_report():
    summary=e.io.read(D/'summary.json');pm=e.io.read(D/'performance_matrix.json')
    transitions=e.io.read(D/'recovery_regression.json');interactions=e.io.read(D/'interaction_residual.json')
    oracles=e.io.read(D/'restricted_oracle.json');contrasts=e.io.read(D/'contrasts.json')
    definitions=e.io.read(D/'oracle_definitions.json')
    report(summary,pm,transitions,interactions,oracles,contrasts,definitions)
    internal_validate(summary,pm,transitions,interactions,oracles)


if __name__=='__main__':
    import sys
    refresh_report() if sys.argv[1:]==['--refresh-report'] else run()
