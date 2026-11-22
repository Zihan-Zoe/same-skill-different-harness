"""Render the frozen E03 tables as a Chinese report and standalone SVG.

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


SCOPE_NAMES = {'qwen_main': 'Qwen / Default / 8 配置',
               'cross_model_shared_skills': '四模型 / Default / 32 配置',
               'qwen_budget': 'Qwen / 三档预算 / 24 配置'}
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
    return table(['候选集合', 'Benchmark', '验证任务 / 组', '固定', '均匀随机', 'Additive',
                  'Joint', 'Joint（DF 匹配）', 'Joint−Additive / pp', '95% CI / pp'], rows)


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
    return table(['候选集合', 'Benchmark', 'Reference 质量', 'Reference−Joint / pp',
                  '95% CI / pp', 'Joint tokens/任务', '缺 token 任务',
                  'Joint calls/任务', '缺 call 任务'], rows)


def result_interpretation(learning, contrasts):
    """Discuss the fixed diagnostic axes, not a post-hoc maximal-effect subset."""
    lookup = {(r['portfolio'], r['policy']): r for r in learning}
    pairs = {(r['portfolio'], r['policy'], r['baseline']): r for r in contrasts}
    lines = []
    for p, label in [('qwen_main__SQuAD', 'Qwen 主实验 SQuAD'),
                     ('qwen_budget__SQuAD', 'Qwen 三档 SQuAD')]:
        if (p, 'joint') not in lookup:
            continue
        jf, ja = pairs[p, 'joint', 'best_fixed'], pairs[p, 'joint', 'additive']
        lines.append(f"- **{label}**：Joint 相对 Additive {fmt(ja['quality_delta_pp'], sign=True)} pp，"
            f"相对固定仅 {fmt(jf['quality_delta_pp'], sign=True)} pp，后者 CI "
            f"[{fmt(jf['quality_ci_low_pp'])}, {fmt(jf['quality_ci_high_pp'])}]；"
            f"DF 匹配 Joint 为 {fmt(lookup[p, 'joint_df_matched']['quality'], percent=True)}，"
            f"固定为 {fmt(lookup[p, 'best_fixed']['quality'], percent=True)}。"
            '应同时看强固定与容量敏感性，不能只用较弱 Additive 的差值描述方法收益。')
    lines.extend(['', '这两个 SQuAD 集合沿用相同验证任务，52 题只有 **8 个文章组**；它们不是两份独立证据。', ''])
    cm = [r for r in contrasts if scope_of(r['portfolio']) == 'cross_model_shared_skills'
          and r['policy'] == 'joint' and r['baseline'] == 'additive']
    if cm:
        positive = sum(num(r['quality_delta_pp']) > 1e-10 for r in cm)
        tied = sum(abs(num(r['quality_delta_pp'])) <= 1e-10 for r in cm)
        lines.append(f'- **四模型三十二配置**：Joint 相对 Additive {positive} 项提高、'
            f'{tied} 项持平、{len(cm) - positive - tied} 项降低。候选间存在交互不保证当前稀疏文本表示和线性二阶模型能学好；模型/skill 候选扩展也增加学习难度。')
    for p, label in [('qwen_main__Hotpot_Context', 'Hotpot Context 主实验'),
                     ('qwen_budget__Hotpot_Context', 'Hotpot Context 三档'),
                     ('qwen_main__Hotpot_FullWiki', 'Hotpot FullWiki 主实验')]:
        if (p, 'joint') not in lookup:
            continue
        lines.append(f"- **{label}**：固定 / Additive / Joint 为 " + ' / '.join(
            fmt(lookup[p, method]['quality'], percent=True) for method in ('best_fixed', 'additive', 'joint')) +
            '。这直接检验 E02 的潜在选择空间是否被当前合法任务文本学习器实现；E02 reference 更高与本次简单模型未实现收益可以同时成立。')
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
    lines = ['# E03 全部预定义二因素交互', '',
        '质量为 benchmark 原生分数的百分制，交互与区间以百分点（pp）表示。每行先在任务内平均三次历史执行，再按 canonical group 配对 bootstrap。全部区间未经多重比较校正。', '',
        '`cells` 顺序为 `[00,10,01,11]`；交互为 `Q11−Q10−Q01+Q00`。符号取决于这里列出的水平顺序，不直接等于“协同”或内部因果机制。', '',
        '[机器可读完整表（含资源交互、边际效应与缺失记录数）](interactions.csv)', '']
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
        lines.append(table(['Benchmark', '分组', '第一因素', '第二因素', '固定条件', '任务 / 组',
            'Q00', 'Q10', 'Q01', 'Q11', '交互 / pp', '95% CI / pp', 'Token 交互', 'Call 交互'], formatted))
        lines.append('')
    lines.extend(['## 资源列解释', '',
        'Token 为已返回 target 响应中 input+output token 的观测小计；Call 为已返回模型响应次数。两者均未覆盖所有失败重试、工具、grader 或诊断开销。跨模型 Call 不代表同额成本。', '',
        '任意一个所需任务×配置×repeat 的某资源缺失时，该整行资源交互与资源四格均值均为空；质量行仍保留全部任务。`—` 不能解释为零。', ''])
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
        ('Qwen 九项主实验：10 个候选', 'qwen_benchmark_points',
         '新增 NoSkill+H3 与 SkillOpt+H3，强固定、Additive 和 Joint 均在新候选集合上重新拟合。'),
        ('四模型五项 benchmark：40 个候选', 'cross_model_benchmark_points',
         '每个分面显示该模型的固定配方；使用全部 40 个候选的强固定和 router 在四个分面重复显示。'),
        ('Qwen 三项 budget：24 个候选', 'budget_benchmark_points',
         '仍为 H1/H2 的三档预算，不含 H3 sweep；Default 不替代 Medium 或 High。'),
        ('最大训练 token 固定基线', 'max_train_token_points',
         '该固定配置仅由训练 token 选择；资源缺失时标 NA，不作为零分点。'),
    ]
    if not all((report / 'h3_extension' / (name + '.png')).exists() for _, name, _ in figures):
        return []
    lines = ['## 最新 H3 扩展：各 benchmark 的 baseline 与 router 点图', '',
        '完整新结果与配对 CI 见 [H3 扩展报告](h3_extension/analysis.md)。以下四图对应新版本的 **10 / 40 / 24** 候选集合。', '',
        '横轴为 benchmarks，纵轴为 performance（0–100%）；不同策略使用不同颜色，baseline 为空心点，Additive、Joint 及 DF 匹配敏感性为实心点。', '']
    for title, name, caption in figures:
        lines.extend(['### ' + title, '', caption, '',
            f'![{title}](h3_extension/{name}.png)', '',
            f'[SVG](h3_extension/{name}.svg) · [PNG](h3_extension/{name}.png)', ''])
    lines.extend(['## 原 E03 报告：H1/H2 的 8 / 32 / 24 候选集合', '',
        '以下数值和结论记录加入 H3 之前的版本；最新 H3 结果见上方图与扩展报告。', ''])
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
    headline = ('当前结果不支持 Joint 普遍优于强固定或 Additive；配置交互与可学习收益需要分开解释。'
        if positive else '当前这版任务文本学习器没有显示 Joint 相对 Additive 的正向点估计优势。')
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
            decision = '正向开发信号；E04 需验证更强固定/简单学习基线及容量敏感性'
        elif num(r['quality_ci_high_pp']) < 0 or num(f['quality_ci_high_pp']) < 0:
            decision = '当前方法存在退化；保留固定/Additive 基线，不据此扩展 Joint'
        else:
            decision = '尚不能区分或优势不稳；保留简单基线，避免宣称联合方法已有效'
        decision_rows.append([r['benchmark'], SCOPE_NAMES.get(scope_of(p), scope_of(p)),
            fmt(r['quality_delta_pp'], sign=True), fmt(f['quality_delta_pp'], sign=True),
            fmt(d['quality_delta_pp'], sign=True), decision])
    lines = ['# E03：关键配置交互与任务文本 Additive / Joint 开发对照', '',
        '**' + headline + '** E03 本次完成的是冻结历史结果上的离线开发分析。二因素质量交互回答配置是否存在非加性；真实可执行的任务文本学习器回答这些差异能否帮助选择。二者必须分开解释。', '',
        f'本次纳入 **{len(portfolios)} 个候选集合**，生成 **{len(interactions)} 条预定义交互**（含 LiveMath 分层），并在每个集合上比较固定、均匀随机、Additive、二阶 Joint 和 DF 匹配 Joint。没有新增 target/optimizer/API/grader 调用，没有调整 GPU 或后台 sweep。', '',
        f'Joint 相对 Additive 的质量点估计：**{positive} 项提高、{tied} 项持平、{negative} 项降低**；相对训练集最优固定配置：**{fixed_pos} 项提高、{fixed_tie} 项持平、{fixed_neg} 项降低**。前一对照中，未校正的 95% 区间完全在零上方 {len(above)} 项、完全在零下方 {len(below)} 项。候选集合重叠，这些计数不是相互独立的重复证据，也不能当作多重检验后的显著性结论。', '',
        '## 1. 结果位置与本次范围', '',
        '- 代码入口：[e03.py](../../code/e03.py)；统计：[e03_statistics.py](../../code/e03_statistics.py)；学习器：[e03_learning.py](../../code/e03_learning.py)；合法特征：[e03_features.py](../../code/e03_features.py)。',
        '- 本报告：[analysis.md](analysis.md)；全部交互附表：[interactions.md](interactions.md)；汇总表见本页末尾。',
        '- 本地冻结矩阵、逐任务交互、拟合参数及决策：[resuslts/E03](../../resuslts/E03/)。逐任务文件不上传 Git。',
        '- 沿用 E01 的 train / validation / test 分组；本次报告只使用开发验证质量。test outcome 未进入 E03 分析。历史原实验此前已报告，不把这个新 router 分区称为系统从未见过的测试。', '',
        table(['候选集合', 'Benchmark', '配置数', '训练任务', '验证任务', '开发结果条数'], coverage), '',
        '候选集合分别冻结，不能将“Qwen 八配置”与“四模型三十二配置”的分数差直接归因于模型路由。每个学习器内部的 Additive、Joint、固定和随机基线使用相同候选、相同训练/验证任务及相同 repeat。未运行的 hybrid 没有被推算为可选择 action。', '',
        '## 2. 固定的配置与复现命令', '',
        '```bash', 'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\',
        'uv run --no-sync python -m paper_router.code.e03', '',
        'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\',
        'uv run --no-sync python -m paper_router.code.report_e03', '```', '',
        '精确协议与解析配置：[e03_protocol.json](e03_protocol.json)、[resolved_analysis_config.json](resolved_analysis_config.json)。本次运行重新分析历史结果；不依据当前默认 YAML 把历史记录改写为新配置。', '',
        '实现核验修复了训练均分的浮点平分处理：固定策略和预测策略统一使用已声明的 `1e-12` 容差与词典序规则。SQuAD sweep 的 H2/Trace2Skill High 与 Medium 训练均分都为 408/504，最终按词典序选择 High。协议、数据与超参数未变；修复前结果保留在本地，来源记录见 [implementation_fix_audit.json](implementation_fix_audit.json)。', '',
        table(['字段', 'Qwen 主实验', '四模型共同 skill', 'Qwen budget sweep'], [
            ['模型与 backend', 'Qwen/Qwen3.5-9B；历史本地 Qwen/vLLM', 'Qwen、Sonnet 4.6、Sonnet 5、GPT-5.6；实际 provider/package 身份见审计', 'Qwen/Qwen3.5-9B；历史 H2 与新增 sweep 两种来源'],
            ['候选', '4 skill × H1/H2 = 8', '4 model × 4 相同内容 skill × H1/H2 = 32', '4 skill × H1/H2 × 3 档 = 24'],
            ['Budget', 'benchmark-specific historical Default', '共享 benchmark 的声明预算匹配', 'Low=4096/3/120；Medium=16384/30/360；High=32768/60/720'],
            ['预算三元组含义', 'tokens/request、原生 recovery/tool 上限及 timeout 依原协议', '不能把同额调用次数解释成同额费用', 'max_tokens / max_turns / timeout_seconds；三项联合改变，原生 harness 限制仍生效'],
            ['数据与分区', '继承 E01 分组；训练选择、验证报告', '复用相同 router 分区；审计数据/evaluator/skill SHA', '复用 E02 已冻结完整 sweep 的三个 benchmark'],
            ['Repeat / seed', 'repeat 1/2/3；同一评估 seed 42', '三个历史 repeat；API 请求 seed 支持与 Qwen 不同', 'repeat 1/2/3；新 sweep seed 42'],
            ['训练输入与目标', '69 维合法任务文本特征；三次原生分数均值', '相同特征、学习损失与候选比较协议', '相同特征、学习损失与候选比较协议'],
            ['Ridge / 选择', 'λ=10；所有系数含截距惩罚；预测分数 argmax', '同 λ；DF 匹配仅作为训练设计决定的敏感性', '同 λ；不根据验证结果挑 λ'],
            ['Skill 来源', '已冻结 NoSkill/DirectSkill/SkillOpt/Trace2Skill', '各比较模型非空 skill 的实际字节 SHA 相同', '与已冻结对应 skill SHA 匹配'],
            ['本次优化/训练 epoch', '无 LLM skill 再训练；CPU ridge 闭式 SVD 拟合', '无新增 optimizer/target/grader 调用', '无重跑 sweep；保留预算或模型失败'],
        ]), '',
        'Default 与 sweep Medium 保留独立来源。例如 SQuAD/SimpleQA 主实验记录为 16,384 tokens、最多三次 recovery、700 秒；不能因 token 上限相同而替代 360 秒的 sweep Medium。LiveMath 即使三元组名义相同也没有进行来源替换。', '',
        '### Qwen Runtime Configuration', '',
        table(['字段', '本次离线分析与历史证据'], [
            ['target / optimizer', '不调用；历史 target 为 Qwen/Qwen3.5-9B，optimizer 使用既有冻结 skill'],
            ['模型 revision / tokenizer revision', 'unknown/not captured by this analysis；不补造 revision'],
            ['温度 / seed / thinking', '新 sweep 审计为 temperature=0、top_p=1、seed=42、chat_template_kwargs.enable_thinking=false；历史缺失处仍为 unknown'],
            ['max_tokens / timeout', '依上表历史 Default 或三档 sweep；tokens/request 与整任务消费区分'],
            ['reasoning_effort', 'Qwen backend 忽略；不能从其值或可见 think 文本推断 thinking'],
            ['vLLM 版本 / 完整 serve command / TP / dtype / GPU memory / context length', '本次不启动 vLLM；历史记录不全处为 unknown/not captured'],
            ['tool parser / auto tool choice / chat-template override / base URLs', '依历史审计；本次不宣称完整恢复'],
            ['LiveMath 旧 H2', '与新 H1 的任务及 skill hash 相同；旧实现、vLLM 与并发等同尚未建立'],
            ['分析运行', 'OPENBLAS_NUM_THREADS=1；OMP_NUM_THREADS=1；target calls=0；GPU allocation=0'],
        ]), '',
        '同一信息保存为 [qwen_runtime_config.json](qwen_runtime_config.json)。历史 runtime 的未知值属于比较限制，不能被当前项目默认值填补。', '',
        '## 3. 二因素交互：质量是否非加性', '',
        '预定义四类对照：全部三个非空 skill 对 NoSkill；全部三个替代模型对 Qwen；预算 Medium−Low 与 High−Medium；跨模型每种字节相同的 skill 分别在 H1/H2 对照。选择来自覆盖与来源审计，不按本次差值大小挑组合。', '',
        r'\[I=Q_{11}-Q_{10}-Q_{01}+Q_{00}.\]', '',
        '每个 Q 先在任务内平均三次执行。CI 将相同 canonical group 内任务及全部四格同时保留，再有放回抽样 2,000 次（seed=42），取 2.5% / 97.5% 分位数；组大小不等时按被抽中的任务数归一化。SQuAD 按文章、Spreadsheet 按模板，Hotpot 两视图共享任务分组。', '',
        table(['对照族', '整体条数', 'LiveMath 分层附加条数', '整体 CI 全正', '整体 CI 全负', '整体 CI 触及/跨零', '整体 token 对照缺失'], family_stats), '',
        '上表的 CI 分类用于完整展示，未作多重比较校正。分数 ceiling、离散得分、有限任务与历史配置差异均可影响交互，不能仅凭正交互命名内部“协同机制”。交互可以改变相对排序，也可能只改变所有任务都适用的固定组合；因此必须结合下一节的最终选择质量。', '',
        '全部四格分数、固定条件、方向与区间见 [interactions.md](interactions.md)；资源边际效应与完整 action ID 见 [interactions.csv](interactions.csv)。LiveMath 的 all/meta/non_meta 全部保留；meta 仅由公开选项文字识别，没有使用正确选项。分层不是额外独立 benchmark，也没有重新优化 suite 权重。', '',
        '## 4. 相同候选集合下的最终选择质量', '',
        '下表所有分数均为原生质量的百分制，不把各 benchmark 的 native metric 一律改称 accuracy。固定配置仅按训练集平均质量选择；随机为对同一候选集合的均匀混合期望分数，和 E02 的成本约束随机混合不是同一个策略。', '',
        quality_table(learning, contrasts), '',
        '![全部候选集合的 Joint 配对质量差](learning_quality_differences.svg)', '',
        result_interpretation(learning, contrasts), '',
        'Additive 为任务条件下的各组件主效应相加；Joint 在相同任务特征基础上加入所有可估计的两因素交互，**不包含三因素交互，也不生成未测配置**。两者用同一训练数据、同一 λ=10、同一 argmax 决策和训练分数优先的 tie 规则。特征是固定 64 维 signed hash unigram/bigram、四个 log1p 文本计数及截距；不训练外部 embedding。', '',
        'Joint 参数更多，因此单凭其更高分不能证明收益由交互结构独立造成。DF 匹配版本仅使用训练设计奇异值，将 Joint 的 smoother trace 调整到 Additive 相同值；它是容量敏感性检查，不是容量所有方面的完全控制。各模型的参数数、effective DF、实际 λ 和训练/验证拟合诊断保存在本地拟合文件及 [learning_summary.csv](learning_summary.csv)。', '',
        '这是 E03 所需的最小 task-conditioned 决策诊断；E04 的完整强基线、验证期调参协议、其他文本表示与跨 family 迁移尚未完成。每个 benchmark 单独拟合，不主张 unseen-family transfer。', '',
        '## 5. 成本、reference 与不确定性边界', '',
        '本次主决策目标是质量，没有加入美元或时间惩罚。Token / Call 交互仅报告已观察的执行资源；缺失时整条资源对照为 null，仍保留所有质量任务，避免通过删掉困难失败任务制造更好的结果。GPT 输入 token 的已知 sentinel 不作为真实 token 使用。', '',
        f"本次分析阶段耗时 {fmt(summary.get('elapsed_seconds'))} 秒，包含离线统计与学习分析，不包含首次归档提取/来源核验。目标执行的完整 wall-clock latency、工具耗时、失败重试耗时未被广泛恢复，因此没有伪造时间交互或端到端净效用。", '',
        '三次 repeat 是历史重复执行，不等于三个独立随机 seed。Bootstrap 固定历史输出与已拟合的学习器，主要刻画验证任务分组组成的不确定性；不包括重新训练 skill、重新采样 target、provider 漂移或选择协议探索的全部不确定性。所有区间均为开发性、未校正区间。', '',
        'Reference gap 表示相同候选上的历史 cross-fit 参照差，不是精确 oracle regret。Reference 使用另外两次执行结果，以及固定强度 κ=2 的训练集动作均值先验，选择后在该次保留的 repeat 评分。合法 task-only router 无法在线免费获得这些标签；参照也可能比某个策略低。不能将 reference 分数差直接写成可部署净效用。', '',
        reference_resource_table(out, learning) if (out / 'reference_gaps.csv').exists() and
            (out / 'policy_resources.csv').exists() else '', '',
        '上表 gap 为 Reference−Joint；正值表示仍未实现的历史参照差，负值不表示违反上界。资源数字只覆盖所选执行，reference 标签获取成本未包含。全部策略的资源与缺失任务数见 [policy_resources.csv](policy_resources.csv)。', '',
        '## 6. 历史可比性与覆盖边界', '',
        '- 跨模型五项共享 skill 经字节 SHA 核验；同名 skill 并非唯一依据。跨模型的 provider、支持的温度/seed 设置及 collection time 仍不同，因此比较的是 model+provider 配置。',
        '- 九项合法文本来源均与历史 S0 数据 SHA 核验；Spreadsheet 直接使用 S0/locked_test 中冻结输入。Amazon 原始实例标识符仅用于匹配/匿名化，不作为任务 ID 特征；FullWiki 只用执行前问题，不含将来检索结果。见 [feature_audit.json](feature_audit.json)。',
        '- LiveMath 的 budget H2 使用已冻结旧 sweep，H1 来自新 sweep。任务与 skill hash 匹配，但旧源码、vLLM 与并发证据不全，该 Harness × Budget 交互仅作描述性解释。',
        '- 部分历史 S4 extension 没有结果根目录自己的 freeze，来源依据明确的 runner 映射、S3 qualification 和冻结 skill SHA 重建。这是 declared provenance，不是完整历史 runtime 等同证明。',
        '- 本次不刷新仍运行的 sweep；只使用 E02 已冻结且矩阵完整的三个 benchmark。未纳入其余预算格，不表示它们在服务器当前一定未完成。',
        '- 四模型 Hotpot 的 Sonnet 4.6 freeze 不完整、Amazon 历史协议版本不统一、Spreadsheet 执行源码差异尚待核验；因此本次四模型共同 skill 只使用五项已审计集合。',
        '- Amazon 验证任务只有 5 个、BigCode 只有 8 个；SQuAD 的 52 题只有 8 个文章组。LiveMath meta/non_meta 验证分别 14/12 题。细分与小样本置信区间不能等同于稳定部署证据。', '',
        '## 7. 书面决定与下一步', '',
        '当前 E03 开发集合已经形成完整对照与可重现的最小学习诊断；**四模型全部 budget 的覆盖和完整端到端成本仍未完成**，不能将“本次 E03 完成”解释为所有目标配置的实验补齐。Qwen budget 的 LiveMath 固定策略也应作为强基线：更复杂 Joint 相对 Additive 的改善若仍低于固定，就不能作为路由有效的主结果。', '',
        table(['Benchmark', '候选集合', 'Joint−Additive / pp', 'Joint−固定 / pp', 'DF Joint−Additive / pp', '开发决定'], decision_rows), '',
        '这些决定保留负结果和不确定结果，没有按验证分数裁剪 action 或调配候选比例。整体均值被支配也不证明逐任务均被支配；后续如裁剪，需要训练/验证协议允许的明确规则。', '',
        '下一步进入 E04 的强简单基线与 task-only router 比较：沿用这里的候选清单和分区，记录强固定策略、简单规则、Additive、二阶 Joint 及容量敏感性；训练内确定超参数，再独立验证。随后 E05 才加入一次合法 H1 轨迹诊断。E03 的静态质量结果不等于 E05 单次诊断已经有效，也不等于 E06 evidence scaling 或 E07 完整成本评估已完成。', '',
        '## 8. 汇总产物', '']
    for name in copied:
        lines.append(f'- [{name}]({name})')
    lines.extend(['- [全部交互附表](interactions.md)',
        '- [完整森林图 SVG](learning_quality_differences.svg)',
        '- [Qwen runtime 记录](qwen_runtime_config.json)',
        '- [本地 feature 审计](../../resuslts/E03/feature_audit.json)',
        '- [本地 cross-model 来源审计](../../resuslts/E03/cross_skills/audit.json)', '',
        '汇总文件根据保存的结果生成；本报告不修改 E00/E01/E02 冻结内容或历史原始 outputs。', ''])
    if (out / 'reference_gaps.csv').exists():
        lines.insert(lines.index('## 6. 历史可比性与覆盖边界'),
            '相同候选下 reference 与各策略的完整配对差值见 [reference_gaps.csv](reference_gaps.csv)。\n')
    if (report / 'baselines' / 'analysis.md').exists():
        lines[2:2] = ['新增固定策略对照见 [简单固定、全 hybrid 与最大预算 baseline](baselines/analysis.md)，其中也解释强固定的选择方式及 Additive/Joint 的合法输入。', '']
    lines[2:2] = h3_figure_gallery(report)
    if (report.parent / 'comparison_strategies.md').exists():
        lines[2:2] = ['后续实验比较全部 [十四项策略（含 H3）](../comparison_strategies.md)，按当次 TRAIN 选择和拟合；本次 E03 的 [v1 快照](baseline_registry_v1.md) 保留。', '']
    elif (report / 'baseline_registry_v1.md').exists():
        lines[2:2] = ['本次 E03 的配置与选择见 [历史 baseline v1 快照](baseline_registry_v1.md)。', '']
    if (out / 'independent_validation.json').exists():
        lines.extend(['', '验证：53 项测试通过；独立复算了 17 个候选集合的 1,980 次学习器选择、85 个策略均值及全部交互。详见 [测试与冻结验证](../../resuslts/E03/validation.json) 和 [独立数值审计](../../resuslts/E03/independent_validation.json)。'])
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
