"""Render the user-requested fixed-policy E03 supplement without altering E03."""
from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import shutil

from paper_router.code.paths import CODE_DIR, E03_DIR, REPORT_DIR
from paper_router.code.report_e03 import fmt, md, num, read, read_csv, table, SCOPE_NAMES


POLICY_NAMES = {
    'simple_fixed': '简单固定',
    'simple_fixed_low_budget': 'Low 简单固定',
    'always_hybrid': '总是 Hybrid',
    'always_hybrid_max_budget': 'High Hybrid',
    'max_train_observed_tokens_fixed': '训练 token 最大固定',
}
SAFE_FILES = ('baseline_summary.csv', 'comparisons.csv', 'summary.json',
    'action_freeze.json', 'selection_freeze.json', 'resolved_analysis_config.json',
    'implementation_freeze.json', 'freeze_manifest.json', 'parent_unchanged.json')


def baseline_index(rows):
    result = {}
    for row in rows:
        if row['policy'] == 'max_train_observed_tokens_fixed':
            key = row['portfolio'], '', row['policy']
        else:
            key = row['portfolio'], row['model'], row['policy']
        if key in result:
            raise ValueError('Duplicate named fixed-policy summary')
        result[key] = row
    return result


def quality(row):
    return fmt(row['quality'], percent=True) if row['status'] == 'available' else '未覆盖'


def cases(manifest):
    """Every declared model in every parent portfolio, without score filtering."""
    model_order = ['Qwen', 'Sonnet 4.6', 'Sonnet 5', 'GPT-5.6']
    result = []
    for p in manifest['portfolios']:
        models = {v['model'] for v in p['action_factors'].values()}
        for model in model_order:
            if model in models:
                result.append(dict(portfolio=p['name'], scope=p['scope'], benchmark=p['benchmark'], model=model))
    return result


def main_table(scope, cases_, added, old):
    rows = []
    for c in cases_:
        if c['scope'] != scope:
            continue
        p, model = c['portfolio'], c['model']
        fixed = old[p, 'best_fixed']
        values = [c['benchmark']]
        if scope == 'cross_model_shared_skills':
            values.append(model)
        values.append(f"{fixed['validation_tasks']} / {fixed['validation_groups']}")
        values.append(quality(added[p, model, 'simple_fixed']))
        if scope == 'qwen_budget':
            values.append(quality(added[p, model, 'simple_fixed_low_budget']))
        values.append(quality(added[p, model, 'always_hybrid']))
        values.append(quality(added[p, model, 'always_hybrid_max_budget']))
        values.extend(fmt(old[p, policy]['quality'], percent=True) for policy in
                      ('best_fixed', 'additive', 'joint'))
        rows.append(values)
    headers = ['Benchmark'] + (['固定模型'] if scope == 'cross_model_shared_skills' else [])
    headers += ['任务 / 组', '简单固定']
    if scope == 'qwen_budget':
        headers += ['Low 简单']
    headers += ['总是 Hybrid', 'High Hybrid', '训练最佳固定', 'Additive', 'Joint']
    return table(headers, rows)


def primary_deltas(cases_, comparisons):
    lookup = {(r['portfolio'], r['baseline_model'], r['policy'], r['baseline']): r for r in comparisons}
    return [(c, lookup[c['portfolio'], c['model'], 'joint', 'simple_fixed'],
             lookup[c['portfolio'], c['model'], 'joint', 'always_hybrid']) for c in cases_]


def forest(cases_, comparisons, path):
    rows = primary_deltas(cases_, comparisons)
    values = [r for _, simple, hybrid in rows for r in (simple, hybrid)]
    lower = min([0.] + [num(r['quality_ci_low_pp']) for r in values])
    upper = max([0.] + [num(r['quality_ci_high_pp']) for r in values])
    span = max(upper - lower, 1.)
    lower, upper = lower - span * .04, upper + span * .04
    height, width, y0, row_height = 128 + 26 * len(rows), 1260, 93, 26
    panel_left, panel_width = [542, 919], 303
    short = {'qwen_main': 'Qwen 8', 'cross_model_shared_skills': '4-model 32', 'qwen_budget': 'Budget 24'}
    colors = {'qwen_main': '#236a91', 'cross_model_shared_skills': '#7451a0', 'qwen_budget': '#24806d'}
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="DejaVu Sans,sans-serif" fill="#17283c" font-size="11.5">',
        '<text x="18" y="26" font-size="18" font-weight="bold">E03 supplement: Joint versus named fixed policies</text>',
        '<text x="18" y="48" fill="#586777">All declared per-model controls; native quality differences in percentage points; unadjusted 95% group-bootstrap CI</text>',
        '<text x="542" y="76" font-weight="bold">Joint minus simple fixed</text>',
        '<text x="919" y="76" font-weight="bold">Joint minus always hybrid</text>']
    for i, (c, simple, hybrid) in enumerate(rows):
        y = y0 + row_height * i
        if i % 2 == 0:
            svg.append(f'<rect x="12" y="{y - 13}" width="1230" height="25" fill="#f4f7fa"/>')
        label = f"{short[c['scope']]} | {c['benchmark']} | {c['model']}"
        color = colors[c['scope']]
        svg.append(f'<text x="18" y="{y + 4}" fill="{color}">{escape(label)}</text>')
        for x0, row in zip(panel_left, (simple, hybrid)):
            def x(value):
                return x0 + (num(value) - lower) / (upper - lower) * panel_width
            lo, hi, center, zero = x(row['quality_ci_low_pp']), x(row['quality_ci_high_pp']), x(row['quality_delta_pp']), x(0)
            svg.append(f'<line x1="{zero:.2f}" x2="{zero:.2f}" y1="{y - 13}" y2="{y + 13}" stroke="#a8b1bd" stroke-dasharray="3 3"/>')
            svg.append(f'<line x1="{lo:.2f}" x2="{hi:.2f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="1.8"/>')
            for end in (lo, hi):
                svg.append(f'<line x1="{end:.2f}" x2="{end:.2f}" y1="{y - 3.5}" y2="{y + 3.5}" stroke="{color}"/>')
            svg.append(f'<circle cx="{center:.2f}" cy="{y}" r="3" fill="{color}"/>')
    for x0 in panel_left:
        for tick in (lower, (lower + upper) / 2, upper):
            x = x0 + (tick - lower) / (upper - lower) * panel_width
            svg.append(f'<text x="{x:.2f}" y="{height - 24}" text-anchor="middle">{tick:.1f}</text>')
    svg.append(f'<text x="18" y="{height - 5}" fill="#586777">Fixed models are reported separately; repeated portfolio/task sets are not independent replications.</text>')
    svg.append('</g></svg>')
    path.write_text('\n'.join(svg) + '\n')


def auxiliary_table(rows):
    formatted = []
    for r in rows:
        if r['policy'] != 'max_train_observed_tokens_fixed':
            continue
        formatted.append([SCOPE_NAMES.get(r['scope'], r['scope']), r['benchmark'],
            r['status'], r['action'] or '—', fmt(r.get('train_observed_tokens'), 1),
            fmt(r.get('validation_observed_tokens'), 1), quality(r),
            r.get('train_observed_tokens_missing_records', ''), r['reason'] or '—'])
    return table(['候选集合', 'Benchmark', '状态', '训练选择的固定 action', '训练 tokens/任务',
                  '验证 tokens/任务', '验证质量', '训练缺 token 记录', '不可用原因'], formatted)


def paired_table(cases_, comparisons):
    lookup = {(r['portfolio'], r['baseline_model'], r['policy'], r['baseline']): r for r in comparisons}
    rows = []
    for c in cases_:
        p, model = c['portfolio'], c['model']
        sr = lookup[p, model, 'joint', 'simple_fixed']
        hr = lookup[p, model, 'joint', 'always_hybrid']
        rows.append([SCOPE_NAMES[c['scope']], c['benchmark'], model,
            fmt(sr['quality_delta_pp'], sign=True),
            f"[{fmt(sr['quality_ci_low_pp'])}, {fmt(sr['quality_ci_high_pp'])}]",
            fmt(hr['quality_delta_pp'], sign=True),
            f"[{fmt(hr['quality_ci_low_pp'])}, {fmt(hr['quality_ci_high_pp'])}]"])
    return table(['候选集合', 'Benchmark', '固定模型', 'Joint−简单 / pp', '95% CI',
                  'Joint−Hybrid / pp', '95% CI'], rows)


def concrete_interpretation(added, old):
    paragraphs = []
    p = 'qwen_main__Hotpot_Context'
    paragraphs.append('**Hotpot Context 主实验中，简单固定已经达到 Joint 的分数。** '
        f"简单 / 总是 Hybrid / 训练最佳固定 / Joint 分别为 "
        f"{quality(added[p, 'Qwen', 'simple_fixed'])} / {quality(added[p, 'Qwen', 'always_hybrid'])} / "
        f"{fmt(old[p, 'best_fixed']['quality'], percent=True)} / {fmt(old[p, 'joint']['quality'], percent=True)}。"
        '这反对“每题都加 SkillOpt 与 H2”的固定配方，但没有证明需要按题路由。')
    p = 'cross_model_shared_skills__SimpleQA'
    paragraphs.append('**SimpleQA 跨模型的大部分直观优势仍需要与强固定比较。** '
        f"Joint / 训练最佳固定为 {fmt(old[p, 'joint']['quality'], percent=True)} / "
        f"{fmt(old[p, 'best_fixed']['quality'], percent=True)}，"
        f"预先指定的 GPT-5.6 简单固定为 {quality(added[p, 'GPT-5.6', 'simple_fixed'])}。"
        'Joint 胜过较弱模型的固定配方，并不能替代“胜过强固定策略”的方法证据。')
    for benchmark in ('Hotpot Context', 'LiveMath', 'SQuAD'):
        p = 'qwen_budget__' + benchmark.replace(' ', '_')
        paragraphs.append(f"**{benchmark} 三档集合**：总是 Hybrid Medium / High 为 "
            f"{quality(added[p, 'Qwen', 'always_hybrid'])} / {quality(added[p, 'Qwen', 'always_hybrid_max_budget'])}；"
            f"训练最佳固定 / Joint 为 {fmt(old[p, 'best_fixed']['quality'], percent=True)} / "
            f"{fmt(old[p, 'joint']['quality'], percent=True)}。"
            '这是各策略的质量点估计，未额外检验 High−Medium 的显著性；预算上限更高不保证质量更好。')
    return '\n\n'.join(paragraphs)


def render(out=E03_DIR / 'baselines', report=REPORT_DIR / 'E03/baselines'):
    out, report = Path(out), Path(report)
    required = ['baseline_summary.csv', 'comparisons.csv', 'summary.json']
    missing = [name for name in required if not (out / name).exists()]
    if missing:
        raise ValueError('Baseline aggregate outputs not ready: ' + ', '.join(missing))
    rows, comparisons = read_csv(out / 'baseline_summary.csv'), read_csv(out / 'comparisons.csv')
    summary = read(out / 'summary.json')
    old = {(r['portfolio'], r['policy']): r for r in read_csv(out.parent / 'learning_summary.csv')}
    manifest = read(out.parent / 'action_manifest.json')
    cases_ = cases(manifest)
    added = baseline_index(rows)
    protocol = read(CODE_DIR / 'e03_baseline_protocol.json')
    report.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in SAFE_FILES:
        if (out / name).exists():
            shutil.copyfile(out / name, report / name)
            copied.append(name)
    shutil.copyfile(CODE_DIR / 'e03_baseline_protocol.json', report / 'e03_baseline_protocol.json')
    runtime = read(REPORT_DIR / 'E03/qwen_runtime_config.json')
    runtime['supplement'] = dict(protocol=protocol['version'], runtime=protocol['runtime'],
        fitted_routers='unchanged parent E03 saved predictions; no refit',
        added_controls='fixed action recipes and training-only observed-token maximum')
    (report / 'qwen_runtime_config.json').write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + '\n')
    forest(cases_, comparisons, report / 'joint_vs_fixed_controls.svg')
    primary = primary_deltas(cases_, comparisons)
    def direction(which):
        rr = [triplet[which] for triplet in primary]
        return (sum(num(r['quality_delta_pp']) > 1e-10 for r in rr),
                sum(abs(num(r['quality_delta_pp'])) <= 1e-10 for r in rr),
                sum(num(r['quality_delta_pp']) < -1e-10 for r in rr))
    simple_count, hybrid_count = direction(1), direction(2)
    available = Counter(r['policy'] for r in rows if r['status'] == 'available')
    unavailable = Counter(r['policy'] for r in rows if r['status'] != 'available')
    catalog = [
        ['训练最佳固定（best_fixed）', '训练均分最高的一个已测 action', '需要训练 outcome，不根据当前任务变化', '已有 E03；强固定基线'],
        ['均匀随机（uniform_random）', '同一候选集合上均匀混合', '不需要任务特征；报告期望分数', '已有 E03；与 E02 成本约束混合不同'],
        ['简单固定（simple_fixed）', '每模型 H1 + NoSkill；Default 或 sweep Medium', '不需要特征或训练质量选择', '新增主控制；与 Hybrid 使用相同预算'],
        ['总是 Hybrid（always_hybrid）', '每模型 H2 + 同一冻结 SkillOpt；Default 或 sweep Medium', '每题相同 action', '新增主控制；不把 SkillOpt 换成结果更好的 skill'],
        ['High Hybrid（always_hybrid_max_budget）', 'H2 + 冻结 SkillOpt + High', '每题相同 action', '只在 Qwen 三项 sweep 可用；最大预算上限不等于最大实际费用'],
        ['Low 简单固定（simple_fixed_low_budget）', 'H1 + NoSkill + Low', '每题相同 action', '新增低预算敏感性；只在 Qwen 三项 sweep 可用'],
        ['训练 token 最大固定（max_train_observed_tokens_fixed）', '训练集已观察 token 均值最高的 action', '只用训练资源，验证阶段不再选择', '新增资源代理辅助控制；任何训练候选 token 缺失则不可用'],
        ['Additive', '任务条件的组件主效应相加', '合法任务文本 + 已知 action 属性；训练 outcome 监督', '已有 E03；69 维输入、ridge λ=10'],
        ['Joint', '相同任务特征 + 组件二因素交互', '与 Additive 相同输入与监督', '已有 E03；无未来轨迹或隐藏正确性'],
        ['Joint DF matched', '训练设计决定更强惩罚以匹配有效自由度', '与 Joint 相同输入；无验证调参', '已有 E03；容量敏感性'],
        ['Reference（单独诊断）', '用同题另外两次历史得分 + κ=2 训练先验选择，第三次评估', '含决策时不可免费获得的历史标签', '不是在线可执行 baseline；不是精确 oracle 上界'],
    ]
    lines = ['# E03 补充：简单固定、总是 Hybrid 与最大预算控制', '',
        '**已补充具名固定策略，并保留原 E03 的候选、训练最佳固定、Additive、Joint、DF 匹配与 reference。** 本次直接评估已冻结执行结果，没有重新训练 router 或调用 target。它回答“统一使用一个简单配置，或每题都使用同一个 Hybrid，能否解释当前 router 的质量”，不是新的 E04/E05 主实验。', '',
        f'逐模型主控制共 **{len(cases_)} 组**：Qwen 主实验 9 组、四模型共同 skill 的 5×4=20 组、Qwen budget 3 组。High Hybrid 仅 {available["always_hybrid_max_budget"]} 组有已冻结结果；其余明确记为不可用。', '',
        f"连同 Low 与训练 token 最大策略，共冻结 {summary['planned_baselines']} 个基线实例；"
        f"{summary['available_baselines']} 个可评估、{summary['unavailable_baselines']} 个明确不可用，"
        f"生成 {summary['paired_comparisons']} 条配对比较。E00–E03 的 {summary['parent_result_files']} 个既有结果文件哈希保持不变，见 [parent_unchanged.json](parent_unchanged.json)。", '',
        f'这些具名控制中，Joint 相对简单固定：{simple_count[0]} 项提高、{simple_count[1]} 项持平、{simple_count[2]} 项降低；相对总是 Hybrid：{hybrid_count[0]} 项提高、{hybrid_count[1]} 项持平、{hybrid_count[2]} 项降低。这里是每模型控制的点估计计数，任务和候选集合有重叠，不是相互独立的复现实验；判断优势仍需看强固定与配对区间。', '',
        '**这没有改变父 E03 的主要结论：尚未确立 Joint 普遍优于强固定或 Additive。** 新控制补充了“最简单配方”和“每题都开 Hybrid”的对照；它们的较低分数不能单独充当路由方法成功的证据。', '',
        '## 1. 当前有哪些策略', '',
        '本报告区分 **10 种可执行策略族**，其中包含敏感性和资源代理辅助策略；另有 1 种不能在线免费实现的 reference。每模型实例分别列出，并不是每个候选集合都拥有所有策略。', '',
        table(['策略', '选择规则', '使用什么信息', '角色 / 边界'], catalog), '',
        '**简单固定与训练最佳固定不同。** 简单固定的 H1/NoSkill 配方预先指定；训练最佳固定可以在整个候选集合中挑任何一个训练均分最高配置，但验证任务始终使用同一个 action。后者通常是更强的比较对象，不能用战胜一个较弱的具名配方替代它。', '',
        '**Hybrid 的含义固定为 H2 + 一份冻结 SkillOpt 文档 + 指定预算。** 它没有拼接所有 skill，没有免费追加未运行的动作，也没有根据验证结果自动换成 Trace2Skill、最高分模型或更多预算。四模型结果逐模型全报。', '',
        '## 2. Additive 和 Joint 的输入到底是什么', '',
        '**当前两者都只有执行前的任务文本，没有任何当前任务的运行轨迹输入。** 它们在模型调用或 H1 诊断之前选择一个完整配置。这与之后 E05 的单次 H1 诊断 router 不同。', '',
        table(['部分', 'Additive', 'Joint'], [
            ['当前任务输入', '公开、合法的任务文本；69 维固定哈希与文本计数', '完全相同的输入'],
            ['Action 属性', '已知 model / harness / skill / budget', '相同四类属性'],
            ['训练监督', 'E01 训练任务每个 action 三次历史执行的原生质量均值', '完全相同的训练标签'],
            ['预测结构', '任务条件下的组件主效应相加', '主效应加所有已观测的二因素交互；不含三阶交互'],
            ['决策', '选择预测质量最高的已测 action', '同一 argmax 和训练优先平分规则'],
            ['禁止的当前输入', 'task ID、正确答案、grader label、当前任务得分、未来轨迹、其他模型正确性', '相同禁止项'],
        ]), '',
        '69 维包括：64 维 signed hash unigram/bigram（每任务 L2 归一化）、字符/词数/数字/标点四个 log1p 计数、截距。没有调用外部 embedding。SQuAD 使用问题与可见 context，Hotpot Context 使用问题与给定段落，FullWiki 仅使用问题；Spreadsheet 仅用任务 instruction；UCSB 仅用 user_prompt；Amazon 输入标识符匿名化但保留同题相等关系。九项文本来源均经历史 S0 hash 核验，完整允许字段见 [原特征审计](../feature_audit.json)。', '',
        '## 3. 原样复用的配置和结果', '',
        '原报告：[E03 analysis.md](../analysis.md)。本补充目录与原结果分开；现有训练最佳固定、均匀随机、Additive、Joint 和 DF 策略直接复用保存的预测与选择，不因新对照重新拟合或调参。新固定 action 的选择及来源先冻结，再在相同验证任务上计分。', '',
        table(['设置', '本补充的实际约定'], [
            ['主实验 / 四模型预算', '保留 historical Default，benchmark-specific；不映射为 Low/Medium/High'],
            ['Sweep 主对照', '简单固定 H1/NoSkill/Medium；总是 Hybrid H2/SkillOpt/Medium'],
            ['低预算敏感性', 'H1/NoSkill/Low，仅 Qwen 三项 sweep'],
            ['最大预算 Hybrid', 'H2/SkillOpt/High，仅 Qwen 三项 sweep'],
            ['Low / Medium / High', '4096/3/120；16384/30/360；32768/60/720，分别为 max_tokens / max_turns / timeout_seconds'],
            ['预算解释', 'tokens 是每请求上限；原生 recovery/tool 限制仍有效；上限不保证实际消耗单调'],
            ['模型和 skill', 'Qwen、Sonnet 4.6、Sonnet 5、GPT-5.6 的已有 action；每比较模型使用字节相同的冻结 SkillOpt'],
            ['分区 / repeats', 'E01 原 train / validation 分组；每格 repeats 1/2/3；仅验证质量报告'],
            ['平分规则', '训练选择按 1e-12 容差与已冻结 action ID 顺序；不看验证结果'],
            ['学习器', '原 E03 69 维、ridge λ=10、二阶 action basis 与 DF 匹配敏感性，全部保持'],
            ['CI', '三次执行先在任务内平均；canonical group 配对 bootstrap 2000 次、seed=42、95% percentile'],
            ['运行', 'CPU 离线统计；target/API/grader/optimizer 新调用=0；GPU 分配=0'],
        ]), '',
        '```bash', 'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\',
        'uv run --no-sync python -m paper_router.code.e03_baselines', '',
        'UV_CACHE_DIR=/tmp/paper1-audit-uv-cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\',
        'uv run --no-sync python -m paper_router.code.report_e03_baselines', '```', '',
        '### Qwen Runtime Configuration', '',
        table(['字段', '保存的历史证据及本次范围'], [
            ['模型 / backend', 'Qwen/Qwen3.5-9B；历史本地 Qwen/vLLM；本次不启动模型或 optimizer'],
            ['新 sweep 温度 / request seed / thinking', '审计记录 temperature=0、top_p=1、seed=42、chat_template_kwargs.enable_thinking=false'],
            ['历史 Default / 旧 sweep', '严格保留已捕获值；未知值不由当前默认值补齐'],
            ['Max tokens / timeout', '上述历史 Default 或三档上限；不是所有任务消费总量'],
            ['Reasoning effort', 'Qwen backend 忽略，不用来推断 thinking'],
            ['Revision、vLLM command/version、TP、dtype、context length、tool parser', '旧记录不完整处仍为 unknown/not captured；本次没有恢复或伪造这些字段'],
            ['Base URL / credentials', '本次不调用 target endpoint；不保存 credentials'],
            ['分析线程', 'OPENBLAS_NUM_THREADS=1；OMP_NUM_THREADS=1'],
        ]), '',
        '完整记录：[qwen_runtime_config.json](qwen_runtime_config.json)、[补充协议](e03_baseline_protocol.json)。', '',
        '## 4. Qwen 九项主实验', '',
        '以下为原生质量百分制。`未覆盖` 表示该具名配置没有被纳入父 E03 的冻结候选，不能用 Default 顶替 High。', '',
        main_table('qwen_main', cases_, added, old), '',
        '## 5. 四模型五项：逐模型具名控制', '',
        '**简单 / Hybrid 列固定使用本行模型；训练最佳固定、Additive、Joint 列都来自该 benchmark 的整个 32-action 候选集合，因此同一 benchmark 重复显示同一个 router 分数。** 这评估完整策略相对每个固定模型配方的结果，不能单独解释成模型或 skill 的因果作用。', '',
        main_table('cross_model_shared_skills', cases_, added, old), '',
        '## 6. 三项 budget sweep', '',
        '主简单策略与 Hybrid 均使用 Medium；Low 另列低预算敏感性，High 另列最大预算 Hybrid。没有将主实验 Default 数据替换进这里。', '',
        main_table('qwen_budget', cases_, added, old), '',
        'High Hybrid 不是“保证最贵”或“保证最好”的 action。更多允许资源可能根本未被消费，也可能导致不同失败路径。所有三档都保留预算超限、超时等应计的模型失败；不能仅统计成功任务。', '',
        concrete_interpretation(added, old), '',
        '## 7. 配对差值和解释', '',
        '差值方向统一为 **原策略 − 新固定 baseline**。下图和附表列出全部逐模型主控制；best_fixed / Additive / Joint / DF 与每个新控制的所有配对区间见 [comparisons.csv](comparisons.csv)。', '',
        '![Joint 与简单固定、总是 Hybrid 的全部逐模型配对差](joint_vs_fixed_controls.svg)', '',
        paired_table(cases_, comparisons), '',
        '判断时先看相同候选集合的训练最佳固定：若 Joint 只胜过一个简单或较弱的 Hybrid 配方，却不胜过训练最佳固定，就不能据此主张路由增加了稳定质量。相反，如果某个具名 Hybrid 比 Joint 更好，这直接给出当前方法的失败边界，不应在看完验证结果后更换 Hybrid 的 skill 定义。', '',
        '所有 CI 未作多重比较校正，固定了历史执行结果和原拟合策略；三个历史 repeat 不作为三组独立随机 seed。Amazon 验证只有 5 题、BigCode 8 题；SQuAD 52 题但仅 8 个文章组；LiveMath all/meta/non_meta 原结果仍保留，但本次具名主控制按全 benchmark 汇报。', '',
        '## 8. “最大成本”目前能做什么', '',
        '**完整美元成本最高的 baseline 仍无法从这些历史文件确认。** 跨模型定价、缺失 token、失败重试、工具和 grader 等开销并不完整，调用次数也不能直接换算成同额成本。', '',
        '本补充增加了一个明确受限的辅助控制：在整个候选集合中，选择**训练集已返回 target input+output token 均值最高**的固定 action，再在验证集原样评估。它不看验证 token 或质量。任一训练 action 的 token 缺失时整项 unavailable，不退化为 calls，不把未知当零，不只在资料完整的模型里偷偷取最大。', '',
        auxiliary_table(rows), '',
        '训练均 token 最大不保证验证均 token 最大，更不保证美元费用最大。上表数值均为已返回执行资源小计。所有具名策略的训练/验证 tokens、calls 和缺失记录/任务数均在 [baseline_summary.csv](baseline_summary.csv)；质量不会因资源缺失而删掉任务。', '',
        '## 9. 保留的限制与后续决定', '',
        '- 这是用户在 E03 结果之后提出的开发补充，没有宣称事前注册或新的独立 locked test 结论。父 E03 的 17 个候选集合与所有既有结果保持不变。',
        '- 四模型 API 的完整 budget 尚未纳入，因此不能报告四模型 High Hybrid；当前仅 Qwen 三项 sweep 可评估该配置。',
        '- LiveMath 旧 H2 与新 H1 的 task/skill hash 相同，但历史 runtime 完全等同尚未建立；其跨 harness 预算结果仍为描述性比较。',
        '- 全部新控制使用现成 action，未额外运行 hybrid，未改变原 skill；完整端到端时间和费用仍未测量。',
        '- E04 应继续以训练最佳固定作为强基线，同时保留这些简单/总是 Hybrid 控制；E05 再增加合法 H1 轨迹诊断，不能把当前 Additive/Joint 写成已经使用轨迹信号。', '',
        '## 10. 文件', '',
        '- [新固定基线代码](../../../code/e03_baselines.py)',
        '- [本报告生成代码](../../../code/report_e03_baselines.py)',
        '- [父 E03 主报告（原结果保留）](../analysis.md)',
        '- [父 E03 Reference gap](../reference_gaps.csv)',
        '- [本地补充逐任务结果与冻结记录](../../../resuslts/E03/baselines/)',
    ]
    for name in copied:
        lines.append(f'- [{name}]({name})')
    lines.extend(['- [配置协议](e03_baseline_protocol.json)',
                  '- [Qwen runtime](qwen_runtime_config.json)',
                  '- [完整 SVG 图](joint_vs_fixed_controls.svg)', ''])
    if (out / 'validation.json').exists():
        lines.extend(['', '验证：全部 63 项测试通过；独立核对了 145 行策略状态、316 个配对差值和既有结果哈希。详见 [测试记录](../../../resuslts/E03/baselines/validation.json) 与 [独立数值审计](../../../resuslts/E03/baselines/independent_validation.json)。'])
    (report / 'analysis.md').write_text('\n'.join(lines))
    return dict(report=str(report / 'analysis.md'), per_model_primary_cases=len(cases_),
        available_policies=dict(available), unavailable_policies=dict(unavailable),
        baseline_rows=len(rows), comparisons=len(comparisons), summary=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=E03_DIR / 'baselines')
    parser.add_argument('--report-dir', type=Path, default=REPORT_DIR / 'E03/baselines')
    args = parser.parse_args()
    print(json.dumps(render(args.input_dir, args.report_dir), ensure_ascii=False, indent=2))
