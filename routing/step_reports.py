"""Render distinct E00/E01 reports from saved audit and split metadata only.

No task outcome table, including test_outcomes.json, is opened by this module.
"""
from collections import Counter, defaultdict
import csv
from html import escape
import json
import shutil

from paper_router.code.paths import E00_DIR, E01_DIR, REPORT_DIR
from paper_router.code.pipeline import read


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def runtime_section(dest):
    """Carry forward recorded historical values without imputing current defaults."""
    source = E00_DIR / 'qwen_runtime_config.json'
    shutil.copyfile(source, dest / source.name)
    runtime = read(source)
    table = ['## Qwen Runtime Configuration', '',
             '| 字段 | 保存的记录 |', '|---|---|']
    table.extend(f'| {key} | {str(value).replace(chr(10), " ")} |'
                 for key, value in runtime.items())
    table.extend(['', '这些记录沿用原审计快照；unknown 不使用当前 YAML、环境变量或正在运行的 vLLM 配置补填。',
                  '完整历史运行与来源配置保留在 [source_metadata.json](../../resuslts/E00/source_metadata.json)，',
                  '本页快照为 [qwen_runtime_config.json](qwen_runtime_config.json)。'])
    return '\n'.join(table)


def config_section():
    config = read(E01_DIR / 'analysis_config.json')
    return '\n'.join(['## 保存的分析配置', '',
        '配置来自 [E01/analysis_config.json](../../resuslts/E01/analysis_config.json)，',
        '对应历史分析，不改写为新实验默认值。历史各目标执行的具体参数以 E00 来源元数据为准。', '',
        '```json', json.dumps(config, ensure_ascii=False, indent=2), '```', '',
        '本次步骤没有训练 optimizer、更新 skill、gate accept/reject 或逐 epoch 曲线；这些字段不适用。',
        'H1/H2 使用历史冻结 skill；S4 Default 是各 benchmark 的历史配置，不能替代 S9 Medium。'])


def report_e00():
    dest = REPORT_DIR / 'E00'
    dest.mkdir(parents=True, exist_ok=True)
    audit = read(E00_DIR / 'audit_summary.json')
    coverage = rows(E00_DIR / 'coverage.csv')
    by_benchmark = defaultdict(list)
    for row in coverage:
        by_benchmark[row['benchmark']].append(row)
    table = ['| Benchmark | 每配置任务数 | Cell 数 | 执行记录数 | 缺失记录 |',
             '|---|---:|---:|---:|---:|']
    for benchmark, group in by_benchmark.items():
        table.append(f'| {benchmark} | {group[0]["expected"]} | {len(group)} | '
                     f'{sum(int(row["observed"]) for row in group)} | '
                     f'{sum(int(row["missing"]) for row in group)} |')
    text = ['# E00：历史执行结果的覆盖与来源审计', '',
        '**结论：选定范围内的 9 个 Qwen benchmark views、8 个 H1/H2 × skill 配置、3 个 repeats 覆盖完整。**',
        f'已核验 {audit["records"]:,} 条执行记录、{audit["cells"]} 个 cells；每个源文件与先前索引的 SHA256 一致，配置间任务 ID 集合一致。',
        '这是一份覆盖审计报告；不据此宣称所有模型、全部 budget sweep 或成本账本完整。', '',
        '## 结果位置与证据', '',
        '- [audit_summary.json](../../resuslts/E00/audit_summary.json)：核验统计、源索引与 common grader 哈希、耗时及限制。',
        '- [coverage.csv](../../resuslts/E00/coverage.csv)：逐 benchmark/action/repeat 的 expected、observed、missing。',
        '- [missing_runs.csv](../../resuslts/E00/missing_runs.csv)：本次范围的缺口和明确排除项。',
        '- [run_manifest.jsonl.gz](../../resuslts/E00/run_manifest.jsonl.gz)：本地逐执行来源、SHA256、配置和质量记录；不提交 Git。',
        '- [source_metadata.json](../../resuslts/E00/source_metadata.json)：历史来源配置元数据；未捕获字段保持 unknown。', '',
        '## 覆盖范围', '', '\n'.join(table), '',
        '每个 benchmark 的 24 个 cells = 2 harnesses × 4 skills × 3 repeats；两个 Hotpot views 存在任务关联，不能视为独立任务来源。',
        '四种 skill 为 NoSkill、DirectSkill、SkillOpt、Trace2Skill。本次不包含 S9 budget sweep、H0/H3/H4 或 API 模型。', '',
        '## 评分与有效性边界', '',
        'SimpleQA 使用已完成的共同 Qwen final-answer grader，并校验 grader 所指原答案文件哈希；其他 benchmark 保留历史 native hard/success/exact-match。',
        '评分失败和已保存的低分不会因报告整理而删除。`errors_retained=0` 仅表示源记录顶层 error 字段统计为零，不能等同于全部任务答对或完整失败原因审计。',
        f'完整成本记录数为 {audit["complete_cost_records"]}：顶层 usage 仅是已观察字段，缺少记录保持 null，不计算完整美元成本或端到端延迟。',
        '后续 E02 成本恢复与跨模型补审计另见 [E02 报告](../E02/analysis.md)，不覆盖改写本次原始审计结论。', '',
        '## 尚未完成的审计与下一步', '',
        '源文件一致不等于所有运行语义相同。历史 runtime、task/skill 内容哈希的语义一致性、skill 开发数据暴露和近重复还需结合后续审计确认。',
        '进入 E01 固定任务分组与 train/validation/test；E00 本身不训练 router，也不给出 accuracy 改善结论。', '',
        config_section(), '', runtime_section(dest), '',
        '## 执行记录', '',
        '迁移后的审计入口（本次未执行）：`UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.pipeline e00`。',
        f'保存的原 E00 离线用时为 **{audit["elapsed_seconds"]:.3f} 秒**；不是目标模型推理延迟。',
        '本次目录整理和报告渲染仅读取已保存的审计与分区元数据，没有重跑 E00、训练、grader 或目标模型，没有 GPU/API 调用。',
        '仅重建报告：`uv run --no-sync python -m paper_router.code.report`。', '',
        '[实现](../../code/pipeline.py) · [协议](../../code/evaluation_protocol.md) · [报告索引](../README.md)']
    (dest / 'analysis.md').write_text('\n'.join(text) + '\n')


def split_figure(by_benchmark, dest):
    width, bar_width = 960, 570
    height = 96 + 35 * len(by_benchmark)
    colors = {'train': '#277da8', 'validation': '#f9c74f', 'test': '#90be6d'}
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="20" y="28" font-size="18">E01: saved grouped task partitions</text>']
    for index, (split, color) in enumerate(colors.items()):
        x = 280 + 190 * index
        svg.extend([f'<rect x="{x}" y="41" width="13" height="13" fill="{color}"/>',
                    f'<text x="{x+20}" y="52" font-size="13">{split}</text>'])
    for index, (benchmark, counts) in enumerate(by_benchmark.items()):
        y = 77 + index * 35
        total = sum(counts.values())
        svg.append(f'<text x="20" y="{y+16}" font-size="14">{escape(benchmark)}</text>')
        x = 250.0
        for split, color in colors.items():
            part = bar_width * counts[split] / total
            svg.extend([f'<rect x="{x:.3f}" y="{y}" width="{part:.3f}" height="23" fill="{color}"/>',
                        f'<text x="{x+part/2:.3f}" y="{y+16}" text-anchor="middle" font-size="12">{counts[split]}</text>'])
            x += part
        svg.append(f'<text x="842" y="{y+16}" font-size="12">n={total}</text>')
    svg.append('</svg>')
    (dest / 'split_counts.svg').write_text('\n'.join(svg) + '\n')


def report_e01():
    dest = REPORT_DIR / 'E01'
    dest.mkdir(parents=True, exist_ok=True)
    freeze = read(E01_DIR / 'freeze_manifest.json')
    counts = rows(E01_DIR / 'split_counts.csv')
    by_benchmark = defaultdict(dict)
    for row in counts:
        by_benchmark[row['benchmark']][row['split']] = int(row['tasks'])
    split_figure(by_benchmark, dest)
    totals = Counter()
    table = ['| Benchmark | Train | Validation | Test | 总任务视图 |', '|---|---:|---:|---:|---:|']
    for benchmark, values in by_benchmark.items():
        totals.update(values)
        table.append(f'| {benchmark} | {values["train"]} | {values["validation"]} | {values["test"]} | {sum(values.values())} |')
    table.append(f'| 合计 | {totals["train"]} | {totals["validation"]} | {totals["test"]} | {sum(totals.values())} |')
    group_counts = Counter(freeze['splits'].values())
    text = ['# E01：候选集合、任务分组与开发评估协议冻结', '',
        '**结论：已有 Qwen S4 八个候选配置及 train/validation/test 分区已冻结；本步骤不计算测试质量。**',
        f'共 {sum(totals.values()):,} 个任务视图，按 {len(freeze["splits"]):,} 个 canonical groups 分区；同任务的所有配置和 repeats 保持在同一分区。',
        '任务视图数包含有关联的两个 Hotpot views，不等于彼此独立的任务数。', '',
        '## 冻结结果位置', '',
        '- [freeze_manifest.json](../../resuslts/E01/freeze_manifest.json)：协议、动作集合、分组分区及输入/输出哈希。',
        '- [split_counts.csv](../../resuslts/E01/split_counts.csv)：各 benchmark 的分区计数。',
        '- [splits.json](../../resuslts/E01/splits.json)：本地 canonical group 到分区的映射。',
        '- [train_outcomes.json](../../resuslts/E01/train_outcomes.json)、[validation_outcomes.json](../../resuslts/E01/validation_outcomes.json)：后续开发分析使用的独立文件；逐任务数据不提交 Git。',
        '- `resuslts/E01/test_outcomes.json`：单独保存的最终评估分区；本次报告生成和 E02 不读取其质量标签。', '',
        '## 实际分区', '', '\n'.join(table), '',
        '![固定分区计数](split_counts.svg)', '',
        f'Canonical groups：train {group_counts["train"]}，validation {group_counts["validation"]}，test {group_counts["test"]}。',
        '计数来自已保存的 split_counts 与 freeze metadata；没有为得到这些数字读取 test outcomes。', '',
        '## 分组和隔离规则', '',
        '分桶使用 SHA256(`42:canonical_group`) 的前 64 bit，名义比例为 60%/20%/20%，不依据质量分数分配，因此实际比例不要求精确等于名义比例。',
        'Hotpot 两个 views 共享 canonical task ID；SQuAD 按 article；Spreadsheet 按任务 ID 第一个连字符之前的模板前缀；其他 benchmark 按 canonical task。',
        'Train 用于选 fixed action、拟合开发基线或后续 reference 先验；validation 用于独立开发评估；test 保留至最终策略与协议锁定后。E02 只读 train/validation。',
        '这些历史结果已被研究者分析过，是新的 router 开发分区，不能称为全系统从未暴露的测试集。skill 开发隔离和语义近重复审计仍有限。', '',
        '## 候选集合与合法信息', '',
        '`' + '`, `'.join(freeze['actions']) + '`。',
        '这是 S4 Default 下 H1/H2 × 四种 skill 的八个候选，不包含 S9 三档预算或全部 API 模型。后续候选扩展使用独立 freeze，保留原分区。',
        '本步骤没有训练 predictor；[feature_allowlist.csv](../../code/feature_allowlist.csv) 规定后续任务文本和合法公开元信息边界，质量分数、gold、任务 ID 不作为预测特征。',
        'E02 的两次 repeats 选动作、第三次评估属于特权离线 reference，不能当作免费在线诊断。在线 probe 与 action evaluation 仍需独立证据协议。', '',
        '## 可复现性与配置', '',
        f'- Protocol SHA256：`{freeze["protocol_sha256"]}`。',
        f'- E00 manifest SHA256：`{freeze["manifest_sha256"]}`。',
        '- 各 partition 的 SHA256 保存于 freeze_manifest；本次迁移保持分区内容与哈希不变。', '',
        config_section(), '', runtime_section(dest), '',
        '## 执行与下一步', '',
        '迁移后的冻结入口（本次未执行）：`UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.pipeline e01`。',
        '目录整理只渲染已有分区和审计元数据，未重新划分任务、读测试标签或新增目标调用。E01 原运行耗时未单独记录，保持 unknown。',
        '后续 E02 使用该分区估计固定策略、随机混合和 reference 的质量、资源代理与不确定性；不以 headroom 必须显著为正作为开始方法开发的门槛。', '',
        '[E02 最新报告](../E02/analysis.md) · [实现](../../code/pipeline.py) · [报告索引](../README.md)']
    (dest / 'analysis.md').write_text('\n'.join(text) + '\n')


def main():
    report_e00()
    report_e01()
    index = ['# Paper router 报告索引', '',
        '| 步骤 | 报告 | 结果目录 |', '|---|---|---|',
        '| E00 | [覆盖与来源审计](E00/analysis.md) | [resuslts/E00](../resuslts/E00/) |',
        '| E01 | [候选与分区协议冻结](E01/analysis.md) | [resuslts/E01](../resuslts/E01/) |',
        '| E02 | [最新三参照结果与研究决定](E02/analysis.md) | [resuslts/E02](../resuslts/E02/) |', '',
        'E02 历史版本：[v1 pilot](E02/pilot/analysis.md) · [v2 refinement](E02/refinement/analysis.md)。',
        '这些报告由已保存的结果生成；本次目录整理没有重跑实验或改变结果。日期报告统一归档在 paper_router/report/dated/。', '',
        '代码：[code/](../code/)；目录与命令说明：[paper_router README](../README.md)。']
    (REPORT_DIR / 'README.md').write_text('\n'.join(index) + '\n')


if __name__ == '__main__':
    main()
