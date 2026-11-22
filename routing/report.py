"""Publish aggregate-only development notes from saved E00/E01/E02 artifacts."""
import csv
import json
import shutil
from paper_router.code.pipeline import read, write
from paper_router.code.paths import E00_DIR, E01_DIR, E02_DIR, REPORT_DIR


def main():
    from paper_router.code.step_reports import main as step_reports
    step_reports()
    dest=REPORT_DIR/'E02/pilot'
    dest.mkdir(parents=True,exist_ok=True)
    summary=read(E02_DIR/'headroom_summary.json')
    audit=read(E00_DIR/'audit_summary.json')
    rows=list(csv.DictReader((E02_DIR/'headroom.csv').open()))
    config=read(E01_DIR/'analysis_config.json')
    runtime=read(E00_DIR/'qwen_runtime_config.json')
    write(dest/'qwen_runtime_config.json',runtime)
    write(dest/'analysis_config.json',config)
    shutil.copyfile(E02_DIR/'headroom.svg',dest/'headroom.svg')
    text=['# Qwen E00–E02：已有主实验的开发分析',
      '\n状态：实现及质量 pilot 完成；成本敏感 E02、完整 provenance/feature 审计尚未完成。',
      '\n## 来源与执行配置',
      '本页保留 E02 v1 pilot 的历史结论；后续完善见 [最新 E02 报告](../analysis.md)。`paper_router/resuslts/E00/`、`E01/`、`E02/` 分别保存审计、冻结分区与结果。',
      '\n命令：`UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.pipeline all`。',
      '\n没有新增目标模型调用，没有使用 GPU，没有修改正在运行的 sweep。',
      '\n配置来自本次保存的 [analysis_config.json](analysis_config.json)：',
      '\n```json\n'+json.dumps(config,indent=2,ensure_ascii=False)+'\n```',
      '\n输入：历史 S4，9 个 benchmark views × 8 配置 × 3 repeats，共 '+str(audit['records'])+' 条，全部 SHA256 与任务覆盖检查通过。',
      'SimpleQA 使用共同 Qwen grader；其他 benchmark 使用原生 hard/success/exact-match。原始错误分数保留。',
      '\n## Qwen Runtime Configuration',
      '\n| 字段 | 本次可确认范围 |\n|---|---|']
    text += [f'| {k} | {v} |' for k,v in runtime.items()]
    text += ['\n上述未知值未用当前默认配置补填。[完整表](qwen_runtime_config.json)。历史温度、预算、工具权限不能凭标签推断一致。',
      '\n## 分区与隔离',
      '\n[split_counts.csv](../../../resuslts/E01/split_counts.csv) 包含实际 train/validation/test 计数。按 canonical group、SQuAD article、Spreadsheet template 分组，Hotpot 两种视图共享分区。',
      'E02 只读 train/validation 文件；测试质量没有在这里计算。历史任务已被研究者分析过，不能称为全系统未见测试集。Skill 开发隔离和其他近重复仍需审计。',
      '\n## E02 结果',
      f'\n固定配置在训练分区选择为 **{summary["fixed_action"]}**。在 {summary["validation_tasks"]} 个验证任务视图上，',
      f'宏平均 reference−fixed = **{summary["macro_headroom_pp"]:.2f} pp**，95% grouped-bootstrap CI **[{summary["task_cluster_bootstrap_95ci_pp"][0]:.2f}, {summary["task_cluster_bootstrap_95ci_pp"][1]:.2f}] pp**。',
      '\n| Benchmark | 验证任务 | Fixed % | Reference % | 差值 pp |\n|---|---:|---:|---:|---:|']
    for r in rows:
        text.append(f'| {r["benchmark"]} | {r["tasks"]} | {100*float(r["fixed_quality"]):.2f} | {100*float(r["crossfit_reference_quality"]):.2f} | {float(r["headroom_pp"]):+.2f} |')
    text += ['\n![headroom](headroom.svg)',
      '\nReference 使用同任务两次 repeats 选动作、第三次评估并轮换，不是可部署策略或精确 oracle。CI 条件于固定已选策略和历史 repeats。',
      '\n## 解释与下一步决定',
      '\n整体区间跨零，尚不能认为存在稳定的总体路由收益。FullWiki 与 UCSB 有正向点估计，LiveMath/Spreadsheet/BigCode 出现负向差值，保留而不截断。',
      'Amazon 验证仅 5 题、BigCode 仅 8 题，分项很不稳定；不能看结果后调整 split 或仅挑有利 benchmark。',
      '\n均匀随机配置仅作未匹配成本的诊断参照。历史 token/latency 记录不完整，完整成本标为 unknown；不提供 cost-matched mixture 或成本节省结论。',
      '\n建议继续成本与 provenance 审计、补入预先定义的预算候选，再判断完整 E02 headroom。若推进 router，只先做简单开发基线；当前结果不支持直接投入复杂或自适应 router。',
      '\n原始数值：[headroom.csv](../../../resuslts/E02/headroom.csv) · [summary](../../../resuslts/E02/headroom_summary.json) · [E00 审计](../../../resuslts/E00/audit_summary.json)。',
      '\n本次没有训练、skill 更新、accept/reject、epoch 曲线或在线改善/退化轨迹，因此这些字段不适用。没有新增 API token 使用；离线 E00 用时见 audit_summary.json。',
      '\n代码和实验协议位于 [paper_router](../../../README.md)。']
    (dest/'analysis.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':
    main()
