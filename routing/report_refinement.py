"""Aggregate-only E02 refinement report, generated from saved audit outputs."""
import csv
import json
import shutil
from html import escape
from paper_router.code.pipeline import read, write
from paper_router.code.paths import E00_DIR, REPORT_DIR
from paper_router.code.refine_e02 import DEST


NOTE=REPORT_DIR/'E02/refinement'


def table(rows,fields):
    lines=['| '+' | '.join(fields)+' |','|'+'|'.join(['---']*len(fields))+'|']
    for r in rows:
        lines.append('| '+' | '.join(str(r.get(k,'')) for k in fields)+' |')
    return '\n'.join(lines)


def plot(rows):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="530">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<text x="20" y="28" font-size="19">Budget E02: quality reference minus training-selected fixed (pp)</text>',
         '<text x="20" y="52" font-size="13">Validation only; task-cluster 95% CI; not a cost-matched comparison</text>']
    for i,r in enumerate(rows):
        y=90+i*40
        x=lambda value:590+float(value)*4
        svg.extend([f'<text x="20" y="{y+5}" font-size="13">{escape(r["benchmark"]+" / "+r["subgroup"]+" / "+r["scope"])}</text>',
          f'<line x1="{x(r["ci_low_pp"])}" x2="{x(r["ci_high_pp"])}" y1="{y}" y2="{y}" stroke="#277da8" stroke-width="2"/>',
          f'<circle cx="{x(r["headroom_pp"])}" cy="{y}" r="4" fill="#277da8"/>',
          f'<text x="885" y="{y+5}">{float(r["headroom_pp"]):+.2f}</text>'])
    svg.append('<line x1="590" x2="590" y1="70" y2="500" stroke="#aaa"/></svg>')
    (NOTE/'budget_headroom.svg').write_text('\n'.join(svg))


def main():
    NOTE.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(E00_DIR/'qwen_runtime_config.json',NOTE/'qwen_runtime_config.json')
    mainrows=list(csv.DictReader((DEST/'main_refinement.csv').open()))
    budgets=list(csv.DictReader((DEST/'budget_headroom.csv').open()))
    coverage=read(DEST/'budget_coverage.json')
    # Per-cell file lists remain local; publish aggregate coverage/provenance only.
    public_coverage={k:v for k,v in coverage.items() if k not in ('cells','scheduler_snapshot')}
    public_coverage['cell_evidence_local']='paper_router/resuslts/E02/refinement/budget_coverage.json'
    # The filtered aggregate was migrated separately; leave frozen inputs untouched.
    if not (DEST/'budget_coverage_summary.json').exists():
        write(DEST/'budget_coverage_summary.json',public_coverage)
    coverage_rows=[dict(Benchmark=r['benchmark'],
        H1=str(sum(r['complete_cells_by_harness_budget']['H1'].values()))+'/36',
        H2=str(sum(r['complete_cells_by_harness_budget']['H2'].values()))+'/36',
        Complete=r['complete']) for r in coverage['benchmarks']]
    plot(budgets)
    def display(rows):
        return [dict(Benchmark=r['benchmark'],Group=r['subgroup'],Scope=r.get('scope','S4'),
            N=r['validation_tasks'],Fixed=r['fixed_action'],
            **{'Fixed %':f"{100*float(r['fixed_quality']):.2f}",
               'Reference %':f"{100*float(r['reference_quality']):.2f}",
               'Delta pp':f"{float(r['headroom_pp']):+.2f}",
               '95% CI':f"[{float(r['ci_low_pp']):.2f}, {float(r['ci_high_pp']):.2f}]"}) for r in rows]
    sections=['# E02 完善：LiveMath 分层、预算候选与成本可恢复性',
      '\n## 本次范围与状态',
      '\n本页保留 E02 v2 历史快照，最新三参照分析见 [E02 报告](../analysis.md)。',
      '\n在原有 Qwen E02 v1 之后开展开发探索。保留旧结果和 train/validation/test，未开展 E03 交互估计、训练 router 或新增模型调用。',
      '本次提供 benchmark 内固定配置对照、LiveMath 可见选项分层、并列动作敏感性，以及完整预算矩阵的质量 headroom。成本敏感 E02 仍以成本审计结论为准。',
      '\n## 完整 Harness × Budget 覆盖',
      '\n完整定义：同一 benchmark 的 H1/H2 × Low/Medium/High × 四种 skill × 三 repeats，共 72 cells；逐 cell 核验 summary、结果任务集与配置。',
      '可用 benchmark 由覆盖决定，不按质量挑选。旧四 bench 的 H2 S9 复用，新 H1/H2 来自运行中 sweep；详细冻结快照见 [budget_coverage_summary.json](../../../resuslts/E02/refinement/budget_coverage_summary.json)。',
      '\n快照截至 '+coverage['finished_at']+'。\n\n'+table(coverage_rows,['Benchmark','H1','H2','Complete']),
      '\n数值与冻结文件：[main_refinement.csv](../../../resuslts/E02/refinement/main_refinement.csv) · [budget_headroom.csv](../../../resuslts/E02/refinement/budget_headroom.csv) · [main freeze](../../../resuslts/E02/refinement/main_refinement_freeze.json) · [budget freeze](../../../resuslts/E02/refinement/budget_refinement_freeze.json)。',
      '\n## E02 配置与分区',
      '\n```json\n'+json.dumps(read(DEST/'budget_refinement_freeze.json'),indent=2,ensure_ascii=False)+'\n```',
      '\n命令（仓库根目录、既有 uv 环境）：',
      '\n```bash\nuv run --no-sync python -m paper_router.code.budget_coverage\nuv run --no-sync python -m paper_router.code.cost_audit\nuv run --no-sync python -m paper_router.code.refine_e02 main\nuv run --no-sync python -m paper_router.code.refine_e02 budget\nuv run --no-sync python -m paper_router.code.report_refinement\n```',
      '\n新预算候选用单独 freeze manifest，S4 Default 不替代 S9 Medium。对照为同一批 sweep 的 Medium-only 八动作 vs 全三档二十四动作，不把不同数据集的分数差当 budget 效果。',
      'Fixed 在各 benchmark 的训练分区选取；reference 两次 repeats 选、第三次评估并轮换。每行均匀随机期望值在 CSV 中，仅为未匹配成本诊断。',
      'LiveMath 146 条已记录 timeout 等预算失败保留；完整指执行覆盖，不指所有任务答对。',
      '两种动作空间的原始 reference regret 不能作为 router 算法提升直接相减。预算数据含不同历史 runtime 来源，配置控制限制保留。',
      '\n## LiveMath meta / non-meta',
      '\n仅根据公开 choices 是否含 stronger-result meta option，不读取 correct_choice、theorem 或 gold。124 题中 meta 53、non-meta 71；验证分区分别 14/12 题。',
      '分层不改变 suite macro 权重，不重新划分任务，也不把分项当两个独立 benchmark。以下固定策略按各分组训练任务选择，区别于 v1 全套 benchmark 共享固定配置。',
      '\n'+table(display([r for r in mainrows if r['benchmark']=='LiveMath']),list(display(mainrows)[0])),
      '\n分组方向不同，但样本很少。Reference 为有限重复估计，出现负 headroom 不代表真实理想 oracle 劣于 fixed。',
      '\n## 预算扩展质量结果',
      '\n'+table(display(budgets),list(display(budgets)[0])),
      '\n![预算候选 headroom](budget_headroom.svg)',
      '\nCI 使用 2,000 次 seed42 分组 bootstrap，条件于已选 fixed 和历史执行，未涵盖全部运行/训练不确定性。多分项为探索分析，未作多重检验确认。',
      '\n## Reference 稳定性',
      '\n原 tie rule 为按 action ID 排序。补充“按训练分区质量优先处理并列”的敏感性，不修改 v1 主结果、不根据验证分数选择有利 tie rule。',
      'LiveMath 主实验 reference 从原规则 55.13% 变为训练优先规则 66.67%；meta 为 47.62%→69.05%，non-meta 为 63.89%→61.11%。这说明三次 repeats 下 winner 估计对并列处理很敏感，不能将单一 reference 当精确上界。',
      '\n## 成本审计与局限',
      '\n[cost_audit.json](../../../resuslts/E02/refinement/cost_audit.json) 和 [cost_audit.csv](../../../resuslts/E02/refinement/cost_audit.csv) 区分原始可恢复字段、部分观察和完整账本。审计不将未记录的 token/latency 填零，不递归重复计数。',
      '本次恢复了原先漏读的 Amazon 1,200 条 attempts usage；有返回请求 token 记录由 32,808 增为 34,008。UCSB 4,200 条可恢复 attempt wall time；Spreadsheet/UCSB 的 token usage 仍缺失。',
      '未完整核验的目标重试、工具时间、grader 成本和系统成本不能由顶层 usage 自动推断。没有完整可比成本前不报告美元节省、成本匹配随机混合或端到端净收益。',
      '\n## Qwen Runtime Configuration',
      '\n| 项目 | 记录 |\n|---|---|\n| Target | Qwen/Qwen3.5-9B |\n| Optimizer | 未调用；历史冻结 skill |\n| 新 sweep temperature / request seed | 0 / 42 |\n| 新 sweep thinking | chat_template_kwargs.enable_thinking=false |\n| 预算 | Low 4096/3/120，Medium 16384/30/360，High 32768/60/720；tokens/turns/nominal timeout |\n| 历史 S4 runtime | 见 qwen_runtime_config.json；缺失值保持 unknown |\n| 新旧 S9 可比性 | 见 coverage 快照、逐 cell effective_config；不推断所有历史 runtime 相同 |\n| 新增 GPU/API 使用 | 无 |',
      '\n本次是离线统计，没有训练轮次、skill 更新、gate accept/reject 或新的执行时间曲线。实际消耗和配置缺口见成本审计；未将分析 CPU 用时冒充目标模型延迟。',
      '\n## 下一步决定',
      '\n保留完整主实验的基线；预算候选只在覆盖完整的 benchmark 上比较。先评估结果对 repeat/tie 规则的敏感性和可恢复成本，再决定进入成本敏感 E02 或 E03 定向对照。',
      '三档候选没有普遍扩大本次 quality reference 的优势：Hotpot Context 的 reference 相同，LiveMath 的全三档 reference 更低，SQuAD 的全三档 headroom 为零。候选更多使有限重复选择更难，不能据此反推更多预算必然无用。',
      'SimpleQA/FullWiki 的运行阻塞不能作为已完成结果；不因其他 benchmark 已齐全就声称全九项预算完成。',
      '\n统计代码：[refine_e02.py](../../../code/refine_e02.py)。逐任务输入、结果路径和私有清单保留在 [resuslts/E02/refinement/](../../../resuslts/E02/refinement/) 下（逐任务数据不提交）。']
    (NOTE/'analysis.md').write_text('\n'.join(sections)+'\n')


if __name__=='__main__':
    main()
