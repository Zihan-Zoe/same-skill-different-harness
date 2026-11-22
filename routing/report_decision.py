"""Publish the E02 three-reference tables without private task-level outcomes."""
from __future__ import annotations
import csv
import json
import shutil
from html import escape
from paper_router.code.pipeline import read, write
from paper_router.code.paths import E00_DIR, REPORT_DIR
from paper_router.code.decision_e02 import DEST

NOTE=REPORT_DIR/'E02'


def load(name):
    return list(csv.DictReader((DEST/name).open()))


def comparison_table(rows,contrasts,scope,subgroup='all'):
    selected=[r for r in rows if r['scope']==scope and r['subgroup']==subgroup and float(r['penalty'])==0]
    lines=['| Benchmark | n | 固定 Q% / 资源 | 随机混合 Q% / 资源 | 收缩 reference Q% / 资源 | Ref−mix pp [95% CI] | Ref−mix 资源 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for b in sorted({r['benchmark'] for r in selected}):
        policies={r['policy']:r for r in selected if r['benchmark']==b}
        def value(name):
            r=policies.get(name)
            return f"{float(r['quality'])*100:.2f} / {float(r['cost']):.3f}" if r else '训练预算不可行'
        delta=next((c for c in contrasts if c['scope']==scope and c['benchmark']==b and c['subgroup']==subgroup
                    and float(c['penalty'])==0 and c['baseline']=='cost_matched_random'),None)
        diff=(f"{float(delta['quality_delta_pp']):+.2f} [{float(delta['quality_ci_low_pp']):.2f}, {float(delta['quality_ci_high_pp']):.2f}]"
              if delta else '不可估计')
        gap=f"{float(delta['cost_delta']):+.3f}" if delta else '不可估计'
        lines.append(f"| {b} | {policies['best_fixed']['validation_tasks']} | {value('best_fixed')} | {value('cost_matched_random')} | {value('conservative_reference')} | {diff} | {gap} |")
    return '\n'.join(lines)


def figure(contrasts):
    chosen=[c for c in contrasts if float(c['penalty'])==0 and c['subgroup']=='all'
        and c['baseline']=='cost_matched_random' and c['scope'] in ('qwen_main_tokens','cross_model_calls')]
    lo=min(-5,min(float(c['quality_ci_low_pp']) for c in chosen))-2
    hi=max(10,max(float(c['quality_ci_high_pp']) for c in chosen))+2
    x=lambda v:370+(float(v)-lo)/(hi-lo)*475
    height=110+len(chosen)*35
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="28" font-size="18">E02: shrinkage reference minus training-budget random mixture</text>',
        '<text x="20" y="49" font-size="13">Quality percentage points, grouped 95% CI; actual validation resource gaps reported separately</text>',
        f'<line x1="{x(0)}" x2="{x(0)}" y1="64" y2="{height-40}" stroke="#999"/>']
    for i,c in enumerate(chosen):
        y=85+i*35;label=('Qwen tokens' if c['scope']=='qwen_main_tokens' else '4 models / calls')+' / '+c['benchmark']
        svg.extend([f'<text x="20" y="{y+4}" font-size="13">{escape(label)}</text>',
            f'<line x1="{x(c["quality_ci_low_pp"])}" x2="{x(c["quality_ci_high_pp"])}" y1="{y}" y2="{y}" stroke="#277da8" stroke-width="2"/>',
            f'<circle cx="{x(c["quality_delta_pp"])}" cy="{y}" r="4" fill="#277da8"/>',
            f'<text x="880" y="{y+4}" font-size="13">{float(c["quality_delta_pp"]):+.2f}</text>'])
    for tick in range(int(lo//5)*5,int(hi)+1,5):
        if lo<=tick<=hi:svg.append(f'<text x="{x(tick)-8}" y="{height-15}" font-size="12">{tick}</text>')
    svg.append('</svg>');(NOTE/'reference_vs_mixture.svg').write_text('\n'.join(svg))


def main():
    NOTE.mkdir(parents=True,exist_ok=True)
    rows=load('three_references.csv')+load('additional_three_references.csv')
    contrasts=load('paired_contrasts.csv')+load('additional_paired_contrasts.csv')
    coverage=load('comparison_coverage.csv')+load('additional_comparison_coverage.csv')
    # Keep component files reproducible, and also provide one consolidated table.
    from paper_router.code.pipeline import csv_write
    csv_write(DEST/'all_three_references.csv',rows)
    csv_write(DEST/'all_paired_contrasts.csv',contrasts)
    csv_write(DEST/'all_comparison_coverage.csv',coverage)
    figure(contrasts)
    source_runtime=E00_DIR/'qwen_runtime_config.json'
    shutil.copyfile(source_runtime,NOTE/'qwen_runtime_config.json')
    # A decision is documented per scope; statistical significance alone is not
    # a router go/no-go gate, especially with small strata and partial resources.
    decisions=[]
    for c in contrasts:
        if c['subgroup']!='all' or float(c['penalty'])!=0 or c['baseline']!='cost_matched_random':continue
        dq=float(c['quality_delta_pp']);low=float(c['quality_ci_low_pp']);dc=float(c['cost_delta'])
        if dq<=0:decision='当前无正向点估计；保留简单基线，不据此投入复杂 router'
        elif low<=0:decision='正向点估计但区间包含零；先做简单开发基线/噪声诊断'
        elif dc>0:decision='正向质量信号但消耗更多资源代理；继续成本约束下的简单 router 验证'
        else:decision='正向质量信号且资源代理点估计不增；可优先进行简单 router 验证'
        sample=next(r for r in rows if r['scope']==c['scope'] and r['benchmark']==c['benchmark']
                    and r['subgroup']=='all' and float(r['penalty'])==0)
        if int(sample['validation_tasks'])<20:
            decision+='；验证任务少于20，精度有限，不能据此确定优先投入'
        decisions.append(dict(scope=c['scope'],benchmark=c['benchmark'],decision=decision,
            qualification='开发探索、固定训练策略条件下的CI；非确认性结论，不含在线标签/probe成本'))
    write(DEST/'next_decisions.json',decisions)
    write(DEST/'combined_summary.json',dict(
        base=read(DEST/'decision_summary.json'),
        comparison_groups=len(coverage),
        complete_proxy_groups=sum(r['status']=='complete_proxy_comparison' for r in coverage),
        qwen_main_benchmarks=sorted({r['benchmark'] for r in rows if r['scope'] in ('qwen_main_tokens','qwen_missing_token_calls')}),
        cross_model_benchmarks=sorted({r['benchmark'] for r in rows if r['scope']=='cross_model_calls'}),
        proxy_caveat='model calls are not dollars or comparable compute; reference label acquisition excluded'))
    text=['# E02：固定策略、训练预算随机混合与收缩 reference',
      '\n## 本次实现与证据状态',
      '\n实现了同候选集合下的三参照质量/资源/不确定性比较、固定先验的 reference 规则、最小跨模型配置审计。旧 E02 v1/v2 结果保留。',
      '所有结果为开发分区的离线分析。这里的“资源”仅为历史可观察 token 或调用次数，不能称为完整美元、计算量、端到端成本或已部署 router 的收益。',
      '\n历史版本：[v1 pilot](pilot/analysis.md) · [v2 refinement](refinement/analysis.md)。完整表与机器可读结论：[all_three_references.csv](../../resuslts/E02/decision/all_three_references.csv) · [combined_summary.json](../../resuslts/E02/decision/combined_summary.json) · [next_decisions.json](../../resuslts/E02/decision/next_decisions.json)。',
      '\n## 统一规则',
      '\n- 固定策略：每个 benchmark/分组在 train 上最大化 Q−λC，validation 独立评估。该固定基线没有被强行约束到 reference 的预算，实际成本单列。',
      '- 收缩 reference：两次 repeats 的质量/成本估计加训练 action 均值，相当于固定 2 次先验观测，第三次 repeat 评估并轮换。先验强度没有按验证结果调优；它是正则化估计，不保证是下界或无偏。',
      '- 随机混合：预算 B 来自 train 上 leave-one-task-out 先验 reference 的实测平均资源；仅根据 train 的各 action 均值求最大质量、平均资源≤B的混合（最多两个 action）。无需强制花满预算，最优解可以退化为固定策略。',
      '- Validation 不重调混合权重。实际资源可能与 reference 不同，表中显式给出差额；不能称为验证集精确成本匹配。',
      '- 原始无先验 cross-fit 保留为敏感性，额外 λ 点均预先写入本次开发配置。主表 λ=0；λ>0 结果全在 CSV，不挑最有利的点作为主结论。',
      '- Reference 的资源只统计所选 action。历史正确性标签是特权离线监督，未当作免费在线 probe；reference 不是可执行策略。',
      '\n95% CI 为 2,000 次 seed42 canonical-group bootstrap；SQuAD article 共同重采样，LiveMath 同任务 repeats 一起保留。区间条件于训练策略和历史执行，不覆盖全部训练/服务随机性；多分项属探索。',
      '\n## Qwen 主实验：8 个 skill×harness 配置',
      '\n资源单位：千个已返回目标请求 input+output tokens。重试未返回的 usage、工具费用、grader 等不包含。Spreadsheet/UCSB 完整 token 代理缺失，因此整 benchmark 的代理比较暂停，未删掉部分任务制造完整子集。',
      '\n'+comparison_table(rows,contrasts,'qwen_main_tokens'),
      '\n每个参照自身的质量和资源 CI、固定 action、混合权重、训练预算见 [all_three_references.csv](../../resuslts/E02/decision/all_three_references.csv)；差值 CI 见 [all_paired_contrasts.csv](../../resuslts/E02/decision/all_paired_contrasts.csv)。',
      '\n缺 token 的两项另用调用次数代理（单位不同，不与上表合并宏平均）：',
      '\n'+comparison_table(rows,contrasts,'qwen_missing_token_calls'),
      '\n## 四模型：相同任务上的最小 H1/H2 NoSkill 集合',
      '\n四模型为 Qwen、Sonnet 4.6、Sonnet 5、GPT-5.6；每模型 H1/H2 NoSkill，共 8 个候选。范围为 LiveMath、SQuAD、SimpleQA，以及补审计后加入的 BigCode、UCSB。对应冻结输入、预算与 evaluator 检查见 [cross_model_audit.json](../../resuslts/E02/decision/cross_model_audit.json) 和 [补充审计](../../resuslts/E02/decision/cross_model_additional_audit.json)。SimpleQA 使用共同 Qwen grader 的最终得分。',
      '该集合不含 Qwen SkillOpt/Trace2Skill 等候选，所以不能声称它超过 Qwen 的最佳 skill 配置；这是模型配置选择的最小对照，还不是完整联合 action set。',
      '资源单位：已返回 model calls。不同模型一次调用的价格、生成量和计算量不同；相同调用次数不是相同费用/compute。GPT 历史 inputTokens 异常置为 unknown，未参与 token 成本比较。',
      '\n'+comparison_table(rows,contrasts,'cross_model_calls'),
      '\n同一批任务、仅 Qwen H1/H2 NoSkill 的对照（不是全部 Qwen skills）：',
      '\n'+comparison_table(rows,contrasts,'qwen_only_matched_calls'),
      '\n扩大动作集合带来的变化不能当作算法提升。各模型的 provider、实际温度/seed 支持差异是配置属性，不能将结果全归因于模型能力。Sonnet 4.6 Hotpot 的 S0/S1 不完整，Hotpot 未纳入此四模型主比较；Amazon 的 v1/v2 与 Spreadsheet 的实现差异仍待解决。BigCode 四模型共享历史 v1，不能因为当前源码已到 v2 就排除历史共同版本；UCSB 的 token 缺失不妨碍另作明确标注的调用数代理比较。',
      '\n## 完整预算候选的资源代理比较',
      '\n候选为 4 skills×H1/H2×三档预算，共24个，仍使用旧冻结 train/validation。LiveMath 虽已完成执行覆盖，但部分 timeout 记录缺失完整返回usage；其预算代理比较暂停，原质量分析保留。',
      '\n'+comparison_table(rows,contrasts,'qwen_budget_tokens'),
      '\n## LiveMath 分层',
      '\n只用公开 choices 判断 meta/non-meta，沿用原分区；验证 meta14/non-meta12。以下分别训练分组固定策略/先验，不改变 suite 权重。',
      '\nQwen 主实验 Meta：\n\n'+comparison_table(rows,contrasts,'qwen_main_tokens','meta'),
      '\nQwen 主实验 Non-meta：\n\n'+comparison_table(rows,contrasts,'qwen_main_tokens','non_meta'),
      '\n跨模型分层及所有敏感性结果完整保留在 CSV。小样本结论仅用于开发，不据此改 test split 或筛有利群体。',
      '\n![Reference 与随机混合](reference_vs_mixture.svg)',
      '\n## 书面下一步决定',
      '\n| 范围 | Benchmark | 开发决定 |\n|---|---|---|']
    text.extend(f"| {d['scope']} | {d['benchmark']} | {d['decision']} |" for d in decisions)
    text += ['\n以上决定不是统一显著性门槛，也不保证在线 router 能实现特权 reference。先推进 E04 简单基线与 E05 方法设计；是否新增 repeats 由噪声是否影响关键决策决定，不整套重跑。',
      '\n## 执行配置与运行记录',
      '\n```json\n'+json.dumps(read(DEST/'decision_freeze.json'),ensure_ascii=False,indent=2)+'\n```',
      '\n命令（既有项目环境）：',
      '\n```bash\nUV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.cross_model_inputs\nOPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.decision_e02\nUV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.cross_model_additional\nOPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.decision_additional\nOPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.report_decision\n```',
      '\n## Qwen Runtime Configuration',
      '\n| 项目 | 本次范围 |\n|---|---|\n| Target | 历史 Qwen/Qwen3.5-9B |\n| Optimizer | 未调用；历史 skill 冻结 |\n| 推理配置 | 逐来源保留，不能以当前默认值补写历史 |\n| 新 sweep | temperature0、seed42、enable_thinking=false；三档tokens/turns/timeout见旧freeze |\n| vLLM/并发/历史serve命令 | 来源未完整捕获时标unknown，见 qwen_runtime_config.json / cross_model_audit.json |\n| 本次 GPU/API 调用 | 0；只做离线解析与统计 |\n| 分析 CPU | BLAS/OMP线程1，bootstrap seed42 |',
      '\n没有训练 epoch、技能更新或accept/reject，相关训练字段不适用。原始逐题数据保留在 [resuslts/E02/decision/paired/](../../resuslts/E02/decision/paired/) 并由 Git 忽略；同目录 CSV/JSON 提供汇总与配置证据。',
      '\n[实现入口](../../code/decision_e02.py) · [参照计算](../../code/decision_methods.py) · [覆盖缺口](../../resuslts/E02/decision/all_comparison_coverage.csv)']
    (NOTE/'analysis.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':main()
