"""Publish existing H5/H6 performance matrices without fitting or model calls."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

from paper_router.code.paths import ROOT, RESULTS_DIR, REPORT_DIR
from paper_router.code.routing_study_inputs import BENCHMARKS, MODELS, SKILLS, save

OUT = RESULTS_DIR / 'H5_H6/comparison_matrix_v1'
REPORT = REPORT_DIR / 'H5_H6/comparison_matrix_v1'
H5 = RESULTS_DIR / 'H5/online_bandit_v1'
H6 = RESULTS_DIR / 'H6/self_evolving_v1'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strict_mean(values):
    return None if any(v is None for v in values) else mean(values)


def matrix(rows, model, budget, columns):
    chosen = {(r['benchmark'], r['strategy']): r for r in rows
              if r['model'] == model and r['budget'] == budget}
    text = '| Benchmark | ' + ' | '.join(columns) + ' |\n'
    text += '|---|' + '---:|' * len(columns) + '\n'
    for b in [*BENCHMARKS, 'Benchmark average']:
        vals = [chosen[b, c]['performance'] for c in columns]
        text += '| ' + b + ' | ' + ' | '.join('NA' if v is None else f'{v:.2f}' for v in vals) + ' |\n'
    return text


def main():
    from paper_router.code.h5_h6_high_inputs import load_h1_high_dev

    summary = read(H5 / 'summary.json')
    controls = {(r['model'], r['benchmark']): r for r in read(H5 / 'fixed_skill_control.json')['rows']}
    availability = {(r['model'], r['benchmark']): r for r in read(H6 / 'availability.json')}
    assert len(summary) == len(controls) == len(availability) == 36
    assert {(r['model'], r['benchmark']) for r in summary} == set(controls)
    rows = []

    def add(model, bench, budget, strategy, value, status='available', note=''):
        assert value is None or 0 <= value <= 100
        rows.append(dict(model=model, benchmark=bench, budget=budget, strategy=strategy,
                         performance=value, unit='percent', status=status, note=note))

    for r in summary:
        m, b = r['model'], r['benchmark']
        for h in ['H0', 'H1', 'H2', 'H3', 'H4 diagnostic', 'H5']:
            key = h.split()[0]
            add(m, b, 'Default', h, r['policies'][key]['performance'],
                note='historical frozen DEV replay; four fixed skill strata equally weighted')
        add(m, b, 'Default', 'Source-best', controls[m, b]['policies']['Per-skill TRAIN-best']['performance'],
            note='choose fixed harness separately per skill on TRAIN; frozen DEV evaluation')
        add(m, b, 'Default', 'Best fixed pooled', max(r['policies'][h]['performance'] for h in ['H0','H1','H2','H3']),
            note='posthoc max after averaging four skills; not per-skill max and not a per-task Oracle')
        assert availability[m, b]['performance'] is None
        add(m, b, 'Default', 'H6', None, 'needs_new_rollout', 'native budget not yet instantiated; no model measurement')

    cache = RESULTS_DIR / 'routing_inputs_v1'
    audit = read(cache / 'audit.json')
    assert digest(cache / 'qwen_high.jsonl.gz') == audit['high_records_sha256']
    with gzip.open(cache / 'qwen_high.jsonl.gz', 'rt') as stream:
        h2 = [r for line in stream if (r := json.loads(line))['split'] == 'validation']
    h1, high_provenance = load_h1_high_dev()
    h1_status = {r['benchmark']: r['status'] for r in high_provenance['benchmarks']}
    grouped = defaultdict(list)
    for r in [*h1, *h2]:
        assert r['split'] == 'validation' and r['budget'] == 'High'
        grouped[r['benchmark'], r['harness']].append(r)
    for m in MODELS:
        for b in BENCHMARKS:
            for h in ['H0','H1','H2','H3']:
                records = grouped.get((b,h), []) if m == 'Qwen' else []
                if records:
                    ids = {r['task_id'] for r in records}
                    expected = {(task,skill,rep) for task in ids for skill in SKILLS for rep in (1,2,3)}
                    assert len(records) == len(expected)
                    assert {(r['task_id'],r['skill'],r['repeat']) for r in records} == expected
                    assert len(ids) == audit['train_dev_counts'][b]['validation']
                    exploratory = h == 'H2' and b in ('Amazon','Spreadsheet','UCSB SOP')
                    add(m,b,'High',h,100*mean(r['score'] for r in records),
                        'historical_binding_exploratory' if exploratory else h1_status[b] if h == 'H1' else 'available',
                        'four skills, three repeats, same E01 DEV IDs; historical High keeps recorded configuration')
                else:
                    add(m,b,'High',h,None,'unavailable','no complete aligned High measurements in audited sources')
            for strategy in ['Best Fixed High','Source-best High','Oracle High']:
                add(m,b,'High',strategy,None,'incomplete_candidate_set',
                    'requires all H0-H3 High; maximum of a subset is not the requested reference')
            for strategy in ['H5','H6']:
                add(m,b,'High',strategy,None,'needs_new_rollout','no High-evaluated learned policy')

    groups = defaultdict(list)
    for r in rows:
        groups[r['model'],r['budget'],r['strategy']].append(r)
    for (m,budget,strategy), cells in groups.items():
        assert len(cells) == 9 and {r['benchmark'] for r in cells} == set(BENCHMARKS)
        value = strict_mean([r['performance'] for r in cells])
        status = 'unavailable' if value is None else ('includes_exploratory' if any('exploratory' in r['status'] for r in cells) else 'available')
        add(m,'Benchmark average',budget,strategy,value,status,'nine benchmarks equally weighted, full precision; no missing-cell averaging')

    OUT.mkdir(parents=True,exist_ok=True); REPORT.mkdir(parents=True,exist_ok=True)
    save(OUT/'matrix.json',rows)
    with (OUT/'matrix.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
    save(OUT/'provenance.json',dict(source_sha256={str(p.relative_to(ROOT)):digest(p) for p in
        [H5/'summary.json',H5/'fixed_skill_control.json',H6/'availability.json',cache/'qwen_high.jsonl.gz',cache/'audit.json']},
        h1_high=high_provenance,new_model_calls=0,model_refits=0,locked_test_opened=False,
        aggregation='same E01 DEV tasks; equal four skill strata and three repeats, then equal nine benchmarks',
        high_completeness='H0/H3 missing; all-harness Best Fixed High, Source-best High and Oracle remain NA'))
    text = '''# H5 / H6 / baseline：四模型逐 benchmark performance matrix

单位 %；Benchmark average 是九项等权平均，不按题数加权。各 benchmark 使用原生 performance 指标；Amazon 是 field accuracy，不能把全部列统一解释成二元 accuracy。四个固定 skill strata 和三次 repeat 等权；不混入 skill retrieval 的选 skill 收益。

**Default 与 High 分开。当前 H5 为 Default 下的历史冻结 DEV 回放，H6 未进行真实 rollout。High 矩阵尚缺 H0/H3，因此 Best Fixed High 不可计算。NA 不代表零分。**

## Default：当前可用比较

Source-best = 每个 skill 在 TRAIN 中选择一个固定 H0–H3，再在 DEV 上评价。它的选择空间与“四个 skill 共用一个固定 harness”不同。

'''
    main_columns=['H0','H1','H2','H3','Source-best','H5','H6']
    for m in MODELS:
        text+='### '+m+'\n\n'+matrix(rows,m,'Default',main_columns)+'\n'
    text+='''## High：目标基线的实际覆盖

H1/H2 的 Qwen 数值同样平均四个 skill，不能直接与仅 SkillOpt/Trace2Skill 的旧 High 表混用。Qwen H2 High 的 Amazon、Spreadsheet、UCSB 使用历史来源，完整 skill/task 内容绑定仍标探索性。Amazon H1 High 的 skill 绑定由已核对的冻结 runner/S1 协议重建，历史配置没有逐次保存 skill SHA。High 不表示已观测 token 最大；这张表只汇总质量。

'''
    for m in MODELS:
        text+='### '+m+' High\n\n'+matrix(rows,m,'High',['H0','H1','H2','H3','Best Fixed High','H5','H6'])+'\n'
    text+='''## 配置、解释和来源

| 项目 | 本次汇总使用的协议 |
|---|---|
| 分区 | E01 validation/DEV；锁定的 E01 TEST 不读取 |
| Seed | 沿用 E01 split seed 42、H5 source training seed 42；本轮没有重训 |
| Default 来源 | H5 online_bandit_v1 已审计 summary 和 per-skill TRAIN-best control；历史温度/采样未捕获项保持 unknown |
| 新 sweep High | Qwen/Qwen3.5-9B；32768 completion cap、60 turns、720s；历史 High 保留原配置，详见 provenance |
| H5 资源 | 保留 H1 计一次；重启计 H1 probe + 完整所选执行；不视为同成本实验 |
| H6 资源与质量 | 未实测；没有通过框架测试推算 benchmark performance |
| 汇总 command | `UV_CACHE_DIR=/tmp/uv-cache uv run --no-sync python -m paper_router.code.report_h5_h6_matrices_v1` |

这些是已多次查看的 DEV 上的开发结果，不是新的独立最终 TEST。Sonnet 4.6 Amazon 为历史 v1，其他模型为 v2，不能据此做严格跨模型优劣判断。表中的零分来自保存的原生评分，缺失项始终用 NA。

当前不能下结论 H5/H6 超过完整 Best Fixed High；需要补齐目标 High 动作集合并进行相应策略评估。H6 还需原生 adapter 与真实新流程 rollout。

H0–H3 与 H5 的已有逐 benchmark 图：

![Default harness comparison](../../H5/online_bandit_v1/harness_comparison.svg)

完整 Default 测量、成本和 CI：[H5 报告](../../H5/online_bandit_v1/analysis.md)。H4 作为 privileged diagnostic 保留于该报告和机器矩阵，不进入主基线。

Qwen 历史/High runtime 记录：[qwen_runtime_config.json](../../H5/online_bandit_v1/qwen_runtime_config.json)。H6 状态：[H6 报告](../../H6/self_evolving_v1/analysis.md)。

机器结果：[matrix.csv](../../../resuslts/H5_H6/comparison_matrix_v1/matrix.csv)、[matrix.json](../../../resuslts/H5_H6/comparison_matrix_v1/matrix.json)、[provenance.json](../../../resuslts/H5_H6/comparison_matrix_v1/provenance.json)。
'''
    (REPORT/'analysis.md').write_text(text)
    print(text)


if __name__=='__main__':
    main()
