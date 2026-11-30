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
    text = '''# H5 / H6 / baseline: four-model per-benchmark performance matrix

Units are %; Benchmark average is the equal-weight mean over the nine benchmarks, not weighted by task count. Each benchmark uses its native performance metric; Amazon is field accuracy, so the columns cannot all be read as binary accuracy. The four fixed skill strata and three repeats are equally weighted; gains from skill retrieval (choosing a skill) are not mixed in.

**Default and High are kept separate. The current H5 is a historical frozen DEV replay under Default, and H6 has had no real rollout. The High matrix still lacks H0/H3, so Best Fixed High cannot be computed. NA does not mean a score of zero.**

## Default: currently available comparison

Source-best = for each skill, pick one fixed H0–H3 on TRAIN, then evaluate on DEV. Its selection space differs from "one fixed harness shared by all four skills".

'''
    main_columns=['H0','H1','H2','H3','Source-best','H5','H6']
    for m in MODELS:
        text+='### '+m+'\n\n'+matrix(rows,m,'Default',main_columns)+'\n'
    text+='''## High: actual coverage of the target baselines

The Qwen H1/H2 values likewise average the four skills and must not be mixed with the old High table that covers only SkillOpt/Trace2Skill. Qwen H2 High for Amazon, Spreadsheet, and UCSB uses historical sources, and full skill/task content binding is still marked exploratory. The Amazon H1 High skill binding was rebuilt from the verified frozen runner/S1 protocol; historical configurations did not save a skill SHA per run. High does not mean the observed token count is maximal; this table summarizes quality only.

'''
    for m in MODELS:
        text+='### '+m+' High\n\n'+matrix(rows,m,'High',['H0','H1','H2','H3','Best Fixed High','H5','H6'])+'\n'
    text+='''## Configuration, Interpretation, and Sources

| Item | Protocol used in this summary |
|---|---|
| Split | E01 validation/DEV; the locked E01 TEST is not read |
| Seed | Reuses E01 split seed 42 and H5 source training seed 42; no retraining in this round |
| Default source | H5 online_bandit_v1 audited summary and per-skill TRAIN-best control; uncaptured historical temperature/sampling fields stay unknown |
| New sweep High | Qwen/Qwen3.5-9B; 32768 completion cap, 60 turns, 720s; historical High keeps its original configuration, see provenance |
| H5 resources | Keep counts H1 once; restart counts H1 probe + the full selected execution; not treated as an equal-cost experiment |
| H6 resources and quality | Not measured; benchmark performance is not extrapolated from framework tests |
| Summary command | `UV_CACHE_DIR=/tmp/uv-cache uv run --no-sync python -m paper_router.code.report_h5_h6_matrices_v1` |

These are development results on a DEV set that has been viewed many times, not a new independent final TEST. Sonnet 4.6 Amazon is historical v1 and the other models are v2, so no strict cross-model ranking can be drawn. Zero scores in the table come from saved native grading; missing entries are always NA.

It cannot currently be concluded that H5/H6 beat the full Best Fixed High; the target High action set must be completed and the corresponding policy evaluation run. H6 additionally needs a native adapter and a real new-pipeline rollout.

Existing per-benchmark figures for H0–H3 and H5:

![Default harness comparison](../../H5/online_bandit_v1/harness_comparison.svg)

Full Default measurements, cost, and CIs: [H5 report](../../H5/online_bandit_v1/analysis.md). H4 is kept as a privileged diagnostic in that report and the machine matrix and does not enter the main baselines.

Qwen historical/High runtime records: [qwen_runtime_config.json](../../H5/online_bandit_v1/qwen_runtime_config.json). H6 status: [H6 report](../../H6/self_evolving_v1/analysis.md).

Machine results: [matrix.csv](../../../resuslts/H5_H6/comparison_matrix_v1/matrix.csv), [matrix.json](../../../resuslts/H5_H6/comparison_matrix_v1/matrix.json), [provenance.json](../../../resuslts/H5_H6/comparison_matrix_v1/provenance.json).
'''
    (REPORT/'analysis.md').write_text(text)
    print(text)


if __name__=='__main__':
    main()
