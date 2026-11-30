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
             '| Field | Saved record |', '|---|---|']
    table.extend(f'| {key} | {str(value).replace(chr(10), " ")} |'
                 for key, value in runtime.items())
    table.extend(['', 'These records carry over the original audit snapshot; unknown values are not back-filled from the current YAML, environment variables, or a running vLLM configuration.',
                  'The full historical runs and source configurations are kept in [source_metadata.json](../../resuslts/E00/source_metadata.json);',
                  'the snapshot for this page is [qwen_runtime_config.json](qwen_runtime_config.json).'])
    return '\n'.join(table)


def config_section():
    config = read(E01_DIR / 'analysis_config.json')
    return '\n'.join(['## Saved analysis configuration', '',
        'The configuration comes from [E01/analysis_config.json](../../resuslts/E01/analysis_config.json)',
        'and corresponds to the historical analysis; it is not rewritten as new experiment defaults. The exact parameters of each historical target run follow the E00 source metadata.', '',
        '```json', json.dumps(config, ensure_ascii=False, indent=2), '```', '',
        'This step has no optimizer training, skill updates, gate accept/reject, or per-epoch curves; those fields do not apply.',
        'H1/H2 use historically frozen skills; S4 Default is each benchmark\'s historical configuration and cannot substitute for S9 Medium.'])


def report_e00():
    dest = REPORT_DIR / 'E00'
    dest.mkdir(parents=True, exist_ok=True)
    audit = read(E00_DIR / 'audit_summary.json')
    coverage = rows(E00_DIR / 'coverage.csv')
    by_benchmark = defaultdict(list)
    for row in coverage:
        by_benchmark[row['benchmark']].append(row)
    table = ['| Benchmark | Tasks per configuration | Cells | Run records | Missing records |',
             '|---|---:|---:|---:|---:|']
    for benchmark, group in by_benchmark.items():
        table.append(f'| {benchmark} | {group[0]["expected"]} | {len(group)} | '
                     f'{sum(int(row["observed"]) for row in group)} | '
                     f'{sum(int(row["missing"]) for row in group)} |')
    text = ['# E00: Coverage and provenance audit of historical run results', '',
        '**Conclusion: coverage is complete for the selected scope of 9 Qwen benchmark views, 8 H1/H2 x skill configurations, and 3 repeats.**',
        f'Verified {audit["records"]:,} run records and {audit["cells"]} cells; every source file matches the SHA256 of the earlier index, and task ID sets agree across configurations.',
        'This is a coverage audit report; it does not claim completeness for all models, every budget sweep, or the cost ledger.', '',
        '## Result locations and evidence', '',
        '- [audit_summary.json](../../resuslts/E00/audit_summary.json): verification statistics, source index and common grader hashes, elapsed time, and limitations.',
        '- [coverage.csv](../../resuslts/E00/coverage.csv): expected, observed, and missing per benchmark/action/repeat.',
        '- [missing_runs.csv](../../resuslts/E00/missing_runs.csv): gaps in this scope and explicit exclusions.',
        '- [run_manifest.jsonl.gz](../../resuslts/E00/run_manifest.jsonl.gz): local per-run provenance, SHA256, configuration, and quality records; not committed to Git.',
        '- [source_metadata.json](../../resuslts/E00/source_metadata.json): historical source configuration metadata; uncaptured fields stay unknown.', '',
        '## Coverage', '', '\n'.join(table), '',
        'The 24 cells per benchmark = 2 harnesses x 4 skills x 3 repeats; the two Hotpot views share tasks and cannot be treated as independent task sources.',
        'The four skills are NoSkill, DirectSkill, SkillOpt, and Trace2Skill. This step excludes the S9 budget sweep, H0/H3/H4, and API models.', '',
        '## Scoring and validity boundaries', '',
        'SimpleQA uses the completed common Qwen final-answer grader and checks the hash of the original answer file the grader points to; other benchmarks keep their historical native hard/success/exact-match.',
        'Grading failures and saved low scores are not deleted by report cleanup. `errors_retained=0` only means the top-level error field in source records counts zero; it is not equivalent to all tasks being correct or to a full failure-cause audit.',
        f'The number of complete cost records is {audit["complete_cost_records"]}: top-level usage is only an observed field, missing records stay null, and no complete dollar cost or end-to-end latency is computed.',
        'The later E02 cost recovery and cross-model supplementary audit are in the [E02 report](../E02/analysis.md); they do not overwrite the conclusions of this original audit.', '',
        '## Outstanding audits and next steps', '',
        'Identical source files do not mean all runs have the same semantics. Historical runtime, semantic consistency of task/skill content hashes, skill-development data exposure, and near-duplicates still need confirmation in later audits.',
        'Next is E01: fixed task grouping and train/validation/test; E00 itself does not train a router or make any accuracy-improvement claim.', '',
        config_section(), '', runtime_section(dest), '',
        '## Run record', '',
        'Post-migration audit entrypoint (not run this time): `UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.pipeline e00`.',
        f'The saved original E00 offline runtime is **{audit["elapsed_seconds"]:.3f} seconds**; this is not target-model inference latency.',
        'This directory cleanup and report rendering only read saved audit and partition metadata; E00, training, the grader, and the target model were not rerun, and there were no GPU/API calls.',
        'Rebuild reports only: `uv run --no-sync python -m paper_router.code.report`.', '',
        '[Implementation](../../code/pipeline.py) · [Protocol](../../code/evaluation_protocol.md) · [Report index](../README.md)']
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
    table = ['| Benchmark | Train | Validation | Test | Total task views |', '|---|---:|---:|---:|---:|']
    for benchmark, values in by_benchmark.items():
        totals.update(values)
        table.append(f'| {benchmark} | {values["train"]} | {values["validation"]} | {values["test"]} | {sum(values.values())} |')
    table.append(f'| Total | {totals["train"]} | {totals["validation"]} | {totals["test"]} | {sum(totals.values())} |')
    group_counts = Counter(freeze['splits'].values())
    text = ['# E01: Freezing the candidate set, task grouping, and development evaluation protocol', '',
        '**Conclusion: the existing eight Qwen S4 candidate configurations and the train/validation/test partition are frozen; this step computes no test quality.**',
        f'{sum(totals.values()):,} task views in total, partitioned by {len(freeze["splits"]):,} canonical groups; all configurations and repeats of the same task stay in the same partition.',
        'The task-view count includes the two linked Hotpot views and is not the number of mutually independent tasks.', '',
        '## Frozen result locations', '',
        '- [freeze_manifest.json](../../resuslts/E01/freeze_manifest.json): protocol, action set, group partition, and input/output hashes.',
        '- [split_counts.csv](../../resuslts/E01/split_counts.csv): partition counts per benchmark.',
        '- [splits.json](../../resuslts/E01/splits.json): local mapping from canonical group to partition.',
        '- [train_outcomes.json](../../resuslts/E01/train_outcomes.json), [validation_outcomes.json](../../resuslts/E01/validation_outcomes.json): separate files used by later development analyses; per-task data is not committed to Git.',
        '- `resuslts/E01/test_outcomes.json`: separately stored final evaluation partition; this report generation and E02 do not read its quality labels.', '',
        '## Actual partition', '', '\n'.join(table), '',
        '![Fixed partition counts](split_counts.svg)', '',
        f'Canonical groups: train {group_counts["train"]}, validation {group_counts["validation"]}, test {group_counts["test"]}.',
        'Counts come from the saved split_counts and freeze metadata; test outcomes were not read to obtain these numbers.', '',
        '## Grouping and isolation rules', '',
        'Bucketing uses the first 64 bits of SHA256(`42:canonical_group`) with nominal ratios of 60%/20%/20%, assigned without reference to quality scores, so the actual ratios need not exactly match the nominal ones.',
        'The two Hotpot views share a canonical task ID; SQuAD groups by article; Spreadsheet groups by the template prefix before the first hyphen in the task ID; other benchmarks group by canonical task.',
        'Train is used to pick fixed actions, fit development baselines, or later reference priors; validation is used for independent development evaluation; test is held out until the final policy and protocol are locked. E02 only reads train/validation.',
        'These historical results have already been analyzed by the researchers; this is a new router development partition and cannot be called a test set never exposed to the whole system. Skill-development isolation and semantic near-duplicate audits remain limited.', '',
        '## Candidate set and legal information', '',
        '`' + '`, `'.join(freeze['actions']) + '`.',
        'These are the eight candidates of H1/H2 x four skills under S4 Default; they exclude the three S9 budget levels and all API models. Later candidate expansions use a separate freeze and keep the original partition.',
        'This step trains no predictor; [feature_allowlist.csv](../../code/feature_allowlist.csv) defines the boundary of task text and legal public metadata for later steps; quality scores, gold, and task IDs are not used as prediction features.',
        'E02 choosing actions on two repeats and evaluating on the third is a privileged offline reference and cannot be treated as a free online diagnostic. Online probes and action evaluation still need a separate evidence protocol.', '',
        '## Reproducibility and configuration', '',
        f'- Protocol SHA256: `{freeze["protocol_sha256"]}`.',
        f'- E00 manifest SHA256: `{freeze["manifest_sha256"]}`.',
        '- The SHA256 of each partition is stored in freeze_manifest; this migration keeps partition contents and hashes unchanged.', '',
        config_section(), '', runtime_section(dest), '',
        '## Execution and next steps', '',
        'Post-migration freeze entrypoint (not run this time): `UV_CACHE_DIR=/tmp/paper1-audit-uv-cache uv run --no-sync python -m paper_router.code.pipeline e01`.',
        'The directory cleanup only renders existing partitions and audit metadata; it did not re-partition tasks, read test labels, or make new target calls. The original E01 runtime was not recorded separately and stays unknown.',
        'The later E02 uses this partition to estimate quality, resource proxies, and uncertainty for fixed policies, random mixtures, and references; a significantly positive headroom is not required as a gate for starting method development.', '',
        '[Latest E02 report](../E02/analysis.md) · [Implementation](../../code/pipeline.py) · [Report index](../README.md)']
    (dest / 'analysis.md').write_text('\n'.join(text) + '\n')


def main():
    report_e00()
    report_e01()
    index = ['# Paper router report index', '',
        '| Step | Report | Results directory |', '|---|---|---|',
        '| E00 | [Coverage and provenance audit](E00/analysis.md) | [resuslts/E00](../resuslts/E00/) |',
        '| E01 | [Candidate and partition protocol freeze](E01/analysis.md) | [resuslts/E01](../resuslts/E01/) |',
        '| E02 | [Latest three-reference results and research decision](E02/analysis.md) | [resuslts/E02](../resuslts/E02/) |', '',
        'E02 historical versions: [v1 pilot](E02/pilot/analysis.md) · [v2 refinement](E02/refinement/analysis.md).',
        'These reports are generated from saved results; this directory cleanup did not rerun experiments or change results. Dated reports are archived under paper_router/report/dated/.', '',
        'Code: [code/](../code/); directory and command guide: [paper_router README](../README.md).']
    (REPORT_DIR / 'README.md').write_text('\n'.join(index) + '\n')


if __name__ == '__main__':
    main()
