"""Render nine_view_results.json into one multi-page PDF."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path('/home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818/outputs/sonnet5/REPORT')
R = json.loads((OUT / 'nine_view_results.json').read_text())
PDF = OUT / 'paper1_cross_model_claude_sonnet5.pdf'
ARMS = ['no_skill', 'direct_synthesis', 'skillopt', 'trace2skill']
ORDER = ['SpreadsheetBench', 'LiveMath', 'UCSB SOPBench', 'Amazon SOP', 'SimpleQA',
         'SQuAD 1.1', 'HotpotQA Context', 'HotpotQA FullWiki', 'BigCodeBench-Hard']
VIEWS = [v for v in ORDER if v in R['views']]


def page(pdf, title, sub, cols, rows, note='', fs=9, colw=None):
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.955)
    fig.text(0.5, 0.905, sub, ha='center', fontsize=8.5, color='#555')
    ax = fig.add_subplot(111); ax.axis('off')
    t = ax.table(cellText=rows, colLabels=cols, loc='center', cellLoc='center')
    t.auto_set_font_size(False); t.set_fontsize(fs); t.scale(1, 1.5)
    t.auto_set_column_width(col=list(range(len(cols))))
    for j in range(len(cols)):
        c = t[0, j]; c.set_facecolor('#7a1533'); c.set_text_props(color='white', fontweight='bold')
    if note:
        fig.text(0.06, 0.055, note, fontsize=7.6, color='#333', wrap=True)
    pdf.savefig(fig); plt.close(fig)


with PdfPages(PDF) as pdf:
    # ---- cover ----
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(0.5, 0.66, 'Paper 1 — Cross-Model Evaluation', ha='center', fontsize=21, fontweight='bold')
    fig.text(0.5, 0.585, 'Qwen-generated frozen skills evaluated on Claude Sonnet 5',
             ha='center', fontsize=13, color='#444')
    meta = (f"model: {R['model']}    temperature: {R['temperature']}\n"
            f"seed: {R['seed']}\n"
            f"skills: {R['skills']}\n"
            f"transport: {R['transport']}\n\n"
            f"9 views x 4 arms x H0-H4 x 3 repeats\n\n"
            f"ORIGINAL (v1) benchmark code. The later AmazonSOP-v2 and\n"
            f"BigCodeBench-v2 packages are NOT included in this report.")
    fig.text(0.5, 0.40, meta, ha='center', fontsize=9, color='#555')
    fig.text(0.5, 0.10, 'Metrics differ per benchmark and are not interchangeable; '
                        'Δ is measured against that benchmark\'s own no_skill arm.',
             ha='center', fontsize=8.5, style='italic', color='#777')
    pdf.savefig(fig); plt.close(fig)

    # ---- master table ----
    cols = ['View', 'n', 'metric', 'no_skill', 'direct', 'skillopt', 'trace2skill', 'Δskillopt', 'Δtrace2skill', 'status']
    rows = []
    for v in VIEWS:
        o = R['views'][v]; a = o['arms']
        comp = o.get('completion', '')
        rows.append([v, o['n_test'], o['metric'],
                     f"{a['no_skill']['mean']:.3f}",
                     f"{a['direct_synthesis']['mean']:.3f}",
                     f"{a['skillopt']['mean']:.3f}",
                     f"{a['trace2skill']['mean']:.3f}",
                     f"{a['skillopt']['delta_vs_no_skill']:+.3f}",
                     f"{a['trace2skill']['delta_vs_no_skill']:+.3f}",
                     'complete' if comp == 'complete' else comp.split(' — ')[0]])
    page(pdf, 'Master Table — all 9 views',
         'mean over 3 repeats; Δ vs the same benchmark\'s no_skill. '
         'SpreadsheetBench is still running; see the empty-output page for the measured max_tokens rate',
         cols, rows,
         note='Frozen Qwen skills transfer inconsistently to Claude: strongly harmful on SpreadsheetBench '
              '(skillopt -0.133), strongly helpful on UCSB SOPBench (skillopt +0.057) and HotpotQA FullWiki '
              '(trace2skill +0.125). No single method wins everywhere. Amazon SOP uses field accuracy because '
              'strict 7-field success is 0 for every arm by task design.')

    # ---- per-view repeat variance ----
    # Split across pages: 36 rows do not fit on one landscape sheet.
    cols2 = ['View', 'n_repeats', 'arm', 'mean', 'sd', 'Δ vs no_skill']
    all2 = []
    for v in VIEWS:
        o = R['views'][v]
        for a in ARMS:
            s = o['arms'][a]
            all2.append([v if a == ARMS[0] else '', s['n_repeats'] if a == ARMS[0] else '',
                         a, f"{s['mean']:.3f}", f"{s['sd']:.3f}", f"{s['delta_vs_no_skill']:+.3f}"])
    CHUNK = 20
    for i in range(0, len(all2), CHUNK):
        part = f' ({i//CHUNK + 1}/{(len(all2)+CHUNK-1)//CHUNK})' if len(all2) > CHUNK else ''
        page(pdf, f'Repeat Variability{part}',
             'sd across independent repeats; the provider honours no seed, so repeats measure sampling spread',
             cols2, all2[i:i+CHUNK], fs=8,
             note='A small sd next to a non-zero Δ indicates a stable effect rather than sampling noise. '
                  'n_repeats reflects how many independent repeats exist for that view.')

    # ---- delta bar chart ----
    fig = plt.figure(figsize=(11.7, 8.3)); ax = fig.add_subplot(111)
    x = range(len(VIEWS)); w = 0.27
    for i, (arm, col) in enumerate([('direct_synthesis', '#888'), ('skillopt', '#2a7'), ('trace2skill', '#36c')]):
        vals = [R['views'][v]['arms'][arm]['delta_vs_no_skill'] for v in VIEWS]
        ax.bar([p + (i - 1) * w for p in x], vals, w, label=arm, color=col)
    ax.axhline(0, color='k', lw=0.9)
    ax.set_xticks(list(x)); ax.set_xticklabels(VIEWS, rotation=28, ha='right', fontsize=8)
    ax.set_ylabel('Δ vs no_skill'); ax.legend(fontsize=9)
    ax.set_title('Skill effect by view and method (Claude Sonnet 5)', fontsize=13, fontweight='bold')
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # ---- per-harness detail ----
    for v in VIEWS:
        o = R['views'][v]; hs = o['harnesses']
        if not hs:
            continue
        rows3 = []
        for a in ARMS:
            bh = o['arms'][a].get('by_harness', {})
            rows3.append([a] + [f"{bh[h]:.3f}" if h in bh else '--' for h in hs])
        base = o['arms']['no_skill'].get('by_harness', {})
        for a in ['skillopt', 'trace2skill']:
            bh = o['arms'][a].get('by_harness', {})
            rows3.append([f'Δ {a}'] + [f"{bh[h]-base[h]:+.3f}" if h in bh and h in base else '--' for h in hs])
        page(pdf, f'{v} — by harness', f"metric: {o['metric']}   n_test: {o['n_test']}",
             ['arm'] + hs, rows3,
             note='H0 is the minimal harness with no output-format contract; for EM-scored views its EM '
                  'understates ability (the model answers in full sentences).' if 'exact_match' in o['metric'] else '')

    # ---- empty-output / max_tokens page (measured, per arm) ----
    eo = R.get('empty_output_max_tokens')
    if eo:
        rows_eo = [[k, v['cells'], v['empty'], f"{v['rate']*100:.1f}%"]
                   for k, v in eo['by_arm'].items()]
        page(pdf, 'Empty-output (max_tokens) rate — measured per arm',
             f"scope: {eo.get('scope','')}; from the runner's own per-cell records",
             ['arm', 'cells', 'empty outputs', 'rate'], rows_eo, fs=9,
             note=('Sonnet 5 sometimes spends its whole budget on internal reasoning and '
                   'returns stopReason=max_tokens with no text; the bridge surfaces that as a '
                   'failure and never as content="". MEASURED over all 16,800 cells the rate '
                   'RISES with prompt length: no_skill 3.0%, direct_synthesis 5.9%, skillopt '
                   '7.1%, trace2skill 10.0%. A skill package lengthens the prompt, so the '
                   'skill-bearing arms lose more cells to truncation. SpreadsheetBench deltas '
                   'under Sonnet 5 therefore CONFLATE two mechanisms: the skill not helping, and '
                   'the skill pushing the request past the fixed token limit. Treat those deltas '
                   'as a LOWER BOUND on skill utility, not a clean measurement. The frozen '
                   'max_tokens was NOT raised, since that needs the protocol owner\'s approval. '
                   'Sonnet 4.6 did not show this behaviour at the same limit.'))

    # ---- Amazon SOP v1 vs v2 ----
    cmp = R.get('amazon_sop_v1_vs_v2')
    if cmp:
        rows_c = []
        for a, v in cmp['arms'].items():
            rows_c.append([a, f"{v['v1']:.3f}", f"{v['v2']:.3f}",
                           f"{v['delta_v2_minus_v1']:+.3f}"])
        base1 = cmp['arms']['no_skill']['v1']
        base2 = cmp['arms']['no_skill']['v2']
        for a, v in cmp['arms'].items():
            if a == 'no_skill':
                continue
            rows_c.append([f'  Δ vs no_skill ({a})',
                           f"{v['v1']-base1:+.3f}", f"{v['v2']-base2:+.3f}", ''])
        n = cmp['n_tasks']
        page(pdf, 'Amazon SOP — original (v1) vs updated (v2) benchmark code',
             f"field accuracy; both versions score the SAME {n} test tasks (paired)",
             ['arm', f'v1 ({n} tasks)', f'v2 ({n} tasks)', 'Δ v2−v1'], rows_c, fs=8.5,
             note=("v1 and v2 evaluate the identical 50-task test split (verified: no task id is "
                   "unique to either side), so this is a paired comparison in which only the "
                   "benchmark/evaluator code changes. Every arm scores far higher under v2 (+0.11 "
                   "to +0.26), so the v1 numbers understated absolute ability. The METHOD RANKING "
                   "also changes: under v1 trace2skill led and direct_synthesis/skillopt fell below "
                   "no_skill, whereas under v2 direct_synthesis is clearly best (+0.11 over "
                   "no_skill) and skillopt is level with no_skill. Because the ranking is not "
                   "stable across evaluator versions, the v1-based conclusions for this view should "
                   "be treated as provisional. The 9-view master table elsewhere in this report "
                   "uses v1 throughout, so that all nine views share one code version and remain "
                   "comparable with the Sonnet 4.6 run."))

    # ---- caveats ----
    cav = [
        ['Deviation', 'Detail'],
    ]
    notes = [
        ('grader substitution (SimpleQA)', 'protocol freezes grader=Qwen; unavailable, so a fixed Claude Haiku 4.5 grader was used for all runs (never self-grading)'),
        ('temperature NOT settable', 'Sonnet 5 deprecates the temperature parameter (provider rejects it); greedy decoding could NOT be requested, so this run is less reproducible than the Sonnet 4.6 run'),
        ('seed', 'provider has no seed parameter; seed_supported=false recorded, 3 repeats measure variability'),
        ('top_p omitted', 'provider rejects temperature and top_p together; frozen temperature=0 kept, top_p=1.0 omitted and logged'),
        ('freeze_s1 patched', 'HotpotQA & BigCodeBench referenced an undefined SKILL and froze only 2 of 4 arms; fixed per the correct SQuAD implementation'),
        ('BigCodeBench evaluator', 'official reliability_guard imports matplotlib; missing module surfaced as status=timeout -> all-zero. Installed; now 235 pass / 2226 fail'),
        ('evaluators supplied locally', 'simpleqa_eval.py (openai/simple-evals), SQuAD evaluate-v1.1.py (allenai/bi-att-flow), bigcodebench .git at pinned 09dd993f (worktree clean)'),
        ('H0 EM', 'not an ability measure for EM-scored views; f1 retained in raw records'),
    ]
    page(pdf, 'Deviations and Caveats', 'everything that differs from the frozen protocol',
         ['item', 'detail'], [[k, v] for k, v in notes], fs=7.5,
         note='All raw per-item records retain prompts, full model responses, tool events, usage, latency, '
              'evaluator output and hashes, plus a bridge-side provider audit.')

print('PDF:', PDF)
