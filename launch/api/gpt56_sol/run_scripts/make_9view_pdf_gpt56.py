"""Render nine_view_results.json into one multi-page PDF."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path('/home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818/outputs/gpt56/REPORT')
R = json.loads((OUT / 'nine_view_results.json').read_text())
PDF = OUT / 'paper1_cross_model_openai_gpt56_sol.pdf'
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


def _empty_note(eo):
    """Interpretation written FROM the measured rates.

    The Sonnet 5 report carried a hand-written paragraph about truncation
    inflating the skill arms. Reusing that prose here would assert a Sonnet 5
    failure mode of a different provider without evidence, so the conclusion is
    derived instead: the ordering no_skill -> trace2skill is what tells you
    whether prompt length is buying truncation, and it is read off the table.
    """
    by = eo['by_arm']
    rates = {a: by[a]['rate'] for a in by}
    detail = ', '.join(f"{a} {rates[a]*100:.1f}%" for a in ARMS if a in rates)
    worst = max(rates.values()) if rates else 0.0
    lo = rates.get('no_skill', 0.0)
    hi = rates.get('trace2skill', 0.0)
    if worst < 0.005:
        verdict = ('MEASURED rates are effectively zero (' + detail + '), so no delta in this '
                   'report is contaminated by truncation, and the SpreadsheetBench numbers can '
                   'be read as a clean measurement of skill utility. This is the opposite of '
                   'Claude Sonnet 5, which lost up to 10.0% of its trace2skill cells to '
                   'stopReason=max_tokens at the same frozen limit.')
    elif hi > lo:
        verdict = ('MEASURED rates RISE with prompt length (' + detail + '). A skill package '
                   'lengthens the prompt, so the skill-bearing arms lose more cells to '
                   'truncation and their deltas CONFLATE two mechanisms: the skill not helping, '
                   'and the skill pushing the request past the fixed token limit. Treat those '
                   'deltas as a LOWER BOUND on skill utility.')
    else:
        verdict = ('MEASURED rates are non-trivial but do NOT increase with prompt length ('
                   + detail + '), so the losses are spread across arms and do not '
                   'systematically favour or penalise the skill arms.')
    return ('The bridge surfaces an empty completion as a failure and never as content="", so '
            'these cells are visible rather than silently scored as wrong answers. ' + verdict
            + ' The frozen max_tokens was NOT raised, since that needs the protocol owner\'s '
              'approval.')


def _arm_balance_verdict(ec):
    """Say whether the surviving errors can explain an arm-to-arm delta.

    Errors that land only in the skill-bearing arms depress exactly the arms
    whose deltas the paper reports, so the balance has to be stated as a verdict
    rather than left for the reader to eyeball off the numbers.
    """
    per = {a: ec['by_arm'].get(a, 0) for a in ARMS}
    tot = sum(per.values())
    if tot == 0:
        return 'No cell carries a surviving error, so nothing needs to be subtracted.'
    skill = per['skillopt'] + per['trace2skill']
    plain = per['no_skill'] + per['direct_synthesis']
    if plain == 0 and skill > 0:
        return (f'WARNING: all {skill} surviving errors fall in the skill-bearing arms and none '
                'in no_skill/direct_synthesis. Each one is scored as a failure, so it depresses '
                'exactly the arms whose Δ this report measures. The affected views are listed '
                'above and their Δ for those arms is a LOWER BOUND until the cells are recomputed.')
    if max(per.values()) > 3 * (min(per.values()) + 1):
        return ('The counts are UNEVEN across arms, so subtract them before reading small deltas '
                'in the affected views.')
    return ('The counts are roughly BALANCED across arms, so they cannot explain any arm-to-arm '
            'delta.')


def _v1v2_note(cmp):
    """Same reasoning as _empty_note: derive the verdict, don't inherit prose.

    The interesting question is not "does v2 score higher" but "does the METHOD
    RANKING survive the evaluator change", because only the ranking carries the
    paper's claim. Both are computed here.
    """
    arms = cmp['arms']
    lvl = [v['delta_v2_minus_v1'] for v in arms.values()]
    b1, b2 = arms['no_skill']['v1'], arms['no_skill']['v2']
    rank1 = sorted((a for a in arms if a != 'no_skill'), key=lambda a: -(arms[a]['v1'] - b1))
    rank2 = sorted((a for a in arms if a != 'no_skill'), key=lambda a: -(arms[a]['v2'] - b2))
    shift = ('The METHOD RANKING is UNCHANGED across evaluator versions ('
             + ' > '.join(rank1) + '), so the v1-based conclusion for this view is robust to the '
             'code update.' if rank1 == rank2 else
             'The METHOD RANKING CHANGES: v1 gives ' + ' > '.join(rank1) + ' but v2 gives '
             + ' > '.join(rank2) + '. Because the ranking is not stable across evaluator '
             'versions, the v1-based conclusion for this view is provisional.')
    return (f"v1 and v2 evaluate the identical {cmp['n_tasks']}-task test split (verified: no "
            "task id is unique to either side), so this is a paired comparison in which only "
            "the benchmark/evaluator code changes. Absolute field accuracy moves by "
            f"{min(lvl):+.3f} to {max(lvl):+.3f} from v1 to v2. " + shift
            + " The 9-view master table elsewhere in this report uses v1 throughout, so all "
              "nine views share one code version and stay comparable with the Sonnet runs.")


with PdfPages(PDF) as pdf:
    # ---- cover ----
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(0.5, 0.66, 'Paper 1 — Cross-Model Evaluation', ha='center', fontsize=21, fontweight='bold')
    fig.text(0.5, 0.585, 'Qwen-generated frozen skills evaluated on OpenAI GPT-5.6 (sol)',
             ha='center', fontsize=13, color='#444')
    meta = (f"model: {R['model']}    id: {R.get('model_id','')}\n"
            f"temperature: {R['temperature']}\n"
            f"top_p: {R.get('top_p','')}\n"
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
    # The headline sentence is GENERATED from the numbers, never written by hand:
    # a hardcoded summary silently goes stale the moment a view is re-run.
    def _extremes(arm):
        d = {v: R['views'][v]['arms'][arm]['delta_vs_no_skill'] for v in VIEWS}
        hi = max(d, key=d.get); lo = min(d, key=d.get)
        return f"{arm}: best {hi} {d[hi]:+.3f}, worst {lo} {d[lo]:+.3f}"
    nviews = len(VIEWS)
    helped = sum(1 for v in VIEWS
                 if max(R['views'][v]['arms'][a]['delta_vs_no_skill']
                        for a in ('direct_synthesis', 'skillopt', 'trace2skill')) > 0)
    incomplete = [v for v in VIEWS if R['views'][v].get('completion') != 'complete']
    page(pdf, f'Master Table — all {nviews} views',
         'mean over 3 repeats; Δ vs the same benchmark\'s no_skill; '
         'the status column is measured from cell counts, not assumed',
         cols, rows,
         note=('At least one skill method beats no_skill on ' + f'{helped}/{nviews} views. '
               + _extremes('skillopt') + '. ' + _extremes('trace2skill') + '. '
               + 'Amazon SOP uses field accuracy because strict 7-field success is 0 for every '
                 'arm by task design. '
               + (f"NOT COMPLETE, read with care: {', '.join(incomplete)}."
                  if incomplete else 'Every view is complete.')))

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
    ax.set_title('Skill effect by view and method (OpenAI GPT-5.6 sol)', fontsize=13, fontweight='bold')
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
             note=_empty_note(eo))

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
             note=_v1v2_note(cmp))

    # ---- EM vs gold-containment: is a collapsed EM about ability or format? ----
    fmt = R.get('em_vs_gold_containment')
    if fmt:
        rows_f = []
        flagged = []
        for v, per in fmt['by_view'].items():
            cont = [per[a]['gold_in_response'] for a in ARMS if a in per]
            spread = (max(cont) - min(cont)) if cont else 0.0
            for a in ARMS:
                if a not in per:
                    continue
                d = per[a]
                gap = d['gold_in_response'] - d['em']
                rows_f.append([v if a == ARMS[0] else '', a, d['cells'],
                               f"{d['em']:.3f}", f"{d['gold_in_response']:.3f}", f"{gap:+.3f}"])
                # Flag an arm whose EM is far below the view's best while its
                # containment is not: that is a format failure, not an ability drop.
                best_em = max(per[x]['em'] for x in per)
                if best_em - d['em'] > 0.15 and spread < 0.10:
                    flagged.append(f'{v}/{a}')
        page(pdf, 'EM vs gold-containment — format compliance check',
             'containment = the gold answer appears ANYWHERE in the response; EM = whole-string equality',
             ['view', 'arm', 'cells', 'EM', 'gold-in-response', 'gap'], rows_f, fs=7.5,
             note=(fmt['note'] + ' '
                   + (('FLAGGED: ' + ', '.join(flagged) + '. For these the model locates the gold '
                       'answer as often as every other arm but wraps it in the skill package\'s '
                       'mandated output scaffold, so EM scores it zero. The master-table Δ for '
                       'these arms measures FORMAT COMPLIANCE, not skill utility, and must not be '
                       'reported as a skill effect.')
                      if flagged else
                      'No arm shows an EM collapse unexplained by containment, so the EM deltas in '
                      'this report can be read as ability differences.')))

    # ---- Amazon SOP v1 output-key compliance ----
    kc = R.get('amazon_sop_v1_key_compliance')
    if kc:
        by = kc['by_arm']
        rows_k = [[a, by[a]['cells'], f"{by[a]['expected_keys_present']:.3f}",
                   f"{by[a]['placeholder_rate']:.3f}", f"{by[a]['field_accuracy']:.3f}"]
                  for a in ARMS if a in by]
        # The two mechanisms separate cleanly in the measured numbers, so name each
        # arm by the one that actually limits it instead of asserting a single cause.
        keyed = [a for a in by if by[a]['expected_keys_present'] < 0.6]
        tmpl = [a for a in by if by[a]['placeholder_rate'] > 0.5]
        kr = ', '.join(f"{a} {by[a]['expected_keys_present']:.3f}" for a in ARMS if a in keyed)
        tr = ', '.join(f"{a} {by[a]['placeholder_rate']:.3f}" for a in ARMS if a in tmpl)
        page(pdf, 'Amazon SOP v1 — output-form compliance (why v1 scores near zero)',
             'field accuracy is bounded by output form, measured over all harnesses and repeats',
             ['arm', 'cells', 'expected keys present', 'placeholder-template rate', 'field accuracy'],
             rows_k, fs=8.5,
             note=(kc['note'] + ' MEASURED, two distinct failures. (1) KEY NAMING: '
                   + (f'{kr} of the seven required keys are present, because the model keys its '
                      'final response by TOOL NAME ("VerifyAircraftClearance", '
                      '"ReportComponentIncident") instead of by field name; field accuracy cannot '
                      'exceed the fraction of keys present. ' if keyed else 'not observed. ')
                   + '(2) PLACEHOLDER ECHO: '
                   + (f'{tr} of cells return the literal template "<field : value; '
                      'shipment_id=...>" AS the value. This arm supplies the required keys but '
                      'never fills them in, which is why it scores lowest of all. ' if tmpl
                      else 'not observed. ')
                   + 'CONSEQUENCE: the Amazon SOP row in the master table (which uses v1) is '
                     'dominated by output FORM for this model rather than SOP execution ability, '
                     'and its arm-to-arm deltas should not be read as skill effects. The v2 '
                     'evaluator scores every arm ~0.82 on the SAME 50 tasks and is the better '
                     'estimate of ability here.'))

    # ---- error census (measured; the run survived one credential interruption) ----
    ec = R.get('error_census')
    if ec:
        import textwrap
        rows_e = [[v, n, f"{100.0*n/ec['cells_scanned']:.3f}%"]
                  for v, n in sorted(ec['by_view'].items(), key=lambda kv: -kv[1])]
        rows_e.append(['TOTAL', ec['cells_with_error'], f"{(ec['rate'] or 0)*100:.3f}%"])
        page(pdf, 'Surviving per-cell errors — measured per view',
             f"{ec['cells_with_error']} of {ec['cells_scanned']} scored cells still carry an error string",
             ['view', 'cells with error', 'share of all cells'], rows_e, fs=8.5,
             note=('The run was interrupted once when AWS rejected expired credentials. '
                   'Evaluation is cell-level resumable, so almost every affected cell was '
                   'recomputed on resume; the cells above are the ones that still hold an error '
                   'and are therefore scored as failures. Per arm: '
                   + ', '.join(f'{a} {ec["by_arm"].get(a, 0)}' for a in ARMS)
                   + f". Of these, {ec.get('credential_errors', 0)} are credential errors "
                     f"(infrastructure, says nothing about the model) and "
                     f"{ec.get('other_errors', 0)} are model/evaluator errors. "
                   + _arm_balance_verdict(ec)))

    # ---- deviations ----
    # Read from the JSON so the PDF and the machine-readable record cannot drift.
    import textwrap
    notes = [(f'{i+1}', '\n'.join(textwrap.wrap(d, 118)))
             for i, d in enumerate(R.get('deviations', []))]
    notes += [
        ('extra', '\n'.join(textwrap.wrap(
            'Shared with the Sonnet runs: freeze_s1 was patched (HotpotQA & BigCodeBench '
            'referenced an undefined SKILL and froze only 2 of 4 arms); BigCodeBench\'s official '
            'reliability_guard needs matplotlib, whose absence surfaced as status=timeout and an '
            'all-zero pass@1; evaluators are supplied locally (simpleqa_eval.py from '
            'openai/simple-evals, SQuAD evaluate-v1.1.py from allenai/bi-att-flow, bigcodebench '
            'pinned at 09dd993f); H0 EM is not an ability measure for EM-scored views because H0 '
            'has no output-format contract, and f1 is retained in the raw records.', 118)))]
    page(pdf, 'Deviations and Caveats', 'everything that differs from the frozen protocol '
         'or from the Sonnet 5 run', ['#', 'detail'], [[k, v] for k, v in notes], fs=6.2,
         note='All raw per-item records retain prompts, full model responses, tool events, usage, latency, '
              'evaluator output and hashes, plus a bridge-side provider audit '
              '(outputs/gpt56/audit_target.jsonl).')

print('PDF:', PDF)
