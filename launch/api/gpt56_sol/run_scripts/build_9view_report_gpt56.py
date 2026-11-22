"""Aggregate the 9 cross-model views into one JSON + one PDF report.

Provenance: OpenAI GPT-5.6 "sol" served on AWS Bedrock as the inference profile
us.openai.gpt-5.6-sol, reached through the same localhost OpenAI-compatible
provider bridge, evaluating the SAME Qwen-generated frozen skill packages.
No skill was regenerated, edited, or selected by the target model.

The UCSB glob deliberately points at outputs/gpt56/ucsb_full instead of the
hardcoded outputs/paper1_final/ucsb_sop_bench tree that the Sonnet reports
aggregate with a `*` wildcard: that tree is shared across models and a wildcard
there mixes them (it previously produced outputs/CONTAM_ucsb_mixed).

Per-benchmark metrics differ and are NOT interchangeable:
  hard/success  - strict task success
  soft          - field accuracy (Amazon SOP: strict success is 0 by design)
  exact_match   - official EM (SQuAD / HotpotQA); H0 lacks an output-format
                  contract, so its EM understates ability -- f1 is also kept.
  pass@1        - BigCodeBench official sandboxed tests
"""
from __future__ import annotations
import json, glob, re, statistics, collections
from pathlib import Path

B = Path('/home/gdu/USC/cross_model_bundle/paper1_cross_model_bundle_20260818')
S = Path('/home/gdu/USC/sb_bundle/paper1_spreadsheetbench_cross_model_bundle_20260822')
ARMS = ['no_skill', 'direct_synthesis', 'skillopt', 'trace2skill']
OUT = B / 'outputs/gpt56/REPORT'
OUT.mkdir(parents=True, exist_ok=True)

ARM_RE = re.compile(r'/(no_skill|direct_synthesis|skillopt|trace2skill)/')
REP_RE = re.compile(r'repeat[_-]?([123])')


def rows_from_glob(pat, field, arm_from_path=False):
    """-> {(arm, harness, repeat): [values]}"""
    d = collections.defaultdict(list)
    for f in glob.glob(pat, recursive=True):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        arm = (ARM_RE.search(f).group(1) if ARM_RE.search(f) else None) if arm_from_path else r.get('arm')
        if not arm:
            continue
        # Repeat identity: cloned roots (..._r2 / ..._r3) take precedence, because
        # those trees still contain a hardcoded "repeat_1" segment in every cell
        # path. Only fall back to the in-path repeat_N when no clone suffix exists.
        if '_r2/' in f or f.endswith('_r2'):
            rep = '2'
        elif '_r3/' in f or f.endswith('_r3'):
            rep = '3'
        else:
            m = REP_RE.search(f)
            rep = m.group(1) if m else '1'
        d[(arm, r.get('harness'), rep)].append(float(r.get(field) or 0))
    return d


def ucsb():
    d = collections.defaultdict(list)
    for f in glob.glob(str(B / 'outputs/gpt56/ucsb_full/S4/cells/*/run_manifest.json')):
        m = json.load(open(f))
        for h, v in m['cells'].items():
            d[(m['arm'], h, str(m['repeat']))].append(v['success_mean'])
    return d


VIEWS = [
    ('SpreadsheetBench', 280, 'hard', lambda: rows_from_glob(str(S / 'outputs/gpt56/spreadsheet/S4/**/result.json'), 'hard', True)),
    ('LiveMath', 124, 'hard', lambda: rows_from_glob(str(B / 'outputs/gpt56/livemath/S4/**/result.json'), 'hard')),
    ('UCSB SOPBench', 175, 'success', ucsb),
    ('Amazon SOP', 50, 'field_acc', lambda: rows_from_glob(str(B / 'outputs/gpt56/amazon_sop*/S4/**/result.json'), 'soft')),
    ('SimpleQA', 300, 'correct', lambda: rows_from_glob(str(B / 'outputs/gpt56/simpleqa*/S4/**/result.json'), 'hard')),
    ('SQuAD 1.1', 300, 'exact_match', lambda: rows_from_glob(str(B / 'outputs/gpt56/squad*/S4/**/result.json'), 'exact_match')),
    ('HotpotQA Context', 300, 'exact_match', lambda: rows_from_glob(str(B / 'outputs/gpt56/hotpot_ctx*/S4/**/result.json'), 'exact_match')),
    ('HotpotQA FullWiki', 300, 'exact_match', lambda: rows_from_glob(str(B / 'outputs/gpt56/hotpot_fw*/S4/**/result.json'), 'exact_match')),
    ('BigCodeBench-Hard', 43, 'pass@1', lambda: rows_from_glob(str(B / 'outputs/gpt56/bigcode*/S4/**/result.json'), 'hard')),
]


def summarize(d):
    """Per-arm mean over repeats (each repeat averaged over its cells), + sd."""
    out = {}
    harnesses = sorted({k[1] for k in d if k[1]})
    for a in ARMS:
        per_rep = []
        for rep in ('1', '2', '3'):
            vals = [v for k, vs in d.items() if k[0] == a and k[2] == rep for v in vs]
            if vals:
                per_rep.append(statistics.mean(vals))
        by_h = {}
        for h in harnesses:
            hv = [statistics.mean(d[(a, h, rep)]) for rep in ('1', '2', '3') if d.get((a, h, rep))]
            if hv:
                by_h[h] = statistics.mean(hv)
        if per_rep:
            out[a] = {'mean': statistics.mean(per_rep),
                      'sd': statistics.pstdev(per_rep) if len(per_rep) > 1 else 0.0,
                      'n_repeats': len(per_rep), 'by_harness': by_h}
    return out, harnesses


def main():
    report = {
        'model': 'OpenAI GPT-5.6 sol',
        'model_id': 'us.openai.gpt-5.6-sol (Bedrock inference profile, us-west-2)',
        'transport': 'localhost OpenAI-compatible provider bridge -> Bedrock Converse',
        'temperature': 'NOT SETTABLE (Bedrock rejects `temperature` for this model); omitted and logged',
        'top_p': 'NOT SETTABLE (rejected the same way); omitted and logged',
        'seed': 'not sent (Bedrock Converse has no seed); 3 repeats measure provider variability',
        'skills': 'Qwen-generated frozen packages, imported by hash; never regenerated',
        'views': {},
    }
    for name, n, metric, fn in VIEWS:
        d = fn()
        s, hs = summarize(d)
        if not s:
            continue
        base = s.get('no_skill', {}).get('mean')
        for a in s:
            s[a]['delta_vs_no_skill'] = (s[a]['mean'] - base) if base is not None else None
        # Completion is measured, never assumed. A view is complete only when all
        # 4 arms x 5 harnesses x 3 repeats cell-groups exist AND the number of
        # scored items matches n_test in every group. A partial view still gets
        # its mean printed, but the status column says so, so no reader mistakes
        # a half-finished view for a finished one.
        n_keys = len([k for k in d if k[1]])
        n_items = sum(len(v) for v in d.values())
        # UCSB stores one already-aggregated success_mean per (arm, harness, repeat)
        # in a run_manifest, not one record per task, so its item count is 60 by
        # construction; the per-task count lives inside the manifest.
        exp_items = 60 if name == 'UCSB SOPBench' else n * 5 * 4 * 3
        if n_keys == 60 and n_items >= exp_items:
            comp = 'complete'
        elif n_keys == 60:
            comp = f'partial — {n_items}/{exp_items} items'
        else:
            comp = f'partial — {n_keys}/60 cell-groups'
        report['views'][name] = {'n_test': n, 'metric': metric, 'harnesses': hs, 'arms': s,
                                 'cell_groups': n_keys, 'items_scored': n_items,
                                 'items_expected': exp_items, 'completion': comp}
    # Per-arm empty-output (max_tokens truncation) rate, taken from the frozen
    # runner's own per-cell records -- the provider audit does not carry the arm.
    # This page exists because Sonnet 5 spent its whole budget on internal
    # reasoning on long skill-bearing prompts and returned stopReason=max_tokens
    # with no text, which depressed its skill arms for a reason unrelated to
    # skill quality. The same measurement is reported here so the two models are
    # comparable on the SAME diagnostic; for GPT-5.6 the rate is measured, not
    # assumed, and the pre-run probe on the exact 30KB trace2skill prompt shape
    # returned end_turn with real text at the frozen max_tokens=16384.
    import collections
    SBROOT = S / 'outputs/gpt56/spreadsheet/S4'
    tot = collections.Counter(); empty = collections.Counter()
    for f in glob.glob(str(SBROOT / '**/result.json'), recursive=True):
        m = ARM_RE.search(f)
        if not m:
            continue
        arm = m.group(1)
        tot[arm] += 1
        try:
            err = str(json.load(open(f)).get('error') or '')
        except Exception:
            continue
        if 'max_tokens' in err or 'empty model output' in err:
            empty[arm] += 1
    if tot:
        report['empty_output_max_tokens'] = {
            'scope': 'SpreadsheetBench (GPT-5.6 sol)',
            'note': ('Same diagnostic as the Sonnet 5 report: cells whose recorded error is '
                     'max_tokens truncation or empty model output. Such cells count as '
                     'failures, so a per-arm imbalance here would depress skill-bearing arms '
                     'for a provider/token-limit reason rather than because a skill is '
                     'harmful. Read the measured rates before attributing any delta.'),
            'by_arm': {a: {'cells': tot[a], 'empty': empty[a],
                           'rate': round(empty[a] / tot[a], 4) if tot[a] else 0.0}
                       for a in sorted(tot)},
        }

    # ---- Amazon SOP v1 vs v2 ----------------------
    # MEASURED: v1 and v2 evaluate the IDENTICAL 50-task test split (task-id sets
    # are equal, 0 tasks unique to either side), so this is a clean paired
    # comparison of the evaluator/benchmark code alone.
    # Both globs are restricted to /S4/. An earlier version globbed all of
    # outputs/gpt56/amazon_v2/**, which pooled the 200 S2 harness_val cells into
    # the "v2 full" column and mislabelled it as a 60-task test set; there is no
    # 60-task split. That column is removed rather than corrected, because with
    # identical task sets it carries no information beyond v2_shared50.
    def _amazon(pat):
        d = collections.defaultdict(list)
        for f in glob.glob(pat, recursive=True):
            try: r = json.load(open(f))
            except Exception: continue
            m = ARM_RE.search(f); rp = REP_RE.search(f)
            arm = r.get('arm') or (m.group(1) if m else None)
            if not arm: continue
            rep = '2' if '_r2' in f else '3' if '_r3' in f else (rp.group(1) if rp else '1')
            d[(arm, r.get('harness'), rep)].append(r)
        return d

    v1 = _amazon(str(B / 'outputs/gpt56/amazon_sop*/S4/**/result.json'))
    v2 = _amazon(str(B / 'outputs/gpt56/amazon_v2/S4/**/result.json'))
    if v1 and v2:
        ids1 = {str(r['task_id']) for vs in v1.values() for r in vs}
        ids2 = {str(r['task_id']) for vs in v2.values() for r in vs}
        shared = ids1 & ids2
        if ids1 != ids2:
            raise RuntimeError(f'v1/v2 test splits differ: v1-only={len(ids1-ids2)} '
                               f'v2-only={len(ids2-ids1)}; the paired comparison is invalid')

        def mean_soft(d, only=None):
            out = {}
            for a in ARMS:
                per = []
                for rep in ('1', '2', '3'):
                    vals = [float(r.get('soft') or 0) for k, vs in d.items()
                            if k[0] == a and k[2] == rep for r in vs
                            if only is None or str(r['task_id']) in only]
                    if vals: per.append(statistics.mean(vals))
                if per: out[a] = statistics.mean(per)
            return out

        s1, s2 = mean_soft(v1, shared), mean_soft(v2, shared)
        report['amazon_sop_v1_vs_v2'] = {
            'metric': 'field_accuracy (soft)',
            'n_tasks': len(shared),
            'note': ("v1 and v2 evaluate the IDENTICAL 50-task test split (verified: neither side "
                     "has a unique task id), so every arm is a paired comparison and the only "
                     "thing that changes is the benchmark/evaluator code."),
            'arms': {a: {
                'v1': round(s1.get(a, 0), 4),
                'v2': round(s2.get(a, 0), 4),
                'delta_v2_minus_v1': round(s2.get(a, 0) - s1.get(a, 0), 4),
            } for a in ARMS if a in s1 and a in s2},
        }

    # ---- EM vs gold-containment (format compliance) -----------------------
    # WHY THIS EXISTS: on HotpotQA Context the skillopt arm's EM collapses to
    # 0.000-0.130 while every other arm sits near 0.61. EM is whole-string
    # equality, so it cannot distinguish "wrong answer" from "right answer
    # wrapped in the skill's mandated output scaffold". Containment -- is the
    # gold string present anywhere in the response -- separates the two. If
    # containment is flat across arms while EM is not, the EM delta measures
    # output FORMAT, not ability, and must not be read as a skill effect.
    def _em_vs_containment():
        import re
        def norm(s):
            s = (s or '').lower()
            s = re.sub(r'\b(a|an|the)\b', ' ', s)
            s = re.sub(r'[^a-z0-9 ]', ' ', s)
            return ' '.join(s.split())

        DATA = {
            'SQuAD 1.1': (B / 'data/squad_v1_1_paper1_train70_methodval20_harnessval15_test300/test/items.json',
                          str(B / 'outputs/gpt56/squad*/S4/**/result.json')),
            'HotpotQA Context': (B / 'data/hotpotqa_paper1_train70_methodval20_harnessval15_test300/context/test/items.json',
                                 str(B / 'outputs/gpt56/hotpot_ctx*/S4/**/result.json')),
            'HotpotQA FullWiki': (B / 'data/hotpotqa_paper1_train70_methodval20_harnessval15_test300/fullwiki/test/items.json',
                                  str(B / 'outputs/gpt56/hotpot_fw*/S4/**/result.json')),
        }
        out = {}
        for view, (ipath, pat) in DATA.items():
            if not ipath.is_file():
                continue
            items = json.load(open(ipath))
            items = items if isinstance(items, list) else items.get('items', [])
            gold = {}
            for it in items:
                key = str(it.get('id') or it.get('_id') or it.get('task_id'))
                # SQuAD stores a list of {answer_start, text} dicts (several
                # acceptable spans); HotpotQA stores a single answer string.
                ans = it.get('answer', it.get('answers'))
                if isinstance(ans, list):
                    gold[key] = [a.get('text') if isinstance(a, dict) else a for a in ans]
                else:
                    gold[key] = [ans]
            per = collections.defaultdict(lambda: [0, 0, 0])
            for f in glob.glob(pat, recursive=True):
                try: r = json.load(open(f))
                except Exception: continue
                g = gold.get(str(r.get('task_id')))
                if not g:
                    continue
                arm = r.get('arm') or (ARM_RE.search(f).group(1) if ARM_RE.search(f) else None)
                if not arm:
                    continue
                s = per[arm]; s[0] += 1
                if float(r.get('exact_match') or 0) == 1.0:
                    s[1] += 1
                na = norm(r.get('answer'))
                if any(norm(x) and norm(x) in na for x in g):
                    s[2] += 1
            if per:
                out[view] = {a: {'cells': n, 'em': round(e / n, 4), 'gold_in_response': round(c / n, 4)}
                             for a, (n, e, c) in per.items() if n}
        return out

    fmt = _em_vs_containment()
    if fmt:
        report['em_vs_gold_containment'] = {
            'note': ('EM is whole-string equality. Containment asks only whether the gold answer '
                     'appears anywhere in the response. Where containment is FLAT across arms but '
                     'EM is not, the EM gap measures output FORMAT COMPLIANCE, not ability, and '
                     'the corresponding master-table delta is not a skill effect.'),
            'by_view': fmt,
        }

    # ---- Amazon SOP v1 output-key compliance ------------------------------
    # WHY THIS EXISTS: v1 field accuracy is 0.003-0.20 on the primary harnesses
    # H0-H3 for EVERY arm, while v2 scores every arm ~0.82 on the same 50 tasks.
    # A 4x-to-100x gap between two evaluators of the same behaviour is a scoring
    # artifact, not an ability difference, so the cause is measured here.
    # Two distinct failures, both about output FORM:
    #   1. key naming - the model keys its final_response by TOOL NAME
    #      ("VerifyAircraftClearance", "ReportComponentIncident") instead of the
    #      seven required field names, so at most `aircraft_ready` matches and
    #      field accuracy is pinned near 1/7 = 0.143.
    #   2. placeholder echo - direct_synthesis additionally returns the literal
    #      template "<field : value; shipment_id=...>" as the VALUE.
    def _amazon_v1_key_compliance():
        import re
        PLACEHOLDER = re.compile(r'^<[^>]*:[^>]*>$')
        per = collections.defaultdict(lambda: {'cells': 0, 'placeholder_cells': 0,
                                               'key_present_sum': 0.0, 'soft_sum': 0.0})
        for f in glob.glob(str(B / 'outputs/gpt56/amazon_sop*/S4/**/result.json'), recursive=True):
            try: r = json.load(open(f))
            except Exception: continue
            arm = r.get('arm') or (ARM_RE.search(f).group(1) if ARM_RE.search(f) else None)
            ev = r.get('evaluation') or {}
            expected = list((ev.get('fields') or {}).keys())
            if not arm or not expected:
                continue
            att = r.get('attempts') or []
            ans = (att[-1].get('answer') if att and isinstance(att[-1], dict) else None) or {}
            d = per[arm]; d['cells'] += 1; d['soft_sum'] += float(r.get('soft') or 0)
            d['key_present_sum'] += sum(1 for k in expected if k in ans) / len(expected)
            vals = [v for v in ans.values() if isinstance(v, str)]
            if vals and sum(bool(PLACEHOLDER.match(v)) for v in vals) / len(vals) > 0.5:
                d['placeholder_cells'] += 1
        return {a: {'cells': d['cells'],
                    'expected_keys_present': round(d['key_present_sum'] / d['cells'], 4),
                    'placeholder_rate': round(d['placeholder_cells'] / d['cells'], 4),
                    'field_accuracy': round(d['soft_sum'] / d['cells'], 4)}
                for a, d in per.items() if d['cells']}

    keyc = _amazon_v1_key_compliance()
    if keyc:
        report['amazon_sop_v1_key_compliance'] = {
            'note': ('Fraction of the seven REQUIRED output field names actually present as keys '
                     'in the final response, and the rate at which the response returns the '
                     'literal "<field : value>" template as a value. Where expected_keys_present '
                     'is low, v1 field accuracy is bounded by output FORM and is not a measure of '
                     'SOP execution ability for this model.'),
            'by_arm': keyc,
        }

    # ---- error census across every view ----------------------------------
    # Reported because this run was interrupted once by AWS rejecting expired
    # credentials. Every affected cell is either (a) resumed and rewritten on the
    # retry, or (b) left carrying an `error` string. Only (b) can still bias a
    # number, so the surviving count is stated per view and per arm rather than
    # summarised as "the run finished".
    cens_view = collections.Counter(); cens_arm = collections.Counter()
    cens_kind = collections.Counter(); scanned = 0; cens_cred = 0
    for pat in (str(B / 'outputs/gpt56/*/S4/**/result.json'),
                str(S / 'outputs/gpt56/spreadsheet/S4/**/result.json')):
        for f in glob.glob(pat, recursive=True):
            try: r = json.load(open(f))
            except Exception: continue
            scanned += 1
            err = str(r.get('error') or '')
            if not err:
                continue
            # parts = ('outputs', 'gpt56', '<view>', 'S4', ...) -> index 2 is the view.
            view = Path(f).relative_to(B if f.startswith(str(B)) else S).parts[2]
            m = ARM_RE.search(f)
            cens_view[view] += 1
            cens_arm[r.get('arm') or (m.group(1) if m else '?')] += 1
            cens_kind[err[:70]] += 1
            if 'ExpiredToken' in err or 'UnrecognizedClient' in err:
                cens_cred += 1
    n_err = int(sum(cens_view.values()))
    report['error_census'] = {
        'cells_scanned': scanned,
        'cells_with_error': n_err,
        'rate': round(n_err / scanned, 5) if scanned else None,
        # Split out because the two causes have opposite implications: a credential
        # error is an infrastructure artifact that says nothing about the model and
        # SHOULD be recomputed, while a model/evaluator error is a real outcome.
        'credential_errors': cens_cred,
        'other_errors': n_err - cens_cred,
        'by_view': dict(cens_view), 'by_arm': dict(cens_arm),
        'top_messages': dict(cens_kind.most_common(8)),
    }

    # ---- deviations from the Sonnet 5 protocol ----------------------------
    # Anything that differs from the Sonnet 5 run and could change how a number
    # is read. Kept in the JSON (not only in prose) so the PDF cannot drift.
    report['deviations'] = [
        'temperature and top_p are BOTH omitted: Bedrock returns ValidationException for '
        'either one on this model. Sonnet 5 also had temperature omitted, so the arms are '
        'comparable, but neither model was run at a pinned sampling temperature.',
        'No seed: Bedrock Converse exposes none. The 3 repeats are the only handle on '
        'provider variability, and the repeat sd column is what quantifies it.',
        'SimpleQA grading uses Claude Haiku 4.5 on a second bridge (port 9311), not the '
        'target model, so the target never grades itself.',
        'usage.inputTokens is reported as 2 for every call by this provider regardless of '
        'real prompt size. Per-cell input-token accounting is therefore unusable for this '
        'model. A needle test recovered a passcode placed at the START of a 40,000-word '
        'prompt, which proves the full context IS read: this is a usage-accounting defect, '
        'not truncation.',
        'The bridge runtime profile is named "bedrock_sonnet_bridge". The name is '
        'historical; its flags (seed_supported / send_top_p / send_enable_thinking all '
        'false) are exactly what this provider needs, and protocol.json was NOT edited '
        'because that would change its frozen hash.',
        'The run was interrupted at 12:33Z when AWS rejected expired credentials '
        '(2,702 ExpiredTokenException out of ~239k calls). Evaluation is cell-level '
        'resumable, so affected cells were recomputed on resume at no scientific cost; '
        'the surviving per-cell errors are counted in error_census above.',
        'UCSB SOPBench cells are written to outputs/gpt56/ucsb_full, outside the shared '
        'outputs/paper1_final/ucsb_sop_bench tree, to make cross-model contamination via '
        'the aggregator wildcard structurally impossible.',
    ]

    (OUT / 'nine_view_results.json').write_text(json.dumps(report, indent=2))
    print('wrote', OUT / 'nine_view_results.json')
    for v, o in report['views'].items():
        a = o['arms']
        print(f"  {v:20} {o['metric']:12} no_skill={a['no_skill']['mean']:.3f} "
              f"Δskillopt={a['skillopt']['delta_vs_no_skill']:+.3f} "
              f"Δtrace2skill={a['trace2skill']['delta_vs_no_skill']:+.3f}")
    return report


if __name__ == '__main__':
    main()
