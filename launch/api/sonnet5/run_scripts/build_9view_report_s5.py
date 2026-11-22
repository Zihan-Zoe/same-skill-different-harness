"""Aggregate the 9 cross-model views into one JSON + one PDF report.

Provenance: Claude Sonnet 4.6 (via a localhost OpenAI-compatible provider
bridge) evaluating the SAME Qwen-generated frozen skill packages.
No skill was regenerated, edited, or selected by the target model.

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
OUT = B / 'outputs/sonnet5/REPORT'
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
    for f in glob.glob(str(B / 'outputs/paper1_final/ucsb_sop_bench/*/S4/cells/*/run_manifest.json')):
        m = json.load(open(f))
        for h, v in m['cells'].items():
            d[(m['arm'], h, str(m['repeat']))].append(v['success_mean'])
    return d


VIEWS = [
    ('SpreadsheetBench', 280, 'hard', lambda: rows_from_glob(str(S / 'outputs/sonnet5/spreadsheet/S4/**/result.json'), 'hard', True)),
    ('LiveMath', 124, 'hard', lambda: rows_from_glob(str(B / 'outputs/sonnet5/livemath/S4/**/result.json'), 'hard')),
    ('UCSB SOPBench', 175, 'success', ucsb),
    ('Amazon SOP', 50, 'field_acc', lambda: rows_from_glob(str(B / 'outputs/sonnet5/amazon_sop*/S4/**/result.json'), 'soft')),
    ('SimpleQA', 300, 'correct', lambda: rows_from_glob(str(B / 'outputs/sonnet5/simpleqa*/S4/**/result.json'), 'hard')),
    ('SQuAD 1.1', 300, 'exact_match', lambda: rows_from_glob(str(B / 'outputs/sonnet5/squad*/S4/**/result.json'), 'exact_match')),
    ('HotpotQA Context', 300, 'exact_match', lambda: rows_from_glob(str(B / 'outputs/sonnet5/hotpot_ctx*/S4/**/result.json'), 'exact_match')),
    ('HotpotQA FullWiki', 300, 'exact_match', lambda: rows_from_glob(str(B / 'outputs/sonnet5/hotpot_fw*/S4/**/result.json'), 'exact_match')),
    ('BigCodeBench-Hard', 43, 'pass@1', lambda: rows_from_glob(str(B / 'outputs/sonnet5/bigcode*/S4/**/result.json'), 'hard')),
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
        'model': 'Claude Sonnet 5',
        'transport': 'localhost OpenAI-compatible provider bridge (Claude API)',
        'temperature': 'NOT SETTABLE (provider deprecates the parameter); omitted and logged',
        'seed': 'not sent (provider has no seed); 3 repeats measure provider variability',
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
        report['views'][name] = {'n_test': n, 'metric': metric, 'harnesses': hs, 'arms': s}
    # Per-arm empty-output (max_tokens truncation) rate, taken from the frozen
    # runner's own per-cell records -- the provider audit does not carry the arm.
    # Sonnet 5 spends its whole budget on internal reasoning on long
    # skill-bearing prompts and returns stopReason=max_tokens with no text.
    # Those cells are recorded as failures, which DEPRESSES the skill arms for a
    # reason that is not "the skill is unhelpful", so the rate is reported next
    # to the deltas to keep the two explanations separate.
    import collections
    SBROOT = S / 'outputs/sonnet5/spreadsheet/S4'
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
            'scope': 'SpreadsheetBench (Sonnet 5)',
            'note': ('Sonnet 5 returns stopReason=max_tokens with empty content on long '
                     'prompts. Such cells count as failures and depress skill-bearing arms. '
                     'This is a provider/token-limit interaction, NOT evidence that a skill '
                     'is harmful.'),
            'by_arm': {a: {'cells': tot[a], 'empty': empty[a],
                           'rate': round(empty[a] / tot[a], 4) if tot[a] else 0.0}
                       for a in sorted(tot)},
        }

    # ---- Amazon SOP v1 vs v2 ----------------------
    # MEASURED: v1 and v2 evaluate the IDENTICAL 50-task test split (task-id sets
    # are equal, 0 tasks unique to either side), so this is a clean paired
    # comparison of the evaluator/benchmark code alone.
    # Both globs are restricted to /S4/. An earlier version globbed all of
    # outputs/sonnet5/amazon_v2/**, which pooled the 200 S2 harness_val cells into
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

    v1 = _amazon(str(B / 'outputs/sonnet5/amazon_sop*/S4/**/result.json'))
    v2 = _amazon(str(B / 'outputs/sonnet5/amazon_v2/S4/**/result.json'))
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
