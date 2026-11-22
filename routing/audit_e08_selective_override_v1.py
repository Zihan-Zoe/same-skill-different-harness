"""Independent recomputation for RBF-default selective override."""
from pathlib import Path
import json

import numpy as np

from paper_router.code import e08 as e
from paper_router.code import e08_selective_override_v1 as s
from paper_router.code import e08_unified_router_v4 as u
from paper_router.code.e03_features import vectorize
from paper_router.code.e03_statistics import paired_difference


def run():
    frozen = e.io.read(s.D / 'frozen_manifest.json')
    for name, digest in frozen['bindings'].items():
        assert e.io.sha((e.ROOT / name).read_bytes()) == digest
    assert frozen['parent_v4_summary_sha256'] == e.io.sha((u.D / 'summary.json').read_bytes())

    manifest = e.io.read(s.D / 'candidate_manifest.json')
    actions = manifest['actions']
    rows = e.io.read(s.D / 'performance.json')
    disagreement_rows = {r['benchmark']: r for r in e.io.read(s.D / 'disagreement.json')}
    contrasts = e.io.read(s.D / 'contrasts.json')
    old_vectors = {v['benchmark']: v for v in e.io.read(u.D / 'private/vectors.json')}
    vectors = e.io.read(s.D / 'private/vectors.json')
    tuning = {r['target_family']: r for r in e.io.read(s.D / 'selector_tuning.json')}
    portfolios, bank, _, _ = e.load_inputs()
    target_texts = {
        p['manifest']['benchmark']: e.partition(p, bank, 'validation')['texts']
        for p in portfolios if p['scope'] == 'qwen_main' and
        p['manifest']['benchmark'] in old_vectors}
    main_rows = 0

    for v in vectors:
        b = v['benchmark']
        old = old_vectors[b]
        y = np.asarray(v['quality'])
        choices = np.asarray(v['expert_choices'], int)
        decisions = {k: np.asarray(value, int) for k, value in v['decisions'].items()}
        assert v['tasks'] == old['tasks'] and v['groups'] == old['groups']
        assert np.array_equal(y, np.asarray(old['quality']))
        for label in ['RBF k=0', 'Static', 'Adaptive'] + s.NON_RBF + s.HIGHS:
            assert np.array_equal(decisions[label], np.asarray(old['decisions'][label]))
        assert np.array_equal(choices[:, 3], decisions['RBF k=0'])
        for k, label in enumerate(s.NON_RBF):
            assert np.array_equal(choices[:, k], decisions[label])

        family = e.family(b)
        fit = e.io.read(s.D / 'private' / e.io.key(family) / 'selector.json')
        assert family not in fit['source_families']
        chosen = max(fit['tuning'], key=lambda row: (row['source_validation_quality'], row['tau']))
        assert fit['tau'] == chosen['tau'] == tuning[family]['tau']
        for audit in fit['nested_audit']:
            assert audit['held_family'] not in audit['delta_training_families']
            assert audit['held_family'] not in audit['expert_training_families']
            for subset in audit['delta_label_oof_subsets']:
                assert audit['held_family'] not in subset
                assert set(subset) < set(audit['delta_training_families'])
        pred = s.predict_delta(fit['delta_model'], vectorize(target_texts[b]))
        assert np.allclose(pred, np.asarray(v['predicted_delta']), rtol=1e-12, atol=1e-12)
        selected, winner, margin, triggered, changed = s.apply_override(pred, choices, fit['tau'])
        assert np.array_equal(selected, decisions['Selective Override'])
        assert np.array_equal(winner, np.asarray(v['winning_non_rbf_expert']))
        assert np.allclose(margin, np.asarray(v['predicted_margin']))
        assert np.array_equal(triggered, np.asarray(v['triggered']))
        assert np.array_equal(changed, np.asarray(v['changed']))

        expert_oracle, oracle_index = s.oracle_expert(y, choices)
        assert np.array_equal(expert_oracle, decisions['Oracle Expert Selector'])
        assert np.array_equal(oracle_index, np.asarray(v['oracle_expert_index']))
        d = np.asarray([len(set(row)) for row in choices], int)
        assert np.array_equal(d, np.asarray(v['disagreement']))
        ix = np.flatnonzero(d > 1)
        saved_d = disagreement_rows[b]
        assert len(ix) == saved_d['disagreement_tasks']
        assert np.isclose(len(ix) / len(d), saved_d['disagreement_rate'])

        for subgroup, ids in [('all', np.arange(len(y))), ('disagreement', ix)]:
            assert len(ids)
            for policy in s.POLICIES:
                selected = decisions[policy][ids]
                quality = y[ids, selected]
                row = next(r for r in rows if r['benchmark'] == b and
                           r['subgroup'] == subgroup and r['policy'] == policy)
                assert np.isclose(row['performance'], 100 * quality.mean())
                rbf = decisions['RBF k=0'][ids]
                ci = paired_difference(100 * (quality - y[ids, rbf]),
                                       [v['groups'][i] for i in ids])
                saved = next(r for r in contrasts if r['benchmark'] == b and
                             r['subgroup'] == subgroup and r['policy'] == policy)
                assert all(np.isclose(ci[key], saved[key]) for key in ci)
                if subgroup == 'all':
                    main_rows += 1

    report = dict(
        main_rows_recomputed=main_rows,
        frozen_hashes_verified=True,
        v4_controls_and_expert_actions_identical=True,
        selector_replay_identical=True,
        conservative_threshold_tie_rule_verified=True,
        nested_source_family_exclusion_verified=True,
        disagreement_sets_recomputed=True,
        expert_oracle_recomputed=True,
        paired_CIs_recomputed=True,
        final_TEST_evaluated=False,
        new_target_calls=0,
        code_sha256={str(path.relative_to(e.ROOT)): e.io.sha(path.read_bytes()) for path in
                     [Path(__file__), Path(s.__file__)]})
    e.save(s.D / 'independent_audit.json', report)
    print(json.dumps(report), flush=True)
if __name__ == '__main__':
    run()
