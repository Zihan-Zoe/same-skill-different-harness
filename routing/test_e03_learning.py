"""Protocol isolation and numerical semantics for the offline E03 pilot."""
import copy
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from paper_router.code.e03_features import (visible_text, vectorize, build_feature_bank,
    iter_requested_items, historical_input_binding, classify_live_math,
    live_math_subgroups, HISTORICAL_INPUTS, INPUTS, digest, META_TEXT)
from paper_router.code.e03_learning import (action_bases, effective_df,
    matched_regularization, fit_ridge, run_portfolio, group_bootstrap_weights,
    training_quality_preference, choose_predictions)


class E03LearningTests(unittest.TestCase):
    def test_training_mean_numerical_ties_use_lexicographic_action(self):
        base = 408 / 504
        actions = ['H2/trace2skill/Medium', 'H2/trace2skill/High', 'H2/trace2skill/Low']
        means = np.array([base + 2e-16, base, base - 2e-12])
        order = training_quality_preference(means, actions, tolerance=1e-12)
        self.assertEqual(order.tolist(), [1, 0, 2])
        chosen = choose_predictions(np.array([[.5, .5, .4]]), order, tolerance=1e-12)
        self.assertEqual(actions[chosen[0]], 'H2/trace2skill/High')
        # Tolerance bands are anchored to their maximum, so a sequence of
        # individually-close differences cannot merge genuinely distinct means.
        self.assertEqual(training_quality_preference([1., 1. - .75e-12, 1. - 1.5e-12],
            ['z', 'y', 'a'], tolerance=1e-12).tolist(), [1, 0, 2])

    def test_changed_input_hash_is_rejected_before_task_parsing(self):
        manifest, _ = HISTORICAL_INPUTS['SimpleQA']
        original = json.dumps([dict(id='sample', problem='original prompt', answer='gold')]).encode()
        row = dict(benchmark='SimpleQA', task_id='sample', split='train', canonical_group='SimpleQA/sample')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'data' / INPUTS['SimpleQA'][0]
            source.parent.mkdir(parents=True)
            source.write_bytes(original)
            metadata_path = root / 'paper_router/resuslts/E00/source_metadata.json'
            metadata_path.parent.mkdir(parents=True)
            metadata_path.write_text(json.dumps({manifest: {'data': {'test': {'sha256': digest(original)}}}}))
            bank, audit = build_feature_bank([row], root=root)
            self.assertEqual(bank['SimpleQA', 'sample'], 'original prompt')
            self.assertTrue(audit[0]['historical_input_verified'])
            self.assertEqual(audit[0]['historical_sha_field'], '/data/test/sha256')
            source.write_text(json.dumps([dict(id='sample', problem='changed prompt', answer='gold')]))
            with patch('paper_router.code.e03_features.iter_requested_items', side_effect=AssertionError('Do not parse changed input')):
                with self.assertRaisesRegex(ValueError, 'Historical input SHA mismatch'):
                    build_feature_bank([row], root=root)
        with self.assertRaisesRegex(ValueError, 'Missing historical input SHA'):
            historical_input_binding('SimpleQA', digest(original), {})

    def test_livemath_subgroup_uses_only_choice_text(self):
        item = dict(question=META_TEXT, choices=[dict(label='A', text='ordinary choice')], correct_choice='A')
        self.assertEqual(classify_live_math(item), 'non_meta')
        item['choices'][0]['text'] = META_TEXT
        self.assertEqual(classify_live_math(item), 'meta')
        item['correct_choice'] = 'Z'
        self.assertEqual(classify_live_math(item), 'meta')
        audit = [dict(benchmark='LiveMath', task_id='example', split='validation',
            status='available', live_math_subgroup='meta')]
        self.assertEqual(live_math_subgroups(audit), {'example': 'meta'})
        audit[0]['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'Protected'):
            live_math_subgroups(audit)

    def test_protected_payload_is_never_json_parsed(self):
        raw = json.dumps([dict(id='train', question='visible', answer='training gold'),
            dict(id='protected', question='protected', answer={'nested': 'TEST_GOLD_SENTINEL'},
                score=1, trajectory=['protected'])]).encode()
        original_loads = json.loads
        def guarded_loads(value, *args, **kwargs):
            self.assertNotIn('TEST_GOLD_SENTINEL', value)
            return original_loads(value, *args, **kwargs)
        with patch('paper_router.code.e03_features.json.loads', side_effect=guarded_loads):
            items = list(iter_requested_items(raw, {'train'}))
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0][0], 'train')

    def test_gold_metadata_and_identifiers_do_not_enter_features(self):
        one = dict(id='private-id', question='Which claim?', choices=[dict(label='A', text='yes')],
            correct_choice='A', theorem='SECRET_GOLD', source_path='private-path')
        two = dict(one, id='different-id', correct_choice='Z', theorem='other secret')
        self.assertEqual(visible_text('LiveMath', one), visible_text('LiveMath', two))
        self.assertEqual(visible_text('Spreadsheet', dict(instruction='sort values', answer_position='A1',
            spreadsheet_path='gold.xlsx')), 'sort values')
        a = {'inputs': dict(aircraft_id='a123', component_serial_number='cs1',
            installed_component_serial_number='cs1', component_weight=12)}
        b = {'inputs': dict(aircraft_id='a999', component_serial_number='cs9',
            installed_component_serial_number='cs9', component_weight=12)}
        self.assertEqual(visible_text('Amazon', a), visible_text('Amazon', b))
        self.assertNotIn('cs1', visible_text('Amazon', a))

    def test_hash_features_do_not_fit_a_corpus(self):
        text = 'a short task 1234?'
        one = vectorize([text])
        many = vectorize(['other task', text, 'validation only vocabulary xyz'])
        np.testing.assert_array_equal(one[0], many[1])
        self.assertEqual(one.shape, (1, 69))
        self.assertAlmostEqual(np.linalg.norm(one[0, 1:65]), 1.0)

    def test_nested_action_spaces_and_true_pairwise_signal(self):
        actions = [f'{h}|{s}' for h, s in itertools.product(('H1', 'H2'), ('no', 'yes'))]
        factors = {a: dict(model='Qwen', harness=a.split('|')[0], skill=a.split('|')[1], budget='fixed') for a in actions}
        add, joint = action_bases(actions, factors)
        self.assertEqual(add.shape, (4, 3))
        self.assertEqual(joint.shape, (4, 4))
        np.testing.assert_allclose(add.T @ add, np.eye(3) * 4, atol=1e-12)
        np.testing.assert_allclose(joint.T @ joint, np.eye(4) * 4, atol=1e-12)
        # The pure 2x2 interaction is outside the additive prediction space.
        y = np.tile([0.0, 1.0, 1.0, 0.0], (20, 1))
        x = np.ones((20, 1))
        pred_add = x @ fit_ridge(x, y, add, 1e-6) @ add.T
        pred_joint = x @ fit_ridge(x, y, joint, 1e-6) @ joint.T
        self.assertGreater(float(np.mean((pred_add - y) ** 2)), .24)
        self.assertLess(float(np.mean((pred_joint - y) ** 2)), 1e-12)

    def test_effective_df_matching_uses_only_design(self):
        spectrum = np.array([35., 10., 1., .1])
        adjusted = matched_regularization(spectrum, 3, 8, 10.)
        self.assertGreater(adjusted, 10.)
        self.assertAlmostEqual(effective_df(spectrum, 3, 10.), effective_df(spectrum, 8, adjusted), places=12)

    @staticmethod
    def example_rows():
        rows = []
        bank = {}
        for split, tasks in [('train', range(12)), ('validation', range(12, 18))]:
            for task in tasks:
                task_id = str(task)
                bank['Toy', task_id] = 'red type' if task % 2 else 'blue type'
                for h, s in itertools.product(('H1', 'H2'), ('no', 'yes')):
                    for repeat in (1, 2, 3):
                        rows.append(dict(benchmark='Toy', task_id=task_id,
                            canonical_group=f'group{task}', split=split, action=f'Qwen|{h}|{s}|fixed',
                            model='Qwen', harness=h, skill=s, budget='fixed', repeat=repeat,
                            score=float((h == 'H2') == (s == ('yes' if task % 2 else 'no')))))
        return rows, bank

    def test_validation_scores_cannot_change_fits_or_choices(self):
        rows, bank = self.example_rows()
        mutated = copy.deepcopy(rows)
        for row in mutated:
            if row['split'] == 'validation':
                row['score'] = 1 - row['score']
        with tempfile.TemporaryDirectory() as tmp:
            a = run_portfolio('toy', rows, bank, Path(tmp) / 'a')
            b = run_portfolio('toy', mutated, bank, Path(tmp) / 'b')
            one = json.loads(Path(a['paired_path']).read_text())
            two = json.loads(Path(b['paired_path']).read_text())
            self.assertEqual(one['selected_actions'], two['selected_actions'])
            self.assertEqual(one['predicted_quality'], two['predicted_quality'])
            fit_a = json.loads(Path(a['model_path']).read_text())
            fit_b = json.loads(Path(b['model_path']).read_text())
            for method in fit_a['fitted']:
                self.assertEqual(fit_a['fitted'][method]['coefficient'], fit_b['fitted'][method]['coefficient'])
                self.assertEqual(fit_a['fitted'][method]['ridge_lambda'], fit_b['fitted'][method]['ridge_lambda'])

    def test_learnable_text_interaction_improves_held_out_selection(self):
        rows, bank = self.example_rows()
        with tempfile.TemporaryDirectory() as tmp:
            result = run_portfolio('toy', rows, bank, tmp)
        quality = {row['policy']: row['quality'] for row in result['summary_rows']}
        self.assertEqual(quality['best_fixed'], .5)
        self.assertEqual(quality['additive'], .5)
        self.assertEqual(quality['joint'], 1.0)
        self.assertEqual(quality['joint_df_matched'], 1.0)

    def test_incomplete_matrix_and_test_split_are_rejected(self):
        rows, bank = self.example_rows()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                run_portfolio('toy', rows[:-1], bank, tmp)
            changed = copy.deepcopy(rows)
            changed[0]['split'] = 'test'
            with self.assertRaisesRegex(ValueError, 'train/validation'):
                run_portfolio('toy', changed, bank, tmp)
            with self.assertRaisesRegex(ValueError, 'Protected split'):
                build_feature_bank(changed)

    def test_missing_feature_blocks_whole_portfolio(self):
        rows, bank = self.example_rows()
        del bank['Toy', '0']
        with tempfile.TemporaryDirectory() as tmp:
            result = run_portfolio('toy', rows, bank, tmp)
            self.assertEqual(result['coverage']['status'], 'blocked_missing_task_text')
            self.assertEqual(result['summary_rows'], [])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_group_bootstrap_keeps_cluster_members_together(self):
        weights = group_bootstrap_weights(['article-a', 'article-a', 'article-b'])
        np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
        np.testing.assert_allclose(weights.sum(axis=1), 1.)


if __name__ == '__main__':
    unittest.main()
