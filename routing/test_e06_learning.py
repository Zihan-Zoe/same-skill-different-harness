"""Synthetic tests for evidence subsets, uniform-k weighting and legal replay."""
from __future__ import annotations

import copy
import json
import unittest

import numpy as np

from paper_router.code.e03_features import vectorize
from paper_router.code.e04_learning import fit_kernel as old_fit_kernel, predict_kernel as old_predict_kernel
from paper_router.code.e05_learning import fit_kernel, fit_preprocessor, predict_kernel, transform_features
from paper_router.code.e06_inputs import (
    PERMUTATIONS, PROBE_ACTION, SUBSETS, build_evidence_states, evidence_features,
    feature_schema, prefix_views,
)
from paper_router.code.e06_learning import fit_scaling_bundle, predict_scaling_quality, select_scaling_actions
from paper_router.code.test_e05_pipeline import fixture


SETTINGS = dict(cv_folds=3, kernel_lambdas=[10])


def evidence_fixture(split='train'):
    portfolio, text, probes, rows = fixture()
    portfolio['manifest']['actions'] = [action for action in portfolio['manifest']['actions'] if action != PROBE_ACTION]
    portfolio['manifest']['action_factors'] = {action: factors for action, factors
        in portfolio['manifest']['action_factors'].items() if action != PROBE_ACTION}
    portfolio['rows'] = [row for row in portfolio['rows'] if row['action'] != PROBE_ACTION]
    state = build_evidence_states(portfolio, text, probes, rows, split)
    return portfolio, text, probes, rows, state


class EvidenceFeatureTests(unittest.TestCase):
    def test_k0_missing_aggregate_masks_and_known_zero_sums(self):
        schema = feature_schema(); x = evidence_features('A new task', [])
        self.assertEqual(x.shape, (135,))
        self.assertEqual(schema['dimensions'], 135)
        self.assertEqual(x[69], 0)
        for index in range(70, 130, 3):
            self.assertTrue(np.isnan(x[index]))
            self.assertTrue(np.isnan(x[index+1]))
            self.assertEqual(x[index+2], 0)
        np.testing.assert_array_equal(x[-5:], np.zeros(5))

    def test_mean_std_use_transformed_single_values_sum_uses_raw_complete_values(self):
        _, _, probes, _, _ = evidence_fixture()
        first = copy.deepcopy(probes['SimpleQA', 'train-00', 1])
        second = copy.deepcopy(probes['SimpleQA', 'train-00', 2])
        first['resource_features']['total_tokens'] = 10
        second['resource_features']['total_tokens'] = 90
        schema = feature_schema(); names = schema['feature_names']
        x = evidence_features('Task', [first, second])
        index = names.index('resource.total_tokens.mean')
        self.assertAlmostEqual(x[index], np.mean(np.log1p([10, 90])))
        self.assertAlmostEqual(x[index+1], np.std(np.log1p([10, 90])))
        self.assertEqual(x[index+2], 1)
        self.assertAlmostEqual(x[names.index('resource.total_tokens.log1p_sum')], np.log1p(100))
        second['resource_features']['total_tokens'] = None
        x = evidence_features('Task', [first, second])
        self.assertAlmostEqual(x[index], np.log1p(10))
        self.assertEqual(x[index+1], 0)
        self.assertEqual(x[index+2], .5)
        self.assertTrue(np.isnan(x[names.index('resource.total_tokens.log1p_sum')]))

    def test_aggregate_is_permutation_invariant_and_ignores_scores_and_other_repeats(self):
        _, _, probes, _, _ = evidence_fixture()
        selected = [copy.deepcopy(probes['SimpleQA', 'train-00', repeat]) for repeat in (1, 2)]
        original = evidence_features('Task', selected)
        np.testing.assert_allclose(original, evidence_features('Task', selected[::-1]), equal_nan=True)
        selected[0]['score'] = 0
        selected[1]['gold'] = 'an illegal answer that must not be read'
        selected[0]['repeat'] = 99
        np.testing.assert_array_equal(original, evidence_features('Task', selected))


class SubsetProtocolTests(unittest.TestCase):
    def test_exact_probe_candidate_is_rejected_without_aliasing_medium(self):
        portfolio, text, probes, rows = fixture()
        with self.assertRaisesRegex(ValueError, 'exact fixed-probe'):
            build_evidence_states(portfolio, text, probes, rows, 'train')
        # The budget name is part of the configuration. A fresh Medium arm is
        # not the historical Default probe even if some settings coincide.
        medium = 'Qwen|H1|no_skill|Medium'
        portfolio['manifest']['actions'] = [medium]
        portfolio['manifest']['action_factors'] = {medium: dict(model='Qwen', harness='H1', skill='no_skill', budget='Medium')}
        portfolio['rows'] = [dict(row, action=medium, budget='Medium', source=row['source']+'.separate-medium')
            for row in rows.values()]
        state = build_evidence_states(portfolio, text, probes, rows, 'train')
        self.assertEqual(state['actions'], [medium])

    def test_eight_unique_states_share_three_repeat_restart_targets_and_task_group(self):
        _, _, _, _, state = evidence_fixture()
        for index, task in enumerate(state['unique_tasks']):
            selected = np.flatnonzero(np.asarray(state['task_ids'])==task)
            self.assertEqual([tuple(state['subsets'][i]) for i in selected], list(SUBSETS))
            self.assertEqual(len({state['groups'][i] for i in selected}), 1)
            np.testing.assert_allclose(state['quality'][selected], np.tile(state['base']['quality'][index], (8, 1)))
            np.testing.assert_allclose(state['tokens'][selected], np.tile(state['base']['tokens'][index], (8, 1)))
            self.assertEqual(state['probe_tokens'][selected[0]], 0)
            for i in selected:
                self.assertEqual(state['sources'][i]['final_repeats'], [1, 2, 3])

    def test_all_six_prefix_orders_are_nested_and_no_new_independent_tasks(self):
        _, _, _, _, state = evidence_fixture('validation')
        views = prefix_views(state)
        for k in range(4):
            self.assertEqual(len(views[k]['task_ids']), len(state['unique_tasks'])*6)
            self.assertEqual(views[k]['unique_tasks'], state['unique_tasks'])
            for index, order in enumerate(PERMUTATIONS):
                self.assertEqual(views[k]['subsets'][index], sorted(order[:k]))
                if k:
                    self.assertTrue(set(views[k-1]['subsets'][index]) <= set(views[k]['subsets'][index]))
                    self.assertLessEqual(views[k-1]['probe_tokens'][index], views[k]['probe_tokens'][index])
            self.assertEqual(len(set(views[k]['state_indices'][:6])), (1, 3, 3, 1)[k])

    def test_changing_probe_labels_changes_neither_features_nor_restart_supervision(self):
        portfolio, text, probes, rows, state = evidence_fixture()
        for row in rows.values():
            row['score'] = 1-row['score']
        other = build_evidence_states(portfolio, text, probes, rows, 'train')
        np.testing.assert_array_equal(state['features'], other['features'])
        np.testing.assert_array_equal(state['quality'], other['quality'])

    def test_missing_probe_cost_stays_unknown_for_subsets_that_use_it(self):
        portfolio, text, probes, rows, _ = evidence_fixture()
        rows['SimpleQA', 'train-00', 2]['observed_tokens'] = None
        state = build_evidence_states(portfolio, text, probes, rows, 'train')
        for index, subset in enumerate(SUBSETS):
            self.assertEqual(bool(np.isnan(state['probe_tokens'][index])), 2 in subset)
        self.assertEqual(state['probe_tokens'][0], 0)


class ScalingLearningTests(unittest.TestCase):
    def test_duplicate_subsets_or_k_dependent_restart_labels_are_rejected(self):
        _, _, _, _, state = evidence_fixture()
        changed = copy.deepcopy(state)
        changed['subsets'][2] = changed['subsets'][1]
        with self.assertRaisesRegex(ValueError, 'eight unique'):
            fit_scaling_bundle(changed, SETTINGS)
        changed = copy.deepcopy(state)
        changed['quality'][0, 0] = 0.125
        with self.assertRaisesRegex(ValueError, 'identical across'):
            fit_scaling_bundle(changed, SETTINGS)

    def test_shared_weights_uniform_over_k_and_groups_never_cross_folds(self):
        _, _, _, _, state = evidence_fixture()
        bundle, tuning = fit_scaling_bundle(state, SETTINGS)
        self.assertEqual(len(tuning), 5)
        model = bundle['shared']
        for task in state['unique_tasks']:
            indices = np.flatnonzero(np.asarray(state['task_ids'])==task)
            for k in range(4):
                selected = [i for i in indices if state['k'][i]==k]
                self.assertAlmostEqual(sum(model['sample_weights'][i] for i in selected), .25)
        for group in set(state['groups']):
            self.assertEqual(len({model['fold_assignment'][i] for i, value in enumerate(state['groups']) if value==group}), 1)
        self.assertEqual(model['training_rows'], 8*len(state['unique_tasks']))

    def test_shared_oof_preprocessing_and_weighted_fit_use_only_inner_train(self):
        _, _, _, _, state = evidence_fixture()
        bundle, _ = fit_scaling_bundle(state, SETTINGS)
        model = bundle['shared']; policy = model['policies']['evidence']
        assignments = np.asarray(model['fold_assignment']); weights = np.asarray(model['sample_weights'])
        for fold in sorted(set(assignments)):
            inner, held = np.flatnonzero(assignments!=fold), np.flatnonzero(assignments==fold)
            preprocessor = fit_preprocessor(state['features'][inner], list(range(135)), weights[inner])
            self.assertEqual(preprocessor, policy['cv_preprocessors'][fold]['preprocessor'])
            independent = fit_kernel(transform_features(preprocessor, state['features'][inner]), state['quality'][inner], 10, weights[inner])
            expected = predict_kernel(independent, transform_features(preprocessor, state['features'][held]))
            np.testing.assert_allclose(expected, np.asarray(policy['oof_quality'])[held], atol=1e-12)

    def test_per_k_zero_is_equivalent_to_task_only_e04_kernel_on_same_candidates(self):
        _, _, _, _, state = evidence_fixture()
        bundle, _ = fit_scaling_bundle(state, SETTINGS)
        view = prefix_views(state)[0]
        old = old_fit_kernel(vectorize(state['base']['texts']), state['base']['quality'], 10)
        expected = old_predict_kernel(old, vectorize(view['texts']))
        actual = predict_scaling_quality(bundle, view['features'], k=0, policy='per_k')
        np.testing.assert_allclose(actual, expected, atol=1e-11)

    def test_serialized_shared_and_per_k_models_route_new_legal_observations(self):
        _, _, probes, _, state = evidence_fixture()
        bundle, _ = fit_scaling_bundle(state, SETTINGS)
        snapshot = json.dumps(bundle, sort_keys=True, allow_nan=False)
        restored = json.loads(snapshot)
        observations = [probes['SimpleQA', 'train-00', repeat] for repeat in (1, 2, 3)]
        features = np.asarray([evidence_features('A new task', observations[:k]) for k in range(4)])
        for policy in ('shared', 'per_k'):
            chosen = select_scaling_actions(restored, features, k=[0, 1, 2, 3], policy=policy)
            self.assertEqual(chosen.shape, (4,))
            self.assertTrue(set(chosen) <= set(range(len(bundle['actions']))))
            np.testing.assert_array_equal(chosen, select_scaling_actions(bundle, features, k=[0, 1, 2, 3], policy=policy))
        self.assertEqual(snapshot, json.dumps(bundle, sort_keys=True, allow_nan=False))
        with self.assertRaisesRegex(ValueError, 'actual evidence count'):
            select_scaling_actions(bundle, features, policy='per_k')


if __name__ == '__main__':
    unittest.main()
