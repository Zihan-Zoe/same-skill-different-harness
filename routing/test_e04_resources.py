"""Scientific contracts for TRAIN-only resource selection and held-out coverage."""
import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

from paper_router.code.e03_features import vectorize
from paper_router.code.e04_learning import fit_kernel, predict_kernel
from paper_router.code.e04_resources import (cost_matched_mixture, evaluate_resources,
    fit_token_router, predict_resource_policies)


class TokenResourceTests(unittest.TestCase):
    def training(self):
        texts = ['small question', 'large question', 'small calculation',
                 'large calculation', 'small context', 'large context']
        q = np.array([[.9, .4], [.4, .9], [.8, .5], [.5, .8], [.7, .6], [.6, .7]])
        train = dict(actions=['a', 'b'], texts=texts, groups=['g0', 'g0', 'g1', 'g1', 'g2', 'g2'],
            quality=q, tokens=np.array([[10., 30.]] * len(texts)))
        bundle = dict(actions=train['actions'], task_only_model=fit_kernel(vectorize(texts), q, 1.),
            task_only_oof_quality=q.tolist(), selected_regularization=1.)
        return train, bundle

    def test_exact_two_arm_mixture_optimizes_training_quality(self):
        mix = cost_matched_mixture(['a', 'b', 'c'], [.3, .8, .7], [10., 20., 30.], 15.)
        self.assertEqual(mix['status'], 'available')
        np.testing.assert_allclose(mix['weights'], [.5, .5, 0.])
        self.assertAlmostEqual(mix['train_expected_tokens'], 15.)
        self.assertAlmostEqual(mix['train_expected_quality'], .55)

    def test_infeasible_cost_is_unavailable_not_clipped(self):
        for target in [5., 35.]:
            mix = cost_matched_mixture(['a', 'b'], [.3, .8], [10., 30.], target)
            self.assertEqual(mix['status'], 'unavailable')
            self.assertIsNone(mix['weights'])
            self.assertEqual(mix['train_target_tokens'], target)

    def test_mixture_action_permutation_and_ties_are_deterministic(self):
        one = cost_matched_mixture(['b', 'a', 'c'], [.8, .8, .9], [10., 10., 30.], 10.)
        two = cost_matched_mixture(['c', 'b', 'a'], [.9, .8, .8], [30., 10., 10.], 10.)
        self.assertEqual(dict(zip(['b', 'a', 'c'], one['weights'])),
                         dict(zip(['c', 'b', 'a'], two['weights'])))
        self.assertEqual(one['weights'], [0., 1., 0.])

    def test_missing_training_cost_prevents_fitting_and_keeps_all_rows(self):
        train, bundle = self.training()
        train['tokens'][0, 1] = np.nan
        with patch('paper_router.code.e04_learning.fit_kernel', side_effect=AssertionError('must not fit')):
            artifact = fit_token_router(train, {}, bundle)
        self.assertEqual(artifact['status'], 'unavailable')
        self.assertEqual(artifact['train_missing_token_cells'], 1)
        self.assertEqual(len(artifact['policies']), 12)
        predictions = predict_resource_policies(artifact, bundle, ['unseen'])
        self.assertEqual(len(predictions['policies']), 12)
        self.assertTrue(all(p['status'] == 'unavailable' for p in predictions['policies'].values()))
        json.dumps(artifact, allow_nan=False)

    def test_zero_tokens_are_valid_and_lambda_zero_matches_quality_selection(self):
        train, bundle = self.training()
        train['tokens'][:] = 0.
        artifact = fit_token_router(train, {}, bundle)
        self.assertEqual(artifact['status'], 'available')
        self.assertEqual(artifact['train_mean_all_candidate_tokens'], 0.)
        self.assertEqual(artifact['token_scale'], 1.)
        self.assertTrue(artifact['scale_zero_fallback'])
        predictions = predict_resource_policies(artifact, bundle, train['texts'])
        expected = np.argmax(predict_kernel(bundle['task_only_model'], vectorize(train['texts'])), axis=1)
        for policy in predictions['policies'].values():
            self.assertEqual(policy['status'], 'available')
            np.testing.assert_array_equal(policy['predicted_tokens'], np.zeros(len(train['texts'])))
            if policy['choices'] is not None:
                np.testing.assert_array_equal(policy['choices'], expected)
        json.dumps(artifact, allow_nan=False)
        json.dumps(predictions, allow_nan=False)

    def test_cv_uses_disjoint_groups_and_selects_only_log_mse(self):
        train, bundle = self.training()
        artifact = fit_token_router(train, {'kernel_lambdas': [.1, 1., 10.]}, bundle)
        self.assertEqual(artifact['cv_folds'], 3)
        self.assertEqual(len(artifact['cv_results']), 3)
        mse = {r['regularization']: r['log_mse'] for r in artifact['cv_results']}
        minimum = min(mse.values())
        eligible = [k for k, v in mse.items() if v <= minimum + 1e-12]
        self.assertEqual(artifact['selected_regularization'], max(eligible))
        bad_folds = [(np.array([0, 2, 3, 4, 5]), np.array([1]))]
        with patch('paper_router.code.e04_learning.group_folds', return_value=bad_folds):
            with self.assertRaisesRegex(ValueError, 'Canonical group'):
                fit_token_router(train, {}, bundle)

    def test_val_labels_and_costs_cannot_change_frozen_decisions(self):
        train, bundle = self.training()
        artifact = fit_token_router(train, {}, bundle)
        predictions = predict_resource_policies(artifact, bundle, ['new small', 'new large'])
        frozen = json.dumps(predictions, sort_keys=True)
        val = dict(actions=['a', 'b'], quality=np.array([[1., 0.], [0., 1.]]),
            tokens=np.array([[11., 33.], [12., 36.]]))
        first = evaluate_resources(predictions, val)
        val['quality'] = 1. - val['quality']; val['tokens'] *= 4
        second = evaluate_resources(predictions, val)
        self.assertEqual(json.dumps(predictions, sort_keys=True), frozen)
        name = 'token_utility_0'
        self.assertAlmostEqual(second['policies'][name]['mean_tokens'], 4 * first['policies'][name]['mean_tokens'])
        self.assertTrue(any(abs(r['actual_minus_train_target_tokens']) > 0
            for r in first['policies'].values() if r['status'] == 'available'))

    def test_missing_val_unselected_candidate_invalidates_whole_frontier(self):
        train, bundle = self.training()
        artifact = fit_token_router(train, {}, bundle)
        prediction = predict_resource_policies(artifact, bundle, ['new'])
        chosen = prediction['policies']['token_utility_0']['choices'][0]
        tokens = np.array([[11., 33.]])
        tokens[0, 1 - chosen] = np.nan
        val = dict(actions=['a', 'b'], quality=np.array([[.2, .8]]), tokens=tokens)
        results = evaluate_resources(prediction, val)
        self.assertFalse(results['complete_candidate_token_matrix'])
        row = results['policies']['token_utility_0']
        self.assertEqual(len(row['quality']), 1)
        self.assertEqual(row['selected_missing_token_tasks'], 0)
        self.assertIsNone(row['mean_tokens'])
        self.assertIsNone(row['actual_within_train_target'])
        self.assertEqual(row['token_frontier_status'], 'unavailable')
        json.dumps(results, allow_nan=False)

    def test_static_mixture_ignores_nan_only_outside_support_without_frontier_claim(self):
        frozen = dict(status='available', actions=['a', 'b'], n_tasks=2, policies={
            'mix': dict(status='available', policy_type='TRAIN_cost_matched_static_mixture',
                utility_lambda=.1, weights=[1., 0.], choices=None, predicted_tokens=[10., 10.],
                train_target_tokens=10., token_scale=10.)})
        val = dict(actions=['a', 'b'], quality=np.array([[.3, .9], [.7, .1]]),
            tokens=np.array([[10., np.nan], [0., np.nan]]))
        row = evaluate_resources(frozen, val)['policies']['mix']
        self.assertEqual(row['tokens'], [10., 0.])
        self.assertEqual(row['quality'], [.3, .7])
        self.assertIsNone(row['mean_tokens'])

    def test_invalid_action_order_is_rejected(self):
        train, bundle = self.training()
        bad = copy.deepcopy(bundle); bad['actions'].reverse()
        with self.assertRaisesRegex(ValueError, 'order mismatch'):
            fit_token_router(train, {}, bad)

    def test_oof_ties_use_inner_train_quality_not_held_group_quality(self):
        train = dict(actions=['a', 'b'], texts=['one', 'two', 'three'], groups=['g0', 'g1', 'g2'],
            quality=np.array([[1., 0.], [0., 1.], [0., 1.]]),
            tokens=np.array([[10., 30.]] * 3))
        # All held-fold predictions tie. A full-TRAIN preference would pick b
        # three times, but fold-specific preferences choose b, a, a.
        bundle = dict(actions=train['actions'], task_only_oof_quality=np.zeros((3, 2)).tolist())
        artifact = fit_token_router(train, {}, bundle)
        self.assertAlmostEqual(artifact['policies']['token_utility_0']['train_target_tokens'], 50 / 3)


if __name__ == '__main__':
    unittest.main()
