"""Synthetic E05 tests for probe dependence, preprocessing and deployment."""
from __future__ import annotations

import copy
import json
import unittest

import numpy as np

from paper_router.code.e04_learning import fit_kernel as old_fit_kernel
from paper_router.code.e04_learning import predict_kernel as old_predict_kernel
from paper_router.code.e05_learning import (
    fit_bundle, fit_kernel, fit_preprocessor, group_folds, predict_kernel,
    predict_quality, select_actions, task_mean, task_weights, transform_features,
)


FEATURE_SETS = dict(task_only=[0, 1], text_resource=[0, 1, 2],
    text_resource_telemetry=[0, 1, 2, 3])
SETTINGS = dict(cv_folds=3, kernel_lambdas=[0.1, 10.0], rule_min_leaf_tasks=2)


def training(tasks=12):
    rng = np.random.default_rng(71)
    task_x = rng.normal(size=(tasks, 2))
    x = np.column_stack([np.repeat(task_x, 3, axis=0), rng.normal(size=(tasks * 3, 2))])
    y = rng.integers(0, 3, size=(tasks * 3, 3)) / 2.0
    return dict(features=x, quality=y, task_ids=[f't{i}' for i in range(tasks) for _ in range(3)],
        groups=[f'g{i // 2}' for i in range(tasks) for _ in range(3)],
        actions=['a', 'b', 'c'], feature_names=['hash0', 'hash1', 'tokens', 'tool_error'],
        rule_flags=x[:, 3] > 0)


class WeightedKernelTests(unittest.TestCase):
    def test_task_mean_equal_weights_despite_unequal_probe_counts(self):
        tasks = ['a', 'a', 'a', 'b']
        np.testing.assert_allclose(task_weights(tasks), [1/3, 1/3, 1/3, 1])
        self.assertAlmostEqual(float(task_mean([0, 0, 0, 1], tasks)), 0.5)

    def test_single_probe_kernel_equals_e04(self):
        rng = np.random.default_rng(12)
        x, y, future = rng.normal(size=(12, 4)), rng.uniform(size=(12, 3)), rng.normal(size=(5, 4))
        original = old_fit_kernel(x, y, 10)
        current = fit_kernel(x, y, 10, np.ones(len(x)))
        np.testing.assert_allclose(predict_kernel(current, future), old_predict_kernel(original, future), atol=1e-12)

    def test_three_probes_preserve_task_only_regularization_and_predictions(self):
        train = training()
        rng = np.random.default_rng(333)
        x = train['features'][:, :2]
        raw_repeat_quality = rng.integers(0, 2, size=(12, 3, 3))
        leave_one_out = (raw_repeat_quality.sum(axis=1)[:, None, :] - raw_repeat_quality) / 2
        weighted = fit_kernel(x, leave_one_out.reshape(36, 3), 10, task_weights(train['task_ids']))
        original = old_fit_kernel(x[::3], raw_repeat_quality.mean(axis=1), 10)
        future = rng.normal(size=(9, 2))
        np.testing.assert_allclose(predict_kernel(weighted, future), old_predict_kernel(original, future), atol=1e-11)
        self.assertAlmostEqual(weighted['effective_training_tasks'], 12)

    def test_all_identical_features_return_task_weighted_target_mean(self):
        x = np.ones((4, 2))
        y = np.asarray([[0, 1], [0, 1], [0, 1], [1, 0]])
        model = fit_kernel(x, y, 1, task_weights(['a', 'a', 'a', 'b']))
        np.testing.assert_allclose(predict_kernel(model, [[1, 1], [2, 9]]), [[.5, .5], [.5, .5]], atol=1e-12)


class LeakageTests(unittest.TestCase):
    def test_all_probe_siblings_and_canonical_siblings_stay_in_one_fold(self):
        train = training()
        bundle, _ = fit_bundle(train, SETTINGS, FEATURE_SETS)
        folds = bundle['fold_assignment']
        for key in ['task_ids', 'groups']:
            for value in set(train[key]):
                self.assertEqual(len({folds[i] for i, item in enumerate(train[key]) if item == value}), 1)

    def test_oof_preprocessing_and_targets_exclude_heldout_probe_rows(self):
        train = training()
        train['features'][:3, 2] = np.nan
        train['features'][3:6, 3] = 100000
        settings = dict(SETTINGS, kernel_lambdas=[10])
        bundle, _ = fit_bundle(train, settings, FEATURE_SETS)
        folds = group_folds(train['groups'], settings['cv_folds'], 42)
        for policy, columns in FEATURE_SETS.items():
            for fold, (inner, held) in enumerate(folds):
                weights = task_weights([train['task_ids'][i] for i in inner])
                preprocessor = fit_preprocessor(train['features'][inner], columns, weights)
                self.assertEqual(bundle['policies'][policy]['cv_preprocessors'][fold]['preprocessor'], preprocessor)
                model = fit_kernel(transform_features(preprocessor, train['features'][inner]),
                    train['quality'][inner], 10, weights)
                expected = predict_kernel(model, transform_features(preprocessor, train['features'][held]))
                np.testing.assert_allclose(np.asarray(bundle['policies'][policy]['oof_quality'])[held], expected, atol=1e-12)
        inner, held = folds[0]
        changed = copy.deepcopy(train)
        changed['quality'][held] = 1 - changed['quality'][held]
        other, _ = fit_bundle(changed, settings, FEATURE_SETS)
        for policy in FEATURE_SETS:
            np.testing.assert_allclose(np.asarray(bundle['policies'][policy]['oof_quality'])[held],
                np.asarray(other['policies'][policy]['oof_quality'])[held], atol=1e-12)

    def test_extra_features_do_not_enter_matched_task_only_fit(self):
        train = training()
        bundle, rows = fit_bundle(train, SETTINGS, FEATURE_SETS)
        changed = copy.deepcopy(train)
        changed['features'][:, 2:] = np.nan
        changed['rule_flags'] = ~changed['rule_flags']
        other, _ = fit_bundle(changed, SETTINGS, FEATURE_SETS)
        self.assertEqual(bundle['policies']['task_only'], other['policies']['task_only'])

    def test_missing_values_use_train_medians_and_preserve_visibility_mask(self):
        x = [[1, np.nan], [3, np.nan], [np.nan, np.nan]]
        preprocessor = fit_preprocessor(x, [0, 1], np.ones(3))
        self.assertEqual(preprocessor['fill_values'], [2, 0])
        np.testing.assert_array_equal(transform_features(preprocessor, [[np.nan, 7], [999, np.nan]]),
            [[2, 7, 1, 0], [999, 0, 0, 1]])

    def test_external_labels_are_never_read(self):
        train = training()
        class Forbidden:
            def __array__(self, *args, **kwargs):
                raise AssertionError('Held-out labels were inspected')
        train['validation_quality'] = Forbidden()
        train['test_quality'] = Forbidden()
        bundle, _ = fit_bundle(train, SETTINGS, FEATURE_SETS)
        self.assertFalse(bundle['external_validation_used'])


class SelectionTests(unittest.TestCase):
    def test_serialized_models_route_new_observations_without_mutation(self):
        train = training()
        bundle, _ = fit_bundle(train, SETTINGS, FEATURE_SETS)
        before = json.dumps(bundle, sort_keys=True, allow_nan=False)
        restored = json.loads(before)
        future = [[3, -1, np.nan, 1], [2, 2, 7, 0]]
        for policy in restored['policies']:
            a = select_actions(restored, future, policy, [True, False])
            np.testing.assert_array_equal(a, select_actions(bundle, future, policy, [True, False]))
            self.assertEqual(a.shape, (2,))
            self.assertTrue(set(a) <= {0, 1, 2})
            self.assertEqual(select_actions(restored, np.empty((0, 4)), policy, []).shape, (0,))
        self.assertEqual(before, json.dumps(bundle, sort_keys=True, allow_nan=False))

    def test_ties_select_largest_regularization_and_constant_rule(self):
        train = training()
        train['quality'][:] = [0.5, 0.5 + 1e-14, 0.5]
        bundle, rows = fit_bundle(train, SETTINGS, FEATURE_SETS)
        for policy in FEATURE_SETS:
            self.assertEqual(bundle['policies'][policy]['regularization'], 10)
            self.assertEqual(select_actions(bundle, [[0, 0, 0, 0]], policy).tolist(), [0])
        self.assertFalse(bundle['policies']['simple_error_rule']['use_branch'])
        self.assertEqual(sum(row['selected'] for row in rows), 4)

    def test_visible_error_rule_learns_useful_branch_on_train(self):
        train = training(30)
        flags = np.repeat(np.arange(30) % 2 == 1, 3)
        train['rule_flags'] = flags
        train['quality'][:] = 0
        train['quality'][~flags, 0] = 1
        train['quality'][flags, 2] = 1
        bundle, _ = fit_bundle(train, SETTINGS, {'task_only': [0, 1]})
        self.assertTrue(bundle['policies']['simple_error_rule']['use_branch'])
        self.assertEqual(select_actions(bundle, [[0, 0, 0, 0]] * 2, 'simple_error_rule', [False, True]).tolist(), [0, 2])

    def test_missing_rule_flags_are_unavailable_not_success_or_failure(self):
        train = training()
        del train['rule_flags']
        bundle, _ = fit_bundle(train, SETTINGS, {'task_only': [0, 1]})
        self.assertEqual(bundle['policies']['simple_error_rule']['status'], 'unavailable')
        with self.assertRaises(ValueError):
            select_actions(bundle, [[0, 0, 0, 0]], 'simple_error_rule')

    def test_invalid_features_labels_and_group_assignments_are_rejected(self):
        train = training()
        bad = copy.deepcopy(train)
        bad['groups'][1] = 'different-group'
        with self.assertRaises(ValueError):
            fit_bundle(bad, SETTINGS, FEATURE_SETS)
        bad = copy.deepcopy(train)
        bad['features'][0, 2] = np.inf
        with self.assertRaises(ValueError):
            fit_bundle(bad, SETTINGS, FEATURE_SETS)
        bad = copy.deepcopy(train)
        bad['quality'][0, 1] = np.nan
        with self.assertRaises(ValueError):
            fit_bundle(bad, SETTINGS, FEATURE_SETS)


if __name__ == '__main__':
    unittest.main()
