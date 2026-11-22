"""Behavioral checks for the H5 selected-feedback and frozen-evaluation contract."""
import copy
import json
import unittest

import numpy as np

from paper_router.code.h5_online_bandit import (
    LinUCB, fit_select, observe_online, predict, transform,
)


class H5BanditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(13)
        cls.x = rng.normal(size=(30, 3))
        cls.x[3, 1] = np.nan
        cls.y = np.zeros((30, 4))
        cls.y[np.arange(30), (cls.x[:, 0] > 0).astype(int) + 1] = 1.
        cls.groups = [f'task_{i // 3}' for i in range(30)]
        cls.fit = fit_select(cls.x, cls.y, cls.groups, seed=42)

    def test_update_affects_only_selected_arm(self):
        model = LinUCB(3)
        before = model.to_state()
        model.observe([1., 2., -1.], 2, 1.)
        for action in (0, 1, 3):
            np.testing.assert_array_equal(model.inverse[action], before['inverse'][action])
            np.testing.assert_array_equal(model.b[action], before['b'][action])
        self.assertEqual(model.pulls.tolist(), [0, 0, 1, 0])
        self.assertGreater(model.values([1., 2., -1.])[2], 0.)

    def test_serialization_and_frozen_eval(self):
        restored = json.loads(json.dumps(self.fit, allow_nan=False))
        before = copy.deepcopy(restored)
        np.testing.assert_array_equal(predict(self.fit, self.x), predict(restored, self.x))
        self.assertEqual(restored, before)
        learner = LinUCB.from_state(restored['model_state'])
        state = learner.to_state()
        learner.act(transform(restored['preprocessing'], self.x[:1])[0], explore=False)
        self.assertEqual(learner.to_state(), state)

    def test_grouped_cv_and_source_only_normalization(self):
        audit = self.fit['tuning_audit']
        for fold in audit['folds']:
            self.assertFalse(set(fold['train_groups']) & set(fold['validation_groups']))
            self.assertEqual(fold['validation_updates'], 0)
            self.assertEqual(fold['train_rows'], 3 * len(fold['train_groups']))
        before = copy.deepcopy(self.fit)
        # Arbitrarily different held-out contexts cannot refit preprocessing.
        predict(self.fit, np.full((5, 3), 1e6))
        self.assertEqual(self.fit, before)
        with self.assertRaises(TypeError):
            predict(self.fit, self.x, self.y)

    def test_online_hook_is_explicit_and_immutable(self):
        before = copy.deepcopy(self.fit)
        updated = observe_online(self.fit, self.x[0], 3, 0.5)
        self.assertEqual(self.fit, before)
        self.assertEqual(updated['online_updates'], 1)
        self.assertEqual(updated['model_state']['pulls'][3], before['model_state']['pulls'][3] + 1)
        self.assertEqual(updated['preprocessing'], before['preprocessing'])

    def test_bandit_can_learn_rewarding_arm_without_unselected_feedback(self):
        learner = LinUCB(1, alpha=1.)
        reward = (0., 0., 1., 0.)
        for _ in range(60):
            action = learner.act([1.])
            learner.observe([1.], action, reward[action])
        self.assertEqual(learner.act([1.], explore=False), 2)
        self.assertEqual(int(learner.pulls.sum()), 60)

    def test_invalid_rewards_fail_closed_and_small_group_fallback(self):
        with self.assertRaises(ValueError):
            fit_select(self.x, np.full_like(self.y, np.nan), self.groups)
        result = fit_select(self.x[:3], self.y[:3], ['one_task'] * 3)
        self.assertEqual(result['tuning_audit']['status'], 'insufficient_groups_fixed_fallback')
        self.assertEqual(result['tuning_audit']['folds'], [])


if __name__ == '__main__':
    unittest.main()
