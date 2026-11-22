"""Scientific contracts: no selection leakage, honest budgets, and no false oracle."""
import unittest

import numpy as np

from paper_router.code.decision_methods import (
    crossfit_reference, evaluate_three_references, leave_one_task_out_priors,
    optimal_random_mixture,
)


class DecisionContracts(unittest.TestCase):
    def test_random_mixture_optimal_boundary_and_no_forced_spending(self):
        mix = optimal_random_mixture([.4, .9, .7], [1, 5, 3], 2)
        np.testing.assert_allclose(mix['weights'], [.5, 0, .5])
        self.assertAlmostEqual(mix['train_quality'], .55)
        self.assertAlmostEqual(mix['train_cost'], 2)
        dominated = optimal_random_mixture([.8, .7], [1, 5], 3)
        np.testing.assert_equal(dominated['weights'], [1, 0])
        self.assertEqual(dominated['train_cost'], 1)
        infeasible = optimal_random_mixture([.8, .7], [2, 5], 1)
        self.assertEqual(infeasible['status'], 'infeasible')
        self.assertNotIn('weights', infeasible)

    def test_reference_heldout_score_and_cost_cannot_change_own_choice(self):
        q = np.array([[[1., 0., 0.], [0., 1., 1.]]])
        c = np.array([[[1., 3., 3.], [2., 1., 1.]]])
        options = dict(prior_scores=[.2, .7], prior_costs=[2., 1.],
                       prior_repeats=2, cost_penalty=.1)
        original = crossfit_reference(q, c, **options)
        changed_q, changed_c = q.copy(), c.copy()
        changed_q[:, :, 0] = [[.2, .9]]
        changed_c[:, :, 0] = [[1000., 999.]]
        changed = crossfit_reference(changed_q, changed_c, **options)
        np.testing.assert_equal(original['choice_per_repeat'][:, 0],
                                changed['choice_per_repeat'][:, 0])
        self.assertNotEqual(original['cost_per_repeat'][0, 0], changed['cost_per_repeat'][0, 0])

    def test_loo_prior_excludes_all_own_task_repeats(self):
        q = np.array([[[1., 1., 1.], [0., 0., 0.]],
                      [[0., 0., 0.], [1., 1., 1.]]])
        c = 1 + q
        pq, pc = leave_one_task_out_priors(q, c)
        np.testing.assert_equal(pq, [[0., 1.], [1., 0.]])
        np.testing.assert_equal(pc, [[1., 2.], [2., 1.]])
        q[0, :, :] = .37
        changed, _ = leave_one_task_out_priors(q, c)
        np.testing.assert_equal(pq[0], changed[0])

    def test_training_policy_and_budget_never_fit_validation(self):
        tq = np.array([[[.4, .4, .4], [.8, .8, .8]],
                       [[.3, .3, .3], [.9, .9, .9]]])
        tc = np.array([[[1., 1., 1.], [3., 3., 3.]],
                       [[1., 1., 1.], [3., 3., 3.]]])
        options = dict(action_ids=['cheap', 'strong'], cost_penalty=.1)
        result = evaluate_three_references(tq, tc, tq, tc, **options)
        changed = evaluate_three_references(tq, tc, 1-tq, tc*100, **options)
        for key in ('train_reference_budget', 'mixture_status'):
            self.assertEqual(result[key], changed[key])
        self.assertEqual(result['rows']['best_fixed']['fixed_action'], 'strong')
        self.assertEqual(changed['rows']['best_fixed']['fixed_action'], 'strong')
        np.testing.assert_equal(result['rows']['cost_matched_random']['mixture_weights'],
                                changed['rows']['cost_matched_random']['mixture_weights'])
        self.assertGreater(changed['rows']['cost_matched_random']['cost_per_task'].mean(),
                           changed['train_reference_budget'])

    def test_raw_crossfit_can_underperform_fixed_and_is_not_perfect_oracle(self):
        # The only successful action alternates: choosing other repeats can fail.
        q = np.array([[[1., 0., 0.], [0., 1., 1.]]])
        raw = crossfit_reference(q, np.ones_like(q), prior_repeats=0)
        np.testing.assert_equal(raw['choice_per_repeat'], [[1, 0, 0]])
        self.assertEqual(raw['quality_per_task'][0], 0)
        self.assertLess(raw['quality_per_task'][0], q[:, 1, :].mean())

    def test_task_adaptive_training_cost_can_make_random_matching_infeasible(self):
        # Each task has a different cheap, good action. Neither task-agnostic
        # fixed action (nor any mixture) achieves the adaptive mean cost of one.
        q = np.repeat(np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])[:, :, None], 3, axis=2)
        c = 9 - 8*q
        result = evaluate_three_references(q, c, q, c)
        self.assertEqual(result['train_reference_budget'], 1)
        self.assertEqual(result['mixture_status'], 'infeasible')
        self.assertNotIn('cost_matched_random', result['rows'])
        self.assertIn('below every fixed-action', result['mixture_reason'])

    def test_missing_cost_and_single_repeat_fail_closed(self):
        q = np.ones((2, 2, 3)); c = q.copy(); c[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'missing cost is not zero'):
            evaluate_three_references(q, c, q, q)
        with self.assertRaisesRegex(ValueError, 'two independent repeats'):
            crossfit_reference(q[:, :, :1], q[:, :, :1], prior_repeats=0)


if __name__ == '__main__':
    unittest.main()
