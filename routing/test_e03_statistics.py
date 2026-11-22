"""Scientific contracts for paired historical E03 component interactions."""
from copy import deepcopy
import unittest

import numpy as np

from paper_router.code.e03_statistics import paired_difference, paired_interaction


CELLS = ['base', 'first', 'second', 'both']


def fixture(quality=(0., .25, .25, .5)):
    rows = []
    for task in range(4):
        for action, score in zip(CELLS, quality):
            for repeat in (1, 2, 3):
                rows.append(dict(task_id=str(task), canonical_group='g' + str(task // 2),
                    action=action, repeat=repeat, score=score,
                    observed_tokens=100 + 100 * score, observed_calls=1 + score))
    return rows


class PairedInteractionContracts(unittest.TestCase):
    def test_additive_zero_and_known_interaction(self):
        result, task = paired_interaction(fixture(), CELLS)
        self.assertEqual(result['interaction_pp'], 0)
        self.assertEqual((result['ci_low_pp'], result['ci_high_pp']), (0, 0))
        self.assertEqual(result['n_groups'], 2)
        self.assertEqual(result['first_effect_at_second0_pp'], 25)
        self.assertEqual(result['tokens_interaction'], 0)
        self.assertTrue(all(t['interaction_quality'] == 0 for t in task))
        result, _ = paired_interaction(fixture((0., .25, .25, .75)), CELLS)
        self.assertEqual(result['interaction_pp'], 25)
        self.assertEqual(result['first_effect_at_second1_pp'], 50)
        self.assertEqual(result['tokens_interaction'], 25)

    def test_level_swap_sign_and_dimension_swap_symmetry(self):
        rows = fixture((0., .25, .5, 1.))
        ordinary, _ = paired_interaction(rows, CELLS)
        reverse_first, _ = paired_interaction(rows, [CELLS[i] for i in (1, 0, 3, 2)])
        exchange, _ = paired_interaction(rows, [CELLS[i] for i in (0, 2, 1, 3)])
        self.assertEqual(reverse_first['interaction_pp'], -ordinary['interaction_pp'])
        self.assertEqual(exchange['interaction_pp'], ordinary['interaction_pp'])
        self.assertEqual(exchange['first_effect_at_second0_pp'],
                         ordinary['second_effect_at_first0_pp'])

    def test_missing_cell_whole_task_duplicate_and_groups_fail_closed(self):
        rows = fixture()
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            paired_interaction(rows[:-1], CELLS)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            paired_interaction(rows + [rows[0]], CELLS)
        extra = dict(rows[0], task_id='entirely_missing', action='other_action')
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            paired_interaction(rows + [extra], CELLS)
        broken = deepcopy(rows)
        broken[1]['canonical_group'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'Canonical group differs'):
            paired_interaction(broken, CELLS)
        with self.assertRaisesRegex(ValueError, 'four distinct'):
            paired_interaction(rows, [CELLS[0]] * 4)
        with self.assertRaisesRegex(ValueError, 'nonempty rows'):
            paired_interaction([], CELLS)

    def test_missing_resource_preserves_quality_without_complete_case_filter(self):
        rows = fixture((0., .25, .25, .75))
        rows[0]['observed_tokens'] = None
        result, tasks = paired_interaction(rows, CELLS)
        self.assertEqual(result['interaction_pp'], 25)
        self.assertEqual(result['n_tasks'], 4)
        self.assertEqual(result['tokens_missing_records'], 1)
        self.assertIsNone(result['tokens_interaction'])
        self.assertIsNone(result['tokens_ci_low'])
        self.assertIsNone(result['tokens_11'])
        self.assertIsNone(tasks[0]['tokens00'])
        self.assertIsNone(tasks[0]['tokens_interaction'])
        self.assertIsNotNone(tasks[1]['tokens_interaction'])
        self.assertEqual(result['calls_missing_records'], 0)
        self.assertEqual(result['calls_interaction'], .25)
        rows[0]['observed_calls'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'observed_calls'):
            paired_interaction(rows, CELLS)

    def test_repeats_average_before_bootstrap_and_permutations_preserved(self):
        rows = fixture((0., .25, .25, .75))
        for row in rows:
            if row['action'] == 'both':
                row['score'] = (0., .5, 1.)[row['repeat'] - 1]
        first, task = paired_interaction(rows, CELLS)
        self.assertEqual(first['interaction_pp'], 0)
        self.assertEqual((first['ci_low_pp'], first['ci_high_pp']), (0, 0))
        permuted = deepcopy(rows[::-1])
        for row in permuted:
            row['repeat'] = 4 - row['repeat']
        other, other_task = paired_interaction(permuted, CELLS)
        self.assertEqual(first, other)
        self.assertEqual(task, other_task)

    def test_group_draws_are_task_weighted_and_order_independent(self):
        values, groups = [-1., 1., 1., 1.], ['a', 'b', 'b', 'b']
        got = paired_difference(values, groups, bootstrap_samples=2000, seed=42)
        rng = np.random.default_rng(42)
        counts = rng.multinomial(2, [.5, .5], size=2000)
        # Group b has three tasks: equal averaging of group means is incorrect.
        draws = (counts @ np.array([-1., 3.])) / (counts @ np.array([1., 3.]))
        lo, hi = np.quantile(draws, [.025, .975])
        self.assertEqual(got, dict(mean=.5, ci_low=lo, ci_high=hi))
        self.assertEqual(got, paired_difference(values[::-1], groups[::-1]))
        # With only one group, every draw preserves its entire task composition.
        same = paired_difference(values, ['a'] * 4)
        self.assertEqual(same, dict(mean=.5, ci_low=.5, ci_high=.5))


if __name__ == '__main__':
    unittest.main()
