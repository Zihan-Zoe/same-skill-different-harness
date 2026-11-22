"""Independent integrity and reward checks for H6's mutable episode boundary."""
import copy
import unittest

import numpy as np

from paper_router.code import h6_evolving_harness as h
from paper_router.code.test_h6_evolving_harness import Adapter, configuration, repair_policy, task


class H6IndependentReviewTests(unittest.TestCase):
    def test_modified_episode_cannot_change_learning_return(self):
        config = configuration()
        policy = repair_policy()
        episode = h.execute_h6(policy, h.HarnessSpec(max_additional_calls=1), task(), Adapter(), config)
        original_state = copy.deepcopy(policy.state())
        episode['total_tokens'] = 0
        with self.assertRaises(ValueError):
            h.update_from_feedback(policy, episode, .5, config, token_penalty=.1)
        self.assertEqual(policy.state(), original_state)

    def test_modified_decision_features_cannot_enter_online_update(self):
        config = configuration()
        policy = repair_policy()
        episode = h.execute_h6(policy, h.HarnessSpec(max_additional_calls=1), task(), Adapter(), config)
        original_state = copy.deepcopy(policy.state())
        episode['decisions'][0]['features'][0] = 10000.
        with self.assertRaises(ValueError):
            h.update_from_feedback(policy, episode, .5, config)
        self.assertEqual(policy.state(), original_state)

    def test_nonfinite_cost_penalty_cannot_corrupt_weights(self):
        config = configuration()
        policy = repair_policy()
        episode = h.execute_h6(policy, h.HarnessSpec(max_additional_calls=1), task(), Adapter(), config)
        original_state = copy.deepcopy(policy.state())
        with self.assertRaises(ValueError):
            h.update_from_feedback(policy, episode, .5, config, token_penalty=np.nan)
        self.assertEqual(policy.state(), original_state)

    def test_frozen_policy_and_spec_do_not_mutate_during_dev_execution(self):
        config = configuration()
        spec = h.HarnessSpec(repair_template='runtime', max_additional_calls=1)
        policy = repair_policy().freeze_for(spec, config)
        original = copy.deepcopy(policy.state())
        episode = h.execute_h6(policy, spec, task(role='dev'), Adapter(), config)
        self.assertEqual(policy.state(), original)
        self.assertEqual(episode['spec']['repair_template'], 'runtime')


if __name__ == '__main__':
    unittest.main()
