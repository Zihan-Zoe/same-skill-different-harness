"""Deployment contract for a frozen zero-to-three-probe selector."""
import copy
import unittest

from paper_router.code.test_e06_pipeline import fixture
from paper_router.code.test_e05_pipeline import visible_probe
from paper_router.code.e06_inputs import build_evidence_states
from paper_router.code.e06_learning import fit_scaling_bundle
from paper_router.code.evidence_scaling_router import route


class RouterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        state = build_evidence_states(*fixture(), 'train')
        model, _ = fit_scaling_bundle(state, dict(cv_folds=2, kernel_lambdas=[10.]))
        cls.bundle = dict(portfolio='synthetic', benchmark='SimpleQA', actions=state['actions'],
            scaling=model, feature_schema=state['feature_schema'], probe_config={'budget':'Default'},
            action_catalog={a:{'action':a} for a in state['actions']})

    def test_zero_to_three_observations_selects_without_target_calls(self):
        for policy in ('shared', 'per_k'):
            for k in range(4):
                result = route(self.bundle, 'A new legal question?',
                               [visible_probe(tokens=40+i) for i in range(k)], policy)
                self.assertEqual(result['observations_used'], k)
                self.assertEqual(result['target_calls'], 0)
                self.assertEqual(result['observed_probe_tokens'], sum(40+i for i in range(k)))
                self.assertIn(result['selected_action']['action'], self.bundle['actions'])

    def test_hidden_fields_wrong_benchmark_and_four_probes_are_rejected(self):
        for probes in ([dict(visible_probe(), score=1)],
                       [dict(visible_probe(), benchmark='BigCode')], [visible_probe()]*4):
            with self.assertRaises(ValueError):
                route(self.bundle, 'Question?', probes)

    def test_missing_probe_tokens_remain_unknown(self):
        probe = copy.deepcopy(visible_probe()); probe['target_usage'] = None
        self.assertIsNone(route(self.bundle, 'Question?', [probe])['observed_probe_tokens'])


if __name__ == '__main__':
    unittest.main()
