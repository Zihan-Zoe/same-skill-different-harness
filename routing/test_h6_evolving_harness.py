"""Exercise real primitive callbacks, metering, source-only RL and evolution."""
from dataclasses import replace
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from paper_router.code import h6_evolving_harness as h


def configuration(**overrides):
    return h.resolve_config(dict(model_id='test-model', benchmark='test-bench',
        dataset_id='fixture-v1', skill_sha256='frozen-skill',
        max_completion_tokens=20, max_total_tokens=100, max_total_calls=4,
        budget='Default', temperature=0., seed=42), overrides)


def task(name='one', group='one', role='source_train'):
    return h.Task(name, group, 'Solve this public task.', role,
                  'test-model', 'test-bench', 'fixture-v1', 'frozen-skill')


def repair_policy(frozen=False):
    policy = h.LinUCB(frozen=frozen)
    policy.b[1, 0] = 20.
    return policy


class Adapter:
    def __init__(self): self.requests = []
    def input_token_upper_bound(self, request): return 4
    def execute(self, request):
        self.requests.append(request)
        fixed = request.primitive == 'repair' and request.spec.repair_template == 'runtime'
        obs = h.Observation('fixed answer' if fixed else 'initial answer',
                            runtime_error='' if fixed else 'visible tool error')
        return h.CallReceipt(obs, 4, min(2, request.max_output_tokens), .01,
                             copy.deepcopy(request.fixed_identity))


class H6Tests(unittest.TestCase):
    def test_actual_repair_prompt_and_all_call_costs(self):
        adapter = Adapter(); config = configuration()
        spec = h.HarnessSpec('runtime', 1, False, 1)
        ep = h.execute_h6(repair_policy(), spec, task(), adapter, config)
        self.assertEqual([r.primitive for r in adapter.requests], ['initial_h1', 'repair'])
        self.assertIn('visible tool or runtime error', adapter.requests[1].directive)
        self.assertEqual(ep['total_target_calls'], 2)
        self.assertEqual(ep['total_tokens'], 12)
        self.assertEqual(ep['final_response'], 'fixed answer')
        self.assertTrue(ep['cost_complete'])
        self.assertIsNone(ep['performance'])
        self.assertEqual(ep['benchmark_status'], 'needs_independent_scoring')
        for receipt in ep['calls']:
            self.assertEqual(receipt['fixed_identity']['model_id'], 'test-model')
            self.assertEqual(receipt['spec_sha256'], ep['spec_sha256'])

    def test_token_cap_prevents_or_truncates_next_actual_call(self):
        adapter = Adapter(); config = configuration(max_total_tokens=9, max_completion_tokens=5)
        ep = h.execute_h6(repair_policy(), h.HarnessSpec(max_additional_calls=2), task(), adapter, config)
        self.assertEqual(len(adapter.requests), 1)
        self.assertEqual(ep['status'], 'token_budget_exhausted')
        self.assertLessEqual(ep['total_tokens'], 9)
        adapter = Adapter(); config = configuration(max_total_tokens=11, max_completion_tokens=5)
        ep = h.execute_h6(repair_policy(), h.HarnessSpec(max_additional_calls=1), task(), adapter, config)
        self.assertEqual(adapter.requests[1].max_output_tokens, 1)
        self.assertEqual(ep['total_tokens'], 11)

    def test_reflection_is_visible_critique_not_final_answer(self):
        class ReflectAdapter(Adapter):
            def execute(self, request):
                rec = super().execute(request)
                if request.primitive == 'reflect':
                    return replace(rec, observation=h.Observation('a critique, not final answer'))
                return rec
        adapter = ReflectAdapter(); policy = h.LinUCB(); policy.b[2, 0] = 30.
        ep = h.execute_h6(policy, h.HarnessSpec(max_recovery_attempts=0,
            outcome_blind_reflection=True, max_additional_calls=1), task(), adapter, configuration())
        self.assertEqual([r.primitive for r in adapter.requests], ['initial_h1', 'reflect'])
        self.assertEqual(ep['final_response'], 'initial answer')
        self.assertIn('without assuming a gold answer', adapter.requests[1].directive)

    def test_failed_calls_and_unmetered_failures_are_charged(self):
        class Failure(Adapter):
            def execute(self, request):
                receipt = super().execute(request)
                raise h.MeteredFailure(replace(receipt, status='provider_timeout'))
        ep = h.execute_h6(h.LinUCB(), h.HarnessSpec(max_recovery_attempts=0,
            max_additional_calls=0), task(), Failure(), configuration())
        self.assertEqual(ep['total_tokens'], 6)
        self.assertEqual(ep['calls'][0]['status'], 'provider_timeout')
        class Unmetered(Adapter):
            def execute(self, request): raise RuntimeError('connection lost after sending')
        policy = h.LinUCB()
        ep = h.execute_h6(policy, h.HarnessSpec(), task(), Unmetered(), configuration())
        self.assertEqual(ep['total_tokens'], 24)
        self.assertFalse(ep['cost_complete'])
        self.assertIsNone(ep['performance'])
        with self.assertRaisesRegex(ValueError, 'Unmetered'):
            h.update_from_feedback(policy, ep, 0., configuration())

    def test_source_only_updates_freeze_and_identity(self):
        config = configuration(); spec = h.HarnessSpec(max_additional_calls=1)
        policy = repair_policy(); ep = h.execute_h6(policy, spec, task(), Adapter(), config)
        h.update_from_feedback(policy, ep, .5, config, token_penalty=.1)
        self.assertEqual(policy.updates, 1)
        with self.assertRaisesRegex(ValueError, 'already consumed'):
            h.update_from_feedback(policy, ep, .5, config)
        with self.assertRaisesRegex(ValueError, 'frozen policy'):
            h.execute_h6(policy, spec, task(role='dev'), Adapter(), config)
        frozen = policy.freeze_for(spec, config)
        dev = h.execute_h6(frozen, spec, task(role='dev'), Adapter(), config)
        with self.assertRaisesRegex(ValueError, 'source TRAIN'):
            h.update_from_feedback(frozen, dev, .5, config)
        with self.assertRaisesRegex(ValueError, 'fixed episode model_id'):
            h.execute_h6(policy, spec, replace(task(), model_id='other'), Adapter(), config)
        with self.assertRaisesRegex(ValueError, 'frozen policy/spec/config binding'):
            h.execute_h6(frozen, replace(spec, repair_template='runtime'), task(role='dev'), Adapter(), config)
        snapshot = h.freeze_snapshot(policy, spec, config)
        self.assertEqual(h.execute_frozen(snapshot, task(role='dev'), Adapter())['spec_sha256'], snapshot['spec_sha256'])

    def test_adapter_identity_violation_is_not_accepted(self):
        class WrongModel(Adapter):
            def execute(self, request):
                receipt = super().execute(request)
                return replace(receipt, fixed_identity=dict(receipt.fixed_identity, model_id='other'))
        ep = h.execute_h6(repair_policy(), h.HarnessSpec(), task(), WrongModel(), configuration())
        self.assertEqual(ep['status'], 'adapter_contract_violation')
        self.assertEqual(ep['total_target_calls'], 1)

    def test_evolution_runs_callbacks_and_promotes_only_source_improvement(self):
        config = configuration(); spec = h.HarnessSpec(max_additional_calls=1)
        initial = h.freeze_snapshot(repair_policy(), spec, config)
        before = copy.deepcopy(initial); adapter = Adapter()
        score = lambda ep: float(ep['final_response'] == 'fixed answer')
        result = h.evolve_source_round(initial, [task('tr', 'train')],
            [task('va', 'validation', 'source_validation')], adapter, score, config, .1)
        self.assertTrue(result['evidence']['promoted'])
        self.assertEqual(result['spec']['repair_template'], 'runtime')
        self.assertGreater(result['evidence']['selected_validation_net_reward'],
                           result['evidence']['incumbent_validation_net_reward'])
        self.assertEqual(initial, before)
        self.assertGreater(len(adapter.requests), 4)
        self.assertIsNone(result['performance'])
        self.assertEqual(result['benchmark_status'], 'needs_new_rollout')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'snapshot.json'; h.dump(result, path)
            self.assertEqual(h.load(path)['snapshot_sha256'], result['snapshot_sha256'])
        rejected = h.evolve_source_round(initial, [task('tr', 'train')],
            [task('va', 'validation', 'source_validation')], Adapter(), lambda ep: .5, config)
        self.assertFalse(rejected['evidence']['promoted'])
        self.assertEqual(rejected['spec'], initial['spec'])
        self.assertTrue(all(not c['accepted_at_comparison'] for c in rejected['evidence']['trials'][1:]))

    def test_group_leakage_and_eval_evolution_forbidden_before_calls(self):
        config = configuration(); initial = h.freeze_snapshot(h.LinUCB(), h.HarnessSpec(), config)
        adapter = Adapter()
        with self.assertRaisesRegex(ValueError, 'Canonical groups overlap'):
            h.evolve_source_round(initial, [task('a', 'duplicate')],
                [task('b', 'duplicate', 'source_validation')], adapter, lambda ep: 0., config)
        with self.assertRaisesRegex(ValueError, 'source TRAIN and source validation'):
            h.evolve_source_round(initial, [task()], [task('dev', 'other', 'dev')], adapter, lambda ep: 0., config)
        self.assertEqual(adapter.requests, [])
        with self.assertRaisesRegex(ValueError, 'source TRAIN runtime'):
            h.propose_mutations(h.HarnessSpec(), dict(partition='dev', runtime_errors=1), config)
        with self.assertRaisesRegex(ValueError, 'additional-call cap'):
            h.HarnessSpec(max_additional_calls=4).validate(config)

    def test_no_rollout_means_no_score_or_fake_success(self):
        snapshot = h.freeze_snapshot(h.LinUCB(), h.HarnessSpec(), configuration())
        self.assertEqual(snapshot['benchmark_status'], 'needs_new_rollout')
        self.assertIsNone(snapshot['performance'])
        with self.assertRaisesRegex(TypeError, 'Actual metered rollout adapter'):
            h.execute_h6(h.LinUCB(), h.HarnessSpec(), task(), {'H0': 1}, configuration())

    def test_rehashed_derived_values_still_require_receipt_and_feature_consistency(self):
        config = configuration(); policy = repair_policy()
        ep = h.execute_h6(policy, h.HarnessSpec(max_additional_calls=1), task(), Adapter(), config)
        original = copy.deepcopy(policy.state())
        for field in ('total_tokens', 'features'):
            edited = copy.deepcopy(ep)
            if field == 'total_tokens': edited[field] = 0
            else: edited['decisions'][0]['features'][0] = 10000.
            edited['episode_id'] = h._hash({k: v for k, v in edited.items() if k != 'episode_id'})
            with self.assertRaises(ValueError):
                h.update_from_feedback(policy, edited, .5, config)
            self.assertEqual(policy.state(), original)

    def test_invalid_rewards_never_mutate_and_invalid_evolution_penalty_never_calls(self):
        config = configuration(); policy = repair_policy()
        ep = h.execute_h6(policy, h.HarnessSpec(max_additional_calls=1), task(), Adapter(), config)
        original = copy.deepcopy(policy.state())
        for quality, penalty in [(np.nan, 0.), (.5, np.inf), (.5, -1.), ([.5], 0.), (.5, [0.])]:
            with self.assertRaises(ValueError):
                h.update_from_feedback(policy, ep, quality, config, penalty)
            self.assertEqual(policy.state(), original)
        adapter = Adapter(); snapshot = h.freeze_snapshot(policy, h.HarnessSpec(), config)
        with self.assertRaises(ValueError):
            h.evolve_source_round(snapshot, [task()], [task('va', 'other', 'source_validation')],
                adapter, lambda ep: .5, config, token_penalty=np.nan)
        self.assertEqual(adapter.requests, [])


if __name__ == '__main__':
    unittest.main()
