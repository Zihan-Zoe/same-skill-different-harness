"""E06 evidence lineage, subset weighting, and resource-contract tests."""
import copy
from itertools import permutations
import unittest

import numpy as np

from paper_router.code.e05_features import RESOURCE_FEATURES, TELEMETRY_FEATURES
from paper_router.code.e06_inputs import (
    PROBE_ACTION, SUBSETS, build_evidence_states, evidence_features, feature_schema,
    prefix_views,
)
from paper_router.code.e06_learning import fit_scaling_bundle, select_scaling_actions
from paper_router.code.e04_baselines import plan_fixed
from paper_router.code.paths import CODE_DIR
from paper_router.code.pipeline import read


def fixture(task_count=8):
    actions = ['Qwen|H1|skillopt|Default', 'Qwen|H2|skillopt|Default', 'Qwen|H3|no_skill|Default']
    benchmark = 'SimpleQA'
    factors = {a: dict(zip(('model', 'harness', 'skill', 'budget'), a.split('|'))) for a in actions}
    rows, texts, probes, probe_rows = [], {}, {}, {}
    for i in range(task_count):
        task = f'task{i:03d}'
        texts[benchmark, task] = f'Visible question number {i} about mathematics?'
        for repeat in (1, 2, 3):
            resources = {name: float(i + repeat + 1) for name in RESOURCE_FEATURES}
            resources['total_tokens'] = float(10 * repeat + i)
            telemetry = {name: float((i + repeat) % 2) for name in TELEMETRY_FEATURES}
            probes[benchmark, task, repeat] = dict(resource_features=resources,
                telemetry_features=telemetry, rule_flag=False, score=999, grade='POISON')
            probe_rows[benchmark, task, repeat] = dict(action=PROBE_ACTION, split='train',
                canonical_group=f'group{i//2}', source=f'probe/{task}/{repeat}.json',
                source_sha256=f'probe-hash-{i}-{repeat}', observed_tokens=resources['total_tokens'],
                observed_calls=resources['returned_calls'], score=(i + repeat) % 2)
            for j, action in enumerate(actions):
                rows.append(dict(task_id=task, action=action, repeat=repeat,
                    split='train', canonical_group=f'group{i//2}',
                    score=((i + repeat + j) % 3) / 2,
                    observed_tokens=float(100 + repeat + j), observed_calls=float(j + 1),
                    source=f'restart/{task}/{action}/{repeat}.json'))
    portfolio = dict(name='synthetic', scope='qwen_main', rows=rows,
        manifest=dict(benchmark=benchmark, actions=actions, action_factors=factors))
    return portfolio, texts, probes, probe_rows


class E06InputsTest(unittest.TestCase):
    def test_eight_unique_subsets_and_constant_restart_labels(self):
        state = build_evidence_states(*fixture(), 'train')
        self.assertEqual(state['features'].shape, (64, 135))
        for i, task in enumerate(state['unique_tasks']):
            inds = np.flatnonzero(np.asarray(state['task_ids']) == task)
            self.assertEqual({tuple(state['subsets'][j]) for j in inds}, set(SUBSETS))
            self.assertEqual(sorted(state['k'][inds]), [0, 1, 1, 1, 2, 2, 2, 3])
            np.testing.assert_allclose(state['quality'][inds], np.tile(state['base']['quality'][i], (8, 1)))
            for index in inds:
                self.assertEqual(state['sources'][index]['final_repeats'], [1, 2, 3])
                self.assertTrue(state['sources'][index]['final_configuration_differs_from_probe'])

    def test_six_nested_prefix_orders_are_repeated_observations(self):
        state = build_evidence_states(*fixture(), 'train')
        views = prefix_views(state)
        for k, view in views.items():
            self.assertEqual(len(view['task_ids']), 48)
            for task in view['unique_tasks']:
                indices = [i for i, t in enumerate(view['task_ids']) if t == task]
                self.assertEqual({tuple(view['permutations'][i]) for i in indices}, set(permutations((1, 2, 3))))
                for i in indices:
                    self.assertEqual(view['subsets'][i], sorted(view['permutations'][i][:k]))
                unique = {tuple(view['subsets'][i]) for i in indices}
                self.assertEqual(len(unique), [1, 3, 3, 1][k])
        for i in range(len(views[0]['task_ids'])):
            for k in range(3):
                self.assertTrue(set(views[k]['subsets'][i]) <= set(views[k+1]['subsets'][i]))

    def test_probe_configuration_cannot_be_a_restart_action(self):
        portfolio, text, probes, sources = fixture()
        portfolio['manifest']['actions'].append(PROBE_ACTION)
        portfolio['manifest']['actions'].sort()
        portfolio['manifest']['action_factors'][PROBE_ACTION] = dict(model='Qwen', harness='H1', skill='no_skill', budget='Default')
        for (benchmark, task, repeat), record in sources.items():
            portfolio['rows'].append(dict(record, task_id=task, repeat=repeat))
        with self.assertRaisesRegex(ValueError, 'Remove the exact'):
            build_evidence_states(portfolio, text, probes, sources, 'train')

    def test_score_and_other_labels_cannot_change_aggregated_features(self):
        args = fixture()
        before = build_evidence_states(*args, 'train')
        changed = copy.deepcopy(args)
        for record in changed[0]['rows']:
            record['score'] = 1 - record['score']
        for record in changed[2].values():
            record.update(score=-999, correct_answer='HIDDEN', evaluator={'success': True}, grade='CORRECT')
        for record in changed[3].values():
            record['score'] = 1 - record['score']
        after = build_evidence_states(*changed, 'train')
        np.testing.assert_allclose(before['features'], after['features'], equal_nan=True)
        np.testing.assert_allclose(after['quality'], 1 - before['quality'])

    def test_unselected_repeat_and_subset_order_do_not_affect_features(self):
        _, text, probes, _ = fixture()
        task = 'task000'
        one = evidence_features(text['SimpleQA', task], [probes['SimpleQA', task, 1]])
        probes['SimpleQA', task, 3]['resource_features']['total_tokens'] = 9999999
        np.testing.assert_allclose(one, evidence_features(text['SimpleQA', task], [probes['SimpleQA', task, 1]]), equal_nan=True)
        selected = [probes['SimpleQA', task, i] for i in (1, 2)]
        np.testing.assert_allclose(evidence_features(text['SimpleQA', task], selected),
                                  evidence_features(text['SimpleQA', task], list(reversed(selected))), equal_nan=True)

    def test_only_k0_cost_is_true_zero_missing_measurements_propagate(self):
        portfolio, text, probes, sources = fixture()
        probes['SimpleQA', 'task000', 2]['resource_features']['total_tokens'] = None
        sources['SimpleQA', 'task000', 2]['observed_tokens'] = None
        state = build_evidence_states(portfolio, text, probes, sources, 'train')
        total_feature = state['feature_names'].index('resource.total_tokens.log1p_sum')
        availability = state['feature_names'].index('resource.total_tokens.availability')
        for i in range(8):
            subset = state['subsets'][i]
            if not subset:
                self.assertEqual(state['probe_tokens'][i], 0)
                self.assertEqual(state['features'][i, total_feature], 0)
                self.assertEqual(state['features'][i, availability], 0)
            elif 2 in subset:
                self.assertTrue(np.isnan(state['probe_tokens'][i]))
                self.assertTrue(np.isnan(state['features'][i, total_feature]))
                self.assertAlmostEqual(state['features'][i, availability], (len(subset) - 1) / len(subset))
            else:
                self.assertGreater(state['probe_tokens'][i], 0)

    def test_four_or_invalid_probe_feature_values_are_rejected(self):
        _, text, probes, _ = fixture()
        values = [probes['SimpleQA', 'task000', 1]]
        with self.assertRaises(ValueError):
            evidence_features(text['SimpleQA', 'task000'], values * 4)
        for invalid in (-1, np.inf, np.nan, True, '10'):
            bad = copy.deepcopy(values)
            bad[0]['resource_features']['total_tokens'] = invalid
            with self.assertRaises(ValueError):
                evidence_features(text['SimpleQA', 'task000'], bad)

    def test_schema_contains_only_declared_e05_resource_and_telemetry_sources(self):
        schema = feature_schema()
        self.assertEqual(schema['resource_keys'], list(RESOURCE_FEATURES))
        self.assertEqual(schema['telemetry_keys'], list(TELEMETRY_FEATURES))
        self.assertEqual(schema['dimensions'], 135)
        for key in schema['feature_names']:
            self.assertFalse(any(forbidden in key.lower() for forbidden in ('gold', 'score', 'correct', 'outcome', 'grader')))

    def test_removed_simple_fixed_recipe_stays_unavailable_without_budget_alias(self):
        state = build_evidence_states(*fixture(), 'train')
        definitions = plan_fixed(state['base'], 'qwen_main',
            read(CODE_DIR / 'comparison_strategies_v2.json'), 1e-12)
        for policy in ('simple_fixed', 'simple_fixed_low_budget', 'always_hybrid_max_budget'):
            rows = [row for row in definitions if row['policy'] == policy]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['status'], 'unavailable')
        best = next(row for row in definitions if row['policy'] == 'best_fixed')
        self.assertEqual(best['status'], 'available')

    def test_any_unknown_candidate_cost_disables_max_token_control(self):
        state = build_evidence_states(*fixture(), 'train')
        state['base']['tokens'][0, 0] = np.nan
        definitions = plan_fixed(state['base'], 'qwen_main',
            read(CODE_DIR / 'comparison_strategies_v2.json'), 1e-12)
        maximum = next(row for row in definitions if row['policy'] == 'max_train_observed_tokens_fixed')
        self.assertEqual(maximum['status'], 'unavailable')
        quality = next(row for row in definitions if row['policy'] == 'best_fixed')
        self.assertEqual(quality['status'], 'available')


class E06WeightingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = build_evidence_states(*fixture(), 'train')
        cls.bundle, cls.tuning = fit_scaling_bundle(cls.state,
            dict(cv_folds=2, kernel_lambdas=[1.0]))

    def test_shared_each_task_each_k_equal_weight(self):
        shared = self.bundle['shared']
        weights = np.asarray(shared['sample_weights'])
        np.testing.assert_allclose(self.bundle['shared_k_training_weights'], [.25] * 4)
        for task in self.state['unique_tasks']:
            task_mask = np.asarray(self.state['task_ids']) == task
            self.assertAlmostEqual(weights[task_mask].sum(), 1)
            for k in range(4):
                selected = task_mask & (self.state['k'] == k)
                self.assertAlmostEqual(weights[selected].sum(), .25)
        model_weights = shared['policies']['evidence']['model']['sample_weights']
        np.testing.assert_allclose(model_weights, weights)

    def test_shared_fold_assignment_keeps_all_task_and_group_siblings_together(self):
        folds = np.asarray(self.bundle['shared']['fold_assignment'])
        for name in ('task_ids', 'groups'):
            identities = np.asarray(self.state[name])
            for identity in set(identities):
                self.assertEqual(len(set(folds[identities == identity])), 1)
        for k, model in self.bundle['per_k'].items():
            rows = np.flatnonzero(self.state['k'] == int(k))
            folds = np.asarray(model['fold_assignment'])
            for group in set(self.state['groups']):
                indices = [i for i, row in enumerate(rows) if self.state['groups'][row] == group]
                self.assertEqual(len(set(folds[indices])), 1)

    def test_shared_fit_frozen_for_all_k_and_serialized_predictions_repeat(self):
        import json
        restored = json.loads(json.dumps(self.bundle, allow_nan=False))
        for k, view in prefix_views(self.state).items():
            for policy in ('shared', 'per_k'):
                expected = select_scaling_actions(self.bundle, view['features'], k=k, policy=policy)
                actual = select_scaling_actions(restored, view['features'], k=k, policy=policy)
                np.testing.assert_array_equal(actual, expected)
                self.assertTrue(set(actual) <= set(range(len(view['actions']))))


if __name__ == '__main__':
    unittest.main()
