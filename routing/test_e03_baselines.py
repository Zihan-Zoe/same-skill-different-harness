"""Isolation and named-recipe tests for the separate E03 baseline supplement."""
import copy
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from paper_router.code.e03_baselines import (
    PROTOCOL_PATH, MAX_POLICY, plan_baselines, evaluate_baseline,
    compare_saved_policies, parent_results_snapshot, assert_parent_unchanged,
    selected_source_manifest,
)
from paper_router.code.pipeline import sha


PROTOCOL = json.loads(PROTOCOL_PATH.read_text())


def portfolio(scope='qwen_budget'):
    budgets = ('Low', 'Medium', 'High') if scope == 'qwen_budget' else ('Default',)
    models = ('Qwen', 'Sonnet 5') if scope == 'cross_model_shared_skills' else ('Qwen',)
    rows = []
    for split, tasks in [('train', ('t0', 't1')), ('validation', ('v0', 'v1'))]:
        for task, model, harness, skill, budget, repeat in itertools.product(
            tasks, models, ('H1', 'H2'), ('no_skill', 'skillopt'), budgets, (1, 2, 3)):
            action = '|'.join((model, harness, skill, budget))
            source = f'fixture/{split}/{task}/{action}/{repeat}'
            tokens = {'Default': 20., 'Low': 10., 'Medium': 20., 'High': 30.}[budget]
            tokens += 2 * (harness == 'H2') + (skill == 'skillopt')
            rows.append(dict(benchmark='Toy', task_id=task, canonical_group='Toy/' + task,
                split=split, action=action, model=model, harness=harness, skill=skill,
                budget=budget, repeat=repeat, skill_sha256=sha(skill.encode()),
                source=source, source_sha256=sha(source.encode()),
                score=float(harness == 'H2' and skill == 'skillopt' and task[-1] == '0'),
                observed_tokens=tokens, observed_calls=float(1 + (harness == 'H2'))))
    return dict(name=scope + '__Toy', scope=scope, rows=rows)


class E03BaselineTests(unittest.TestCase):
    def test_exact_named_recipes_and_per_model_controls(self):
        p = portfolio('cross_model_shared_skills')
        plans, _ = plan_baselines(p, PROTOCOL)
        for policy, harness, skill in [('simple_fixed', 'H1', 'no_skill'), ('always_hybrid', 'H2', 'skillopt')]:
            chosen = [row for row in plans if row['policy'] == policy]
            self.assertEqual({row['model'] for row in chosen}, {'Qwen', 'Sonnet 5'})
            for row in chosen:
                self.assertEqual(row['status'], 'available')
                self.assertEqual(row['action'], '|'.join((row['model'], harness, skill, 'Default')))
        for row in plans:
            if row['policy'] in ('simple_fixed_low_budget', 'always_hybrid_max_budget'):
                self.assertEqual(row['status'], 'unavailable')
                self.assertIsNone(row['action'])
                self.assertIn('not an alias', row['reason'])

    def test_sweep_primary_budgets_and_high_sensitivity(self):
        plans, _ = plan_baselines(portfolio(), PROTOCOL)
        actions = {row['policy']: row['action'] for row in plans}
        self.assertEqual(actions['simple_fixed'], 'Qwen|H1|no_skill|Medium')
        self.assertEqual(actions['simple_fixed_low_budget'], 'Qwen|H1|no_skill|Low')
        self.assertEqual(actions['always_hybrid'], 'Qwen|H2|skillopt|Medium')
        self.assertEqual(actions['always_hybrid_max_budget'], 'Qwen|H2|skillopt|High')

    def test_validation_labels_and_resources_cannot_change_selection(self):
        original = portfolio()
        changed = copy.deepcopy(original)
        for row in changed['rows']:
            if row['split'] == 'validation':
                row['score'] = 1. - row['score']
                row['observed_tokens'] = 1e12 if row['harness'] == 'H1' else None
                row['observed_calls'] = None
        first, _ = plan_baselines(original, PROTOCOL)
        second, _ = plan_baselines(changed, PROTOCOL)
        self.assertEqual(first, second)
        self.assertEqual(selected_source_manifest(first, {original['name']: original}),
            selected_source_manifest(second, {changed['name']: changed}))

    def test_missing_any_train_token_blocks_global_max_without_calls_fallback(self):
        p = portfolio()
        p['rows'][0]['observed_tokens'] = None
        self.assertTrue(all(row['observed_calls'] is not None for row in p['rows']))
        plans, _ = plan_baselines(p, PROTOCOL)
        maximum = next(row for row in plans if row['policy'] == MAX_POLICY)
        self.assertEqual(maximum['status'], 'unavailable')
        self.assertIsNone(maximum['action'])
        self.assertEqual(maximum['selector_training_missing_token_records'], 1)
        self.assertIn('no fallback', maximum['reason'])
        self.assertTrue(all(row['status'] == 'available' for row in plans if row['policy'] != MAX_POLICY))

    def test_max_train_proxy_selects_one_fixed_action_with_lexical_ties(self):
        p = portfolio()
        for row in p['rows']:
            if row['split'] == 'train':
                row['observed_tokens'] = 100 + (1e-13 if row['budget'] == 'Medium' else 0)
        plans, _ = plan_baselines(p, PROTOCOL)
        maximum = next(row for row in plans if row['policy'] == MAX_POLICY)
        self.assertEqual(maximum['action'], min(row['action'] for row in p['rows']))
        self.assertEqual(maximum['model'], 'Qwen')

    def test_protected_tasks_and_missing_repeat_rejected(self):
        p = portfolio()
        p['rows'][0]['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'Protected test'):
            plan_baselines(p, PROTOCOL)
        p = portfolio()
        p['rows'].pop()
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            plan_baselines(p, PROTOCOL)

    def test_missing_recipe_is_not_synthesized(self):
        p = portfolio('cross_model_shared_skills')
        p['rows'] = [row for row in p['rows'] if row['skill'] == 'no_skill']
        plans, _ = plan_baselines(p, PROTOCOL)
        for row in plans:
            if row['policy'] == 'always_hybrid':
                self.assertEqual(row['status'], 'unavailable')
                self.assertIn('absent', row['reason'])

    def test_missing_val_resource_retains_every_quality_task(self):
        p = portfolio()
        target = 'Qwen|H2|skillopt|Medium'
        for row in p['rows']:
            if row['split'] == 'validation' and row['task_id'] == 'v0' and row['action'] == target and row['repeat'] == 1:
                row['observed_tokens'] = None
        plans, structure = plan_baselines(p, PROTOCOL)
        plan = next(row for row in plans if row['policy'] == 'always_hybrid')
        summary, paired = evaluate_baseline(plan, structure, PROTOCOL)
        self.assertEqual(summary['quality'], .5)
        self.assertEqual(summary['validation_tasks'], 2)
        self.assertIsNone(summary['validation_observed_tokens'])
        self.assertEqual(summary['validation_observed_tokens_missing_records'], 1)
        self.assertEqual(summary['validation_observed_tokens_missing_tasks'], 1)
        self.assertEqual(len(paired['quality_per_task']['validation']), 2)
        self.assertIsNotNone(summary['validation_observed_calls'])

    def test_existing_policy_comparison_uses_same_candidates_and_saved_vectors(self):
        p = portfolio()
        plans, structure = plan_baselines(p, PROTOCOL)
        plan = next(row for row in plans if row['policy'] == 'simple_fixed')
        _, fixed = evaluate_baseline(plan, structure, PROTOCOL)
        saved = dict(validation_tasks=structure['tasks']['validation'],
            canonical_groups=structure['groups']['validation'], actions=sorted(structure['actions']),
            observed_quality_per_task={policy: [1., 0.] for policy in PROTOCOL['paired_comparisons']})
        comparisons = compare_saved_policies(plan, structure, fixed, saved, PROTOCOL)
        self.assertEqual(len(comparisons), 4)
        self.assertTrue(all(row['quality_delta_pp'] == 50. for row in comparisons))
        saved['actions'].pop()
        with self.assertRaisesRegex(ValueError, 'candidate space differs'):
            compare_saved_policies(plan, structure, fixed, saved, PROTOCOL)

    def test_parent_file_guard_ignores_new_supplement_and_detects_original_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / 'E03' / 'summary.json'
            original.parent.mkdir()
            original.write_text('original')
            before = parent_results_snapshot(root)
            new = root / 'E03' / 'baselines' / 'summary.json'
            new.parent.mkdir()
            new.write_text('supplement')
            self.assertTrue(assert_parent_unchanged(before, root)['parent_results_unchanged'])
            original.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'Parent E00–E03 results changed'):
                assert_parent_unchanged(before, root)


if __name__ == '__main__':
    unittest.main()
