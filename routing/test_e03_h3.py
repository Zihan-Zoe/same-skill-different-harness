"""Sparse H3 candidate-grid and retraining checks; no frozen modules changed."""
import itertools
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from paper_router.code.e03_learning import (
    action_bases, effective_df, matched_regularization, fit_ridge, run_portfolio,
)
from paper_router.code.e03_h3 import assemble_portfolios, plan_controls, PROTOCOL_PATH
from paper_router.code.e03_inputs import action_id, validate_portfolio
from paper_router.code.pipeline import sha


SKILLS = ('no_skill', 'direct_synthesis', 'skillopt', 'trace2skill')
MODELS = ('Qwen', 'Sonnet 4.6', 'Sonnet 5', 'GPT-5.6')


def assembly_fixture():
    """Three real-shaped parent portfolios sharing one benchmark's tasks."""
    locations = {('SQuAD', task): dict(split=split, canonical_group='SQuAD/' + task)
        for split, tasks in [('train', ('t0', 't1')), ('validation', ('v0', 'v1'))] for task in tasks}

    def record(task, model, harness, skill, budget, repeat):
        action = action_id(model, harness, skill, budget)
        source = '/'.join(('fixture', task, action, str(repeat)))
        return dict(benchmark='SQuAD', task_id=task, **locations['SQuAD', task],
            model=model, model_id=model, harness=harness, skill=skill, budget=budget,
            action=action, repeat=repeat, score=.5, observed_tokens=100., observed_calls=2.,
            skill_sha256=sha(b'' if skill == 'no_skill' else skill.encode()),
            source=source, source_sha256=sha(source.encode()),
            regime='main_Default' if budget == 'Default' else 'sweep_Low_Medium_High')

    parents = []
    for scope in ('qwen_main', 'cross_model_shared_skills', 'qwen_budget'):
        models = MODELS if scope == 'cross_model_shared_skills' else ('Qwen',)
        budgets = ('Low', 'Medium', 'High') if scope == 'qwen_budget' else ('Default',)
        rows = [record(task, model, harness, skill, budget, repeat)
            for (_, task), model, harness, skill, budget, repeat in itertools.product(
                locations, models, ('H1', 'H2'), SKILLS, budgets, (1, 2, 3))]
        manifest = validate_portfolio(rows, locations)
        name = scope + '__SQuAD'
        parents.append(dict(name=name, scope=scope, rows=rows,
            manifest=dict(manifest, name=name, scope=scope)))
    h3 = [record(task, model, 'H3', skill, 'Default', repeat)
        for (_, task), model, skill, repeat in itertools.product(
            locations, MODELS, ('no_skill', 'skillopt'), (1, 2, 3))]
    return parents, h3


def sparse_h3_actions(model_count):
    factors = {}
    for model, harness, skill in itertools.product(
            [f'model-{index}' for index in range(model_count)], ('H1', 'H2', 'H3'), SKILLS):
        if harness == 'H3' and skill not in ('no_skill', 'skillopt'):
            continue
        action = '|'.join((model, harness, skill, 'Default'))
        factors[action] = dict(model=model, harness=harness, skill=skill, budget='Default')
    return sorted(factors), factors


class E03H3Tests(unittest.TestCase):
    def test_assembly_preserves_parent_and_measured_sparse_grids(self):
        parents, h3 = assembly_fixture()
        untouched = copy.deepcopy(parents)
        expanded = assemble_portfolios(parents, h3)
        self.assertEqual(parents, untouched)
        self.assertEqual([len(p['manifest']['actions']) for p in expanded], [10, 40, 24])
        self.assertEqual(expanded[-1]['rows'], parents[-1]['rows'])
        self.assertTrue(all(row['harness'] in ('H1', 'H2') for row in expanded[-1]['rows']))
        for parent, new in zip(parents, expanded):
            self.assertTrue(set(parent['manifest']['actions']).issubset(new['manifest']['actions']))

    def test_assembly_rejects_missing_whole_h3_action_and_repeat(self):
        parents, h3 = assembly_fixture()
        missing_action = [row for row in h3 if not (row['model'] == 'GPT-5.6' and row['skill'] == 'skillopt')]
        with self.assertRaisesRegex(ValueError, 'whole H3 candidate'):
            assemble_portfolios(parents, missing_action)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            assemble_portfolios(parents, h3[:-1])

    def test_assembly_rejects_protected_and_unmeasured_h3_rows(self):
        parents, h3 = assembly_fixture()
        for field, value in [('split', 'test'), ('budget', 'Medium'), ('skill', 'trace2skill')]:
            with self.subTest(field=field):
                changed = copy.deepcopy(h3)
                changed[0][field] = value
                with self.assertRaises(ValueError):
                    assemble_portfolios(parents, changed)
        with self.assertRaisesRegex(ValueError, 'Duplicate H3'):
            assemble_portfolios(parents, h3 + [h3[0]])

    def test_assembly_binds_h3_skill_to_parent_h2_bytes(self):
        parents, h3 = assembly_fixture()
        changed = copy.deepcopy(h3)
        for row in changed:
            if row['model'] == 'Qwen' and row['skill'] == 'skillopt':
                row['skill_sha256'] = sha(b'different skill')
        with self.assertRaisesRegex(ValueError, 'H3 and parent H2 skill bytes differ'):
            assemble_portfolios(parents, changed)

    def test_h3_controls_match_only_exact_default_actions(self):
        parents, h3 = assembly_fixture()
        expanded = assemble_portfolios(parents, h3)
        protocol = json.loads(PROTOCOL_PATH.read_text())
        for portfolio in expanded:
            plans, _ = plan_controls(portfolio, protocol)
            selected = [row for row in plans if row['policy'] in ('no_skill_h3', 'skillopt_h3')]
            self.assertEqual(len(selected), 8 if portfolio['scope'] == 'cross_model_shared_skills' else 2)
            for row in selected:
                if portfolio['scope'] == 'qwen_budget':
                    self.assertEqual(row['status'], 'unavailable')
                    self.assertIsNone(row['action'])
                    self.assertIn('not a sweep budget', row['reason'])
                else:
                    skill = 'no_skill' if row['policy'] == 'no_skill_h3' else 'skillopt'
                    self.assertEqual(row['action'], action_id(row['model'], 'H3', skill, 'Default'))

    def test_expanded_controls_do_not_select_using_validation_or_missing_cost(self):
        parents, h3 = assembly_fixture()
        expanded = assemble_portfolios(parents, h3)[0]
        protocol = json.loads(PROTOCOL_PATH.read_text())
        before, _ = plan_controls(expanded, protocol)
        changed = copy.deepcopy(expanded)
        for row in changed['rows']:
            if row['split'] == 'validation':
                row['score'] = 1. - row['score']
                row['observed_tokens'] = None
        after, _ = plan_controls(changed, protocol)
        self.assertEqual(before, after)
        next(row for row in changed['rows'] if row['split'] == 'train' and row['harness'] == 'H3')['observed_tokens'] = None
        plans, _ = plan_controls(changed, protocol)
        maximum = next(row for row in plans if row['policy'] == 'max_train_observed_tokens_fixed')
        self.assertEqual(maximum['status'], 'unavailable')
        self.assertIsNone(maximum['action'])

    def test_observed_sparse_grids_have_expected_nested_ranks(self):
        for model_count, expected_actions, expected_add, expected_joint in (
                (1, 10, 6, 10), (4, 40, 9, 28)):
            with self.subTest(model_count=model_count):
                actions, factors = sparse_h3_actions(model_count)
                additive, joint = action_bases(actions, factors)
                self.assertEqual(len(actions), expected_actions)
                self.assertEqual(additive.shape, (expected_actions, expected_add))
                self.assertEqual(joint.shape, (expected_actions, expected_joint))
                np.testing.assert_allclose(additive.T @ additive,
                    expected_actions * np.eye(expected_add), atol=1e-11)
                np.testing.assert_allclose(joint.T @ joint,
                    expected_actions * np.eye(expected_joint), atol=1e-11)
                np.testing.assert_allclose(joint[:, :expected_add], additive, atol=1e-12)
                self.assertTrue(all(factors[action]['skill'] in ('no_skill', 'skillopt')
                    for action in actions if factors[action]['harness'] == 'H3'))

    def test_sparse_joint_ridge_satisfies_normal_equations(self):
        actions, factors = sparse_h3_actions(4)
        _, joint = action_bases(actions, factors)
        rng = np.random.default_rng(42)
        x = rng.normal(size=(31, 69))
        y = rng.uniform(size=(31, len(actions)))
        coefficient = fit_ridge(x, y, joint, 10.)
        gradient = x.T @ (x @ coefficient @ joint.T - y) @ joint / len(actions) + 10. * coefficient
        np.testing.assert_allclose(gradient, 0., atol=1e-11)

    def test_sparse_joint_effective_df_matches_train_design_only(self):
        spectrum = np.linalg.svd(np.random.default_rng(42).normal(size=(31, 69)), compute_uv=False) ** 2
        for add_rank, joint_rank in ((6, 10), (9, 28)):
            penalty = matched_regularization(spectrum, add_rank, joint_rank, 10.)
            self.assertGreater(penalty, 10.)
            self.assertAlmostEqual(effective_df(spectrum, add_rank, 10.),
                effective_df(spectrum, joint_rank, penalty), places=10)

    @staticmethod
    def toy_rows():
        actions, factors = sparse_h3_actions(1)
        rows, bank = [], {}
        for split, ids in [('train', range(6)), ('validation', range(6, 9))]:
            for index in ids:
                task = f'task-{index}'
                bank['Toy H3', task] = 'An ordinary synthetic request.'
                for action, repeat in itertools.product(actions, (1, 2, 3)):
                    factors_for_action = factors[action]
                    h3_skillopt = factors_for_action['harness'] == 'H3' and factors_for_action['skill'] == 'skillopt'
                    rows.append(dict(benchmark='Toy H3', task_id=task, canonical_group=task,
                        split=split, action=action, repeat=repeat, **factors_for_action,
                        score=1. if h3_skillopt else .25 if factors_for_action['harness'] == 'H2' else 0.))
        return rows, bank

    def test_expanded_candidate_retraining_can_select_h3_without_inventing_cells(self):
        rows, bank = self.toy_rows()
        with tempfile.TemporaryDirectory() as tmp:
            original = run_portfolio('old', [row for row in rows if row['harness'] != 'H3'], bank, Path(tmp) / 'old')
            expanded = run_portfolio('expanded', rows, bank, Path(tmp) / 'expanded')
            original_summary = {row['policy']: row for row in original['summary_rows']}
            expanded_summary = {row['policy']: row for row in expanded['summary_rows']}
            self.assertEqual(original_summary['best_fixed']['quality'], .25)
            self.assertEqual(expanded_summary['best_fixed']['quality'], 1.)
            self.assertIn('|H3|skillopt|', expanded_summary['best_fixed']['fixed_action'])
            artifact = json.loads(Path(expanded['paired_path']).read_text())
            self.assertEqual(len(artifact['actions']), 10)
            self.assertFalse(any('|H3|direct_synthesis|' in action or '|H3|trace2skill|' in action
                for action in artifact['actions']))
            for choices in artifact['selected_actions'].values():
                if choices is not None:
                    self.assertTrue(set(choices).issubset(artifact['actions']))
            # A genuinely missing measured execution cannot be repaired by the
            # sparse action representation or by an imputed score.
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                run_portfolio('missing', rows[:-1], bank, Path(tmp) / 'missing')


if __name__ == '__main__':
    unittest.main()
