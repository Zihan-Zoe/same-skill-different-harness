"""E05 restart accounting, repeat independence and frozen deployment checks."""
from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from paper_router.code import e05, single_probe_router
from paper_router.code.e05_features import (
    RESOURCE_FEATURES, TELEMETRY_FEATURES, VISIBLE_FIELDS,
    feature_registry, features_from_visible,
)
from paper_router.code.e05_inputs import (
    build_states, execution_values, gate_states, shuffled_features, task_means,
)
from paper_router.code.e05_learning import fit_bundle, task_weights
from paper_router.code.test_e04_pipeline import ROSTER, synthetic_portfolio


def visible_probe(text='A generated answer', tokens=40):
    view = dict.fromkeys(VISIBLE_FIELDS)
    view.update(schema_version=1, benchmark='SimpleQA', assistant_texts=[text],
        final_output=text, returned_calls=1,
        target_usage=[dict(prompt_tokens=tokens-5, completion_tokens=5)])
    return view


def fixture():
    portfolio, original_bank = synthetic_portfolio()
    portfolio['name'] = 'qwen_main__SimpleQA'
    portfolio['manifest']['benchmark'] = 'SimpleQA'
    bank = {('SimpleQA', task): text for (_, task), text in original_bank.items()}
    probes, probe_rows = {}, {}
    for row in portfolio['rows']:
        row.update(benchmark='SimpleQA', regime='main_Default',
            source=f"synthetic/{row['task_id']}/{row['action']}/{row['repeat']}.json",
            source_sha256='synthetic-sha')
        if row['action'] == 'Qwen|H1|no_skill|Default':
            key = ('SimpleQA', row['task_id'], row['repeat'])
            visible = visible_probe('answer ' * row['repeat'], row['observed_tokens'])
            probes[key] = dict(benchmark='SimpleQA', task_id=row['task_id'], repeat=row['repeat'],
                visible=visible, **features_from_visible(visible))
            probe_rows[key] = row
    return portfolio, bank, probes, probe_rows


def states(split='validation'):
    p, bank, probes, rows = fixture()
    state = build_states(p, bank, probes, rows, split, RESOURCE_FEATURES, TELEMETRY_FEATURES)
    return p, state


def prediction_bundle():
    p, train = states('train')
    sets = dict(task_only=list(range(69)), text_resource=list(range(74)),
        text_resource_telemetry=list(range(89)))
    settings = dict(cv_folds=3, kernel_lambdas=[10], rule_min_leaf_tasks=2)
    probe, _ = fit_bundle(train, settings, sets)
    gate_train = gate_states(train, p)
    gate, _ = fit_bundle(gate_train, settings, sets)
    return dict(portfolio=p['name'], benchmark='SimpleQA', probe=probe, gate=gate,
        gate_restart_action=gate_train['restart_action'], resource_keys=list(RESOURCE_FEATURES),
        telemetry_keys=list(TELEMETRY_FEATURES), probe_config=dict(model='Qwen', harness='H1', skill='no_skill', budget='Default'),
        action_catalog={a: dict(action=a, execution_mode='restart') for a in train['actions']})


class RepeatIndependenceTests(unittest.TestCase):
    def test_restart_labels_use_only_other_two_repeats_and_preserve_task_mean(self):
        p, bank, probes, rows = fixture()
        state = build_states(p, bank, probes, rows, 'validation', RESOURCE_FEATURES, TELEMETRY_FEATURES)
        lookup = {(r['task_id'], r['action'], r['repeat']): r for r in p['rows']}
        for i, (task, repeat) in enumerate(zip(state['task_ids'], state['repeats'])):
            held = [r for r in (1, 2, 3) if r != repeat]
            for j, action in enumerate(state['actions']):
                self.assertEqual(state['quality'][i, j], np.mean([lookup[task, action, r]['score'] for r in held]))
                self.assertEqual(state['tokens'][i, j], np.mean([lookup[task, action, r]['observed_tokens'] for r in held]))
            self.assertEqual(state['sources'][i]['restart_repeats'], held)
        np.testing.assert_allclose(task_means(state['quality'], state), state['base']['quality'])
        np.testing.assert_allclose(task_weights(state['task_ids']), np.full(12, 1/3))

    def test_changing_probe_score_cannot_change_its_restart_labels_or_features(self):
        p, bank, probes, rows = fixture()
        original = build_states(p, bank, probes, rows, 'validation', RESOURCE_FEATURES, TELEMETRY_FEATURES)
        row = rows['SimpleQA', 'validation-00', 1]
        row['score'] = 1 - row['score']
        changed = build_states(p, bank, probes, rows, 'validation', RESOURCE_FEATURES, TELEMETRY_FEATURES)
        np.testing.assert_array_equal(original['features'], changed['features'])
        np.testing.assert_array_equal(original['quality'][0], changed['quality'][0])
        self.assertNotEqual(original['probe_quality'][0], changed['probe_quality'][0])

    def test_missing_restart_cost_is_not_imputed_or_used_as_failure_quality(self):
        p, bank, probes, rows = fixture()
        original = build_states(p, bank, probes, rows, 'validation', RESOURCE_FEATURES, TELEMETRY_FEATURES)
        action = p['manifest']['actions'][0]
        row = next(r for r in p['rows'] if r['task_id']=='validation-00' and r['action']==action and r['repeat']==2)
        row['observed_tokens'] = None
        changed = build_states(p, bank, probes, rows, 'validation', RESOURCE_FEATURES, TELEMETRY_FEATURES)
        np.testing.assert_array_equal(original['quality'], changed['quality'])
        self.assertTrue(np.isnan(changed['tokens'][0, 0]))
        self.assertTrue(np.isfinite(changed['tokens'][1, 0]))
        self.assertTrue(np.isnan(changed['tokens'][2, 0]))

    def test_shuffling_moves_only_single_probe_extras_within_repeat(self):
        _, state = states()
        shuffled, mapping = shuffled_features(state, 42)
        np.testing.assert_array_equal(shuffled[:, :69], state['features'][:, :69])
        for recipient, source in mapping:
            self.assertEqual(state['repeats'][recipient], state['repeats'][source])
            np.testing.assert_array_equal(shuffled[recipient, 69:], state['features'][source, 69:])
        changed = dict(state, quality=np.zeros_like(state['quality']), probe_quality=np.zeros_like(state['probe_quality']))
        again, other_mapping = shuffled_features(changed, 42)
        np.testing.assert_array_equal(again, shuffled)
        self.assertEqual(mapping, other_mapping)


class CostAccountingTests(unittest.TestCase):
    def summary(self, spec, state, train):
        tasks = state['unique_tasks']
        weights = np.full((2, len(tasks)), 1/len(tasks))
        return e05.summarize(spec, state, train, {}, tasks, weights)[0]

    def test_direct_control_pays_no_probe_but_has_matched_protocol_cost(self):
        _, val = states(); _, train = states('train')
        spec = dict(policy='fixed', status='available', choices=[0]*len(val['task_ids']),
            train_choices=[0]*len(train['task_ids']), weights=None, uses_probe=False)
        direct = self.summary(spec, val, train)
        probing = self.summary(dict(spec, uses_probe=True, cost_mode='probe_then_restart'), val, train)
        probe_cost = float(task_means(val['probe_tokens'], val).mean())
        execution = float(task_means(val['tokens'][:, 0], val).mean())
        self.assertAlmostEqual(direct['observed_tokens'], execution)
        self.assertEqual(direct['probe_tokens'], 0)
        self.assertAlmostEqual(probing['observed_tokens'], execution+probe_cost)
        self.assertAlmostEqual(direct['probe_protocol_total_tokens'], probing['observed_tokens'])
        self.assertAlmostEqual(direct['quality'], probing['quality'])

    def test_gate_keep_pays_only_probe_and_restart_pays_fresh_execution(self):
        p, val = states(); _, train = states('train')
        val, train = gate_states(val, p), gate_states(train, p)
        probe_cost = float(task_means(val['probe_tokens'], val).mean())
        for choice in (0, 1):
            spec = dict(policy='gate', status='available', choices=[choice]*len(val['task_ids']),
                train_choices=[choice]*len(train['task_ids']), weights=None, uses_probe=True)
            summary = self.summary(spec, val, train)
            self.assertAlmostEqual(summary['observed_tokens'], probe_cost+float(task_means(val['tokens'][:, choice], val).mean()))
            if choice == 0:
                self.assertEqual(summary['execution_tokens'], 0)
                self.assertAlmostEqual(summary['quality'], float(task_means(val['probe_quality'], val).mean()))

    def test_missing_probe_cost_preserves_quality_and_disables_full_resource_claim(self):
        _, val = states(); _, train = states('train')
        spec = dict(policy='router', status='available', choices=[0]*len(val['task_ids']),
            train_choices=[0]*len(train['task_ids']), weights=None, uses_probe=True)
        original = self.summary(spec, val, train)
        val['probe_tokens'][0] = np.nan
        missing = self.summary(spec, val, train)
        self.assertEqual(original['quality'], missing['quality'])
        self.assertIsNone(missing['observed_tokens'])
        self.assertFalse(missing['resource_frontier_eligible'])

    def test_random_mixture_propagates_only_costs_in_its_support(self):
        matrix = np.asarray([[2, np.nan], [3, 9]])
        np.testing.assert_array_equal(execution_values(matrix, dict(weights=[1, 0])), [2, 3])
        self.assertTrue(np.isnan(execution_values(matrix, dict(weights=[.5, .5]))[0]))


class DeploymentTests(unittest.TestCase):
    def test_new_single_visible_probe_routes_and_rejects_hidden_fields(self):
        bundle = prediction_bundle(); visible = visible_probe()
        before = json.dumps(bundle, sort_keys=True, allow_nan=False)
        for mode in ('restart', 'gate'):
            result = single_probe_router.route(bundle, 'A previously unseen legal question', visible, mode)
            self.assertEqual(result['observations_used'], 1)
            self.assertEqual(result['target_calls'], 0)
            self.assertIn(result['decision'], ('restart', 'keep_current'))
            if result['decision'] == 'restart':
                self.assertIn(result['selected_action']['action'], bundle['action_catalog'])
        with self.assertRaisesRegex(ValueError, 'extra fields'):
            single_probe_router.route(bundle, 'task text', dict(visible, score=1))
        with self.assertRaises(ValueError):
            single_probe_router.route(bundle, 'task text', dict(visible, benchmark='other'))
        self.assertEqual(before, json.dumps(bundle, sort_keys=True, allow_nan=False))

    def test_actual_cli_reads_only_visible_payload_and_verifies_frozen_model(self):
        bundle = prediction_bundle()
        with tempfile.TemporaryDirectory(prefix='.e05-cli-test-', dir=e05.RESULTS_DIR) as tmp:
            root = Path(tmp); model = root/'model.json'; probe = root/'probe.json'
            model.write_text(json.dumps(bundle, allow_nan=False))
            probe.write_text(json.dumps(dict(visible=visible_probe(), score='forbidden wrapper label')))
            manifest = dict(models=[dict(portfolio=bundle['portfolio'], model_path=str(model.relative_to(e05.ROOT)),
                sha256=e05.sha(model.read_bytes()))])
            (root/'fit_manifest.json').write_text(json.dumps(manifest))
            argv = ['single_probe_router', '--results', str(root), '--portfolio', bundle['portfolio'],
                '--probe-json', str(probe), '--text', 'new task input']
            with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()) as output:
                single_probe_router.main()
            self.assertEqual(json.loads(output.getvalue())['observations_used'], 1)
            model.write_text(model.read_text()+'\n')
            with patch.object(sys, 'argv', argv), self.assertRaisesRegex(ValueError, 'SHA mismatch'):
                single_probe_router.main()


class OrchestrationTests(unittest.TestCase):
    def test_complete_mini_run_freezes_all_choices_before_evaluation_and_keeps_14_rows(self):
        p, bank, probes, probe_rows = fixture()
        protocol = dict(version='synthetic-e05-test', date='synthetic', expected_portfolios=1,
            expected_probe_records=len(probe_rows), probe=dict(model='Qwen', harness='H1', skill='no_skill', budget='Default'),
            settings=dict(hash_dimensions=64, ridge_lambda=10., tie_atol=1e-12, seed=42, cv_folds=3,
                kernel_lambdas=[10.], bootstrap_samples=30, bootstrap_seed=42, repeats=[1, 2, 3]))
        catalog = {a: dict(action=a, skill_artifact_status='verified') for a in p['manifest']['actions']}
        real_read, real_fit_probe, real_fit_text, real_evaluate = e05.read, e05.fit_probe, e05.fit_text, e05.evaluate
        stages = []
        with tempfile.TemporaryDirectory(prefix='.e05-pipeline-test-', dir=e05.RESULTS_DIR) as tmp:
            dest = Path(tmp)
            def read(path):
                return protocol if Path(path)==e05.CODE_DIR/'e05_protocol.json' else real_read(path)
            def fit_probe(train, *args):
                self.assertTrue(all(t.startswith('train-') for t in train['task_ids']))
                self.assertFalse((dest/'selection_manifest.json').exists())
                stages.append('fit')
                return real_fit_probe(train, *args)
            def fit_text(train, *args):
                self.assertTrue(all(t.startswith('train-') for t in train['tasks']))
                self.assertFalse((dest/'selection_manifest.json').exists())
                stages.append('fit')
                return real_fit_text(train, *args)
            def evaluate(*args, **kwargs):
                self.assertTrue((dest/'fit_manifest.json').is_file())
                manifest = real_read(dest/'selection_manifest.json')
                self.assertTrue(manifest['frozen_before_scoring'])
                for frozen in manifest['selections']:
                    path = e05.ROOT/frozen['path']
                    self.assertEqual(e05.sha(path.read_bytes()), frozen['sha256'])
                stages.append('evaluate')
                return real_evaluate(*args, **kwargs)
            with patch.object(e05, 'DEST', dest), patch.object(e05, 'read', side_effect=read),\
                patch.object(e05, 'historical_snapshot', return_value={'old': 'unchanged'}),\
                patch.object(e05, 'load_inputs', return_value=([p], bank, {}, {})),\
                patch.object(e05, 'read_gz', return_value=p['rows']),\
                patch.object(e05, 'extract_probes', return_value=(probes, {}, feature_registry())),\
                patch.object(e05, 'candidate_catalog', return_value=catalog),\
                patch.object(e05, 'fit_probe', side_effect=fit_probe),\
                patch.object(e05, 'fit_text', side_effect=fit_text),\
                patch.object(e05, 'evaluate', side_effect=evaluate),\
                patch.dict(os.environ, {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}),\
                contextlib.redirect_stdout(io.StringIO()):
                e05.run()
            self.assertEqual(stages, ['fit', 'fit', 'fit', 'evaluate', 'evaluate'])
            summary = real_read(dest/'summary.json')
            self.assertTrue(summary['parent_results_unchanged'])
            self.assertEqual(summary['required_availability_rows'], 14)
            with (dest/'availability.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({r['policy'] for r in rows}, {r['id'] for r in ROSTER['strategies']})
            self.assertEqual(summary['target_calls'], 0)
            self.assertEqual(summary['gpu_count'], 0)


if __name__ == '__main__':
    unittest.main()
