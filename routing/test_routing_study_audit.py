"""Independent safety/behavior checks for H5 and whole-document retrieval.

Synthetic inputs only: these tests never open experiment outcomes or make calls.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from paper_router.code import h5_online_bandit as bandit
from paper_router.code import h2_high_skill_retrieval as retrieval
from paper_router.code.e05_features import sanitize_probe, features_from_visible


class H5Audit(unittest.TestCase):
    def test_one_reward_only_changes_the_selected_arm(self):
        learner = bandit.LinUCB(3, alpha=0.1, ridge=2.)
        before = learner.to_state()
        context = np.asarray([1., -2., 0.5])
        learner.observe(context, 2, 0.75)
        for action in (0, 1, 3):
            np.testing.assert_array_equal(learner.inverse[action], before['inverse'][action])
            np.testing.assert_array_equal(learner.b[action], before['b'][action])
        self.assertEqual(learner.pulls.tolist(), [0, 0, 1, 0])
        np.testing.assert_allclose(learner.b[2], 0.75 * context)

    def test_frozen_prediction_and_explicit_online_update_are_separate(self):
        x = np.asarray([[0., 1.], [1., np.nan], [2., 3.], [3., 4.]])
        y = np.asarray([[0.2, 0., 0.8, 0.5]] * 4)
        fit = bandit._replay_fit(x, y, dict(alpha=0.1, ridge=1., passes=1), 42)
        before = json.dumps(fit, sort_keys=True)
        action = bandit.predict(fit, [[1., 2.]])[0]
        self.assertEqual(before, json.dumps(fit, sort_keys=True))
        with self.assertRaises(TypeError):
            bandit.predict(fit, [[1., 2.]], y)
        updated = bandit.observe_online(fit, [1., 2.], int(action), 1.)
        self.assertEqual(before, json.dumps(fit, sort_keys=True))
        self.assertEqual(updated['online_updates'], 1)
        self.assertEqual(sum(updated['model_state']['pulls']), sum(fit['model_state']['pulls']) + 1)

    def test_repeat_groups_stay_together_and_inner_scaling_excludes_validation(self):
        x = np.asarray([[float(i), float(i % 2)] for i in range(8)])
        y = np.tile([0.2, 0.4, 0.5, 0.6], (8, 1))
        groups = ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd']
        observed_fits = []
        original = bandit.fit_preprocessor

        def record(values):
            observed_fits.append(np.asarray(values).copy())
            return original(values)

        with patch.object(bandit, 'ALPHAS', (0.1,)), patch.object(bandit, 'RIDGES', (1.,)), \
                patch.object(bandit, 'PASSES', (1,)), patch.object(bandit, 'fit_preprocessor', record):
            fit = bandit.fit_select(x, y, groups)
        folds = fit['tuning_audit']['folds']
        self.assertEqual(len(observed_fits), len(folds) + 1)
        for values, fold in zip(observed_fits, folds):
            self.assertFalse(set(fold['train_groups']) & set(fold['validation_groups']))
            expected = x[[g in fold['train_groups'] for g in groups]]
            np.testing.assert_array_equal(values, expected)
        np.testing.assert_array_equal(observed_fits[-1], x)

    def test_hidden_grades_never_change_visible_probe_features(self):
        raw = dict(harness='H1', arm='trace2skill', answer='Possibly a short answer',
                   telemetry=dict(turns=1), usage=dict(prompt_tokens=10, completion_tokens=5))
        changed = copy.deepcopy(raw)
        changed.update(hard=1., soft=0.8, exact_match=1., f1=1., correct_answer='secret',
                       selected={'evaluation': {'success': True}}, evaluation={'hidden_tests': 'secret'},
                       attempted=[{'score': 1.}], future_H2_score=1.)
        a = sanitize_probe('SimpleQA', raw, expected_skill='trace2skill')
        b = sanitize_probe('SimpleQA', changed, expected_skill='trace2skill')
        self.assertEqual(a, b)
        self.assertEqual(features_from_visible(a), features_from_visible(b))
        for illegal in (dict(raw, harness='H4'), dict(raw, telemetry={'gold_feedback': True})):
            with self.assertRaises(ValueError):
                sanitize_probe('SimpleQA', illegal, expected_skill='trace2skill')


class RetrievalAudit(unittest.TestCase):
    documents = ['', 'algebra solve linear equations', 'compile code debug errors',
                 'default instructions check answer']

    def test_no_match_and_ties_keep_default_without_query_fitting(self):
        self.assertEqual(retrieval.plain_retrieve(self.documents, ['zzzz_unseen_token']).tolist(), [3])
        docs = ['', 'shared common text', 'unrelated', 'shared common text']
        self.assertEqual(retrieval.plain_retrieve(docs, ['shared common']).tolist(), [3])
        index = retrieval._index(['source only'], self.documents)
        before = json.dumps(index, sort_keys=True)
        retrieval._matches(index, ['target only unseen_word'])
        self.assertEqual(before, json.dumps(index, sort_keys=True))
        self.assertNotIn('unseen_word', index['vocabulary'])

    def test_source_folds_rebuild_retrieval_index_from_inner_train(self):
        texts = [f'unique_task_{i} algebra' for i in range(8)]
        groups = ['a', 'a', 'b', 'b', 'c', 'c', 'd', 'd']
        qualities = np.tile([0.2, 0.3, 0.4, 0.8], (8, 1))
        fits = []
        original = retrieval._prepare

        def record(t, q, docs):
            result = original(t, q, docs)
            fits.append((list(t), result[0]))
            return result

        with patch.object(retrieval, 'ALPHAS', (1.,)), \
                patch.object(retrieval, 'THRESHOLDS', (0.,)), patch.object(retrieval, '_prepare', record):
            model = retrieval.fit_select(texts, qualities, groups, self.documents)
        self.assertTrue(model['force_trace'])
        self.assertEqual(retrieval.predict(model, ['new query']).tolist(), [3])
        for (train_texts, index), fold in zip(fits, model['source_cv']['folds']):
            self.assertFalse(set(fold['train_groups']) & set(fold['validation_groups']))
            expected = [t for t, g in zip(texts, groups) if g in fold['train_groups']]
            self.assertEqual(train_texts, expected)
            for i, group in enumerate(groups):
                self.assertEqual(f'unique_task_{i}' in index['vocabulary'], group in fold['train_groups'])

    def test_serialized_document_corruption_is_detected(self):
        texts = ['source algebra', 'source code']
        quality = np.tile([0.2, 0.3, 0.4, 0.8], (2, 1))
        # One group uses the fixed fallback without cross-validation.
        model = retrieval.fit_select(texts, quality, ['same', 'same'], self.documents)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.json'
            retrieval.dump(model, path)
            self.assertEqual(retrieval.load(path)['skills'], list(retrieval.SKILLS))
            raw = json.loads(path.read_text())
            raw['fit']['index']['documents'][1] += ' silently changed'
            path.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                retrieval.load(path)


class RunnerAudit(unittest.TestCase):
    @staticmethod
    def fixture():
        rows = []
        for task in ('a', 'b'):
            for skill_i, skill in enumerate(retrieval.SKILLS):
                for h in range(5):
                    for repeat in (1, 2, 3):
                        rows.append(dict(task_id=task, canonical_group='group_' + task,
                            skill=skill, split='validation', harness=f'H{h}', repeat=repeat,
                            score=(h + repeat + skill_i) / 12.,
                            tokens=1000 * h + 100 * repeat + skill_i,
                            calls=h + repeat, trajectory=[repeat, h, skill_i],
                            source=f'{task}/{skill}/H{h}/{repeat}', source_sha256='synthetic'))
        return rows

    def test_repeat_rotation_preserves_fixed_means_and_excludes_observed_restart(self):
        from paper_router.code import run_h5_and_skill_retrieval_v1 as runner
        rows = self.fixture()
        for skill in retrieval.SKILLS:
            ds = runner.dataset(rows, {'a': 'question a', 'b': 'question b'}, skill, 'validation')
            for h in range(5):
                raw = [r['score'] for r in rows if r['skill'] == skill and r['harness'] == f'H{h}']
                self.assertAlmostEqual(np.mean(raw), np.mean([b[f'H{h}']['score'] for b in ds['baseline']]))
            for i, state in enumerate(ds['states']):
                self.assertNotIn(state['repeat'], state['restart_repeats'])
                self.assertEqual(len(state['restart_repeats']), 2)
                p = next(r for r in rows if r['source'] == state['probe_source'])
                self.assertEqual(ds['y'][i, 0], p['score'])
                self.assertEqual(ds['costs'][i][0]['tokens'], p['tokens'])
                for j, harness in enumerate(runner.ORDER[1:], start=1):
                    sources = state['restart_sources'][harness]
                    restart = [r for r in rows if r['source'] in sources]
                    self.assertTrue(all(r['repeat'] != p['repeat'] for r in restart))
                    self.assertAlmostEqual(ds['y'][i, j], np.mean([r['score'] for r in restart]))
                    self.assertAlmostEqual(ds['costs'][i][j]['tokens'], p['tokens'] + np.mean([r['tokens'] for r in restart]))
                    self.assertAlmostEqual(ds['costs'][i][j]['calls'], p['calls'] + np.mean([r['calls'] for r in restart]))

    def test_missing_restart_usage_cannot_be_reported_as_zero_or_partial_full_cost(self):
        from paper_router.code import run_h5_and_skill_retrieval_v1 as runner
        rows = self.fixture()
        missing = next(r for r in rows if r['task_id'] == 'a' and r['skill'] == 'no_skill'
                       and r['harness'] == 'H2' and r['repeat'] == 2)
        missing['tokens'] = None
        ds = runner.dataset(rows, {'a': 'question a', 'b': 'question b'}, 'no_skill', 'validation')
        for i, state in enumerate(ds['states']):
            if state['task_id'] == 'a' and state['repeat'] in (1, 3):
                self.assertIsNone(ds['costs'][i][2]['tokens'])
                self.assertIsNotNone(ds['costs'][i][0]['tokens'])
        self.assertIsNone(runner.strict_mean([None, 3.]))
        self.assertEqual(runner.add_cost(0., 10.), 10.)


if __name__ == '__main__':
    unittest.main()
