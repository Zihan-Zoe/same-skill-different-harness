"""No-model-call execution contract tests with controlled callback receipts."""
import copy
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from paper_router.code import h5_online_bandit as bandit
from paper_router.code.e05_features import VISIBLE_FIELDS
from paper_router.code.h5_skill_deployment import (
    execute_h5, execute_skill_retrieval, h5_context, route_h5,
)
from paper_router.code import h2_high_skill_retrieval as retrieval


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.visible = {key: None for key in VISIBLE_FIELDS}
        self.visible.update(schema_version=1, benchmark='SimpleQA', assistant_texts=['An answer'],
            final_output='An answer', returned_calls=1,
            target_usage=[dict(prompt_tokens=80, completion_tokens=20)])

    def fit(self, chosen):
        context = h5_context('A question', self.visible, 'Qwen', 'SimpleQA')[None, :]
        pre = bandit.fit_preprocessor(context)
        learner = bandit.LinUCB(bandit.transform(pre, context).shape[1])
        learner.b[chosen, 0] = 10.
        return dict(preprocessing=pre, model_state=learner.to_state(), action_order=list(bandit.ACTIONS))

    def test_keep_reuses_one_execution_without_double_counting(self):
        calls = []
        def callback(**kwargs):
            calls.append(kwargs)
            return dict(answer='same answer', visible_probe=self.visible, observed_tokens=100, observed_calls=1)
        fit = self.fit(0); original = copy.deepcopy(fit)
        output = execute_h5(fit, 'A question', model='Qwen', benchmark='SimpleQA', skill='skillopt', execute_harness=callback)
        self.assertEqual(len(calls), 1)
        self.assertEqual(output['observed_tokens'], 100)
        self.assertEqual(output['answer'], 'same answer')
        self.assertEqual(output['policy_updates'], 0)
        self.assertEqual(fit, original)

    def test_restart_adds_probe_and_full_restart_once(self):
        calls = []
        def callback(**kwargs):
            calls.append(kwargs)
            if kwargs['harness'] == 'H1':
                return dict(answer='probe', visible_probe=self.visible, observed_tokens=100, observed_calls=1)
            return dict(answer='restart', observed_tokens=250, observed_calls=2)
        result = execute_h5(self.fit(2), 'A question', model='Qwen', benchmark='SimpleQA', skill='trace2skill', execute_harness=callback)
        self.assertEqual([call['harness'] for call in calls], ['H1', 'H2'])
        self.assertEqual(result['observed_tokens'], 350)
        self.assertEqual(result['observed_calls'], 3)
        self.assertEqual(result['answer'], 'restart')
        self.assertTrue(all(call['budget'] == 'Default' for call in calls))
        self.assertTrue(all('messages' not in call for call in calls))

    def test_missing_cost_stays_unknown_and_h4_is_rejected(self):
        calls = []
        def callback(**kwargs):
            calls.append(kwargs)
            return dict(answer='answer', visible_probe=self.visible, observed_tokens=None, observed_calls=1)
        result = execute_h5(self.fit(3), 'A question', model='Qwen', benchmark='SimpleQA', skill='skillopt', execute_harness=callback)
        self.assertIsNone(result['observed_tokens'])
        self.assertEqual([c['harness'] for c in calls], ['H1', 'H3'])
        invalid = self.fit(0); invalid['model_state']['action_order'][-1] = 'restart_H4'
        with self.assertRaises(ValueError):
            execute_h5(invalid, 'A question', model='Qwen', benchmark='SimpleQA', skill='skillopt', execute_harness=callback)
        self.assertEqual(len(calls), 2)

    def test_gzip_model_and_visible_allowlist(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'fit.json.gz'
            with gzip.open(path, 'wt') as stream:
                json.dump(self.fit(1), stream)
            self.assertEqual(route_h5(path, 'A question', self.visible, model='Qwen', benchmark='SimpleQA'), 'restart_H0')
        bad = dict(self.visible, hard=1)
        with self.assertRaises(ValueError):
            route_h5(self.fit(0), 'A question', bad, model='Qwen', benchmark='SimpleQA')
        scoped = dict(self.fit(0), model='Qwen', benchmark='SimpleQA', skill='skillopt')
        with self.assertRaises(ValueError):
            route_h5(scoped, 'A question', self.visible, model='Sonnet 5', benchmark='SimpleQA', skill='skillopt')

    def retrieval_fit(self):
        documents = ['', 'Direct text', 'SkillOpt content', 'Trace document']
        return dict(schema=retrieval.SCHEMA, skills=list(retrieval.SKILLS),
            fixed_harness='H2', fixed_budget='High', force_trace=True,
            fit=dict(index=dict(documents=documents,
                document_sha256=[hashlib.sha256(d.encode()).hexdigest() for d in documents])))

    def test_skill_retrieval_executes_once_with_exact_content(self):
        calls = []
        def callback(**kwargs):
            calls.append(kwargs)
            self.assertEqual(hashlib.sha256(kwargs['skill_content'].encode()).hexdigest(), kwargs['skill_sha256'])
            return dict(answer='retrieved answer', observed_tokens=500, observed_calls=3, skill_sha256=kwargs['skill_sha256'])
        result = execute_skill_retrieval(self.retrieval_fit(), 'A question', model='Qwen', benchmark='SimpleQA', execute_harness=callback)
        self.assertEqual(len(calls), 1)
        self.assertEqual((calls[0]['harness'], calls[0]['budget'], calls[0]['skill']), ('H2', 'High', 'trace2skill'))
        self.assertEqual(result['observed_tokens'], 500)

    def test_changed_document_and_mismatched_execution_receipt_fail(self):
        changed = self.retrieval_fit(); changed['fit']['index']['documents'][3] = 'changed'
        calls = []
        def callback(**kwargs):
            calls.append(kwargs)
            return dict(answer='answer', skill_sha256='wrong')
        with self.assertRaises(ValueError):
            execute_skill_retrieval(changed, 'A question', model='Qwen', benchmark='SimpleQA', execute_harness=callback)
        self.assertFalse(calls)
        with self.assertRaises(ValueError):
            execute_skill_retrieval(self.retrieval_fit(), 'A question', model='Qwen', benchmark='SimpleQA', execute_harness=callback)
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
