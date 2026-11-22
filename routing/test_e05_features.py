"""Leakage, identity, missingness, and single-probe provenance tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from paper_router.code.e05_features import (
    PROBE, RESOURCE_FEATURES, TELEMETRY_FEATURES, digest, extract_probes,
    features_from_visible, sanitize_probe,
)


def qa():
    return dict(task_id='task', arm='no_skill', harness='H1', answer='Paris',
        telemetry=dict(turns=1, oracle_feedback=False),
        usage=[dict(prompt_tokens=10, completion_tokens=4)])


class ForbiddenDict(dict):
    forbidden = {'evaluation', 'evaluator_components', 'grade', 'grader_records',
        'score', 'hard', 'soft', 'exact_match', 'f1', 'attempted', 'cases',
        'database', 'selected', 'predicted_label', 'error'}

    def get(self, key, *args):
        if key in self.forbidden:
            raise AssertionError('Forbidden field read: ' + key)
        return super().get(key, *args)

    def __getitem__(self, key):
        if key in self.forbidden:
            raise AssertionError('Forbidden field read: ' + key)
        return super().__getitem__(key)


class FeaturesTest(unittest.TestCase):
    def test_qa_hidden_labels_and_grader_usage_do_not_change_features(self):
        clean = qa()
        poisoned = copy.deepcopy(clean)
        poisoned.update(hard=1, soft=1, grade='CORRECT', attempted=1,
            score=1, exact_match=1, f1=1, correct_answer='Paris',
            grader_records=[dict(grade='CORRECT', usage=dict(prompt_tokens=900000))],
            error='hidden grader says success')
        baseline = features_from_visible(sanitize_probe('SimpleQA', clean))
        found = features_from_visible(sanitize_probe('SimpleQA', ForbiddenDict(poisoned)))
        self.assertEqual(baseline, found)
        self.assertEqual(found['resource_features']['total_tokens'], 14)

    def test_missing_tokens_do_not_become_zero_or_use_partial_usage(self):
        raw = qa()
        for usage, calls in [(None, 1), ([], 1), ([None], 1),
            ([dict(prompt_tokens=3, completion_tokens=2), None], 1),
            ([dict(prompt_tokens=3)], 1),
            ([dict(prompt_tokens=3, completion_tokens=float('nan'))], 1)]:
            raw['usage'], raw['telemetry']['turns'] = usage, calls
            got = features_from_visible(sanitize_probe('SimpleQA', raw))
            self.assertIsNone(got['resource_features']['total_tokens'])

    def test_bigcode_syntax_uses_output_without_private_evaluator(self):
        attempt = ForbiddenDict(solution='def f(:\n pass',
                                evaluation=dict(passed=True, details='SECRET'))
        raw = ForbiddenDict(qa(), attempts=[attempt])
        got = features_from_visible(sanitize_probe('BigCode', raw))
        self.assertEqual(got['telemetry_features']['code_syntax_valid'], 0)
        self.assertTrue(got['rule_flag'])
        self.assertIsNone(got['telemetry_features']['tool_error_count'])
        attempt['solution'] = 'def f():\n return 1'
        attempt['evaluation'] = {'passed': False, 'status': 'compile_error'}
        got = features_from_visible(sanitize_probe('BigCode', raw))
        self.assertEqual(got['telemetry_features']['code_syntax_valid'], 1)
        self.assertFalse(got['rule_flag'])

    def test_ucsb_evaluator_components_and_database_not_read(self):
        interaction = [dict(role='assistant', content='Calling', tool_calls=[
            dict(id='t1', function=dict(name='check', arguments='{}'))]),
            dict(role='tool', tool_call_id='t1', content='Invalid argument'),
            dict(role='assistant', content='Unable to determine')]
        attempt = ForbiddenDict(interaction=interaction, latency_seconds=2,
            token_usage=None, telemetry=ForbiddenDict(evaluator_components={'success': True}),
            evaluation={'success': True}, database={'secret': 'x'})
        got = features_from_visible(sanitize_probe('UCSB SOP',
            ForbiddenDict(qa(), attempts=[attempt], selected=attempt)))
        self.assertEqual(got['telemetry_features']['tool_error_count'], 1)
        self.assertEqual(got['resource_features']['attempt_wall_seconds'], 2)
        self.assertIsNone(got['resource_features']['total_tokens'])
        self.assertTrue(got['rule_flag'])

    def test_amazon_only_current_attempt_no_selected_alias(self):
        attempt = ForbiddenDict(raw_turns=[dict(text='bad', finish_reason='length')],
            usage=[dict(prompt_tokens=4, completion_tokens=8)], answer=None,
            tool_events=[], protocol_events=[dict(kind='rejected_action')],
            evaluation={'success': False})
        raw = ForbiddenDict(qa(), attempts=[attempt], selected=attempt)
        found = features_from_visible(sanitize_probe('Amazon', raw))
        self.assertEqual(found['resource_features']['total_tokens'], 12)
        self.assertEqual(found['telemetry_features']['explicit_length_finish_count'], 1)
        self.assertTrue(found['rule_flag'])
        raw['attempts'].append(attempt)
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            sanitize_probe('Amazon', raw)

    def test_spreadsheet_uses_only_generation_and_ast(self):
        raw = ForbiddenDict(harness='H1', task_id='task',
            telemetry=dict(base_turns=1),
            cases=[dict(exec_ok=False, failure_stage='execution', error='hidden error')])
        got = features_from_visible(sanitize_probe('Spreadsheet', raw,
            {'base_solution.py': 'x = 1', 'final_solution.py': 'invalid code !!!'}))
        self.assertEqual(got['telemetry_features']['code_syntax_valid'], 1)
        self.assertFalse(got['rule_flag'])
        self.assertIsNone(got['resource_features']['total_tokens'])
        self.assertIsNone(got['telemetry_features']['tool_error_count'])

    def test_sidecar_only_assistant_text_not_hidden_or_user_text(self):
        sidecar = {'conversation.json': [dict(role='system', content='SECRET'),
            dict(role='user', content='not sure ' * 20),
            dict(role='assistant', content='I am not sure') ]}
        visible = sanitize_probe('SimpleQA', qa(), sidecar)
        self.assertEqual(visible['assistant_texts'], ['I am not sure'])
        self.assertEqual(features_from_visible(visible)['telemetry_features']['assistant_uncertainty_count'], 1)

    def test_visible_schema_rejects_added_correctness(self):
        visible = sanitize_probe('SimpleQA', qa())
        visible['score'] = 1
        with self.assertRaisesRegex(ValueError, 'extra fields'):
            features_from_visible(visible)

    def test_missing_output_and_explicit_empty_are_distinct(self):
        visible = sanitize_probe('Spreadsheet', dict(harness='H1', telemetry={}))
        missing = features_from_visible(visible)
        self.assertIsNone(missing['telemetry_features']['final_output_present'])
        self.assertFalse(missing['rule_flag'])
        visible = sanitize_probe('Spreadsheet', dict(harness='H1', telemetry={}),
                                 {'base_solution.py': ''})
        empty = features_from_visible(visible)
        self.assertEqual(empty['telemetry_features']['final_output_present'], 0)
        self.assertTrue(empty['rule_flag'])

    def test_protected_source_rejected_before_read(self):
        row = dict(PROBE, benchmark='SimpleQA', task_id='x', repeat=1,
                   split='test', source='DOES_NOT_EXIST', source_sha256='none')
        with self.assertRaisesRegex(ValueError, 'Protected'):
            extract_probes([row], root=Path('/tmp'))

    def test_source_sha_repeat_coverage_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for repeat in (1, 2, 3):
                path = root / str(repeat) / 'result.json'
                path.parent.mkdir()
                raw = json.dumps(qa()).encode()
                path.write_bytes(raw)
                rows.append(dict(PROBE, benchmark='SimpleQA', task_id='task',
                    repeat=repeat, split='train', canonical_group='g',
                    source=str(path.relative_to(root)), source_sha256=digest(raw),
                    observed_tokens=14, score=1))
            bank, audit, registry = extract_probes(rows, root=root)
            self.assertEqual(len(bank), 3)
            self.assertEqual(audit['task_views'], 1)
            for record in bank.values():
                self.assertNotIn('score', record)
                self.assertEqual(set(record['resource_features']), set(RESOURCE_FEATURES))
                self.assertEqual(set(record['telemetry_features']), set(TELEMETRY_FEATURES))
            self.assertEqual(len(registry['features']), 20)
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                extract_probes(rows[:2], root=root)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                extract_probes(rows + [rows[0]], root=root)
            rows[0]['source_sha256'] = 'bad'
            with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
                extract_probes(rows, root=root)


if __name__ == '__main__':
    unittest.main()
