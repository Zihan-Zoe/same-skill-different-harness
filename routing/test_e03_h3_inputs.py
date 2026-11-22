"""H3 input/whole-branch accounting contracts independent of outcome quality."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from paper_router.code import e03_h3_inputs as h3


def usage(inp=2, out=3):
    return {'prompt_tokens': inp, 'completion_tokens': out}


class H3InputContracts(unittest.TestCase):
    def sample(self, benchmark='LiveMath'):
        result = dict(task_id='x', arm='no_skill', harness='H3', hard=1,
                      telemetry={'reflection': True, 'oracle_feedback': False, 'turns': 2},
                      usage=[usage(), usage()])
        raw = json.dumps(result).encode()
        selected = dict(benchmark=benchmark, task_id='x', arm='no_skill', harness='H3',
                        repeat=1, source='fixture/S4/H3/no_skill/x/result.json', sha256=h3.sha(raw),
                        provenance=dict(skill_sha256=h3.sha(b''), declared_protocol={},
                        declared_h3_definition='outcome-blind revision', provenance_binding='source_root',
                        s0_source='fixture/S0/freeze_manifest.json', skill_freeze_sources=[],
                        parent_h2_source='fixture/H2', parent_h2_source_sha256='prior'))
        tasks = {(benchmark, 'x'): dict(split='validation', canonical_group=benchmark + '/x')}
        return result, raw, selected, tasks

    def test_entire_qa_prefix_and_revision_are_counted(self):
        result, _, _, _ = self.sample()
        measured = h3.h3_measurements('LiveMath', 'Qwen', result)
        self.assertEqual(measured['observed_calls'], 2)
        self.assertEqual(measured['observed_tokens'], 10)
        self.assertFalse(measured['total_cost_complete'])

    def test_partial_usage_never_becomes_whole_h3_tokens(self):
        result, _, _, _ = self.sample()
        result['usage'][1] = {}
        measured = h3.h3_measurements('LiveMath', 'Qwen', result)
        self.assertIsNone(measured['observed_tokens'])
        self.assertEqual(measured['observed_calls'], 2)
        result['usage'] = [usage(), usage()]
        self.assertIsNone(h3.h3_measurements('LiveMath', 'GPT-5.6', result)['observed_tokens'])

    def test_amazon_fallback_still_charges_replay_and_reflection(self):
        result = dict(harness='H3', selected_attempt=0, telemetry={},
            attempts=[dict(raw_turns=[{}], usage=[usage()]),
                      dict(raw_turns=[{}, {}], usage=[usage(), usage()])],
            reflection_usage=usage())
        measured = h3.h3_measurements('Amazon', 'Qwen', result)
        self.assertEqual(measured['observed_calls'], 4)
        self.assertEqual(measured['observed_tokens'], 20)
        result['reflection_usage'] = None
        self.assertIsNone(h3.h3_measurements('Amazon', 'Qwen', result)['observed_tokens'])

    def test_ucsb_selected_alias_is_not_counted_and_empty_reflection_is_a_response(self):
        first = dict(interaction=[{'role': 'assistant'}, {'role': 'user'}, {'role': 'assistant'}],
                     telemetry={'turn_count': 2}, latency_seconds=2)
        replay = dict(interaction=[{'role': 'assistant'}], telemetry={'turn_count': 1}, latency_seconds=3)
        result = dict(attempts=[first, replay], selected=first, reflection='')
        measured = h3.h3_measurements('UCSB SOP', 'Qwen', result)
        self.assertEqual(measured['observed_calls'], 4)
        self.assertEqual(measured['observed_attempt_wall_seconds'], 5)
        self.assertIsNone(measured['observed_tokens'])

    def test_spreadsheet_counts_actual_responses_in_both_sidecars_even_on_fallback(self):
        result = dict(telemetry={'base_turns': 3, 'fallback': True, 'outcome_blind_reflection': True})
        first = [{'role': 'assistant'}, {'role': 'user'}, {'role': 'assistant'}]
        revision = [{'role': 'assistant'}]
        measured = h3.h3_measurements('Spreadsheet', 'Qwen', result, revision, first)
        self.assertEqual(measured['observed_calls'], 3)
        self.assertFalse(measured['base_turn_counter_matches_observed_responses'])
        self.assertIsNone(h3.h3_measurements('Spreadsheet', 'Qwen', result, None, first)['observed_calls'])

    def test_h3_oracle_signal_is_rejected(self):
        result, _, _, _ = self.sample()
        result['telemetry']['oracle_feedback'] = True
        with self.assertRaisesRegex(ValueError, 'oracle/gold'):
            h3.h3_measurements('LiveMath', 'Qwen', result)
        with self.assertRaisesRegex(ValueError, 'reflection attempt missing'):
            h3.h3_measurements('BigCode', 'Qwen', {'attempts': [{}, {'stage': 'oracle'}]})

    def test_locked_outcomes_are_rejected_before_json_decode(self):
        _, raw, selected, tasks = self.sample()
        tasks['LiveMath', 'x']['split'] = 'test'
        with patch.object(h3.json, 'loads', side_effect=AssertionError('protected outcome decoded')):
            with self.assertRaisesRegex(ValueError, 'before score parsing'):
                h3.make_record('Qwen', selected, raw, tasks, {})

    def test_source_hash_and_simpleqa_common_grader_binding(self):
        _, raw, selected, tasks = self.sample('SimpleQA')
        with self.assertRaisesRegex(ValueError, 'source SHA'):
            h3.make_record('Qwen', selected, raw + b' ', tasks, {})
        grade = {selected['source']: dict(source_sha256=selected['sha256'],
                                         feedback_grader_unharmonized=False, new_hard=0)}
        self.assertEqual(h3.make_record('Qwen', selected, raw, tasks, grade)['score'], 0)
        grade[selected['source']]['feedback_grader_unharmonized'] = True
        with self.assertRaisesRegex(ValueError, 'common SimpleQA grader'):
            h3.make_record('Qwen', selected, raw, tasks, grade)

    def test_h3_extension_requires_explicit_h3_declaration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'scripts').mkdir()
            runner = root / 'scripts/run_paper1_s4_extension_cell.py'
            common = "QUALIFICATION={'simpleqa':REPO/'main/S3/qualification_freeze.json'}\nSKILLS={}\n"
            runner.write_text("HARNESSES=('H1','H2')\n" + common)
            row = dict(source=h3.EXTENSION_PREFIX + 'simpleqa/S4/H3/no_skill/x/result.json',
                       benchmark='SimpleQA', arm='no_skill', harness='H3')
            metadata = {'main/S3/qualification_freeze.json': dict(status='qualified_code_and_interface_only',
                test_access=False, harnesses=['H3'], arms=['no_skill']),
                'main/S1/freeze_manifest.json': {'arms': {'no_skill': {'sha256': h3.sha(b'')}}}}
            with patch.object(h3, 'ROOT', root):
                with self.assertRaisesRegex(ValueError, 'does not declare H3'):
                    h3.h3_extension_binding(row, metadata)
                runner.write_text("HARNESSES=('H1','H2','H3')\n" + common)
                linked, evidence = h3.h3_extension_binding(row, metadata)
                self.assertEqual(linked, 'main')
                self.assertEqual(evidence['verified_skill_sha256'], h3.sha(b''))


if __name__ == '__main__':
    unittest.main()
