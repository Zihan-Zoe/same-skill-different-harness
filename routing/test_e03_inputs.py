"""Contracts protecting E03 paired portfolios and frozen development inputs."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from paper_router.code import e03_inputs as inputs


class E03InputContracts(unittest.TestCase):
    def portfolio(self):
        expected = {
            ('B', 'a'): dict(split='train', canonical_group='B/g1'),
            ('B', 'b'): dict(split='validation', canonical_group='B/g2')}
        rows = [dict(benchmark='B', task_id=task, **location, model='Qwen',
                     harness=harness, skill='no_skill', budget='Default',
                     action=inputs.action_id('Qwen', harness, 'no_skill'),
                     repeat=repeat, skill_sha256=inputs.sha(b''), regime='main_Default')
                for (_, task), location in expected.items()
                for harness in ('H1', 'H2') for repeat in (1, 2, 3)]
        return rows, expected

    def test_full_task_action_repeat_pairing_required(self):
        rows, expected = self.portfolio()
        manifest = inputs.validate_portfolio(rows, expected)
        self.assertEqual((manifest['train_tasks'], manifest['validation_tasks']), (1, 1))
        self.assertEqual(manifest['records'], 12)
        with self.assertRaisesRegex(ValueError, 'Incomplete paired'):
            inputs.validate_portfolio(rows[:-1], expected)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            inputs.validate_portfolio(rows + [rows[0]], expected)

    def test_locked_and_inconsistent_groups_rejected(self):
        rows, expected = self.portfolio()
        rows[0]['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'Protected'):
            inputs.validate_portfolio(rows, expected)
        rows[0]['split'] = 'train'
        rows[0]['canonical_group'] = 'wrong-group'
        with self.assertRaisesRegex(ValueError, 'inconsistent task'):
            inputs.validate_portfolio(rows, expected)

    def test_action_cannot_change_skill_document_across_tasks(self):
        rows, expected = self.portfolio()
        rows[-1]['skill_sha256'] = 'different-document'
        with self.assertRaisesRegex(ValueError, 'Action meaning changes'):
            inputs.validate_portfolio(rows, expected)

    def test_test_partition_stops_before_reading_any_raw_result(self):
        row = dict(canonical_group='B/g', benchmark='B', task_id='x',
                   source='must-not-open', action='H1/no_skill')
        with patch.object(inputs, 'parent_inputs', return_value={}), \
                patch.object(inputs, 'dev_records', return_value=(
                    {'splits': {'B/g': 'test'}}, {'test': [row]})), \
                patch.object(inputs, 'read', return_value={}), \
                patch.object(inputs, 'read_gz', return_value=[]), \
                patch.object(Path, 'read_bytes', side_effect=AssertionError('raw outcome opened')):
            with self.assertRaisesRegex(ValueError, 'Protected or inconsistent source partition'):
                inputs.core_records()

    def test_skill_hash_conflict_and_nonempty_noskill_fail(self):
        source = 'fixture/S4/test/H1/repeat_1/no_skill/x/result.json'
        row = dict(source=source, action='H1/no_skill')
        metadata = {'fixture/S1/freeze_manifest.json':
                    {'arms': {'no_skill': {'sha256': inputs.sha(b'')}}}}
        self.assertEqual(inputs.skill_provenance(row, metadata)['skill_sha256'], inputs.sha(b''))
        bad = copy.deepcopy(metadata)
        bad['fixture/S1/freeze_manifest.json']['arms']['no_skill']['sha256'] = 'not-empty'
        with self.assertRaisesRegex(ValueError, 'NoSkill must be empty'):
            inputs.skill_provenance(row, bad)
        metadata['fixture/S3/qualification_freeze.json'] = {
            'frozen_arms': {'no_skill': {'sha256': 'conflicting'}}}
        with self.assertRaisesRegex(ValueError, 'conflicting frozen skill'):
            inputs.skill_provenance(row, metadata)

    def test_existing_source_and_result_freezes_are_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'freeze.json'
            inputs.freeze(path, {'sources': ['a']})
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'Frozen E03 content changed'):
                inputs.freeze(path, {'sources': ['b']})
            self.assertEqual(path.read_bytes(), original)
            records = Path(directory) / 'records.jsonl.gz'
            digest = inputs.save_gz(records, [{'score': 0}])
            self.assertEqual(inputs.save_gz(records, [{'score': 0}]), digest)
            with self.assertRaisesRegex(ValueError, 'Frozen E03 records changed'):
                inputs.save_gz(records, [{'score': 1}])


if __name__ == '__main__':
    unittest.main()
