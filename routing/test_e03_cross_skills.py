"""Scientific input contracts for E03 fixed-document cross-model contrasts."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from paper_router.code import e03_cross_skills as mod


class CrossSkillContracts(unittest.TestCase):
    def sample(self, model='Qwen', arm='skillopt'):
        root = 'fixture/run'
        raw = json.dumps(dict(task_id='x', harness='H1', arm=arm, hard=1,
                              telemetry={'turns': 1},
                              usage=[dict(prompt_tokens=2, completion_tokens=30)])).encode()
        row = dict(source=root + '/S4/test/H1/repeat_1/' + arm + '/x/result.json',
                   benchmark='LiveMath', task_id='x', harness='H1', arm=arm,
                   repeat=1, budget='Default', stage='S4', config={}, sha256=mod.base.sha(raw))
        metadata = {
            root + '/S0/freeze_manifest.json': dict(
                data={'train': {'sha256': 'dataset'}},
                protocol={'default_budget': {'max_tokens': 100}}),
            root + '/S1/freeze_manifest.json': dict(arms={
                'no_skill': {'sha256': mod.base.sha(b'')},
                'skillopt': {'sha256': 'frozen-skill'}})}
        row['provenance'] = mod.source_provenance(row, metadata)
        tasks = {('LiveMath', 'x'): dict(split='validation', canonical_group='LiveMath/x')}
        return row, raw, tasks, metadata

    def test_locked_partition_rejected_before_result_decode(self):
        row, raw, tasks, _ = self.sample()
        tasks['LiveMath', 'x']['split'] = 'test'
        with patch.object(mod.json, 'loads', side_effect=AssertionError('score was parsed')):
            with self.assertRaisesRegex(ValueError, 'before score parsing'):
                mod.make_record('Qwen', row, raw, tasks, {})

    def test_source_hash_and_invalid_provider_usage(self):
        row, raw, tasks, _ = self.sample()
        with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
            mod.make_record('Qwen', row, raw + b' ', tasks, {})
        result = mod.make_record('GPT-5.6', row, raw, tasks, {})
        self.assertIsNone(result['observed_tokens'])
        self.assertIsNone(result['input_tokens'])
        self.assertEqual(result['observed_calls'], 1)

    def test_missing_skill_may_use_pretest_s3_but_conflicts_fail(self):
        row, _, _, metadata = self.sample()
        s1 = 'fixture/run/S1/freeze_manifest.json'
        s3 = 'fixture/run/S3/qualification_freeze.json'
        metadata[s3] = dict(frozen_arms={'skillopt': {'sha256': 'frozen-skill'}})
        del metadata[s1]['arms']['skillopt']
        p = mod.source_provenance(row, metadata)
        self.assertEqual(p['skill_freeze_sources'], [s3])
        metadata[s1]['arms']['skillopt'] = {'sha256': 'different-skill'}
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            mod.source_provenance(row, metadata)

    def test_no_skill_must_be_empty_and_s0_is_source_root_specific(self):
        row, _, _, metadata = self.sample(arm='no_skill')
        metadata['fixture/run/S1/freeze_manifest.json']['arms']['no_skill']['sha256'] = 'not-empty'
        with self.assertRaisesRegex(ValueError, 'not empty'):
            mod.source_provenance(row, metadata)
        row['source'] = row['source'].replace('fixture/run/', 'fixture/another_repeat/')
        with self.assertRaisesRegex(ValueError, 'source-root S0'):
            mod.source_provenance(row, metadata)

    def test_same_arm_with_different_document_is_not_shared(self):
        row, _, tasks, metadata = self.sample()
        indexes = {}
        for model in ('Qwen', 'Sonnet 5'):
            indexes[model] = [dict(row, harness=h, repeat=r,
                                 source=f'fixture/run/S4/test/{h}/repeat_{r}/skillopt/x/result.json')
                              for h in ('H1', 'H2') for r in (1, 2, 3)]
        other = copy.deepcopy(metadata)
        other['fixture/run/S1/freeze_manifest.json']['arms']['skillopt']['sha256'] = 'different-skill'
        with patch.object(mod, 'BENCHMARKS', ('LiveMath',)), \
                patch.object(mod, 'SKILLS', ('skillopt',)), \
                patch.dict(mod.base.MODELS, {'Qwen': 'qwen', 'Sonnet 5': 'sonnet5'}, clear=True):
            selected, audit = mod.select_sources(indexes, {'Qwen': metadata, 'Sonnet 5': other}, tasks)
        self.assertEqual(len(selected['Sonnet 5']), 6)
        self.assertEqual(len(audit['gaps']), 0)
        for candidate in audit['candidates']:
            self.assertEqual(candidate['identical_skill_models'], [candidate['model']])

    def test_simpleqa_requires_source_matched_common_grader(self):
        row, raw, _, _ = self.sample()
        row['benchmark'] = 'SimpleQA'
        tasks = {('SimpleQA', 'x'): dict(split='validation', canonical_group='SimpleQA/x')}
        bad = {row['source']: dict(source_sha256='wrong', feedback_grader_unharmonized=False, new_hard=1)}
        with self.assertRaisesRegex(ValueError, 'common SimpleQA grader'):
            mod.make_record('Qwen', row, raw, tasks, bad)

    def test_exact_extension_linkage_accepts_entrypoint_and_verifies_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'scripts').mkdir()
            skill = root / 'frozen.md'
            skill.write_text('fixed skill')
            (root / 'scripts/run_paper1_s4_extension_cell.py').write_text(
                "QUALIFICATION = {'simpleqa': REPO / 'main/S3/qualification_freeze.json'}\n"
                "SKILLS = {}\n")
            row = dict(source=mod.EXTENSION_PREFIX + 'simpleqa/S4/test/H1/direct_synthesis/result.json',
                       benchmark='SimpleQA', harness='H1', arm='direct_synthesis')
            metadata = {
                'main/S3/qualification_freeze.json': dict(status='qualified_code_and_interface_only',
                    arms=['direct_synthesis'], harnesses=['H1'], test_access=False),
                'main/S1/freeze_manifest.json': dict(arms={'direct_synthesis':
                    dict(entrypoint='frozen.md', sha256=mod.base.sha(skill.read_bytes()))})}
            with patch.object(mod.base, 'ROOT', root):
                linked, evidence = mod.extension_linkage(row, metadata)
                self.assertEqual(linked, 'main')
                self.assertEqual(evidence['verified_current_skill_path'], 'frozen.md')
                self.assertEqual(evidence['provenance_binding'], 'runner_linked_declared_provenance')
                skill.write_text('changed')
                with self.assertRaisesRegex(ValueError, 'differ from archived freeze'):
                    mod.extension_linkage(row, metadata)

    def test_cached_record_requires_source_and_task_identity(self):
        row, raw, tasks, _ = self.sample()
        record = mod.make_record('GPT-5.6', row, raw, tasks, {})
        with patch.object(mod.tarfile, 'open', side_effect=AssertionError('archive reopened')):
            result = mod.extract_model('GPT-5.6', {row['source']: row}, tasks, {},
                                       {row['source']: record})
        self.assertEqual(result, [record])
        record['task_id'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'newly frozen source'):
            mod.extract_model('GPT-5.6', {row['source']: row}, tasks, {}, {row['source']: record})


if __name__ == '__main__':
    unittest.main()
