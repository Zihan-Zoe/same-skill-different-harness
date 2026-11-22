"""Regression checks for separated E00/E01 inputs and protected test outputs."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from paper_router.code import pipeline, refine_e02


class StepLayoutTests(unittest.TestCase):
    def test_e01_reads_audit_and_writes_frozen_partitions_in_separate_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit, partitions = root / 'E00', root / 'E01'
            audit.mkdir()
            rows = [dict(benchmark='BigCode', task_id=str(i),
                         canonical_group=f'BigCode/{i}') for i in range(12)]
            manifest = audit / 'run_manifest.jsonl.gz'
            with gzip.open(manifest, 'wt') as handle:
                for row in rows:
                    handle.write(json.dumps(row) + '\n')
            original = manifest.read_bytes()
            with patch.object(pipeline, 'E00_DIR', audit), \
                    patch.object(pipeline, 'E01_DIR', partitions):
                pipeline.e01()
            self.assertEqual(manifest.read_bytes(), original)
            self.assertFalse((audit / 'freeze_manifest.json').exists())
            frozen = pipeline.read(partitions / 'freeze_manifest.json')
            self.assertEqual(frozen['manifest_sha256'], pipeline.sha(original))
            for split in ('train', 'validation', 'test'):
                raw = (partitions / f'{split}_outcomes.json').read_bytes()
                self.assertEqual(pipeline.sha(raw), frozen['partition_sha256'][split])

    def test_development_reader_never_opens_test_partition(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            hashes = {}
            for split in ('train', 'validation'):
                path = directory / f'{split}_outcomes.json'
                path.write_text('[]\n')
                hashes[split] = pipeline.sha(path.read_bytes())
            pipeline.write(directory / 'freeze_manifest.json',
                           {'partition_sha256': hashes})
            (directory / 'test_outcomes.json').write_text('protected test sentinel')
            original_open = Path.open

            def guarded_open(path, *args, **kwargs):
                if path.name == 'test_outcomes.json':
                    raise AssertionError('E02 opened the protected test partition')
                return original_open(path, *args, **kwargs)

            with patch.object(refine_e02, 'E01_DIR', directory), \
                    patch.object(Path, 'open', guarded_open):
                _, records = refine_e02.dev_records()
            self.assertEqual(records, {'train': [], 'validation': []})

    def test_development_reader_rejects_changed_partition_after_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            pipeline.write(directory / 'freeze_manifest.json',
                           {'partition_sha256': {'train': pipeline.sha(b'[]\n')}})
            (directory / 'train_outcomes.json').write_text('[{}]\n')
            with patch.object(refine_e02, 'E01_DIR', directory):
                with self.assertRaisesRegex(ValueError, 'Frozen development partition changed'):
                    refine_e02.dev_records()


if __name__ == '__main__':
    unittest.main()
