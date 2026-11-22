"""Check content use, grouped fitting, abstention, and safe text-only inference."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from paper_router.code import h2_high_skill_retrieval as r


DOCS = ['', 'algebra equation solve polynomial',
        'spreadsheet cell formula workbook', 'search evidence source verify']


class RetrievalTests(unittest.TestCase):
    def test_plain_retrieval_uses_real_document_content(self):
        queries = ['solve polynomial equation', 'workbook formula cell', 'never_seen_abc']
        self.assertEqual(r.plain_retrieve(DOCS, queries).tolist(), [1, 2, 3])
        swapped = [DOCS[0], DOCS[2], DOCS[1], DOCS[3]]
        self.assertEqual(r.plain_retrieve(swapped, queries).tolist(), [2, 1, 3])

    def test_no_improvement_abstains(self):
        texts = [f'evidence question {i}' for i in range(8)]
        q = np.tile([.1, .2, .3, .9], (8, 1))
        model = r.fit_select(texts, q, [f'g{i//2}' for i in range(8)], DOCS)
        self.assertTrue(model['force_trace'])
        self.assertEqual(r.predict(model, ['algebra', 'cell']).tolist(), [3, 3])

    def test_inner_index_excludes_validation_tasks_and_duplicate_groups(self):
        texts = [f'exclusive_group_{i//2} query_{i}' for i in range(12)]
        groups = [str(i//2) for i in range(12)]
        q = np.tile([.1, .7, .2, .4], (12, 1))
        banks = []
        original = r._index
        def inspect(texts, documents):
            banks.append(list(texts))
            return original(texts, documents)
        with patch.object(r, '_index', inspect):
            model = r.fit_select(texts, q, groups, DOCS)
        self.assertEqual(len(banks), len(model['source_cv']['folds']) + 1)
        for bank, fold in zip(banks, model['source_cv']['folds']):
            self.assertFalse(set(fold['train_groups']) & set(fold['validation_groups']))
            for group in fold['validation_groups']:
                self.assertFalse(any(f'exclusive_group_{group} ' in text for text in bank))
            self.assertEqual(len(bank), fold['train_tasks'])

    def test_learns_utility_and_roundtrips_without_labels(self):
        texts = ['solve polynomial equation' if i % 2 else 'search evidence source' for i in range(32)]
        q = np.asarray([[.1, .9, .1, .3] if i % 2 else [.1, .1, .1, .8] for i in range(32)])
        model = r.fit_select(texts, q, [str(i) for i in range(32)], DOCS)
        self.assertFalse(model['force_trace'])
        queries = ['polynomial equation solve', 'source evidence search']
        choices = r.predict(model, queries)
        self.assertEqual(choices.tolist(), [1, 3])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'router.json'
            r.dump(model, path)
            restored = r.load(path)
            self.assertEqual(r.predict(restored, queries).tolist(), choices.tolist())
            contents = json.loads(path.read_text())
            contents['fit']['index']['documents'][1] = 'tampered skill'
            path.write_text(json.dumps(contents))
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                r.load(path)
        # Passing a task record, potentially containing gold, is rejected.
        with self.assertRaises(TypeError):
            r.predict(model, [{'question': 'algebra', 'answer': 'gold'}])

    def test_insufficient_groups_never_uses_training_fit_as_validation(self):
        model = r.fit_select(['one task', 'duplicate'], [[0, 1, 0, 0]] * 2,
                             ['same', 'same'], DOCS)
        self.assertTrue(model['force_trace'])
        self.assertEqual(model['source_cv']['fallback_reason'], 'insufficient_groups')


if __name__ == '__main__':
    unittest.main()
