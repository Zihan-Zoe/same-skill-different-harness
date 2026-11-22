from __future__ import annotations

import unittest

from agentrx_stratified import evaluation_evidence


class EvaluationEvidenceTests(unittest.TestCase):
    def test_valid_wrong_livemath_label_is_semantic_not_contract_or_recall(self):
        row = {"benchmark": "LiveMath", "task_id": "202511:28", "score": 0}
        evidence = evaluation_evidence(row, {"predicted_label": "D", "response": "<answer>D</answer>",
                                             "hard": False}, [])
        self.assertEqual(evidence["answer_relation"], "valid_label_semantic_mismatch")
        self.assertNotIn(6, evidence["allowed_failure_cases"])
        self.assertNotIn(8, evidence["allowed_failure_cases"])
        self.assertIn(9, evidence["allowed_failure_cases"])

    def test_squad_reference_containment_makes_span_contract_eligible(self):
        row = {"benchmark": "SQuAD", "task_id": "squad1.1:dev:572870b2ff5b5019007da225", "score": 0}
        raw = {"answer": "Based on context, **Eugene Fama** is the answer.", "exact_match": 0, "f1": .4}
        evidence = evaluation_evidence(row, raw, [])
        self.assertEqual(evidence["answer_relation"], "reference_contained_in_prediction")
        self.assertIn(8, evidence["allowed_failure_cases"])
        self.assertNotIn(6, evidence["allowed_failure_cases"])

    def test_squad_semantic_mismatch_requires_non_contract_evidence_or_abstention(self):
        row = {"benchmark": "SQuAD", "task_id": "squad1.1:dev:572870b2ff5b5019007da225", "score": 0}
        evidence = evaluation_evidence(row, {"answer": "Milton Friedman", "exact_match": 0, "f1": 0}, [])
        self.assertEqual(evidence["answer_relation"], "semantic_mismatch_or_no_overlap")
        self.assertNotIn(8, evidence["allowed_failure_cases"])
        self.assertNotIn(6, evidence["allowed_failure_cases"])

    def test_fullwiki_wrong_recall_is_eligible_but_semantic_mismatch_is_not_contract(self):
        row = {"benchmark": "Hotpot FullWiki", "task_id": "hotpotqa:5a7f392b55429934daa2fd26", "score": 0}
        evidence = evaluation_evidence(row, {"answer": "Manchester United", "exact_match": 0, "f1": 0}, [])
        self.assertIn(6, evidence["allowed_failure_cases"])
        self.assertNotIn(8, evidence["allowed_failure_cases"])


if __name__ == "__main__":
    unittest.main()
