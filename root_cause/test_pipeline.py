from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pipeline import attribute, check, normalize, upstream_validator


class PipelineTests(unittest.TestCase):
    def test_pinned_upstream_accepts_fullwiki_ir_and_locates_terminal_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "result.json"
            conversation = source.with_name("conversation.json")
            conversation.write_text(json.dumps([
                {"role": "user", "content": "Question:\nWho?"},
                {"role": "assistant", "content": "<search>who</search>"},
                {"role": "user", "content": "Tool observation:\nresult"},
            ]))
            raw = {"error": "RuntimeError: task budget exhausted: target turn cap",
                   "telemetry": {"tool_calls": [{"action": "search", "argument": "who", "error": ""}]}}
            source.write_text(json.dumps(raw))
            row = {"execution_id": "test", "benchmark": "Hotpot FullWiki"}
            ir, coverage = normalize(row, raw, source)
            upstream_validator()(ir)
            self.assertTrue(coverage["model_visible_tool_observations"])
            violations = check(row, raw, source, ir)
            attribution = attribute(row, violations)
            self.assertEqual(attribution["top_level_root"], "horizon_termination")
            self.assertEqual(attribution["critical_step"], 4)

    def test_earlier_tool_error_prevents_cap_from_becoming_confirmed_root(self):
        row = {"benchmark": "Hotpot FullWiki"}
        violations = [
            {"kind": "invalid_action", "candidate_root": "execution_tool", "provenance": "direct_log", "ir_step": 3},
            {"kind": "task_budget_exhausted", "candidate_root": "horizon_termination", "provenance": "direct_log", "ir_step": 9},
        ]
        result = attribute(row, violations)
        self.assertIsNone(result["top_level_root"])
        self.assertEqual(result["status"], "candidate_only")

    def test_unclosed_final_answer_is_answer_contract_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "result.json"
            source.with_name("conversation.json").write_text(json.dumps([
                {"role": "user", "content": "Question:\nWho?"},
                {"role": "assistant", "content": "<answer>Unfinished answer"},
            ]))
            raw = {"answer": "", "error": "", "telemetry": {"tool_calls": [
                {"action": "invalid", "argument": "", "error": "ValueError: expected one action"}]}}
            source.write_text(json.dumps(raw))
            row = {"execution_id": "test", "benchmark": "Hotpot FullWiki"}
            ir, _ = normalize(row, raw, source)
            violations = check(row, raw, source, ir)
            self.assertEqual(violations[0]["kind"], "invalid_final_answer_envelope")
            result = attribute(row, violations)
            self.assertEqual(result["top_level_root"], "evaluation_answer_contract")
            self.assertEqual(result["critical_step"], 2)

    def test_ucsb_posthoc_flags_are_candidates_without_localized_step(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "result.json"
            raw = {"selected": {"prompt": "Follow prerequisites", "interaction": [{"role": "user", "content": "Do task"}],
                                "evaluation": {"constraint_not_violated": False, "database_match": False}}}
            source.write_text(json.dumps(raw))
            row = {"execution_id": "test", "benchmark": "UCSB SOP"}
            ir, _ = normalize(row, raw, source)
            upstream_validator()(ir)
            result = attribute(row, check(row, raw, source, ir))
            self.assertEqual(result["candidate_roots"], ["procedural", "state_grounding"])
            self.assertIsNone(result["critical_step"])

    def test_nine_benchmark_ir_adapters_validate(self):
        samples = {
            "Hotpot FullWiki": {"answer": "wrong"},
            "Hotpot Context": {"answer": "wrong"},
            "LiveMath": {"response": "work", "predicted_label": "B"},
            "SimpleQA": {"answer": "wrong"},
            "SQuAD": {"answer": "wrong"},
            "UCSB SOP": {"selected": {"prompt": "Do task", "interaction": [{"role": "user", "content": "Do task"}]}},
            "Amazon": {"attempts": [{"messages": [{"role": "user", "content": "Do task"}]}], "selected_attempt": 0},
            "BigCode": {"attempts": [{"solution": "pass", "evaluation": {"status": "fail", "passed": False}}]},
            "Spreadsheet": {"cases": []},
        }
        validate = upstream_validator()
        with tempfile.TemporaryDirectory() as directory:
            for benchmark, raw in samples.items():
                with self.subTest(benchmark=benchmark):
                    source = Path(directory) / benchmark / "result.json"
                    source.parent.mkdir()
                    source.write_text(json.dumps(raw))
                    row = {"execution_id": benchmark, "benchmark": benchmark, "harness": "H0"}
                    ir, _ = normalize(row, raw, source)
                    validate(ir)

    def test_hidden_test_failure_is_not_a_diagnosed_reasoning_root(self):
        row = {"benchmark": "BigCode", "execution_id": "code"}
        raw = {"attempts": [{"solution": "return 1", "evaluation": {"status": "fail", "passed": False}}]}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "result.json"
            source.write_text(json.dumps(raw))
            ir, _ = normalize(row, raw, source)
            self.assertEqual(check(row, raw, source, ir), [])

    def test_spreadsheet_execution_timeout_is_horizon(self):
        row = {"benchmark": "Spreadsheet", "execution_id": "sheet"}
        raw = {"cases": [{"case": "1", "exec_ok": False, "error": "timeout after 120s"}]}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "result.json"
            source.write_text(json.dumps(raw))
            ir, _ = normalize(row, raw, source)
            result = attribute(row, check(row, raw, source, ir))
            self.assertEqual(result["top_level_root"], "horizon_termination")

    def test_malformed_final_before_cap_is_answer_contract(self):
        row = {"benchmark": "Hotpot FullWiki"}
        violations = [
            {"kind": "invalid_final_answer_envelope", "candidate_root": "evaluation_answer_contract",
             "provenance": "direct_log", "ir_step": 3},
            {"kind": "task_budget_exhausted", "candidate_root": "horizon_termination",
             "provenance": "direct_log", "ir_step": 5},
        ]
        result = attribute(row, violations)
        self.assertEqual(result["top_level_root"], "evaluation_answer_contract")
        self.assertEqual(result["critical_step"], 3)


if __name__ == "__main__":
    unittest.main()
