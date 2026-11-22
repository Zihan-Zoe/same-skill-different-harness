from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .runner import actionable_error, generic_error, load_tasks, resolved_config


class ControlledRootInductionTests(unittest.TestCase):
    def test_feedback_differs_only_in_diagnostic_content(self) -> None:
        generic = generic_error()
        targeted = actionable_error("Search", {"query": "x"})
        self.assertIn("failed", generic.lower())
        self.assertIn("not committed", targeted)
        self.assertIn("Retry the identical", targeted)
        self.assertNotIn("identical", generic)

    def test_source_side_task_manifest_is_deterministic(self) -> None:
        root = Path(__file__).resolve().parents[3]
        config_path = Path(__file__).with_name("config.json")
        config = json.loads(config_path.read_text())
        first, first_sources = load_tasks(config)
        second, second_sources = load_tasks(config)
        self.assertEqual(first_sources, second_sources)
        self.assertEqual(
            {key: [row["id"] for row in value] for key, value in first.items()},
            {key: [row["id"] for row in value] for key, value in second.items()},
        )
        self.assertTrue(all(len(value) == 15 for value in first.values()))
        self.assertFalse(config["test_access"])
        self.assertTrue(root.is_dir())

    def test_resolved_config_counts_crossed_jobs(self) -> None:
        config_path = Path(__file__).with_name("config.json")
        value = resolved_config(config_path, ["http://localhost:8000/v1"], 4)
        self.assertEqual(value["resolved_task_count"], 45)
        self.assertEqual(value["resolved_execution_count"], 180)


if __name__ == "__main__":
    unittest.main()
