from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.jouleroute.runner import run_policy


class RunnerTests(unittest.TestCase):
    def test_run_policy_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            trace_path = Path(d) / "trace.jsonl"
            row = {
                "request_id": "r1",
                "workload": "chat",
                "difficulty": 0.45,
                "prompt_tokens": 600,
                "output_tokens": 140,
                "reuse_score": 0.7,
                "retrieval_need": 0.3,
                "thermal_state": 0.5,
                "battery_state": 0.8,
            }
            trace_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            out_dir = Path(d) / "out"
            summary = run_policy(
                str(trace_path),
                "static_tuned",
                seed=7,
                output_dir=str(out_dir),
                backend_name="simulator",
            )

            self.assertEqual(summary["requests"], 1)
            self.assertIn("task_success_per_joule", summary)
            self.assertEqual(summary["backend"], "simulator")
            csv_files = list(out_dir.glob("*.csv"))
            json_files = list(out_dir.glob("*.summary.json"))
            self.assertEqual(len(csv_files), 1)
            self.assertEqual(len(json_files), 1)

    def test_run_policy_unknown_backend_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            trace_path = Path(d) / "trace.jsonl"
            row = {
                "request_id": "r1",
                "workload": "chat",
                "difficulty": 0.45,
                "prompt_tokens": 600,
                "output_tokens": 140,
                "reuse_score": 0.7,
                "retrieval_need": 0.3,
                "thermal_state": 0.5,
                "battery_state": 0.8,
            }
            trace_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                run_policy(
                    str(trace_path),
                    "static_tuned",
                    seed=7,
                    output_dir=str(Path(d) / "out"),
                    backend_name="unknown",
                )


if __name__ == "__main__":
    unittest.main()
