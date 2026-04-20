from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.jouleroute.workload import load_trace


class WorkloadTests(unittest.TestCase):
    def test_load_trace_parses_rows(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace.jsonl"
            row = {
                "request_id": "r1",
                "workload": "chat",
                "difficulty": 0.5,
                "prompt_tokens": 100,
                "output_tokens": 50,
                "reuse_score": 0.6,
                "retrieval_need": 0.4,
                "thermal_state": 0.5,
                "battery_state": 0.7,
            }
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            requests = load_trace(path)
            self.assertEqual(len(requests), 1)
            self.assertEqual(requests[0].request_id, "r1")


if __name__ == "__main__":
    unittest.main()
