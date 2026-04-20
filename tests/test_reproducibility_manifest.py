from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.jouleroute.runner import run_policy


class ReproducibilityManifestTests(unittest.TestCase):
    def test_fixed_seed_outputs_match_golden_manifest(self) -> None:
        manifest_path = Path("tests/fixtures/repro_manifest.json")
        trace_path = Path("tests/fixtures/repro_trace.jsonl")

        self.assertTrue(manifest_path.exists(), "Missing tests/fixtures/repro_manifest.json")
        self.assertTrue(trace_path.exists(), "Missing tests/fixtures/repro_trace.jsonl")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        seed = int(manifest["seed"])
        backend = str(manifest["backend"])
        expected = manifest["expected"]

        with tempfile.TemporaryDirectory() as d:
            for policy_name, expected_summary in expected.items():
                summary = run_policy(
                    trace_path=str(trace_path),
                    policy_name=policy_name,
                    seed=seed,
                    output_dir=d,
                    backend_name=backend,
                )
                for metric_name, expected_value in expected_summary.items():
                    actual_value = summary[metric_name]
                    if isinstance(expected_value, float):
                        self.assertAlmostEqual(float(actual_value), expected_value, places=6)
                    else:
                        self.assertEqual(actual_value, expected_value)


if __name__ == "__main__":
    unittest.main()
