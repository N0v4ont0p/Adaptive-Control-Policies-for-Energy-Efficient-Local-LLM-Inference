from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.jouleroute.runner import run_policy


def _make_trace(path: Path, scenario: str) -> None:
    rows: list[dict[str, float | int | str]] = []
    for i in range(90):
        if scenario == "thermal":
            thermal_state = 0.82 + (i % 5) * 0.03
            battery_state = 0.35 - (i % 4) * 0.04
            retrieval = 0.55 + (i % 3) * 0.08
            prompt = 1600 + (i % 7) * 280
        elif scenario == "retrieval":
            thermal_state = 0.58 + (i % 4) * 0.05
            battery_state = 0.62 - (i % 4) * 0.06
            retrieval = 0.72 + (i % 4) * 0.06
            prompt = 2200 + (i % 6) * 320
        else:
            raise ValueError("unknown scenario")

        row = {
            "request_id": f"{scenario}_{i:03d}",
            "workload": ["chat", "rag", "agent"][i % 3],
            "difficulty": min(1.0, 0.42 + (i % 8) * 0.07),
            "prompt_tokens": prompt,
            "output_tokens": 130 + (i % 6) * 35,
            "reuse_score": max(0.0, min(1.0, 0.5 + (i % 5) * 0.08 - (0.04 if scenario == 'retrieval' else 0.0))),
            "retrieval_need": min(1.0, retrieval),
            "thermal_state": min(1.0, thermal_state),
            "battery_state": max(0.05, battery_state),
        }
        rows.append(row)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


class RobustnessStressTests(unittest.TestCase):
    def test_unified_policy_noncatastrophic_under_stress(self) -> None:
        seeds = [7, 13, 29, 43, 59]
        scenarios = ["thermal", "retrieval"]

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            for scenario in scenarios:
                trace = tmp / f"{scenario}.jsonl"
                _make_trace(trace, scenario)

                static_scores: list[float] = []
                unified_scores: list[float] = []
                unified_success: list[float] = []
                for seed in seeds:
                    s = run_policy(
                        trace_path=str(trace),
                        policy_name="static_tuned",
                        seed=seed,
                        output_dir=d,
                        backend_name="simulator",
                    )
                    u = run_policy(
                        trace_path=str(trace),
                        policy_name="unified_adaptive",
                        seed=seed,
                        output_dir=d,
                        backend_name="simulator",
                    )
                    static_scores.append(float(s["task_success_per_joule"]))
                    unified_scores.append(float(u["task_success_per_joule"]))
                    unified_success.append(float(u["success_rate"]))

                static_mean = sum(static_scores) / len(static_scores)
                unified_mean = sum(unified_scores) / len(unified_scores)
                success_mean = sum(unified_success) / len(unified_success)

                # Robustness bar: no catastrophic collapse under stress.
                self.assertGreaterEqual(unified_mean, static_mean * 0.92)
                self.assertGreater(success_mean, 0.62)


if __name__ == "__main__":
    unittest.main()
