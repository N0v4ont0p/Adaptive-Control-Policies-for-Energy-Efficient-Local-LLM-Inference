from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.jouleroute.runner import run_policy
from src.jouleroute.stats import bootstrap_ci, cohens_d_paired


class StatisticalEffectsTests(unittest.TestCase):
    def test_unified_improves_chat_efficiency_with_positive_bootstrap_ci(self) -> None:
        trace = Path("workloads/chat_trace.jsonl")
        self.assertTrue(trace.exists(), "workloads/chat_trace.jsonl is required")

        seeds = [7, 13, 29, 43, 59, 71, 89, 101, 131]
        with tempfile.TemporaryDirectory() as d:
            static_vals: list[float] = []
            unified_vals: list[float] = []
            success_rate_diffs: list[float] = []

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
                static_vals.append(float(s["task_success_per_joule"]))
                unified_vals.append(float(u["task_success_per_joule"]))
                success_rate_diffs.append(float(u["success_rate"]) - float(s["success_rate"]))

            paired_deltas = [u - s for s, u in zip(static_vals, unified_vals)]
            mean_delta, ci_lo, ci_hi = bootstrap_ci(paired_deltas, iters=3000, seed=11)
            effect = cohens_d_paired(unified_vals, static_vals)

            self.assertGreater(mean_delta, 0.0)
            self.assertGreater(ci_lo, 0.0)
            # Practical effect threshold for pilot-scale paper claims.
            self.assertGreater(effect, 0.8)

            # Guardrail: quality/success drop cannot be catastrophic.
            mean_success_diff = sum(success_rate_diffs) / len(success_rate_diffs)
            self.assertGreater(mean_success_diff, -0.15)


if __name__ == "__main__":
    unittest.main()
