from __future__ import annotations

import unittest

from src.jouleroute.stats import (
    bootstrap_ci,
    ci95_normal,
    cohens_d_paired,
    mean,
    paired_permutation_pvalue,
)


class StatsTests(unittest.TestCase):
    def test_ci95_normal_contains_mean(self) -> None:
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        m, lo, hi = ci95_normal(vals)
        self.assertAlmostEqual(m, mean(vals), places=8)
        self.assertLessEqual(lo, m)
        self.assertGreaterEqual(hi, m)

    def test_bootstrap_ci_contains_mean(self) -> None:
        vals = [0.1, 0.4, 0.9, 1.2, 1.7, 1.9]
        m, lo, hi = bootstrap_ci(vals, iters=2000, seed=3)
        self.assertLessEqual(lo, m)
        self.assertGreaterEqual(hi, m)

    def test_cohens_d_and_paired_permutation(self) -> None:
        a = [2.0, 2.4, 2.8, 3.0, 3.3, 3.7]
        b = [1.4, 1.9, 2.1, 2.3, 2.7, 3.0]
        d = cohens_d_paired(a, b)
        p = paired_permutation_pvalue(a, b, iters=3000, seed=7)
        self.assertGreater(d, 0.8)
        self.assertLess(p, 0.05)


if __name__ == "__main__":
    unittest.main()
