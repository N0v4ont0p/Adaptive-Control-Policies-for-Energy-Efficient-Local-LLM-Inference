from __future__ import annotations

import math
import random


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("mean requires at least one value")
    return sum(values) / len(values)


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def ci95_normal(values: list[float]) -> tuple[float, float, float]:
    m = mean(values)
    if len(values) < 2:
        return m, m, m
    sem = sample_std(values) / math.sqrt(len(values))
    half = 1.96 * sem
    return m, m - half, m + half


def cohens_d_paired(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("cohens_d_paired requires equal non-empty samples")
    diffs = [x - y for x, y in zip(a, b)]
    sd = sample_std(diffs)
    if sd == 0:
        return 0.0
    return mean(diffs) / sd


def bootstrap_ci(
    values: list[float],
    *,
    iters: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    if not values:
        raise ValueError("bootstrap_ci requires at least one value")
    if len(values) == 1:
        v = values[0]
        return v, v, v

    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(iters):
        sample = [values[rng.randrange(0, n)] for _ in range(n)]
        means.append(mean(sample))

    means.sort()
    lo_idx = int((alpha / 2) * iters)
    hi_idx = int((1 - alpha / 2) * iters) - 1
    lo = means[max(0, min(iters - 1, lo_idx))]
    hi = means[max(0, min(iters - 1, hi_idx))]
    return mean(values), lo, hi


def paired_permutation_pvalue(
    a: list[float],
    b: list[float],
    *,
    iters: int = 4000,
    seed: int = 0,
) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("paired_permutation_pvalue requires equal non-empty samples")

    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(mean(diffs))
    if observed == 0.0:
        return 1.0

    rng = random.Random(seed)
    extreme = 0
    for _ in range(iters):
        signs = [1 if rng.random() < 0.5 else -1 for _ in diffs]
        perm_mean = abs(mean([d * s for d, s in zip(diffs, signs)]))
        if perm_mean >= observed:
            extreme += 1
    return (extreme + 1) / (iters + 1)
