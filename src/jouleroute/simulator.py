from __future__ import annotations

import hashlib
import random

from .types import ActionPlan, Observation, Request


def _noise(seed: int, request_id: str) -> float:
    digest = hashlib.sha256(f"{seed}:{request_id}".encode("utf-8")).hexdigest()
    local_seed = int(digest[:16], 16)
    rng = random.Random(local_seed)
    return rng.uniform(-1.0, 1.0)


def simulate_request(req: Request, action: ActionPlan, seed: int) -> Observation:
    base_complexity = req.prompt_tokens * 0.004 + req.output_tokens * 0.018

    tier_latency_mult = 1.0 if action.model_tier == "small" else 1.34
    tier_quality_bias = -0.06 if action.model_tier == "small" else 0.05
    tier_energy_mult = 1.0 if action.model_tier == "small" else 1.5

    context_ratio = action.context_budget / 3072
    context_latency_mult = 1.0 + max(0.0, context_ratio - 1.0) * 0.22
    context_energy_mult = 1.0 + max(0.0, context_ratio - 1.0) * 0.28
    if action.context_budget < req.prompt_tokens:
        context_penalty = min(0.18, (req.prompt_tokens - action.context_budget) / req.prompt_tokens * 0.25)
    else:
        context_penalty = 0.0

    if action.cache_mode == "prefix_reuse":
        cache_latency_mult = 1.0 - 0.18 * req.reuse_score
        cache_energy_mult = 1.0 - 0.15 * req.reuse_score
        cache_quality_bias = -0.01 if req.retrieval_need > 0.8 else 0.0
    elif action.cache_mode == "heavy_hitter":
        cache_latency_mult = 0.95
        cache_energy_mult = 0.94
        cache_quality_bias = 0.02 if req.retrieval_need > 0.7 else -0.01
    else:
        cache_latency_mult = 1.0
        cache_energy_mult = 1.0
        cache_quality_bias = 0.0

    if action.speculative_decode:
        acceptance = max(0.25, 1.0 - req.difficulty * 0.8)
        spec_latency_mult = 1.0 - 0.24 * acceptance
        spec_energy_mult = 1.0 - 0.17 * acceptance
        spec_quality_bias = -0.008
    else:
        spec_latency_mult = 1.0
        spec_energy_mult = 1.0
        spec_quality_bias = 0.0

    thermal_latency_mult = 1.0 + max(0.0, req.thermal_state - 0.72) * 0.55
    thermal_energy_mult = 1.0 + max(0.0, req.thermal_state - 0.72) * 0.28

    noise = _noise(seed, req.request_id)
    jitter = 1.0 + noise * 0.04

    latency_ms = (
        120.0
        + base_complexity * 100.0
        * tier_latency_mult
        * context_latency_mult
        * cache_latency_mult
        * spec_latency_mult
        * thermal_latency_mult
        * jitter
    )

    energy_j = (
        0.35
        + base_complexity * 0.95
        * tier_energy_mult
        * context_energy_mult
        * cache_energy_mult
        * spec_energy_mult
        * thermal_energy_mult
        * jitter
    )

    quality_score = (
        0.82
        - req.difficulty * 0.24
        + tier_quality_bias
        + cache_quality_bias
        + spec_quality_bias
        - context_penalty
        + (noise * 0.015)
    )
    quality_score = max(0.0, min(1.0, quality_score))

    success = 1 if quality_score >= 0.63 else 0

    thermal_out = min(
        1.0,
        max(
            0.0,
            req.thermal_state * 0.91
            + (0.055 if action.model_tier == "medium" else 0.028)
            + (0.02 if action.context_budget > 3072 else 0.0)
            - (0.014 if action.speculative_decode else 0.0),
        ),
    )

    return Observation(
        request_id=req.request_id,
        workload=req.workload,
        policy_name=action.policy_name,
        model_tier=action.model_tier,
        context_budget=action.context_budget,
        cache_mode=action.cache_mode,
        speculative_decode=action.speculative_decode,
        latency_ms=round(latency_ms, 4),
        energy_j=round(energy_j, 6),
        quality_score=round(quality_score, 6),
        task_success=success,
        thermal_out=round(thermal_out, 6),
    )
