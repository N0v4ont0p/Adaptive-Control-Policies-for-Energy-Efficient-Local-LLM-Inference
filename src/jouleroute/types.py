from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    request_id: str
    workload: str
    difficulty: float
    prompt_tokens: int
    output_tokens: int
    reuse_score: float
    retrieval_need: float
    thermal_state: float
    battery_state: float


@dataclass(frozen=True)
class ActionPlan:
    policy_name: str
    model_tier: str
    context_budget: int
    cache_mode: str
    speculative_decode: bool


@dataclass(frozen=True)
class Observation:
    request_id: str
    workload: str
    policy_name: str
    model_tier: str
    context_budget: int
    cache_mode: str
    speculative_decode: bool
    latency_ms: float
    energy_j: float
    quality_score: float
    task_success: int
    thermal_out: float
