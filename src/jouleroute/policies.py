from __future__ import annotations

from dataclasses import dataclass

from .types import ActionPlan, Request


@dataclass
class PolicyContext:
    prev_thermal: float = 0.5


class BasePolicy:
    name: str = "base"

    def choose(self, req: Request, ctx: PolicyContext) -> ActionPlan:
        raise NotImplementedError


class StaticPolicy(BasePolicy):
    name = "static_tuned"

    def choose(self, req: Request, ctx: PolicyContext) -> ActionPlan:
        return ActionPlan(
            policy_name=self.name,
            model_tier="medium",
            context_budget=3072,
            cache_mode="standard",
            speculative_decode=False,
        )


class RoutingOnlyPolicy(BasePolicy):
    name = "routing_only"

    def choose(self, req: Request, ctx: PolicyContext) -> ActionPlan:
        hard = req.difficulty > 0.72 or req.retrieval_need > 0.7
        tier = "medium" if hard else "small"
        return ActionPlan(
            policy_name=self.name,
            model_tier=tier,
            context_budget=3072,
            cache_mode="standard",
            speculative_decode=False,
        )


class UnifiedAdaptivePolicy(BasePolicy):
    name = "unified_adaptive"

    def choose(self, req: Request, ctx: PolicyContext) -> ActionPlan:
        thermal_risk = max(req.thermal_state, ctx.prev_thermal)
        hard = (
            req.difficulty > 0.62
            or req.retrieval_need > 0.58
            or req.prompt_tokens > 2800
        )

        if hard:
            tier = "medium"
        elif thermal_risk > 0.82 and req.battery_state < 0.4:
            tier = "small"
        else:
            tier = "small"

        if req.retrieval_need > 0.75:
            context_budget = 4096
        elif req.difficulty < 0.3 and req.reuse_score > 0.72 and req.retrieval_need < 0.45:
            context_budget = 2048
        else:
            context_budget = 3072

        if req.reuse_score > 0.68 and req.retrieval_need < 0.72:
            cache_mode = "prefix_reuse"
        elif req.retrieval_need > 0.68:
            cache_mode = "heavy_hitter"
        else:
            cache_mode = "standard"

        speculative = (
            req.output_tokens > 220
            and req.difficulty < 0.5
            and req.retrieval_need < 0.6
            and thermal_risk < 0.82
        )

        return ActionPlan(
            policy_name=self.name,
            model_tier=tier,
            context_budget=context_budget,
            cache_mode=cache_mode,
            speculative_decode=speculative,
        )


def policy_from_name(name: str) -> BasePolicy:
    registry = {
        "static_tuned": StaticPolicy,
        "routing_only": RoutingOnlyPolicy,
        "unified_adaptive": UnifiedAdaptivePolicy,
    }
    try:
        return registry[name]()
    except KeyError as exc:
        known = ", ".join(sorted(registry))
        raise ValueError(f"Unknown policy '{name}'. Known: {known}") from exc
