from __future__ import annotations

import unittest

from src.jouleroute.policies import PolicyContext, policy_from_name
from src.jouleroute.types import Request


class PolicyTests(unittest.TestCase):
    def test_policy_registry(self) -> None:
        for name in ("static_tuned", "routing_only", "unified_adaptive"):
            policy = policy_from_name(name)
            self.assertEqual(policy.name, name)

    def test_unified_policy_prefers_reuse_mode(self) -> None:
        req = Request(
            request_id="x",
            workload="chat",
            difficulty=0.2,
            prompt_tokens=500,
            output_tokens=220,
            reuse_score=0.9,
            retrieval_need=0.2,
            thermal_state=0.3,
            battery_state=0.8,
        )
        policy = policy_from_name("unified_adaptive")
        action = policy.choose(req, PolicyContext())
        self.assertEqual(action.cache_mode, "prefix_reuse")

    def test_unified_policy_escalates_hard_request(self) -> None:
        req = Request(
            request_id="hard1",
            workload="rag",
            difficulty=0.81,
            prompt_tokens=3400,
            output_tokens=220,
            reuse_score=0.2,
            retrieval_need=0.88,
            thermal_state=0.5,
            battery_state=0.7,
        )
        policy = policy_from_name("unified_adaptive")
        action = policy.choose(req, PolicyContext())
        self.assertEqual(action.model_tier, "medium")
        self.assertEqual(action.context_budget, 4096)


if __name__ == "__main__":
    unittest.main()
