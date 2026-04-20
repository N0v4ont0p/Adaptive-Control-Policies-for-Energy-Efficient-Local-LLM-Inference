from __future__ import annotations

from ..simulator import simulate_request
from ..types import ActionPlan, Observation, Request
from .base import InferenceBackend


class SimulatorBackend(InferenceBackend):
    name = "simulator"

    def run_request(self, req: Request, action: ActionPlan, seed: int) -> Observation:
        return simulate_request(req=req, action=action, seed=seed)
