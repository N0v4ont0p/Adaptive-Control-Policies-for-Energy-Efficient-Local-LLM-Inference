from __future__ import annotations

from typing import Any

from ..types import ActionPlan, Observation, Request


class InferenceBackend:
    name: str = "base"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}

    def run_request(self, req: Request, action: ActionPlan, seed: int) -> Observation:
        raise NotImplementedError
