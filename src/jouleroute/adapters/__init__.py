from __future__ import annotations

from typing import Any

from .base import InferenceBackend
from .llamacpp_backend import LlamaCppBackend
from .simulator_backend import SimulatorBackend


def backend_from_name(name: str, config: dict[str, Any] | None = None) -> InferenceBackend:
    registry: dict[str, type[InferenceBackend]] = {
        "simulator": SimulatorBackend,
        "llamacpp": LlamaCppBackend,
    }
    try:
        return registry[name](config=config)
    except KeyError as exc:
        known = ", ".join(sorted(registry))
        raise ValueError(f"Unknown backend '{name}'. Known: {known}") from exc
