from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .types import Request


def _validate_range(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


def load_trace(path: str | Path) -> list[Request]:
    trace_path = Path(path)
    if not trace_path.exists():
        raise FileNotFoundError(f"Trace not found: {trace_path}")

    requests: list[Request] = []
    with trace_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            req = Request(
                request_id=str(row["request_id"]),
                workload=str(row["workload"]),
                difficulty=float(row["difficulty"]),
                prompt_tokens=int(row["prompt_tokens"]),
                output_tokens=int(row["output_tokens"]),
                reuse_score=float(row["reuse_score"]),
                retrieval_need=float(row["retrieval_need"]),
                thermal_state=float(row["thermal_state"]),
                battery_state=float(row["battery_state"]),
            )
            _validate_request(req, trace_path, line_no)
            requests.append(req)

    if not requests:
        raise ValueError(f"Trace has no requests: {trace_path}")
    return requests


def _validate_request(req: Request, trace_path: Path, line_no: int) -> None:
    if req.prompt_tokens <= 0 or req.output_tokens <= 0:
        raise ValueError(
            f"Invalid token counts at {trace_path}:{line_no} "
            f"(prompt={req.prompt_tokens}, output={req.output_tokens})"
        )
    _validate_range("difficulty", req.difficulty)
    _validate_range("reuse_score", req.reuse_score)
    _validate_range("retrieval_need", req.retrieval_need)
    _validate_range("thermal_state", req.thermal_state)
    _validate_range("battery_state", req.battery_state)


def iter_trace(paths: Iterable[str | Path]) -> list[Request]:
    merged: list[Request] = []
    for path in paths:
        merged.extend(load_trace(path))
    return merged
