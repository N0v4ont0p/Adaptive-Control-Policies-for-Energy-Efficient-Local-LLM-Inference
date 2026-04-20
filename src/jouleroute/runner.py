from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .adapters import backend_from_name
from .policies import PolicyContext, policy_from_name
from .types import Observation
from .workload import load_trace


def run_policy(
    trace_path: str,
    policy_name: str,
    seed: int,
    output_dir: str,
    backend_name: str = "simulator",
    backend_config: dict[str, Any] | None = None,
) -> dict[str, float | int | str]:
    requests = load_trace(trace_path)
    policy = policy_from_name(policy_name)
    backend = backend_from_name(backend_name, config=backend_config)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    observations: list[Observation] = []
    ctx = PolicyContext()
    for req in requests:
        action = policy.choose(req, ctx)
        obs = backend.run_request(req=req, action=action, seed=seed)
        observations.append(obs)
        ctx.prev_thermal = obs.thermal_out

    csv_path = out_dir / f"{Path(trace_path).stem}__{policy_name}__{backend_name}__seed{seed}.csv"
    _write_observations_csv(csv_path, observations)

    summary = _summarize(
        observations,
        trace_name=Path(trace_path).name,
        policy_name=policy_name,
        seed=seed,
        backend_name=backend_name,
    )
    json_path = out_dir / f"{Path(trace_path).stem}__{policy_name}__{backend_name}__seed{seed}.summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def _write_observations_csv(csv_path: Path, observations: list[Observation]) -> None:
    if not observations:
        raise ValueError("No observations to write")

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(observations[0]).keys()))
        writer.writeheader()
        for obs in observations:
            writer.writerow(asdict(obs))


def _summarize(
    observations: list[Observation],
    trace_name: str,
    policy_name: str,
    seed: int,
    backend_name: str,
) -> dict[str, float | int | str]:
    n = len(observations)
    total_energy = sum(x.energy_j for x in observations)
    total_latency = sum(x.latency_ms for x in observations)
    successes = sum(x.task_success for x in observations)
    avg_quality = sum(x.quality_score for x in observations) / n
    avg_latency = total_latency / n
    avg_energy = total_energy / n

    return {
        "trace": trace_name,
        "policy": policy_name,
        "backend": backend_name,
        "seed": seed,
        "requests": n,
        "successes": successes,
        "success_rate": round(successes / n, 6),
        "avg_quality": round(avg_quality, 6),
        "avg_latency_ms": round(avg_latency, 6),
        "avg_energy_j": round(avg_energy, 6),
        "task_success_per_joule": round(successes / total_energy, 6),
        "total_energy_j": round(total_energy, 6),
        "total_latency_ms": round(total_latency, 4),
    }
