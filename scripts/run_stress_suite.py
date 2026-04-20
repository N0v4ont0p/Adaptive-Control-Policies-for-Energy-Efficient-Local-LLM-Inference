from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.jouleroute.runner import run_policy


def _gen_stress_trace(path: Path, scenario: str, n: int, seed: int) -> None:
    rng = random.Random(seed)
    rows: list[dict[str, float | int | str]] = []
    for i in range(n):
        if scenario == "thermal_spike":
            thermal = min(1.0, 0.75 + rng.random() * 0.25)
            battery = max(0.1, 0.5 - rng.random() * 0.35)
            difficulty = min(1.0, 0.55 + rng.random() * 0.4)
        elif scenario == "retrieval_heavy":
            thermal = min(1.0, 0.45 + rng.random() * 0.3)
            battery = max(0.15, 0.6 - rng.random() * 0.3)
            difficulty = min(1.0, 0.45 + rng.random() * 0.45)
        elif scenario == "long_context":
            thermal = min(1.0, 0.5 + rng.random() * 0.35)
            battery = max(0.2, 0.55 - rng.random() * 0.28)
            difficulty = min(1.0, 0.4 + rng.random() * 0.45)
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        workload = ["chat", "rag", "agent"][i % 3]
        prompt_tokens = 800 + (i % 7) * 420
        if scenario == "long_context":
            prompt_tokens += 1800
        output_tokens = 140 + (i % 5) * 45

        rows.append(
            {
                "request_id": f"{scenario}_{i:04d}",
                "workload": workload,
                "difficulty": round(difficulty, 6),
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "reuse_score": round(max(0.0, min(1.0, rng.gauss(0.45, 0.2))), 6),
                "retrieval_need": round(max(0.0, min(1.0, rng.gauss(0.75 if scenario == 'retrieval_heavy' else 0.55, 0.22))), 6),
                "thermal_state": round(thermal, 6),
                "battery_state": round(battery, 6),
            }
        )

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    scenarios = ["thermal_spike", "retrieval_heavy", "long_context"]
    policies = ["static_tuned", "unified_adaptive"]
    seeds = [5, 11, 17, 23, 31]

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | int | str]] = []
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        for scenario in scenarios:
            trace_path = tmp / f"{scenario}.jsonl"
            _gen_stress_trace(trace_path, scenario=scenario, n=120, seed=101)
            for seed in seeds:
                for policy in policies:
                    row = run_policy(
                        trace_path=str(trace_path),
                        policy_name=policy,
                        seed=seed,
                        output_dir=str(out_dir),
                        backend_name="simulator",
                    )
                    row["scenario"] = scenario
                    rows.append(row)

    summary_path = out_dir / "stress_suite_summary.json"
    summary_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # Minimal publication guardrails for robustness reporting.
    for scenario in scenarios:
        static_vals = [
            float(r["task_success_per_joule"])
            for r in rows
            if r["scenario"] == scenario and r["policy"] == "static_tuned"
        ]
        unified_vals = [
            float(r["task_success_per_joule"])
            for r in rows
            if r["scenario"] == scenario and r["policy"] == "unified_adaptive"
        ]
        static_mean = sum(static_vals) / len(static_vals)
        unified_mean = sum(unified_vals) / len(unified_vals)
        delta_pct = ((unified_mean - static_mean) / static_mean) * 100.0
        print(
            f"{scenario}: static_mean={static_mean:.6f}, "
            f"unified_mean={unified_mean:.6f}, delta_pct={delta_pct:.2f}%"
        )

    print(f"Wrote stress summary: {summary_path}")


if __name__ == "__main__":
    main()
