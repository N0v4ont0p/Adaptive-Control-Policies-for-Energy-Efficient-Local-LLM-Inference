from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

# Ensure scripts are runnable directly without manual PYTHONPATH setup.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.jouleroute.runner import run_policy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-seed policy research suite.")
    parser.add_argument("--backend", default="simulator", help="Backend: simulator or llamacpp")
    parser.add_argument(
        "--seeds",
        default="7,13,29,43,59,71,89,101,131",
        help="Comma-separated seed list",
    )
    parser.add_argument(
        "--backend-config",
        default="",
        help="Path to backend JSON config (optional)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    traces = [
        "workloads/chat_trace.jsonl",
        "workloads/rag_trace.jsonl",
        "workloads/agent_trace.jsonl",
    ]
    policies = ["static_tuned", "routing_only", "unified_adaptive"]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if not seeds:
        raise ValueError("At least one seed is required")
    out_dir = "results"
    backend_config: dict[str, object] | None = None
    if args.backend_config:
        with Path(args.backend_config).open("r", encoding="utf-8") as f:
            backend_config = json.load(f)

    rows: list[dict[str, float | int | str]] = []
    for seed in seeds:
        for trace in traces:
            for policy in policies:
                rows.append(
                    run_policy(
                        trace_path=trace,
                        policy_name=policy,
                        seed=seed,
                        output_dir=out_dir,
                        backend_name=args.backend,
                        backend_config=backend_config,
                    )
                )

    summary_path = Path(out_dir) / "research_suite_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    aggregate: dict[tuple[str, str, str], dict[str, float]] = defaultdict(
        lambda: {"success_rate": 0.0, "avg_latency_ms": 0.0, "avg_energy_j": 0.0, "task_success_per_joule": 0.0, "n": 0.0}
    )
    for row in rows:
        key = (str(row["trace"]), str(row["policy"]), str(row["backend"]))
        agg = aggregate[key]
        agg["success_rate"] += float(row["success_rate"])
        agg["avg_latency_ms"] += float(row["avg_latency_ms"])
        agg["avg_energy_j"] += float(row["avg_energy_j"])
        agg["task_success_per_joule"] += float(row["task_success_per_joule"])
        agg["n"] += 1.0

    rolled_up: list[dict[str, float | str]] = []
    for (trace, policy, backend), vals in sorted(aggregate.items()):
        n = vals["n"]
        rolled_up.append(
            {
                "trace": trace,
                "policy": policy,
                "backend": backend,
                "mean_success_rate": round(vals["success_rate"] / n, 6),
                "mean_avg_latency_ms": round(vals["avg_latency_ms"] / n, 6),
                "mean_avg_energy_j": round(vals["avg_energy_j"] / n, 6),
                "mean_task_success_per_joule": round(vals["task_success_per_joule"] / n, 6),
            }
        )

    rollup_path = Path(out_dir) / "research_suite_rollup.json"
    with rollup_path.open("w", encoding="utf-8") as f:
        json.dump(rolled_up, f, indent=2)

    print(f"Wrote detailed summaries to {summary_path}")
    print(f"Wrote rollup metrics to {rollup_path}")
    print("Rollup (mean across seeds):")
    for row in rolled_up:
        print(
            f"- {row['trace']} [{row['policy']}, {row['backend']}]: "
            f"success_rate={row['mean_success_rate']}, "
            f"latency_ms={row['mean_avg_latency_ms']}, "
            f"energy_j={row['mean_avg_energy_j']}, "
            f"task_success_per_joule={row['mean_task_success_per_joule']}"
        )


if __name__ == "__main__":
    main()
