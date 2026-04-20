from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# Ensure scripts are runnable directly without manual PYTHONPATH setup.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.jouleroute.runner import run_policy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run JouleRoute policy experiments on trace files.")
    parser.add_argument("--trace", action="append", required=True, help="Path to trace .jsonl (repeatable)")
    parser.add_argument(
        "--policy",
        action="append",
        required=True,
        help="Policy name (repeatable): static_tuned, routing_only, unified_adaptive",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results")
    parser.add_argument("--backend", default="simulator", help="Backend: simulator or llamacpp")
    parser.add_argument(
        "--backend-config",
        default="",
        help="Path to backend JSON config (optional)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries: list[dict[str, float | int | str]] = []
    backend_config: dict[str, object] | None = None
    if args.backend_config:
        with Path(args.backend_config).open("r", encoding="utf-8") as f:
            backend_config = json.load(f)

    for trace in args.trace:
        for policy in args.policy:
            summary = run_policy(
                trace_path=trace,
                policy_name=policy,
                seed=args.seed,
                output_dir=args.out,
                backend_name=args.backend,
                backend_config=backend_config,
            )
            summaries.append(summary)

    summary_csv = Path(args.out) / f"summary_seed{args.seed}.csv"
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)

    print(f"Wrote {len(summaries)} summary rows to {summary_csv}")
    print("Top-level metrics by (trace, policy):")
    for row in summaries:
        print(
            f"- {row['trace']}, {row['policy']} [{row['backend']}]: "
            f"success_rate={row['success_rate']}, "
            f"avg_latency_ms={row['avg_latency_ms']}, "
            f"avg_energy_j={row['avg_energy_j']}, "
            f"task_success_per_joule={row['task_success_per_joule']}"
        )


if __name__ == "__main__":
    main()
