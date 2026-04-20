from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.jouleroute.stats import (
    bootstrap_ci,
    ci95_normal,
    cohens_d_paired,
    mean,
    paired_permutation_pvalue,
)


def _pct_delta(new: float, base: float) -> float:
    if base == 0:
        return 0.0
    return (new - base) / base * 100.0


def main() -> None:
    summary_path = Path("results/research_suite_summary.csv")
    if not summary_path.exists():
        raise FileNotFoundError(
            "Missing results/research_suite_summary.csv. Run scripts/run_research_suite.py first."
        )

    grouped: dict[tuple[str, str, str], list[dict[str, float]]] = defaultdict(list)
    with summary_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            trace = str(row["trace"])
            policy = str(row["policy"])
            backend = str(row.get("backend", "simulator"))
            grouped[(trace, policy, backend)].append(
                {
                    "success_rate": float(row["success_rate"]),
                    "avg_latency_ms": float(row["avg_latency_ms"]),
                    "avg_energy_j": float(row["avg_energy_j"]),
                    "task_success_per_joule": float(row["task_success_per_joule"]),
                }
            )

    rollup: dict[tuple[str, str, str], dict[str, float]] = {}
    rollup_ci: dict[tuple[str, str, str], dict[str, tuple[float, float, float]]] = {}
    for key, rows in grouped.items():
        metrics = {
            "success_rate": [r["success_rate"] for r in rows],
            "avg_latency_ms": [r["avg_latency_ms"] for r in rows],
            "avg_energy_j": [r["avg_energy_j"] for r in rows],
            "task_success_per_joule": [r["task_success_per_joule"] for r in rows],
        }
        rollup[key] = {
            name: mean(values)
            for name, values in metrics.items()
        }
        rollup_ci[key] = {
            name: ci95_normal(values)
            for name, values in metrics.items()
        }

    trace_backend_pairs = sorted({(trace, backend) for trace, _, backend in rollup.keys()})
    lines: list[str] = []
    lines.append("# Pilot Analysis from Executed Research Suite")
    lines.append("")
    lines.append("Comparisons are mean values across seeds from results/research_suite_summary.csv.")
    lines.append("Confidence intervals use normal-approx 95% CI over seed-level summaries.")
    lines.append("")

    for trace, backend in trace_backend_pairs:
        static = rollup[(trace, "static_tuned", backend)]
        routing = rollup[(trace, "routing_only", backend)]
        unified = rollup[(trace, "unified_adaptive", backend)]
        static_ci = rollup_ci[(trace, "static_tuned", backend)]
        routing_ci = rollup_ci[(trace, "routing_only", backend)]
        unified_ci = rollup_ci[(trace, "unified_adaptive", backend)]

        lines.append(f"## {trace} [{backend}]")
        lines.append("")
        lines.append("Baseline: static_tuned")
        lines.append(
            f"- static_tuned task_success_per_joule 95% CI: [{static_ci['task_success_per_joule'][1]:.6f}, {static_ci['task_success_per_joule'][2]:.6f}]"
        )
        lines.append(
            f"- routing_only task_success_per_joule 95% CI: [{routing_ci['task_success_per_joule'][1]:.6f}, {routing_ci['task_success_per_joule'][2]:.6f}]"
        )
        lines.append(
            f"- unified_adaptive task_success_per_joule 95% CI: [{unified_ci['task_success_per_joule'][1]:.6f}, {unified_ci['task_success_per_joule'][2]:.6f}]"
        )
        lines.append(
            f"- routing_only task_success_per_joule delta: {_pct_delta(routing['task_success_per_joule'], static['task_success_per_joule']):.2f}%"
        )
        lines.append(
            f"- unified_adaptive task_success_per_joule delta: {_pct_delta(unified['task_success_per_joule'], static['task_success_per_joule']):.2f}%"
        )
        lines.append(
            f"- unified_adaptive latency delta: {_pct_delta(unified['avg_latency_ms'], static['avg_latency_ms']):.2f}%"
        )
        lines.append(
            f"- unified_adaptive energy delta: {_pct_delta(unified['avg_energy_j'], static['avg_energy_j']):.2f}%"
        )
        lines.append(
            f"- unified_adaptive success rate delta: {_pct_delta(unified['success_rate'], static['success_rate']):.2f}%"
        )

        static_seed_vals = grouped[(trace, "static_tuned", backend)]
        unified_seed_vals = grouped[(trace, "unified_adaptive", backend)]
        static_eff = [r["task_success_per_joule"] for r in static_seed_vals]
        unified_eff = [r["task_success_per_joule"] for r in unified_seed_vals]
        paired_deltas = [u - s for s, u in zip(static_eff, unified_eff)]
        delta_mean, delta_lo, delta_hi = bootstrap_ci(paired_deltas, iters=4000, seed=17)
        d = cohens_d_paired(unified_eff, static_eff)
        p = paired_permutation_pvalue(unified_eff, static_eff, iters=6000, seed=29)
        lines.append(
            f"- unified-static delta (task_success_per_joule): mean={delta_mean:.6f}, bootstrap95=[{delta_lo:.6f}, {delta_hi:.6f}]"
        )
        lines.append(f"- paired effect size (Cohen d): {d:.4f}")
        lines.append(f"- paired permutation p-value: {p:.6f}")
        lines.append("")

    report_path = Path("results/pilot_analysis.md")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote analysis report: {report_path}")


if __name__ == "__main__":
    main()
