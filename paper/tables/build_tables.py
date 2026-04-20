from __future__ import annotations

import csv
from pathlib import Path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_markdown(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    evidence_csv = repo_root / "evidence" / "research_suite_summary.csv"
    out_md = repo_root / "paper" / "tables" / "results_table.md"

    rows = _read_csv(evidence_csv)

    # Aggregate mean metrics by trace+policy+backend.
    agg: dict[tuple[str, str, str], dict[str, float]] = {}
    counts: dict[tuple[str, str, str], int] = {}
    for r in rows:
        key = (r["trace"], r["policy"], r.get("backend", "simulator"))
        if key not in agg:
            agg[key] = {
                "success_rate": 0.0,
                "avg_latency_ms": 0.0,
                "avg_energy_j": 0.0,
                "task_success_per_joule": 0.0,
            }
            counts[key] = 0
        agg[key]["success_rate"] += float(r["success_rate"])
        agg[key]["avg_latency_ms"] += float(r["avg_latency_ms"])
        agg[key]["avg_energy_j"] += float(r["avg_energy_j"])
        agg[key]["task_success_per_joule"] += float(r["task_success_per_joule"])
        counts[key] += 1

    lines = []
    lines.append("# Results Table (Mean Across Seeds)")
    lines.append("")
    lines.append("Source: evidence/research_suite_summary.csv")
    lines.append("")
    lines.append("| Trace | Policy | Backend | Mean success_rate | Mean avg_latency_ms | Mean avg_energy_j | Mean task_success_per_joule |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")

    for key in sorted(agg.keys()):
        trace, policy, backend = key
        n = counts[key]
        vals = agg[key]
        lines.append(
            "| "
            + " | ".join(
                [
                    trace,
                    policy,
                    backend,
                    f"{vals['success_rate']/n:.6f}",
                    f"{vals['avg_latency_ms']/n:.6f}",
                    f"{vals['avg_energy_j']/n:.6f}",
                    f"{vals['task_success_per_joule']/n:.6f}",
                ]
            )
            + " |"
        )

    _write_markdown(out_md, lines)
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
