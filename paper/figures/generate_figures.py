from __future__ import annotations

import csv
from pathlib import Path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _aggregate(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], float]:
    acc: dict[tuple[str, str, str], float] = {}
    cnt: dict[tuple[str, str, str], int] = {}
    for r in rows:
        key = (r["trace"], r["policy"], r.get("backend", "simulator"))
        acc[key] = acc.get(key, 0.0) + float(r["task_success_per_joule"])
        cnt[key] = cnt.get(key, 0) + 1
    return {k: acc[k] / cnt[k] for k in acc}


def _write_svg(path: Path, title: str, traces: list[str], policies: list[str], data: dict[tuple[str, str, str], float]) -> None:
    width = 980
    height = 480
    margin_left = 100
    margin_top = 60
    chart_w = 820
    chart_h = 330

    max_val = max(data.values()) if data else 1.0
    scale = chart_h / max_val if max_val > 0 else 1.0

    colors = {
        "static_tuned": "#24403e",
        "routing_only": "#4d7ea8",
        "unified_adaptive": "#db6c41",
    }

    group_w = chart_w / max(1, len(traces))
    bar_w = group_w / (len(policies) + 1)

    parts: list[str] = []
    parts.append(f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>")
    parts.append("<rect width='100%' height='100%' fill='#f6f2ea'/>")
    parts.append(f"<text x='{width/2}' y='30' text-anchor='middle' font-size='22' fill='#1e2b2a' font-family='Georgia'>{title}</text>")
    parts.append(f"<line x1='{margin_left}' y1='{margin_top + chart_h}' x2='{margin_left + chart_w}' y2='{margin_top + chart_h}' stroke='#222' stroke-width='2'/>")
    parts.append(f"<line x1='{margin_left}' y1='{margin_top}' x2='{margin_left}' y2='{margin_top + chart_h}' stroke='#222' stroke-width='2'/>")

    for i, trace in enumerate(traces):
        gx = margin_left + i * group_w
        parts.append(
            f"<text x='{gx + group_w/2}' y='{margin_top + chart_h + 24}' text-anchor='middle' font-size='13' fill='#263a38' font-family='Georgia'>{trace.replace('_trace.jsonl','')}</text>"
        )
        for j, policy in enumerate(policies):
            val = data.get((trace, policy, "simulator"), 0.0)
            bh = val * scale
            x = gx + (j + 0.5) * bar_w
            y = margin_top + chart_h - bh
            color = colors.get(policy, "#888")
            parts.append(f"<rect x='{x:.2f}' y='{y:.2f}' width='{bar_w*0.7:.2f}' height='{bh:.2f}' fill='{color}' rx='3'/>")

    legend_x = margin_left + chart_w - 230
    legend_y = margin_top + 10
    for idx, policy in enumerate(policies):
        y = legend_y + idx * 24
        parts.append(f"<rect x='{legend_x}' y='{y}' width='14' height='14' fill='{colors.get(policy, '#777')}'/>")
        parts.append(f"<text x='{legend_x + 22}' y='{y + 12}' font-size='12' fill='#223' font-family='Georgia'>{policy}</text>")

    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    src = repo_root / "evidence" / "research_suite_summary.csv"
    out = repo_root / "paper" / "figures" / "efficiency_by_trace.svg"

    rows = _read_csv(src)
    means = _aggregate(rows)

    traces = sorted({r["trace"] for r in rows})
    policies = ["static_tuned", "routing_only", "unified_adaptive"]

    _write_svg(out, "Task Success per Joule by Trace", traces, policies, means)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
