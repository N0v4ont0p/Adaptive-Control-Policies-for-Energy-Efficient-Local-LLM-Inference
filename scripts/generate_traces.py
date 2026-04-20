from __future__ import annotations

import json
import random
from pathlib import Path


def _make_request(workload: str, idx: int, rng: random.Random) -> dict[str, float | int | str]:
    if workload == "chat":
        difficulty = min(1.0, max(0.0, rng.gauss(0.48, 0.2)))
        prompt_tokens = int(rng.uniform(380, 2100))
        output_tokens = int(rng.uniform(80, 260))
        reuse_score = min(1.0, max(0.0, rng.gauss(0.62, 0.22)))
        retrieval_need = min(1.0, max(0.0, rng.gauss(0.35, 0.2)))
    elif workload == "rag":
        difficulty = min(1.0, max(0.0, rng.gauss(0.58, 0.18)))
        prompt_tokens = int(rng.uniform(1100, 4200))
        output_tokens = int(rng.uniform(90, 240))
        reuse_score = min(1.0, max(0.0, rng.gauss(0.28, 0.14)))
        retrieval_need = min(1.0, max(0.0, rng.gauss(0.78, 0.15)))
    elif workload == "agent":
        difficulty = min(1.0, max(0.0, rng.gauss(0.66, 0.2)))
        prompt_tokens = int(rng.uniform(900, 3300))
        output_tokens = int(rng.uniform(140, 360))
        reuse_score = min(1.0, max(0.0, rng.gauss(0.52, 0.2)))
        retrieval_need = min(1.0, max(0.0, rng.gauss(0.68, 0.2)))
    else:
        raise ValueError(f"Unknown workload: {workload}")

    thermal_state = min(1.0, max(0.0, rng.gauss(0.56, 0.18)))
    battery_state = min(1.0, max(0.0, rng.gauss(0.56, 0.28)))

    return {
        "request_id": f"{workload}_{idx:04d}",
        "workload": workload,
        "difficulty": round(difficulty, 6),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "reuse_score": round(reuse_score, 6),
        "retrieval_need": round(retrieval_need, 6),
        "thermal_state": round(thermal_state, 6),
        "battery_state": round(battery_state, 6),
    }


def generate_trace(path: Path, workload: str, n: int, seed: int) -> None:
    rng = random.Random(seed)
    rows = [_make_request(workload, i, rng) for i in range(1, n + 1)]

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    out_dir = Path("workloads")
    generate_trace(out_dir / "chat_trace.jsonl", "chat", n=120, seed=11)
    generate_trace(out_dir / "rag_trace.jsonl", "rag", n=120, seed=17)
    generate_trace(out_dir / "agent_trace.jsonl", "agent", n=120, seed=23)
    print("Generated traces:")
    print("- workloads/chat_trace.jsonl")
    print("- workloads/rag_trace.jsonl")
    print("- workloads/agent_trace.jsonl")


if __name__ == "__main__":
    main()
