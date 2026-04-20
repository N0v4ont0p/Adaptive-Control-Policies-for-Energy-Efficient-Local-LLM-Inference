from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _assert_file(path: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing expected artifact: {path}")


def main() -> None:
    py = sys.executable

    _run([py, "scripts/run_research_suite.py", "--backend", "simulator"])
    _run([py, "scripts/analyze_results.py"])
    _run([py, "scripts/run_stress_suite.py"])
    _run([py, "-m", "unittest", "discover", "-s", "tests", "-v"])

    _assert_file("results/research_suite_summary.csv")
    _assert_file("results/research_suite_rollup.json")
    _assert_file("results/pilot_analysis.md")
    _assert_file("results/stress_suite_summary.json")
    _assert_file("tests/fixtures/repro_manifest.json")

    stress = json.loads(Path("results/stress_suite_summary.json").read_text(encoding="utf-8"))
    if len(stress) < 20:
        raise AssertionError("Stress suite produced too few rows")

    print("Publication-grade validation checks passed.")


if __name__ == "__main__":
    main()
