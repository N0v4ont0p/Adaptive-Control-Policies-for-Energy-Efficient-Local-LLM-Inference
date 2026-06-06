"""
Phase 0 — energy summary from a REAL powermetrics log.

Project Rule 1 is the whole point of redoing JouleRoute on hardware:
    Energy may ONLY be reported from a powermetrics capture written to a raw,
    timestamped log under results/energy/. Never estimate it, never derive it
    from layer counts. If there is no log, the answer is "energy not measured".

So this file does exactly one honest thing: it reads a raw powermetrics text log
that already exists on disk and summarizes the power samples in it. It does NOT
run powermetrics, does NOT invent samples, and refuses to emit a number if the
log contains no parseable power samples.

powermetrics on Apple Silicon (with `--samplers cpu_power`) prints, per sample:
    CPU Power: <n> mW
    GPU Power: <n> mW
    ANE Power: <n> mW
We sum CPU+GPU+ANE per sample to get total SoC power, then integrate over the
sampling window to get joules. Integrating measured power over measured time is
a real measurement — it is NOT the kind of layer-count estimation Rule 1 forbids.

Usage:
    python energy.py --log results/energy/<file>.log --interval-ms 500 [--label idle]
"""

import argparse
import json
import os
import re
from datetime import datetime, timezone

CPU_RE = re.compile(r"CPU Power:\s*([\d.]+)\s*mW")
GPU_RE = re.compile(r"GPU Power:\s*([\d.]+)\s*mW")
ANE_RE = re.compile(r"ANE Power:\s*([\d.]+)\s*mW")


def parse_log(path):
    with open(path, "r", errors="replace") as f:
        text = f.read()
    cpu = [float(x) for x in CPU_RE.findall(text)]
    gpu = [float(x) for x in GPU_RE.findall(text)]
    ane = [float(x) for x in ANE_RE.findall(text)]
    return cpu, gpu, ane


def summarize(path, interval_ms, label):
    cpu, gpu, ane = parse_log(path)
    n = len(cpu)
    if n == 0:
        # Refuse to fabricate. No samples => no energy number (Rule 1).
        raise SystemExit(
            f"[refuse] no 'CPU Power' samples found in {path}. "
            "Energy NOT measured — will not emit a fabricated number."
        )
    # Pad GPU/ANE if powermetrics omitted a line in some sample (defensive).
    gpu += [0.0] * (n - len(gpu))
    ane += [0.0] * (n - len(ane))
    combined_mw = [cpu[i] + gpu[i] + ane[i] for i in range(n)]

    interval_s = interval_ms / 1000.0
    duration_s = n * interval_s
    mean_w = sum(combined_mw) / n / 1000.0
    # Energy = integral of measured power over the measured window.
    energy_j = mean_w * duration_s

    return {
        "label": label,
        "log_file": os.path.relpath(path),
        "interval_ms": interval_ms,
        "num_samples": n,
        "duration_s": duration_s,
        "mean_cpu_w": sum(cpu) / n / 1000.0,
        "mean_gpu_w": sum(gpu) / n / 1000.0,
        "mean_ane_w": sum(ane) / n / 1000.0,
        "mean_combined_w": mean_w,
        "peak_combined_w": max(combined_mw) / 1000.0,
        "energy_j": energy_j,
        "parsed_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def main():
    ap = argparse.ArgumentParser(description="Summarize a real powermetrics log (Phase 0).")
    ap.add_argument("--log", required=True, help="path to raw powermetrics log under results/energy/")
    ap.add_argument("--interval-ms", type=int, required=True, help="the -i interval powermetrics ran with")
    ap.add_argument("--label", default="capture", help="e.g. idle / active")
    ap.add_argument("--out", default="", help="optional JSON path to write the summary")
    args = ap.parse_args()

    s = summarize(args.log, args.interval_ms, args.label)
    print(json.dumps(s, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(s, f, indent=2)
        print(f"[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
