"""
Phase 3 — threshold sweep with REAL energy (per-depth gold standard), latency, curve.

For a grid of entropy thresholds we record accuracy, avg exit layer, per-example
latency, and a REAL energy figure traceable to powermetrics logs.

Two integrity rules dominate:
  Rule 1 — every energy number traces to a powermetrics log; never from layer counts.
  Rule 2 — report the honest curve; no cherry-picking, no flattering artifacts.

------------------------------------------------------------------------------
ENERGY METHODOLOGY (v3 — the per-depth gold standard).

History of why we landed here:
  v1 (bs=1 Python loop): at shallow exits throughput hit 100s/s, so the measurement
     became CPU dispatch churn, not model compute. Noisy, non-monotonic. Rejected.
  v2 (batched, bucketed by exit layer): GPU-saturated, but bucket *packing* varied
     with the exit distribution — when exits spread across layers, examples fragment
     into partial batches, under-saturating the GPU. Throughput came out non-monotonic
     (proof the measurement was confounded by batch packing, not pure compute). The
     implied energy savings were dramatically too large. Rejected per Rule 2.
  v3 (this file): measure energy PER FIXED DEPTH with identical full batches, then
     weight by the real exit distribution.

How v3 works:
  * Build ONE fixed set of full bs=32 batches over the whole val set.
  * For each depth D = 1..12, run those SAME batches through exactly D layers and
     capture powermetrics. Because the batches are identical across depths, GPU
     saturation is constant, so e(D) = power(D)/throughput(D) cleanly isolates the
     cost of depth. 3 repeats each -> mean ± std. Every e(D) traces to 3 raw logs.
  * For a threshold, energy/example = Σ_L (count_L / N) · e(L), i.e. the MEASURED
     per-depth energy weighted by the threshold's REAL measured exit-layer histogram.
     This is Rule-1 compliant: the joules are measured at each depth, not assumed
     from layer counts; the weights are the actual routing decisions.

Accuracy / avg layers / latency are unchanged (the bs=1 routed forward), and the
exit histogram per threshold supplies the weights above.
------------------------------------------------------------------------------

The hand-driven forward matches the stock model to 0.0 (bs=1, no padding -> full
bidirectional attention), verified before this sweep.
"""

import csv
import json
import math
import os
import statistics
import subprocess
import time
from datetime import datetime, timezone

import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.masking_utils import create_bidirectional_mask

from baseline import MODEL_NAME, pick_device
from router import entropy_from_logits
from energy import summarize as summarize_energy

NUM_LAYERS = 12
HIDDEN = 768
LN2 = math.log(2.0)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
ENERGY_DIR = os.path.join(RESULTS_DIR, "energy")
CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints")

TAU_GRID = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50, LN2]

PM_INTERVAL_MS = 500
PM_SAMPLES = 30                 # 15 s window
PM_REPEATS = 3
WORKLOAD_SECONDS = PM_SAMPLES * PM_INTERVAL_MS / 1000.0 + 2.0
WORKLOAD_BS = 32


# --------------------------------------------------------------------------
# Forwards
# --------------------------------------------------------------------------
def early_exit_forward(bert, heads, ids, mask, ttype, tau):
    """bs=1 routed forward; STOP at first layer with entropy <= tau. -> (pred, exit_layer)."""
    emb = bert.embeddings(input_ids=ids, token_type_ids=ttype)
    attn = create_bidirectional_mask(config=bert.config, inputs_embeds=emb, attention_mask=mask)
    h = emb
    for i, layer in enumerate(bert.encoder.layer):
        h = layer(h, attention_mask=attn)
        logits = heads[i](h[:, 0, :])
        if entropy_from_logits(logits)[0].item() <= tau:
            return int(logits.argmax(dim=-1).item()), i + 1
    return int(logits.argmax(dim=-1).item()), NUM_LAYERS


def truncated_forward(bert, ids, mask, ttype, depth):
    """Run a batched input through exactly `depth` encoder layers (energy workload)."""
    emb = bert.embeddings(input_ids=ids, token_type_ids=ttype)
    attn = create_bidirectional_mask(config=bert.config, inputs_embeds=emb, attention_mask=mask)
    h = emb
    for i in range(depth):
        h = bert.encoder.layer[i](h, attention_mask=attn)
    return h


# --------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------
def load_everything(device):
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval().to(device)
    bert = model.bert
    bert.requires_grad_(False)

    heads = torch.nn.ModuleList([torch.nn.Linear(HIDDEN, 2) for _ in range(NUM_LAYERS)])
    heads.load_state_dict(torch.load(os.path.join(CKPT_DIR, "heads.pt"))["heads_state_dict"])
    heads.eval().to(device)

    val = load_dataset("nyu-mll/glue", "sst2", split="validation")
    sentences, labels = val["sentence"], [int(y) for y in val["label"]]

    # bs=1 tensors for the routed accuracy/latency pass.
    inputs = []
    for s in sentences:
        enc = tok([s], return_tensors="pt")
        ids = enc["input_ids"].to(device)
        inputs.append((ids, enc["attention_mask"].to(device), torch.zeros_like(ids)))

    # ONE fixed set of full bs=32 batches, reused at every depth (constant saturation).
    full_batches = []
    for i in range(0, len(sentences), WORKLOAD_BS):
        enc = tok(sentences[i:i + WORKLOAD_BS], padding=True, truncation=True,
                  max_length=128, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        full_batches.append((ids, enc["attention_mask"].to(device), torch.zeros_like(ids)))
    return bert, heads, inputs, labels, full_batches


# --------------------------------------------------------------------------
# Routed eval: accuracy, avg layer, latency, exit histogram
# --------------------------------------------------------------------------
@torch.inference_mode()
def eval_pass(bert, heads, inputs, labels, device, tau, warmup=10):
    for k in range(warmup):
        early_exit_forward(bert, heads, *inputs[k % len(inputs)], tau)
    correct, exit_layers, timings = 0, [], []
    for (ids, mask, ttype), y in zip(inputs, labels):
        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        pred, L = early_exit_forward(bert, heads, ids, mask, ttype, tau)
        if device.type == "mps":
            torch.mps.synchronize()
        timings.append((time.perf_counter() - t0) * 1000.0)
        correct += int(pred == y)
        exit_layers.append(L)
    ts = sorted(timings); n = len(ts)
    return {
        "accuracy": correct / n,
        "avg_exit_layer": sum(exit_layers) / n,
        "latency_median_ms": ts[n // 2],
        "latency_mean_ms": sum(ts) / n,
        "latency_p90_ms": ts[min(n - 1, int(0.9 * n))],
        "exit_hist": {L: exit_layers.count(L) for L in range(1, NUM_LAYERS + 1)},
    }


# --------------------------------------------------------------------------
# Energy: per-depth measurement with identical full batches
# --------------------------------------------------------------------------
def capture_powermetrics(logpath, samples=PM_SAMPLES, interval_ms=PM_INTERVAL_MS):
    f = open(logpath, "w")
    p = subprocess.Popen(
        ["sudo", "-n", "/usr/bin/powermetrics", "-i", str(interval_ms),
         "-n", str(samples), "--samplers", "cpu_power"],
        stdout=f, stderr=subprocess.DEVNULL)
    return p, f


@torch.inference_mode()
def measure_depth(bert, full_batches, device, depth, ts, repeat_idx):
    """One repeat at fixed `depth`: capture power while looping the fixed full batches."""
    logpath = os.path.join(ENERGY_DIR, f"depth_d{depth:02d}_r{repeat_idx}_{ts}.log")
    p, f = capture_powermetrics(logpath)
    start = time.perf_counter(); processed = 0; bi = 0
    while time.perf_counter() - start < WORKLOAD_SECONDS:
        ids, mask, ttype = full_batches[bi]
        truncated_forward(bert, ids, mask, ttype, depth)
        if device.type == "mps":
            torch.mps.synchronize()
        processed += ids.shape[0]
        bi = (bi + 1) % len(full_batches)
    elapsed = time.perf_counter() - start
    p.wait(); f.close()
    es = summarize_energy(logpath, PM_INTERVAL_MS, f"d{depth}_r{repeat_idx}")
    return {"log": os.path.relpath(logpath, REPO_ROOT),
            "mean_w": es["mean_combined_w"], "throughput_eps": processed / elapsed}


def measure_all_depths(bert, full_batches, device, idle_w, ts):
    """e(D) for D=1..12, each averaged over PM_REPEATS. Returns per-depth dicts."""
    depth_energy = {}
    for D in range(1, NUM_LAYERS + 1):
        reps = [measure_depth(bert, full_batches, device, D, ts, r) for r in range(PM_REPEATS)]
        e_tot = [r["mean_w"] / r["throughput_eps"] for r in reps]
        e_att = [max(0.0, r["mean_w"] - idle_w) / r["throughput_eps"] for r in reps]
        depth_energy[D] = {
            "depth": D,
            "mean_power_w": statistics.fmean(r["mean_w"] for r in reps),
            "throughput_eps": statistics.fmean(r["throughput_eps"] for r in reps),
            "e_total_mean": statistics.fmean(e_tot), "e_total_std": statistics.pstdev(e_tot),
            "e_attr_mean": statistics.fmean(e_att), "e_attr_std": statistics.pstdev(e_att),
            "logs": [r["log"] for r in reps],
        }
        d = depth_energy[D]
        print(f"  depth {D:2d}: power={d['mean_power_w']:6.2f}W thr={d['throughput_eps']:6.0f}eps "
              f"e_attr={d['e_attr_mean']:.4f}±{d['e_attr_std']:.4f}J")
    return depth_energy


def threshold_energy(exit_hist, depth_energy, n):
    """Weight measured per-depth energy by the real exit-layer histogram."""
    w = {L: exit_hist[L] / n for L in range(1, NUM_LAYERS + 1)}
    tot = sum(w[L] * depth_energy[L]["e_total_mean"] for L in w)
    att = sum(w[L] * depth_energy[L]["e_attr_mean"] for L in w)
    # Variance propagation treating depth measurements as independent.
    tot_var = sum((w[L] ** 2) * (depth_energy[L]["e_total_std"] ** 2) for L in w)
    att_var = sum((w[L] ** 2) * (depth_energy[L]["e_attr_std"] ** 2) for L in w)
    return tot, math.sqrt(tot_var), att, math.sqrt(att_var)


# --------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------
def draw_curve(rows, baseline_acc, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    taus = [r["tau"] for r in rows]; acc = [r["accuracy"] for r in rows]
    layers = [r["avg_exit_layer"] for r in rows]
    e = [r["energy_j_per_example_attributable_mean"] for r in rows]
    e_std = [r["energy_j_per_example_attributable_std"] for r in rows]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12, 5))
    axA.plot(layers, acc, "o-", color="#2c7fb8")
    for x, y, t in zip(layers, acc, taus):
        axA.annotate(f"τ={t:.2f}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
    axA.axhline(baseline_acc, ls="--", color="gray", label=f"full-depth baseline ({baseline_acc:.4f})")
    axA.set_xlabel("avg layers computed (of 12)"); axA.set_ylabel("accuracy (SST-2 val)")
    axA.set_title("Accuracy vs compute (avg layers)"); axA.legend(loc="lower right", fontsize=8)
    axA.grid(alpha=0.3)

    axB.errorbar(e, acc, xerr=e_std, fmt="o-", color="#d95f0e", capsize=3)
    for x, y, t in zip(e, acc, taus):
        axB.annotate(f"τ={t:.2f}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
    axB.axhline(baseline_acc, ls="--", color="gray")
    axB.set_xlabel("measured energy / example (J, attributable; per-depth, weighted)")
    axB.set_ylabel("accuracy (SST-2 val)"); axB.set_title("Accuracy vs REAL energy")
    axB.grid(alpha=0.3)
    fig.suptitle("JouleRoute-LM v2 — early-exit accuracy/efficiency trade-off (real measurements)")
    fig.tight_layout(); fig.savefig(out_path, dpi=130)
    print(f"[ok] wrote {out_path}")


# --------------------------------------------------------------------------
# Sweep
# --------------------------------------------------------------------------
def main():
    device = pick_device()
    print(f"[info] device={device} model={MODEL_NAME}")
    os.makedirs(ENERGY_DIR, exist_ok=True)
    bert, heads, inputs, labels, full_batches = load_everything(device)
    n = len(inputs)
    print(f"[info] val={n} | grid={[round(t,3) for t in TAU_GRID]} | "
          f"energy: per-depth D=1..12, {PM_REPEATS}x{int(WORKLOAD_SECONDS)}s batched(bs={WORKLOAD_BS})")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    idle_log = os.path.join(ENERGY_DIR, f"idle_{ts}.log")
    print("[idle] capturing idle floor (~20s)...")
    p, f = capture_powermetrics(idle_log, samples=40); p.wait(); f.close()
    idle = summarize_energy(idle_log, PM_INTERVAL_MS, "idle")
    idle_w = idle["mean_combined_w"]
    print(f"[idle] mean_combined_w={idle_w:.3f}  log={os.path.relpath(idle_log)}")

    # --- routed eval per threshold (accuracy/layers/latency/exit hist) ---
    evals = {}
    print("\n[eval] routed bs=1 passes per threshold:")
    for tau in TAU_GRID:
        ev = eval_pass(bert, heads, inputs, labels, device, tau)
        evals[tau] = ev
        print(f"  tau={tau:.3f} acc={ev['accuracy']:.4f} avg_layers={ev['avg_exit_layer']:.2f} "
              f"lat_median={ev['latency_median_ms']:.2f}ms")

    # --- per-depth energy (the expensive, artifact-free measurement) ------
    print("\n[energy] per-depth captures (identical full batches at each depth):")
    depth_energy = measure_all_depths(bert, full_batches, device, idle_w, ts)

    # --- assemble rows ----------------------------------------------------
    rows = []
    for tau in TAU_GRID:
        ev = evals[tau]
        e_tot, e_tot_sd, e_att, e_att_sd = threshold_energy(ev["exit_hist"], depth_energy, n)
        rows.append({
            "tau": tau, "accuracy": ev["accuracy"], "avg_exit_layer": ev["avg_exit_layer"],
            "latency_median_ms": ev["latency_median_ms"], "latency_mean_ms": ev["latency_mean_ms"],
            "energy_j_per_example_total_mean": e_tot, "energy_j_per_example_total_std": e_tot_sd,
            "energy_j_per_example_attributable_mean": e_att,
            "energy_j_per_example_attributable_std": e_att_sd,
            "exit_hist": ev["exit_hist"],
        })

    csv_path = os.path.join(RESULTS_DIR, "sweep.csv")
    cols = ["tau", "accuracy", "avg_exit_layer", "latency_median_ms", "latency_mean_ms",
            "energy_j_per_example_total_mean", "energy_j_per_example_total_std",
            "energy_j_per_example_attributable_mean", "energy_j_per_example_attributable_std"]
    with open(csv_path, "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(r[c], 5) if isinstance(r[c], float) else r[c]) for c in cols})
    print(f"\n[ok] wrote {csv_path}")

    BASELINE_ACC = 0.9243119266055045
    draw_curve(rows, BASELINE_ACC, os.path.join(RESULTS_DIR, "curve.png"))

    with open(os.path.join(RESULTS_DIR, "sweep_summary.json"), "w") as fj:
        json.dump({
            "phase": 3, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": MODEL_NAME, "device": str(device), "n_val": n, "tau_grid": TAU_GRID,
            "energy_method": {
                "approach": "per-depth gold standard: measure e(D) with identical full bs=32 batches, "
                            "weight by real exit-layer histogram",
                "batch_size": WORKLOAD_BS, "interval_ms": PM_INTERVAL_MS,
                "samples_per_capture": PM_SAMPLES, "repeats": PM_REPEATS,
                "window_s": WORKLOAD_SECONDS, "samplers": "cpu_power (CPU+GPU+ANE)",
                "scope": "whole-SoC package power; attributable = active - idle. Proxy, not BERT-in-isolation.",
                "rule1_note": "joules measured at each depth from logs; thresholds weight by real routing, "
                              "NOT computed from layer counts.",
            },
            "idle": idle, "idle_log": os.path.relpath(idle_log, REPO_ROOT),
            "baseline_full_depth_acc": BASELINE_ACC,
            "per_depth_energy": depth_energy,
            "rows": rows,
        }, fj, indent=2)
    print(f"[ok] wrote {os.path.join(RESULTS_DIR, 'sweep_summary.json')}")
    print("\n[CHECKPOINT] every per-depth energy traces to 3 logs under results/energy/.")


if __name__ == "__main__":
    main()
