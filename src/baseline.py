"""
Phase 0 — static full-depth baseline for JouleRoute-LM v2.

This script establishes the HONEST reference point *before* any early-exit
routing exists. Everything later (exit heads, entropy routing, the battery
budget) is judged against the numbers produced here. So this file deliberately
does the boring, full-depth thing and measures it carefully.

We record four things on the frozen, SST-2 fine-tuned BERT-base backbone:

  1. Accuracy on the SST-2 *validation* split.
  2. Per-example latency at batch size 1.
  3. Peak process RAM.
  4. A repeatable inference "workload" mode (see --workload-seconds) so an
     external `powermetrics` capture has a steady load to measure. Energy itself
     is NEVER computed here — per project Rule 1 it is only ever read from a real
     powermetrics log. This script just provides the load to measure.

----------------------------------------------------------------------------
Design decisions (left in comments so they can be defended in an interview):

* Backbone = textattack/bert-base-uncased-SST-2.
    Rule 4 freezes the backbone and trains only the exit heads (DeeBERT style),
    so the backbone must already be a competent SST-2 classifier. We use a public
    pre-fine-tuned checkpoint for reproducibility.
    Rejected: starting from raw `bert-base-uncased` (scores ~50% on SST-2 — a
    meaningless baseline) or fine-tuning our own (adds a training phase not in the
    plan and doesn't change the experiment's logic).

* Eval split = SST-2 "validation" (872 examples), not "test".
    GLUE SST-2 test labels are hidden behind the leaderboard, so test accuracy
    can't be computed locally. validation is the standard local proxy and is what
    DeeBERT-style work reports against.

* Latency measured at batch size 1, sequentially.
    Early-exit routing is inherently per-example (each sentence decides when to
    stop). Batched throughput would average away the per-example cost we later try
    to cut, making the baseline a dishonest comparison. We also call
    torch.mps.synchronize() before stopping each timer: MPS dispatch is async, so
    without a sync we'd time the *launch* of the work, not its completion, and
    report latencies that are too good to be true.

* Accuracy measured batched (bs=32) — accuracy is order-independent, so batching
    here only saves wall-clock and changes nothing about the result.

* max_length = 128. SST-2 is single short sentences; 128 tokens covers essentially
    all of them without padding waste. (Longest SST-2 sentences are well under this.)
----------------------------------------------------------------------------
"""

import argparse
import json
import os
import platform
import resource
import statistics
import time
from datetime import datetime, timezone

import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# --- Reproducibility -------------------------------------------------------
# Inference on a frozen model is deterministic given fixed inputs, but we set a
# seed anyway so the latency-sampling subset and any future sampling are stable.
SEED = 0
torch.manual_seed(SEED)

MODEL_NAME = "textattack/bert-base-uncased-SST-2"
MAX_LENGTH = 128
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def pick_device():
    """MPS on this M5 laptop, with an explicit CPU fallback (Rule 5).

    We do NOT use CUDA here — there's no NVIDIA GPU. If MPS ever reports
    unavailable (e.g. a torch build mismatch), we fall back to CPU loudly rather
    than crashing, because a working-but-slow run is more useful than no run.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print("[warn] MPS not available — falling back to CPU. Latency will be much higher.")
    return torch.device("cpu")


def peak_ram_mb():
    """Peak resident set size of THIS process, in MB.

    On macOS, ru_maxrss is reported in bytes (on Linux it's kilobytes — noted so
    nobody is surprised if this is ever run on Linux). This is process peak RAM,
    which is what Rule 5 (don't silently swap on a 24 GB laptop) cares about.
    """
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return maxrss / (1024 * 1024)        # bytes -> MB
    return maxrss / 1024                       # kB -> MB (Linux)


def load_model_and_data(device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()                  # disable dropout etc. — this is pure inference
    model.to(device)
    # SST-2 validation split. We pull from "nyu-mll/glue" — the canonical Parquet
    # mirror of GLUE. (The bare "glue" script loader was removed in datasets 4.x.)
    # `datasets` caches under ~/.cache/huggingface by default; we keep that default
    # so re-runs are offline-fast.
    val = load_dataset("nyu-mll/glue", "sst2", split="validation")
    return tokenizer, model, val


def encode(tokenizer, sentences, device):
    enc = tokenizer(
        sentences,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )
    return {k: v.to(device) for k, v in enc.items()}


@torch.inference_mode()
def measure_accuracy(tokenizer, model, val, device, batch_size=32):
    """Full-depth accuracy over the whole validation split, batched."""
    correct, total = 0, 0
    sentences, labels = val["sentence"], val["label"]
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        y = torch.tensor(labels[i : i + batch_size], device=device)
        logits = model(**encode(tokenizer, batch, device)).logits
        preds = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()
        total += len(batch)
    return correct / total, total


@torch.inference_mode()
def measure_latency(tokenizer, model, val, device, n_samples=200, warmup=10):
    """Per-example latency at batch size 1.

    We warm up first: the first few MPS calls pay one-time graph/kernel
    compilation costs that would otherwise pollute the measurement. Then we time
    `n_samples` single examples, syncing MPS after each so we time completed work,
    not just dispatch. We report median (robust to outliers) plus mean and p90.
    """
    sentences = val["sentence"]
    n_samples = min(n_samples, len(sentences))

    def run_one(text):
        inputs = encode(tokenizer, [text], device)
        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        _ = model(**inputs).logits
        if device.type == "mps":
            torch.mps.synchronize()   # wait for the GPU to actually finish
        return time.perf_counter() - t0

    for i in range(warmup):
        run_one(sentences[i % len(sentences)])

    timings_ms = [run_one(sentences[i]) * 1000.0 for i in range(n_samples)]
    timings_ms.sort()
    p90 = timings_ms[min(len(timings_ms) - 1, int(0.90 * len(timings_ms)))]
    return {
        "n_samples": n_samples,
        "warmup": warmup,
        "median_ms": statistics.median(timings_ms),
        "mean_ms": statistics.fmean(timings_ms),
        "p90_ms": p90,
        "min_ms": timings_ms[0],
        "max_ms": timings_ms[-1],
    }


@torch.inference_mode()
def run_workload(tokenizer, model, val, device, seconds, batch_size=1):
    """Steady, repeatable full-depth inference load for an external energy capture.

    This computes NO energy itself. It just keeps the model busy at batch size 1
    (the per-example regime the routed system will later run in) for `seconds`,
    looping over the validation set, so a concurrently-running `powermetrics`
    process has something real and constant to measure. We print the exact wall
    window and example count so the energy log can be matched to this workload.
    """
    sentences = val["sentence"]
    start = time.perf_counter()
    processed = 0
    idx = 0
    print(f"[workload] start={datetime.now(timezone.utc).isoformat()} seconds={seconds} bs={batch_size}")
    while time.perf_counter() - start < seconds:
        batch = sentences[idx : idx + batch_size]
        if not batch:
            idx = 0
            continue
        _ = model(**encode(tokenizer, batch, device)).logits
        if device.type == "mps":
            torch.mps.synchronize()
        processed += len(batch)
        idx = (idx + batch_size) % len(sentences)
    elapsed = time.perf_counter() - start
    print(f"[workload] end={datetime.now(timezone.utc).isoformat()} elapsed_s={elapsed:.3f} examples={processed} throughput_eps={processed/elapsed:.2f}")
    return {"elapsed_s": elapsed, "examples": processed, "batch_size": batch_size}


def main():
    ap = argparse.ArgumentParser(description="Phase 0 baseline")
    ap.add_argument("--mode", choices=["eval", "workload"], default="eval",
                    help="eval = accuracy+latency+RAM; workload = steady load for energy capture")
    ap.add_argument("--latency-samples", type=int, default=200)
    ap.add_argument("--workload-seconds", type=float, default=30.0)
    ap.add_argument("--limit", type=int, default=0, help="cap eval examples (0 = full split); smoke-test aid")
    args = ap.parse_args()

    device = pick_device()
    print(f"[info] device={device} torch={torch.__version__} model={MODEL_NAME}")
    tokenizer, model, val = load_model_and_data(device)
    if args.limit:
        val = val.select(range(min(args.limit, len(val))))
    print(f"[info] SST-2 validation examples loaded: {len(val)}")

    if args.mode == "workload":
        run_workload(tokenizer, model, val, device, args.workload_seconds)
        return

    # --- eval mode -------------------------------------------------------
    acc, n = measure_accuracy(tokenizer, model, val, device)
    print(f"[result] accuracy={acc:.4f} over {n} examples")
    lat = measure_latency(tokenizer, model, val, device, n_samples=args.latency_samples)
    print(f"[result] latency median={lat['median_ms']:.2f}ms mean={lat['mean_ms']:.2f}ms p90={lat['p90_ms']:.2f}ms")
    ram = peak_ram_mb()
    print(f"[result] peak_process_ram_mb={ram:.1f}")

    out = {
        "phase": 0,
        "kind": "static_full_depth_baseline",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "num_layers": 12,
        "device": str(device),
        "torch_version": torch.__version__,
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "eval_split": "glue/sst2/validation",
        "accuracy": acc,
        "num_eval_examples": n,
        "latency_bs1": lat,
        "peak_process_ram_mb": ram,
        # Energy is intentionally absent here. It is filled in only by the energy
        # capture step, and only from a real powermetrics log (Rule 1).
        "energy": "not measured in this script — see results/energy/ and baseline.json energy block",
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "baseline.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[ok] wrote {path}")


if __name__ == "__main__":
    main()
