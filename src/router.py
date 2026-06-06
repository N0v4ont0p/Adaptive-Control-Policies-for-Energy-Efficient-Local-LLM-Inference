"""
Phase 2 — entropy-threshold exit router + SIMULATED battery budget.

This phase builds the decision logic that turns the Phase 1 depth gradient into
adaptive compute. For each example the router walks layers 1->12 and stops at the
first layer whose head is confident enough (softmax entropy below a threshold).
On top of that sits a SIMULATED battery budget: as the budget depletes, the exit
threshold loosens so examples exit EARLIER, spending less compute — the v1
"budget pressure" continuity hook.

What this phase is NOT:
  * It does not measure energy. The battery here is arbitrary "compute units," not
    joules. Real energy only ever comes from a powermetrics log (Rule 1) in Phase 3.
  * It does not sweep thresholds or draw the curve (also Phase 3).
The Phase 2 checkpoint is purely behavioral: entropy-exit works, and the battery
tightening is visible in the logs.

----------------------------------------------------------------------------
Design decisions (interview-ready comments):

* Confidence = softmax ENTROPY, exit when H <= tau.
    Low entropy = a peaked softmax = the head is sure. For 2 classes H is in
    [0, ln2≈0.693]; ln2 is maximum uncertainty (50/50).
    Rejected max-softmax-prob: monotonically equivalent for binary, but CLAUDE.md
    specifies entropy and entropy generalizes to >2 classes.

* Battery deplete -> exit EARLIER (loosen tau), not later.
    The whole point of a budget is to spend less when you're low. We raise tau as
    the battery drains so the confidence bar drops and examples bail out sooner.
    Rejected the opposite reading ("demand more confidence when low") — that burns
    MORE compute as you deplete, the opposite of conservation.

* tau ramps SMOOTHLY with remaining fraction (linear), not as a hard step.
    tau_eff = tau_base + (1-f)*(ln2 - tau_base), f = remaining/capacity.
    Full battery -> tau_base (accurate, deep exits); empty -> ln2 (everything exits
    at layer 1, the cheapest possible). Rejected a step-function cutoff: a smooth
    ramp makes the tightening legible row-by-row in the log, which is the deliverable.

* Reuse Phase 1's cached [CLS] features instead of re-running BERT.
    The backbone is frozen, so per-layer head logits are fully determined by the
    cached features. We faithfully simulate the EXIT DECISION and report average
    layers computed. Actually skipping the compute to save real time/energy is a
    Phase 3 concern; route_example() below is the kernel Phase 3 will reuse.
----------------------------------------------------------------------------
"""

import csv
import json
import math
import os
from datetime import datetime, timezone

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline import MODEL_NAME, SEED, pick_device

NUM_LAYERS = 12
HIDDEN = 768
LN2 = math.log(2.0)                 # max entropy for 2 classes (nats)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints")

TAU_BASE = 0.20                     # H<=0.20 nats ≈ >95.7% confident on the winning class


# --------------------------------------------------------------------------
# Confidence + routing kernel
# --------------------------------------------------------------------------
def entropy_from_logits(logits):
    """Softmax entropy in nats. logits: [..., 2] -> H: [...]."""
    logp = F.log_softmax(logits, dim=-1)
    p = logp.exp()
    return -(p * logp).sum(dim=-1)


def route_example(ent_row, pred_row, tau):
    """Walk layers 1..12; exit at the first whose entropy <= tau.

    ent_row, pred_row: length-12 sequences (per-layer entropy and argmax pred).
    Returns (exit_layer[1..12], prediction, exit_entropy). Falls through to layer 12
    (full depth) if no layer is confident enough — i.e. hard examples pay full price,
    which is exactly the behavior we want.
    """
    for L in range(NUM_LAYERS):
        if ent_row[L] <= tau:
            return L + 1, pred_row[L], ent_row[L]
    return NUM_LAYERS, pred_row[NUM_LAYERS - 1], ent_row[NUM_LAYERS - 1]


# --------------------------------------------------------------------------
# Simulated battery budget (NOT energy — arbitrary compute units; Rule 1)
# --------------------------------------------------------------------------
class BatteryBudget:
    def __init__(self, capacity_units):
        self.capacity = float(capacity_units)
        self.remaining = float(capacity_units)

    def fraction(self):
        return max(0.0, self.remaining / self.capacity)

    def tau_eff(self, tau_base):
        # Loosen toward ln2 as the battery drains. f=1 -> tau_base; f=0 -> ln2.
        f = self.fraction()
        return tau_base + (1.0 - f) * (LN2 - tau_base)

    def consume(self, units):
        # Each example costs the number of layers we actually computed.
        self.remaining = max(0.0, self.remaining - float(units))


# --------------------------------------------------------------------------
# Load Phase 1 artifacts and precompute per-layer entropies/preds for val
# --------------------------------------------------------------------------
def load_precomputed(device):
    heads_path = os.path.join(CKPT_DIR, "heads.pt")
    feats_path = os.path.join(CKPT_DIR, "cls_features.pt")
    if not (os.path.exists(heads_path) and os.path.exists(feats_path)):
        raise SystemExit("[error] missing checkpoints/heads.pt or cls_features.pt — run src/heads.py (Phase 1) first.")

    heads = nn.ModuleList([nn.Linear(HIDDEN, 2) for _ in range(NUM_LAYERS)])
    heads.load_state_dict(torch.load(heads_path)["heads_state_dict"])
    heads.eval().to(device)

    blob = torch.load(feats_path)
    Xva, yva = blob["Xva"].to(device), blob["yva"]

    with torch.no_grad():
        # [N,12,2] logits, then per-layer entropy and prediction.
        logits = torch.stack([heads[L](Xva[:, L, :]) for L in range(NUM_LAYERS)], dim=1)
        ent = entropy_from_logits(logits).cpu().tolist()        # [N][12]
        preds = logits.argmax(dim=-1).cpu().tolist()            # [N][12]
    labels = yva.tolist()
    return ent, preds, labels


# --------------------------------------------------------------------------
# Demo driver
# --------------------------------------------------------------------------
def summarize(rows):
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n
    avg_layer = sum(r["exit_layer"] for r in rows) / n
    hist = {L: 0 for L in range(1, NUM_LAYERS + 1)}
    for r in rows:
        hist[r["exit_layer"]] += 1
    return {"n": n, "accuracy": acc, "avg_exit_layer": avg_layer, "exit_layer_hist": hist}


def run():
    device = pick_device()
    print(f"[info] device={device} model={MODEL_NAME} tau_base={TAU_BASE}")
    ent, preds, labels = load_precomputed(device)
    n = len(labels)

    # Fixed, seeded stream order so the run is reproducible.
    g = torch.Generator().manual_seed(SEED)
    order = torch.randperm(n, generator=g).tolist()

    # ---- Pass 1: STATIC threshold (plain entropy exit) -------------------
    static_rows = []
    for pos, idx in enumerate(order):
        L, pred, e = route_example(ent[idx], preds[idx], TAU_BASE)
        static_rows.append({
            "order_idx": pos, "mode": "static", "battery_frac_before": 1.0,
            "tau_eff": TAU_BASE, "exit_layer": L, "exit_entropy": e,
            "pred": pred, "label": labels[idx], "correct": int(pred == labels[idx]),
            "battery_after": 1.0,
        })

    # Size the battery so a single pass MUST tighten: give it 55% of what the
    # static run would spend. (Computed from real static consumption, not guessed.)
    static_units = sum(r["exit_layer"] for r in static_rows)
    capacity = round(0.55 * static_units)

    # ---- Pass 2: BATTERY budget (tightens as it drains) ------------------
    batt = BatteryBudget(capacity)
    batt_rows = []
    for pos, idx in enumerate(order):
        f_before = batt.fraction()
        tau = batt.tau_eff(TAU_BASE)
        L, pred, e = route_example(ent[idx], preds[idx], tau)
        batt.consume(L)
        batt_rows.append({
            "order_idx": pos, "mode": "battery", "battery_frac_before": f_before,
            "tau_eff": tau, "exit_layer": L, "exit_entropy": e,
            "pred": pred, "label": labels[idx], "correct": int(pred == labels[idx]),
            "battery_after": batt.fraction(),
        })

    # ---- Write per-example log ------------------------------------------
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log_path = os.path.join(RESULTS_DIR, "router_log.csv")
    fields = ["order_idx", "mode", "battery_frac_before", "tau_eff", "exit_layer",
              "exit_entropy", "pred", "label", "correct", "battery_after"]
    with open(log_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in static_rows + batt_rows:
            w.writerow({**r, "tau_eff": round(r["tau_eff"], 4),
                        "exit_entropy": round(float(r["exit_entropy"]), 4),
                        "battery_frac_before": round(r["battery_frac_before"], 4),
                        "battery_after": round(r["battery_after"], 4)})

    # ---- Console: prove the behavior ------------------------------------
    st, bt = summarize(static_rows), summarize(batt_rows)

    print("\n=== STATIC entropy-exit (constant tau) ===")
    print(f"accuracy={st['accuracy']:.4f}  avg_exit_layer={st['avg_exit_layer']:.2f}")
    print(f"exit-layer histogram: {st['exit_layer_hist']}")

    print(f"\n=== SIMULATED BATTERY (capacity={capacity} units = 55% of static's {static_units}) ===")
    print(f"accuracy={bt['accuracy']:.4f}  avg_exit_layer={bt['avg_exit_layer']:.2f}")
    print(f"exit-layer histogram: {bt['exit_layer_hist']}")

    # Quartile view: the tightening should show as battery_frac falling while
    # avg exit layer falls and tau_eff rises across the stream.
    print("\n--- battery run, by stream quartile (the tightening) ---")
    print("quartile | mean_batt_frac | mean_tau_eff | avg_exit_layer | accuracy")
    q = n // 4
    for k in range(4):
        seg = batt_rows[k * q: (k + 1) * q if k < 3 else n]
        mf = sum(r["battery_frac_before"] for r in seg) / len(seg)
        mt = sum(r["tau_eff"] for r in seg) / len(seg)
        ml = sum(r["exit_layer"] for r in seg) / len(seg)
        ma = sum(r["correct"] for r in seg) / len(seg)
        print(f"   Q{k+1}    |     {mf:.3f}      |    {mt:.3f}     |     {ml:.2f}      |  {ma:.3f}")

    # A few sample rows: first 4 (full battery) vs last 4 (drained).
    def show(label, rows):
        print(f"\n{label}")
        print("ord | batt_frac | tau_eff | exit_L | H_exit | pred/label | ok")
        for r in rows:
            print(f"{r['order_idx']:>4}|   {r['battery_frac_before']:.3f}   |  {r['tau_eff']:.3f}  |"
                  f"   {r['exit_layer']:>2}   | {float(r['exit_entropy']):.3f}  |   {r['pred']}/{r['label']}     | {r['correct']}")
    show("battery run — FIRST 4 examples (battery full):", batt_rows[:4])
    show("battery run — LAST 4 examples (battery drained):", batt_rows[-4:])

    # ---- Save summary JSON ----------------------------------------------
    summary = {
        "phase": 2,
        "kind": "entropy_router_plus_simulated_battery",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tau_base": TAU_BASE,
        "tau_max_ln2": LN2,
        "n_examples": n,
        "seed": SEED,
        "battery_capacity_units": capacity,
        "battery_units_note": "SIMULATED compute units (layers computed), NOT joules. Real energy is Phase 3 via powermetrics (Rule 1).",
        "static": st,
        "battery": bt,
        "phase1_late_head_acc_for_reference": 0.9197,
        "phase0_full_depth_acc_for_reference": 0.9243,
    }
    with open(os.path.join(RESULTS_DIR, "router_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[ok] wrote {log_path}")
    print(f"[ok] wrote {os.path.join(RESULTS_DIR, 'router_summary.json')}")
    print("\n[CHECKPOINT] entropy-exit works AND battery tightening visible:",
          bt["avg_exit_layer"] < st["avg_exit_layer"])


if __name__ == "__main__":
    run()
