"""
Phase 4 — statistics on the REAL measurements.

Point estimates lie by omission. Phase 3 said "τ=0.20 → ~37% fewer layers, ~25%
energy, 98.8% of baseline accuracy." Phase 4 asks whether the accuracy change is
real or noise, how big it is WITH a confidence interval, and whether it survives
training randomness. Three tools:

  * Multiple seeds — the only randomness is head training (the backbone is frozen
    and deterministic), so we retrain the 12 linear heads under 5 seeds and report
    the spread. Stability across seeds = the result isn't a lucky init.
  * Paired permutation test — on the SAME 872 examples, is acc(early-exit) different
    from acc(full-depth)? Sign-flip permutation on per-example correctness diffs.
  * Bootstrap CI — resample examples (and seeds) to put a 95% interval on the effect
    sizes: Δaccuracy, layers saved, energy saved.

Rule 2: report effect sizes honestly, however modest. The hoped-for result is
"meaningful compute/energy savings with NO statistically significant accuracy loss"
— a CI on Δacc that straddles zero is a WIN here, and we say so plainly.

Rule 1 (energy): we do not run powermetrics in this phase. We REUSE Phase 3's
measured per-depth energy e(D) (from results/sweep_summary.json) and re-weight it by
each seed's real exit-layer distribution. The joules are measured; only the weights
(actual routing decisions) change per seed. No joule is invented from layer counts.

Comparator (chosen with the user): early-exit@τ vs the SAME SEED's full-depth
(layer-12 head). This isolates the cost of the exit DECISION — same heads, same
features, the only difference is whether we stop early. The Phase 0 original model
(0.9243) is reported as an external reference only.
"""

import json
import os

import numpy as np
import torch

from baseline import MODEL_NAME
from heads import build_heads, train_heads      # reuse Phase 1 training, unchanged

try:
    from scipy import stats as scipy_stats       # optional exact-McNemar cross-check
except Exception:
    scipy_stats = None

NUM_LAYERS = 12
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints")

SEEDS = [0, 1, 2, 3, 4]
TAUS = [0.20, 0.10]                              # headline first
B_PERM = 10_000
B_BOOT = 10_000
PHASE0_BASELINE_ACC = 0.9243119266055045
RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------
# Per-seed routed predictions on the val features
# --------------------------------------------------------------------------
def softmax_entropy_and_preds(heads, Xva, device):
    with torch.no_grad():
        logits = torch.stack([heads[L](Xva[:, L, :]) for L in range(NUM_LAYERS)], dim=1)  # [N,12,2]
        logp = torch.log_softmax(logits, dim=-1)
        ent = -(logp.exp() * logp).sum(-1)        # [N,12] nats
        preds = logits.argmax(-1)                 # [N,12]
    return ent.cpu().numpy(), preds.cpu().numpy()


def route(ent, preds, tau):
    """Vectorized early-exit over [N,12] entropy/preds.
    Returns exit_layer (1..12), pred_exit, pred_full(layer 12)."""
    mask = ent <= tau                              # [N,12]
    any_exit = mask.any(axis=1)
    first = np.where(any_exit, mask.argmax(axis=1), NUM_LAYERS - 1)   # 0-based layer idx
    rows = np.arange(ent.shape[0])
    pred_exit = preds[rows, first]
    pred_full = preds[:, NUM_LAYERS - 1]
    return first + 1, pred_exit, pred_full


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def permutation_pvalue(diff, B=B_PERM):
    """Two-sided paired permutation (sign-flip) test on per-example diffs d in {-1,0,1}.
    Null: the two systems are exchangeable per example -> each d[i] equally likely ±."""
    obs = diff.mean()
    if np.all(diff == 0):
        return obs, 1.0
    signs = RNG.choice(np.array([-1.0, 1.0]), size=(B, diff.shape[0]))
    perm = (signs * diff).mean(axis=1)
    p = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (B + 1)
    return obs, float(p)


def bootstrap_ci(correct_exit, correct_full, exit_layer, e_per_ex, e_full, B=B_BOOT):
    """Paired bootstrap over examples. 95% percentile CI on:
    Δacc (exit-full), layers saved (12 - avg exit layer), energy saved fraction."""
    n = correct_exit.shape[0]
    dacc, lsave, esave = np.empty(B), np.empty(B), np.empty(B)
    for b in range(B):
        idx = RNG.integers(0, n, n)
        dacc[b] = correct_exit[idx].mean() - correct_full[idx].mean()
        lsave[b] = NUM_LAYERS - exit_layer[idx].mean()
        esave[b] = 1.0 - e_per_ex[idx].mean() / e_full
    ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return {"dacc_ci": ci(dacc), "layers_saved_ci": ci(lsave), "energy_saved_frac_ci": ci(esave)}


def nested_bootstrap_dacc(seed_arrays, B=B_BOOT):
    """Headline CI that includes BOTH seed and example variance: each draw picks a
    random seed, then resamples its examples."""
    out = np.empty(B)
    keys = list(seed_arrays.keys())
    for b in range(B):
        s = keys[RNG.integers(0, len(keys))]
        ce, cf = seed_arrays[s]
        idx = RNG.integers(0, ce.shape[0], ce.shape[0])
        out[b] = ce[idx].mean() - cf[idx].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def cohens_h(p1, p2):
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
def main():
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"[info] device={device} model={MODEL_NAME} seeds={SEEDS} taus={TAUS}")

    blob = torch.load(os.path.join(CKPT_DIR, "cls_features.pt"))
    Xtr, ytr = blob["Xtr"], blob["ytr"]
    Xva, yva = blob["Xva"].to(device), blob["yva"].numpy()
    N = Xva.shape[0]

    # Measured per-depth energy from Phase 3 (Rule 1: real joules; we only re-weight).
    pde = json.load(open(os.path.join(RESULTS_DIR, "sweep_summary.json")))["per_depth_energy"]
    e_attr = np.array([pde[str(D)]["e_attr_mean"] for D in range(1, NUM_LAYERS + 1)])  # idx 0 -> depth1
    e_full = e_attr[NUM_LAYERS - 1]

    # Train heads once per seed, cache the val entropy/preds.
    per_seed_ent, per_seed_preds = {}, {}
    for s in SEEDS:
        torch.manual_seed(s)
        heads = build_heads(device)
        print(f"\n[seed {s}] training heads...")
        train_heads(heads, Xtr, ytr, device)        # AdamW, 3 epochs (Phase 1 config)
        ent, preds = softmax_entropy_and_preds(heads, Xva, device)
        per_seed_ent[s], per_seed_preds[s] = ent, preds

    report = {"model": MODEL_NAME, "seeds": SEEDS, "n_val": N,
              "comparator": "same-seed full-depth (layer-12 head)",
              "phase0_baseline_acc_reference": PHASE0_BASELINE_ACC,
              "energy_note": "per-threshold energy = measured per-depth e(D) weighted by real exit histogram (Rule 1)",
              "by_tau": {}}

    for tau in TAUS:
        seed_rows = []
        ce_by_seed = {}                              # for nested bootstrap
        for s in SEEDS:
            exit_layer, pred_exit, pred_full = route(per_seed_ent[s], per_seed_preds[s], tau)
            correct_exit = (pred_exit == yva).astype(float)
            correct_full = (pred_full == yva).astype(float)
            e_per_ex = e_attr[exit_layer - 1]        # measured energy at each example's exit depth

            hist = {int(L): int(np.sum(exit_layer == L)) for L in range(1, NUM_LAYERS + 1)}
            acc_exit, acc_full = correct_exit.mean(), correct_full.mean()
            energy_exit = e_per_ex.mean()

            diff = correct_exit - correct_full
            obs, pval = permutation_pvalue(diff)
            b = int(np.sum((correct_full == 1) & (correct_exit == 0)))   # full right, exit wrong
            c = int(np.sum((correct_exit == 1) & (correct_full == 0)))   # exit right, full wrong
            mcnemar_p = (float(scipy_stats.binomtest(min(b, c), b + c, 0.5).pvalue)
                         if scipy_stats and (b + c) > 0 else None)
            boot = bootstrap_ci(correct_exit, correct_full, exit_layer.astype(float), e_per_ex, e_full)

            ce_by_seed[s] = (correct_exit, correct_full)
            seed_rows.append({
                "seed": s, "acc_full": float(acc_full), "acc_exit": float(acc_exit),
                "delta_acc": float(acc_exit - acc_full), "avg_exit_layer": float(exit_layer.mean()),
                "layers_saved_frac": float(1 - exit_layer.mean() / NUM_LAYERS),
                "energy_per_ex_exit_j": float(energy_exit),
                "energy_saved_frac": float(1 - energy_exit / e_full),
                "perm_pvalue": pval, "discordant_b_fullRight_exitWrong": b,
                "discordant_c_exitRight_fullWrong": c, "mcnemar_exact_p": mcnemar_p,
                "cohens_h": float(cohens_h(acc_exit, acc_full)),
                "bootstrap_ci": boot, "exit_hist": hist,
            })

        # Aggregate across seeds.
        def msd(key):
            v = np.array([r[key] for r in seed_rows]); return float(v.mean()), float(v.std(ddof=1))
        agg = {k: msd(k) for k in ["acc_full", "acc_exit", "delta_acc", "avg_exit_layer",
                                   "layers_saved_frac", "energy_per_ex_exit_j", "energy_saved_frac"]}
        nested = nested_bootstrap_dacc(ce_by_seed)
        report["by_tau"][f"{tau:.2f}"] = {
            "tau": tau, "per_seed": seed_rows, "across_seed_mean_std": agg,
            "nested_bootstrap_dacc_ci95": nested,
        }

        # Console summary.
        dacc_m, dacc_s = agg["delta_acc"]
        lf_m, _ = agg["layers_saved_frac"]; ef_m, _ = agg["energy_saved_frac"]
        af_m, _ = agg["acc_full"]; ae_m, _ = agg["acc_exit"]
        pvals = [r["perm_pvalue"] for r in seed_rows]
        sig = nested[1] < 0 or nested[0] > 0       # CI excludes 0?
        print(f"\n=== tau={tau:.2f} (5 seeds) ===")
        print(f"  acc_full = {af_m:.4f}   acc_exit = {ae_m:.4f}")
        print(f"  Δacc = {dacc_m*100:+.2f} pp  (seed sd {dacc_s*100:.2f} pp)")
        print(f"  nested bootstrap 95% CI on Δacc = [{nested[0]*100:+.2f}, {nested[1]*100:+.2f}] pp")
        print(f"  permutation p-values across seeds: {[round(p,3) for p in pvals]}")
        print(f"  layers saved = {lf_m*100:.1f}%   energy saved = {ef_m*100:.1f}%")
        print(f"  VERDICT: accuracy change is "
              f"{'STATISTICALLY SIGNIFICANT' if sig else 'NOT significant (CI covers 0)'} at 95%; "
              f"effect size Δacc≈{dacc_m*100:+.2f}pp")

    with open(os.path.join(RESULTS_DIR, "stats.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[ok] wrote {os.path.join(RESULTS_DIR, 'stats.json')}")
    print("[CHECKPOINT] multi-seed + paired permutation + bootstrap CI computed on real measurements.")


if __name__ == "__main__":
    main()
