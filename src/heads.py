"""
Phase 1 — early-exit heads (DeeBERT-style off-ramps).

We attach a linear classifier after each of the 12 BERT encoder layers, freeze
the backbone, and train ONLY the 12 heads on SST-2. This phase does not route or
exit early yet — it just establishes the premise of the whole project:

    each layer already carries enough signal to classify, and that signal
    IMPROVES WITH DEPTH.

That depth gradient is the point. If a layer-3 head were as accurate as a layer-12
head, there would be no accuracy/compute trade-off to exploit later. So the Phase 1
checkpoint is two conditions:
    (a) every head beats random (0.50 on binary SST-2), and
    (b) accuracy trends up with depth (early heads underperform late ones).

----------------------------------------------------------------------------
Design decisions (kept as comments to defend in an interview):

* Head input = the [CLS] token hidden state at each layer (hidden_states[L][:,0,:]).
    BERT was pre-trained/fine-tuned to summarize a sequence into [CLS] for
    classification, so it's the natural per-layer summary vector.
    Rejected: mean-pooling over tokens — sometimes helps early layers but diverges
    from how the backbone was trained and muddies the apples-to-apples comparison.

* 12 uniform linear heads, trained from scratch — including head 12.
    We deliberately do NOT reuse the checkpoint's pooler+classifier for head 12.
    Uniform heads make the depth gradient a clean like-for-like comparison. The
    cost: head 12 is a bare Linear on frozen [CLS], so it lands a bit below the
    92.43% full-depth baseline (which used pooler+tanh+classifier). That's expected
    and honest.

* Linear head (nn.Linear(768, 2)), not an MLP.
    An exit head must be cheap — its whole purpose is to let us skip compute. A
    fat MLP off-ramp would burn the savings we're trying to measure. (Also what
    was asked.)

* Precompute [CLS] features ONCE, then train heads on the cache.
    The backbone is frozen, so its outputs are constant across epochs. Caching the
    per-layer [CLS] vectors turns head training into 12 cheap logistic regressions
    over fixed features — fast on a laptop, and we never pay the BERT forward cost
    more than once. Train cache ≈ 67,349 × 12 × 768 × 4 B ≈ 2.5 GB float32, which
    fits in 24 GB RAM (Rule 5 — no silent swapping).
----------------------------------------------------------------------------
"""

import json
import os
from datetime import datetime, timezone

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification

# Reuse the Phase 0 building blocks rather than redefining them — single source
# of truth for the model name, tokenization, and device policy.
from baseline import MODEL_NAME, MAX_LENGTH, SEED, pick_device, encode
from transformers import AutoTokenizer

NUM_LAYERS = 12
HIDDEN = 768
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints")

torch.manual_seed(SEED)


@torch.no_grad()
def extract_cls_features(tokenizer, backbone, sentences, device, batch_size=64):
    """Run the FROZEN backbone once and keep the [CLS] vector after each layer.

    Returns a CPU tensor of shape [N, NUM_LAYERS, HIDDEN]. We move features to CPU
    immediately so the 2.5 GB train cache lives in regular RAM, not the smaller
    unified-memory budget we want free for MPS compute.
    """
    feats = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        out = backbone(**encode(tokenizer, batch, device), output_hidden_states=True)
        # hidden_states = (embeddings, layer1, ..., layer12). Drop index 0 (embeddings),
        # keep the 12 layer outputs; take token 0 ([CLS]) from each.
        cls = torch.stack([out.hidden_states[L][:, 0, :] for L in range(1, NUM_LAYERS + 1)], dim=1)
        feats.append(cls.to("cpu"))
    return torch.cat(feats, dim=0)


def get_features(tokenizer, backbone, device):
    """Load cached [CLS] features if present, else compute and cache them."""
    os.makedirs(CKPT_DIR, exist_ok=True)
    cache = os.path.join(CKPT_DIR, "cls_features.pt")
    if os.path.exists(cache):
        print(f"[info] loading cached features from {cache}")
        blob = torch.load(cache)
        return blob["Xtr"], blob["ytr"], blob["Xva"], blob["yva"]

    print("[info] no cache — running frozen backbone over train+val (one-time cost)")
    tr = load_dataset("nyu-mll/glue", "sst2", split="train")
    va = load_dataset("nyu-mll/glue", "sst2", split="validation")
    Xtr = extract_cls_features(tokenizer, backbone, tr["sentence"], device)
    ytr = torch.tensor(tr["label"])
    Xva = extract_cls_features(tokenizer, backbone, va["sentence"], device)
    yva = torch.tensor(va["label"])
    torch.save({"Xtr": Xtr, "ytr": ytr, "Xva": Xva, "yva": yva}, cache)
    print(f"[info] cached features -> {cache}  (train={tuple(Xtr.shape)} val={tuple(Xva.shape)})")
    return Xtr, ytr, Xva, yva


def build_heads(device):
    # One independent linear off-ramp per layer. ModuleList so they're a single
    # trainable object we can checkpoint together.
    return nn.ModuleList([nn.Linear(HIDDEN, 2) for _ in range(NUM_LAYERS)]).to(device)


def train_heads(heads, Xtr, ytr, device, epochs=3, batch_size=64, lr=1e-3):
    """Train all 12 heads jointly on cached features.

    The loss is the SUM of each head's cross-entropy. Heads are independent (no
    shared params), so summing just trains all 12 in one pass — there's no
    cross-head interference because each head only sees its own layer's features.
    The backbone is absent here entirely; we're optimizing 12 small linear maps.
    """
    opt = torch.optim.AdamW(heads.parameters(), lr=lr, weight_decay=0.01)
    ce = nn.CrossEntropyLoss()
    N = Xtr.shape[0]
    for ep in range(epochs):
        heads.train()
        perm = torch.randperm(N)
        running = 0.0
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = Xtr[idx].to(device)            # [B, 12, 768]
            yb = ytr[idx].to(device)            # [B]
            opt.zero_grad()
            loss = sum(ce(heads[L](xb[:, L, :]), yb) for L in range(NUM_LAYERS))
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)
        print(f"[train] epoch {ep+1}/{epochs}  mean_summed_loss={running / N:.4f}")


@torch.no_grad()
def eval_heads(heads, Xva, yva, device, batch_size=256):
    """Per-head validation accuracy."""
    heads.eval()
    N = Xva.shape[0]
    correct = [0] * NUM_LAYERS
    for i in range(0, N, batch_size):
        xb = Xva[i : i + batch_size].to(device)
        yb = yva[i : i + batch_size].to(device)
        for L in range(NUM_LAYERS):
            preds = heads[L](xb[:, L, :]).argmax(dim=-1)
            correct[L] += (preds == yb).sum().item()
    return [c / N for c in correct]


def spearman(xs, ys):
    """Spearman rank correlation, dependency-free.

    We use rank correlation (not Pearson) because we care about the depth gradient
    being *monotonic*, not linear — accuracy typically rises fast then plateaus.
    Implemented by hand to avoid leaning on scipy here (we'll use scipy properly
    for the Phase 4 statistics).
    """
    n = len(xs)

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0           # average rank for ties (1-based)
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    vx = sum((rx[i] - mx) ** 2 for i in range(n)) ** 0.5
    vy = sum((ry[i] - my) ** 2 for i in range(n)) ** 0.5
    return cov / (vx * vy) if vx and vy else 0.0


def main():
    device = pick_device()
    print(f"[info] device={device} model={MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    backbone = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).bert
    backbone.requires_grad_(False)              # Rule 4: freeze the backbone
    backbone.eval().to(device)

    Xtr, ytr, Xva, yva = get_features(tokenizer, backbone, device)

    heads = build_heads(device)
    train_heads(heads, Xtr, ytr, device)
    accs = eval_heads(heads, Xva, yva, device)

    # --- checkpoint conditions ------------------------------------------
    layers = list(range(1, NUM_LAYERS + 1))
    all_beat_random = all(a > 0.50 for a in accs)
    rho = spearman(layers, accs)
    depth_gradient_ok = rho > 0                 # accuracy rises with depth

    print("\nlayer | val_acc | delta_vs_random(0.50)")
    print("------+---------+----------------------")
    for L, a in zip(layers, accs):
        print(f"  {L:2d}  |  {a:.4f} |  {a - 0.50:+.4f}")
    print(f"\n[check] every head > 0.50 (random): {all_beat_random}")
    print(f"[check] depth gradient (Spearman layer vs acc): rho={rho:.3f} -> rises_with_depth={depth_gradient_ok}")
    # Flag non-monotonic dips honestly rather than smoothing them over.
    dips = [layers[i] for i in range(1, NUM_LAYERS) if accs[i] < accs[i - 1] - 0.005]
    if dips:
        print(f"[note] non-monotonic dips at layer(s) {dips} (reported, not hidden)")

    # --- persist --------------------------------------------------------
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    torch.save(
        {"heads_state_dict": heads.state_dict(), "num_layers": NUM_LAYERS,
         "hidden": HIDDEN, "model": MODEL_NAME, "seed": SEED},
        os.path.join(CKPT_DIR, "heads.pt"),
    )
    out = {
        "phase": 1,
        "kind": "linear_exit_heads_frozen_backbone",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "head_input": "CLS_token_per_layer",
        "head_arch": "Linear(768,2) x12, trained from scratch (uniform)",
        "train": {"epochs": 3, "batch_size": 64, "lr": 1e-3, "weight_decay": 0.01,
                  "optimizer": "AdamW", "n_train": int(Xtr.shape[0]), "seed": SEED},
        "eval_split": "glue/sst2/validation",
        "n_val": int(Xva.shape[0]),
        "per_layer_val_acc": {str(L): a for L, a in zip(layers, accs)},
        "checkpoint": {
            "all_heads_beat_random": all_beat_random,
            "spearman_layer_vs_acc": rho,
            "rises_with_depth": depth_gradient_ok,
            "non_monotonic_dips_at_layers": dips,
        },
        "phase0_full_depth_acc_for_reference": 0.9243119266055045,
    }
    path = os.path.join(RESULTS_DIR, "heads.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[ok] wrote {path}")
    print(f"[ok] wrote {os.path.join(CKPT_DIR, 'heads.pt')}")
    print(f"\n[CHECKPOINT] phase1_pass = {all_beat_random and depth_gradient_ok}")


if __name__ == "__main__":
    main()
