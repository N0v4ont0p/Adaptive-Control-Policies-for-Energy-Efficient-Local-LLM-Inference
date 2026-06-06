# JouleRoute-LM v2 — Adaptive Early-Exit Inference, Measured on Real Hardware

## What this is
This repository is the **v2 rebuild** of an earlier simulation-stage project
(*JouleRoute-LM v1*, archived — see `legacy/v1/`). v1 asked "could a unified
adaptive inference controller save energy on local LLM workloads?" and answered
it with a **simulator backend** — synthetic traces, modeled power curves, and
task-success-per-joule numbers that were never grounded in a hardware power
sensor.

v2 throws that scaffolding away and answers a narrower, harder version of the
same question **on real model weights, real inference passes, and real
`powermetrics` energy captures** on an Apple Silicon laptop (M5 MacBook Air,
24 GB). It is smaller in scope than v1's pitch — one encoder, one task, one
machine — and that is the point: every number in this repo traces to a log
file you can open and re-derive yourself.

> **TL;DR — the headline, stated honestly:**
> Routing BERT-base (SST-2 sentiment classification) through a per-layer
> entropy-based early-exit gate computed at **τ = 0.20** lets **~36–37 % of
> encoder layers be skipped**, for a **measured ~37 % drop in joules per
> example**, while keeping accuracy within **~1 percentage point of the
> full-depth baseline** (91.3 % vs. 92.4 %; under the seed-controlled
> comparison in Phase 4 the accuracy delta is **−0.23 pp, 95 % CI
> [−1.15, +0.69] pp — not statistically distinguishable from zero**, p > 0.29
> across five seeds). That is a *modest, believable* result, not a dramatic
> one — and per the project's own ground rules, that is success.

## Why the rebuild
The v1 finding ("unified adaptive control improves task-success-per-joule by
+14.43 % on chat... Cohen's d = 7.49...") was a **simulator artifact**. None of
those joules came from a power sensor; they came from a hand-tuned model of
what power *might* look like. A Cohen's d of 7.49 on a real measurement would
be an extraordinary, career-making result — on a simulated one it just means
the simulation's noise model was too narrow. v2 exists to find out what is left
of that claim once you replace the simulator with a real model, a real chip,
and a real probe. The honest answer is: a real, reproducible, but much smaller
effect — fewer layers computed, less energy drawn, at a small and statistically
uncertain accuracy cost.

## The experiment, in one paragraph
We attach a small linear classification head ("exit head") after each of the 12
transformer layers of `textattack/bert-base-uncased-SST-2`, freeze the backbone
entirely (DeeBERT-style — Xin et al., 2020), and train only the 12 heads on
SST-2. At inference time, a router reads the softmax entropy of each head's
prediction and stops the forward pass at the first layer confident enough
(`H ≤ τ`). A simulated "battery budget" tightens τ as a notional charge
depletes — the continuity hook back to v1's framing, clearly labeled as
*simulated compute-units, not joules*. We sweep τ over 7 values, and for **each
threshold** we run a real `powermetrics` capture (CPU + GPU + ANE rails),
subtract a measured idle floor, and report attributable joules per example —
never an estimate from layer counts. Multi-seed statistics (paired permutation
test, nested bootstrap CIs) then ask whether the accuracy change survives
training-noise and example-sampling variance.

## Headline results (all numbers trace to `results/`)

| τ | accuracy | avg. layers | energy / example (attributable, J) | vs. full depth |
|---|---|---|---|---|
| 0.02 | 0.915 | 9.95 | 0.0226 | ≈ full depth (in-harness reference) |
| 0.05 | 0.919 | 9.32 | 0.0211 | −22 % energy |
| 0.10 | 0.916 | 8.63 | 0.0195 | −28 % energy |
| **0.20** | **0.913** | **7.55** | **0.0170** | **−37 % energy / −36 % layers** |
| 0.35 | 0.892 | 5.93 | 0.0135 | −50 % energy |
| 0.50 | 0.860 | 4.25 | 0.0101 | −63 % energy |
| 0.69 (ln 2) | 0.713 | 1.00 | 0.0042 | −85 % energy (everything exits at layer 1) |

Full-depth reference: **92.43 % accuracy**, median 6.5 ms/example, 0.0573 J/example
attributable (Phase 0, `results/baseline.json`, `results/energy/active_*.log` +
`idle_*.log`).

The curve in `results/curve.png` is the deliverable: accuracy holds almost flat
from τ = 0.02 → 0.20 while energy drops by more than a third, then bends —
beyond τ ≈ 0.35 the system starts trading real accuracy for real savings. **τ ≈
0.20 sits right at that knee**, which is why it is the headline operating point.

## Is the accuracy drop real, or noise? (Phase 4)
Because the backbone is frozen and deterministic, the only randomness is head
training. We retrained the 12 heads under 5 seeds and compared each seed's
early-exit accuracy against *that same seed's* full-depth (layer-12) head — the
comparison that isolates the cost of the exit *decision* from any other
variable.

| τ | Δaccuracy (early-exit − full-depth, same seed) | nested-bootstrap 95 % CI | permutation p (5 seeds) | layers saved | energy saved |
|---|---|---|---|---|---|
| 0.20 | −0.23 pp ± 0.22 pp (seed sd) | [−1.15, +0.69] pp | 0.30 – 1.00 (all n.s. at α = .05) | 36.5 % ± 0.2 | 36.7 % ± 0.3 |
| 0.10 | +0.14 pp ± 0.15 pp (seed sd) | [−0.46, +0.69] pp | 0.37 – 1.00 (all n.s. at α = .05) | 28.2 % ± 0.3 | 28.3 % ± 0.4 |

Both confidence intervals straddle zero. **We cannot distinguish the
early-exit accuracy from the full-depth accuracy at the 95 % level, at either
operating point, across five independent training runs.** That is the
intended result: meaningful, *measured* compute and energy savings with no
statistically detectable accuracy cost — reported plainly, not spun as "no
loss whatsoever" (the point estimate at τ = 0.20 is slightly negative; the CI
just can't rule out zero).

## Repository structure
```
joule-v2/
  data/                 # cached SST-2 (GLUE, validation split = 872 examples)
  src/
    baseline.py         # Phase 0 — static full-depth baseline + energy capture
    energy.py           # powermetrics log parser (refuses to fabricate; the audit trail)
    heads.py            # Phase 1 — 12 linear exit heads, frozen-backbone training
    router.py           # Phase 2 — entropy-threshold router + simulated battery budget
    measure.py          # Phase 3 — genuine layer-by-layer early-exit forward,
                        #           per-depth energy gold-standard, threshold sweep, curve
    stats.py            # Phase 4 — multi-seed permutation test + bootstrap CIs
  checkpoints/
    heads.pt, cls_features.pt
  results/
    baseline.json       # Phase 0 numbers, written before any routing code existed
    heads.json          # Phase 1 — per-layer accuracy, depth gradient (Spearman ρ = 0.99)
    router_log.csv / router_summary.json   # Phase 2 — exit-decision logs incl. battery tightening
    sweep.csv           # Phase 3 — one row per threshold: acc, avg layers, latency, energy
    sweep_summary.json  # per-depth energy table e(D), D = 1..12 — the gold-standard reference
    stats.json          # Phase 4 — per-seed and aggregate statistics, CIs, p-values
    curve.png           # the deliverable: accuracy-vs-layers / accuracy-vs-energy
    energy/             # raw, timestamped powermetrics .log files — every joule's source of truth
  legacy/v1/            # the archived v1 simulator-stage repo, kept for the audit trail
  CLAUDE.md             # the non-negotiable measurement rules this project was held to
```

## How the energy methodology evolved (worth reading before you trust a number)
Getting a trustworthy per-threshold energy figure took three attempts, and the
failures are part of the record:

1. **v1 method (per-example, batch-size 1):** noisy and *non-monotonic* —
   shallow exits sometimes drew more measured power than deep ones. Root cause:
   CPU dispatch overhead dominates at low per-call compute, an artifact of the
   measurement harness, not the model.
2. **v2 method (batched, bucketed by realized exit layer):** monotonic, but a
   throughput audit (409 → 396 → 324 → 357 → 424 → 605 → 2232 examples/sec
   across thresholds) showed GPU saturation varied with how examples happened
   to pack into batches — a confound that would have silently biased every
   energy number in the sweep.
3. **v3 — per-depth gold standard (what's reported):** measure energy at each
   *fixed* depth D = 1…12 using **identical, fully-saturating batches of 32**
   (so GPU load is constant across measurements, not an accident of routing),
   three repeats each, then **re-weight those real per-depth joules by each
   threshold's actual exit-layer histogram**. This is the number in
   `sweep_summary.json["per_depth_energy"]` and every energy figure in this
   README derives from it. No joule here was ever computed from a layer count
   alone — every one traces to a `.log` file under `results/energy/`.

## Non-negotiable measurement rules (carried over verbatim from `CLAUDE.md`)
1. **Energy numbers must be real.** Reported only from a `powermetrics`
   capture written to a raw, timestamped log under `results/energy/`. No log,
   no number — "energy not measured" is always an acceptable answer; a
   fabricated joule figure is not.
2. **The honest curve is the goal.** A modest 25–35 %-fewer-layers,
   98–99 %-of-baseline-accuracy result was the expected, *successful* outcome
   — not a large effect size. We got ~37 % fewer layers at ~98.8 % of baseline
   accuracy (raw point estimate) / a statistically-indistinguishable accuracy
   delta (seed-controlled). No threshold was cherry-picked to inflate the gap.
3. **Encoder classification only.** BERT-base on SST-2. Generative/decoder
   early-exit is explicitly out of scope (see Limitations) — the missing-KV
   problem makes it a research frontier, not a weekend extension.
4. **Freeze the backbone, train only the heads.** Standard DeeBERT recipe.
5. **MPS with CPU fallback**, modest batch sizes, never silently swap to disk.

## Reproducing a number
Every results file names the log(s) behind it. For example, to verify the
τ = 0.20 energy figure:
```
python3 -c "import json; d=json.load(open('results/sweep_summary.json')); \
print(d['per_depth_energy'])"          # per-depth e(D), each entry lists its .log files
cat results/energy/depth_d08_r0_*.log   # raw powermetrics capture, CPU/GPU/ANE power lines
python3 src/energy.py results/energy/depth_d08_r0_*.log   # re-derive mean power & joules
```
`src/energy.py::summarize()` is the single audited parser used everywhere in
this repo — it raises rather than returns a number if a log is empty or
malformed.

## What this does *not* claim
- **Not** a measurement of "BERT in isolation." `powermetrics` reports
  whole-SoC package power; we subtract a measured idle floor and report both
  total and "attributable" figures, but this remains a package-level proxy
  (see Limitations §3 of the paper).
- **Not** a multi-task or multi-domain result. One encoder, one binary
  classification task, one validation split (872 examples).
- **Not** a claim that this generalizes to decoder/generative LLMs (the
  Ollama / llama.cpp question people keep asking). It very likely does *not*,
  without first solving the missing-KV problem — see the paper's Limitations
  and Future Work.

## Documents
- **`paper/main.md`** — *Research Paper v2.0* (replaces v1.0): a full
  formal write-up — Abstract, Related Work (BranchyNet, DeeBERT), Methods,
  Results, Discussion, Limitations, Conclusion, References.
- **`legacy/v1/`** — the original simulator-stage repository (research briefs,
  v1.0 paper draft, simulator results), kept intact as the project's own
  before/after audit trail. Read `legacy/v1/paper/main.md` next to
  `paper/main.md` if you want to see exactly how far a simulated number can
  drift from a measured one.

## Citation lineage
This work follows the **BranchyNet** (Teerapittayanon et al., 2016) /
**DeeBERT** (Xin et al., 2020) line of early-exit research, adapted from
"train a whole new branchy network" / "fine-tune the whole encoder" to a
frozen-backbone, heads-only variant suited to a single laptop, and grounded in
on-device power measurement rather than FLOP-count proxies. Full references in
`paper/main.md §9`.
