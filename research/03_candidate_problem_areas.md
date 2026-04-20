# 03 Candidate Problem Areas

## Scoring framework
Scores use 1-5 scale (higher is better):
- Impact
- Originality
- Completability
- Solo feasibility
- Practical usefulness
- Paper potential

Composite rank emphasizes: impact + completability + solo feasibility.

## Candidate 1: Unified adaptive local inference controller (recommended front-runner)
- Problem description: Build a policy layer that jointly controls model routing, context budget, prefix/KV reuse policy, and decode mode based on request features and device telemetry.
- Why it matters: Most local waste comes from static one-size-fits-all settings across heterogeneous workloads.
- Prior work: FrugalGPT, vLLM APC, RadixAttention, speculative decoding, KV management papers.
- What is open: Cross-layer, telemetry-aware orchestration under quality constraints.
- Potential novelty: Unified objective (task success per joule with latency guardrails), practical policy algorithm, and reproducible benchmark harness.
- Difficulty: Medium-High.
- Practical feasibility: High with open runtimes and off-the-shelf models.
- Measurable metrics: joules/task, joules/token, latency, success@task, quality drop bounds.
- Paper potential: High.
- Risks: Controller instability, noisy energy telemetry, overfitting to specific devices.

## Candidate 2: Thermal-aware sustained inference scheduler
- Problem description: Adapt runtime parameters and model choice based on thermal trajectory to maximize sustained performance over long sessions.
- Why it matters: Cold-start benchmarks misrepresent real interactive use.
- Prior work: limited direct work in LLM serving; mostly general systems thermal management.
- What is open: LLM-specific thermal policy under user-visible QoS constraints.
- Potential novelty: predictive throttling-aware policy for interactive sessions.
- Difficulty: Medium.
- Practical feasibility: Medium-High.
- Metrics: sustained tokens/sec, latency stability, thermal headroom, energy per accepted response.
- Paper potential: Medium-High.
- Risks: device instrumentation complexity and variability across OS/hardware.

## Candidate 3: Retrieval/context utility-per-token optimizer
- Problem description: Learn context pruning and retrieval budget policy that maximizes answer utility per added token cost.
- Why it matters: context inflation is a major hidden systems cost.
- Prior work: RAG heuristics, retrieval ranking, context compression.
- What is open: direct coupling of retrieval quality with local energy/latency budgets.
- Potential novelty: utility-per-joule retrieval policy with confidence fallback.
- Difficulty: Medium.
- Practical feasibility: High.
- Metrics: task quality vs token budget, joules per successful answer, TTFT.
- Paper potential: Medium-High.
- Risks: high dependence on dataset/task design quality.

## Candidate 4: Dynamic speculative decoding controller
- Problem description: Enable speculative decode only when predicted acceptance and net gains exceed threshold.
- Why it matters: speculative decoding can backfire in bad regimes.
- Prior work: speculative decoding algorithm family.
- What is open: robust online gating policy for local workloads.
- Potential novelty: low-overhead acceptance predictor + policy switcher.
- Difficulty: Medium.
- Practical feasibility: Medium-High.
- Metrics: net speedup, net joule savings, quality equivalence.
- Paper potential: Medium.
- Risks: marginal gains if runtime already strongly optimized.

## Candidate 5: Adaptive KV-cache policy selection
- Problem description: Switch between recency-only, heavy-hitter, sink-aware, and quantized KV policies by workload characteristics.
- Why it matters: no single KV policy dominates all settings.
- Prior work: H2O, Scissorhands, StreamingLLM, quantized KV implementations.
- What is open: practical online policy selection with quality constraints.
- Potential novelty: policy-selection meta-controller for KV strategy.
- Difficulty: Medium-High.
- Practical feasibility: Medium.
- Metrics: memory footprint, eviction error proxies, long-context quality, energy.
- Paper potential: Medium-High.
- Risks: implementation burden across runtimes and model variants.

## Candidate 6: Battery-budgeted LLM serving
- Problem description: Explicitly optimize inference behavior against battery budget (for example target N interactions before charge floor).
- Why it matters: critical for phone/tablet and unplugged laptop usage.
- Prior work: sparse for LLM-specific policy design.
- What is open: translating battery state into inference policy safely.
- Potential novelty: battery-aware cost model integrated with quality constraints.
- Difficulty: Medium.
- Practical feasibility: Medium (device APIs may vary).
- Metrics: interactions-per-charge, quality under battery constraints, user-perceived latency.
- Paper potential: Medium.
- Risks: hard to standardize across devices and OS constraints.

## Candidate 7: Agentic workflow cost-shaping compiler
- Problem description: Rewrite agent plans to reduce LLM calls, context growth, and redundant tool interactions.
- Why it matters: agent frameworks often waste tokens and calls.
- Prior work: prompt programming systems, caching, orchestration tools.
- What is open: automated cost-quality optimization for local agent graphs.
- Potential novelty: static + runtime optimizations for agent traces.
- Difficulty: Medium-High.
- Practical feasibility: Medium.
- Metrics: task success, call count, token count, joules/task.
- Paper potential: Medium-High.
- Risks: benchmarking complexity and confounding framework effects.

## Candidate 8: Local model cascade with calibrated confidence
- Problem description: cheap-small-model first, escalate to larger model only when uncertainty triggers.
- Why it matters: easy queries dominate many interactive distributions.
- Prior work: FrugalGPT-like cascades.
- What is open: robust uncertainty calibration in local, open-model context.
- Potential novelty: confidence estimator tuned for local tasks and constraints.
- Difficulty: Medium.
- Practical feasibility: High.
- Metrics: escalation rate, quality parity, energy savings.
- Paper potential: Medium.
- Risks: calibration drift and domain shift.

## Candidate 9: Runtime-level mixed precision scheduler
- Problem description: choose precision mode dynamically by layer/request/phase.
- Why it matters: static precision may leave efficiency on table.
- Prior work: many quantization methods, less unified runtime scheduling.
- What is open: robust and low-overhead dynamic precision in local stacks.
- Potential novelty: per-phase precision policy with quality guardrails.
- Difficulty: High.
- Practical feasibility: Medium-Low for solo due to kernel/runtime integration burden.
- Metrics: quality degradation profile, tokens/joule, throughput.
- Paper potential: Medium-High.
- Risks: engineering complexity and hardware dependence.

## Candidate 10: Memory traffic aware context chunking and prefill strategy
- Problem description: adapt chunked prefill and context segmentation to reduce memory stalls and TTFT.
- Why it matters: prefill dominates many long-prompt use cases.
- Prior work: chunked prefill support in modern runtimes.
- What is open: adaptive policy for chunking based on predicted decode length and cache reuse.
- Potential novelty: context-shape-aware prefill planner.
- Difficulty: Medium.
- Practical feasibility: Medium-High.
- Metrics: TTFT, prefill joules, overall response quality and latency.
- Paper potential: Medium.
- Risks: gains may overlap with existing runtime heuristics.

## Candidate 11: Cross-device transfer learning for inference policies
- Problem description: train policy on one device class and adapt quickly to another with minimal calibration.
- Why it matters: avoids per-device policy retraining burden.
- Prior work: limited direct evidence in local LLM serving.
- What is open: portable control policies for heterogeneous hardware.
- Potential novelty: meta-policy adaptation with few-shot telemetry calibration.
- Difficulty: High.
- Practical feasibility: Medium-Low.
- Metrics: adaptation time, retained savings, quality stability.
- Paper potential: High if successful.
- Risks: broad hardware access requirements.

## Candidate 12: End-to-end local benchmark suite for quality-latency-energy-agentic tradeoffs
- Problem description: build benchmark traces and metrics representing realistic local assistant behavior.
- Why it matters: current benchmarks often miss interactive and agentic patterns.
- Prior work: MLPerf and runtime internal benchmarks.
- What is open: standardized local agentic benchmark with energy instrumentation.
- Potential novelty: benchmark contribution and protocol.
- Difficulty: Medium.
- Practical feasibility: High.
- Metrics: benchmark validity, reproducibility, discrimination power across methods.
- Paper potential: Medium-High (especially as companion artifact).
- Risks: benchmark-only work may be seen as less novel without algorithmic contribution.

## Ranked comparison table
| Rank | Candidate | Impact | Originality | Completability | Solo feasibility | Practical usefulness | Paper potential | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | Unified adaptive local inference controller | 5 | 4 | 4 | 4 | 5 | 5 | Best balance of impact and buildability |
| 2 | Thermal-aware sustained inference scheduler | 4 | 4 | 4 | 4 | 5 | 4 | Strong practical gap, lower algorithmic breadth |
| 3 | Retrieval/context utility-per-token optimizer | 4 | 4 | 4 | 4 | 4 | 4 | High leverage, narrower systems scope |
| 4 | Local model cascade with calibrated confidence | 4 | 3 | 5 | 5 | 4 | 4 | Very feasible, originality depends on rigor |
| 5 | Adaptive KV-cache policy selection | 4 | 4 | 3 | 3 | 4 | 4 | Strong but integration-heavy |
| 6 | Agentic workflow cost-shaping compiler | 4 | 4 | 3 | 3 | 4 | 4 | Good but high evaluation complexity |
| 7 | Dynamic speculative decoding controller | 3 | 3 | 4 | 4 | 3 | 3 | Useful but potentially incremental |
| 8 | Memory-traffic aware prefill strategy | 3 | 3 | 4 | 4 | 3 | 3 | May overlap with existing runtime heuristics |
| 9 | Battery-budgeted LLM serving | 3 | 4 | 3 | 3 | 4 | 3 | Valuable but cross-device measurement hard |
| 10 | End-to-end local benchmark suite | 3 | 3 | 4 | 5 | 4 | 4 | Better as companion artifact |
| 11 | Runtime mixed precision scheduler | 4 | 4 | 2 | 2 | 4 | 4 | High complexity for solo implementation |
| 12 | Cross-device policy transfer | 4 | 5 | 2 | 2 | 4 | 5 | High upside, high hardware burden |

## Why top ranks beat lower ranks
- #1 beats #2 because it captures thermal adaptation plus additional knobs, increasing research contribution breadth while staying feasible.
- #2 beats #5 because thermal-aware scheduling can be implemented with fewer deep runtime internals than multi-policy KV integration.
- #4 ranks high on feasibility but below #1 because cascade-only work risks incremental novelty without broader orchestration.
- Kernel-heavy directions score lower on completability for a solo independent project.
