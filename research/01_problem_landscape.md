# 01 Problem Landscape: Local AI Efficiency

## Scope definition
This landscape focuses on practical efficiency for local LLM inference and agentic workflows on:
- consumer laptops,
- desktops/workstations,
- phones/tablets,
- edge devices with constrained RAM/thermal envelopes.

Efficiency is defined jointly, not as a single metric:
- quality per joule,
- task success per joule,
- latency-constrained quality,
- sustained throughput under thermal throttling,
- memory footprint under realistic context and multi-turn usage.

## Why this matters
Local AI value propositions (privacy, offline access, lower recurring cloud cost) fail when systems:
- drain battery rapidly,
- overheat and throttle,
- run out of memory on realistic contexts,
- require oversized models for trivial queries,
- waste compute on repeated prompt prefixes.

Practical edge adoption depends on making local pipelines robust under long sessions, not just fast on short synthetic prompts.

## What local AI efficiency means in practice
A practical local AI system must optimize all of:
1. User-perceived responsiveness: low TTFT and acceptable tokens/sec.
2. End-task utility: answer quality and completion success.
3. Device constraints: sustained power, thermal headroom, battery draw.
4. Resource stability: bounded RAM/VRAM/KV growth.
5. Robustness across workload heterogeneity: short chat, long context, tool calls, retrieval-heavy tasks.

## Bottleneck taxonomy

### 1) Memory footprint
- Model weights still dominate static footprint for 7B+ class models.
- KV cache can surpass weight memory in long-context/multi-session settings.
- Additional memory pressure from retrieval context, tool outputs, and multimodal tokens.

### 2) Memory bandwidth
- On modern devices, decode often becomes memory-bandwidth-bound rather than pure FLOP-bound.
- Weight fetches, KV reads/writes, and cache-miss behavior limit throughput and increase joules/token.

### 3) KV cache growth
- KV grows approximately linearly with generated/context tokens and active sessions.
- Fragmentation and poor reuse policies reduce effective capacity.
- Multi-turn agent workflows amplify this problem due to repeated long prefixes.

### 4) Prompt/context inflation
- Agentic pipelines frequently over-inject history, retrieval chunks, and tool traces.
- Inflated context increases prefill cost, memory traffic, and energy even when marginal utility is low.

### 5) Quantization tradeoffs
- Lower-bit quantization reduces footprint and often improves speed.
- Over-aggressive quantization can degrade reasoning/coding quality or destabilize specific tasks.
- Hardware/kernel support is uneven across devices and bit formats.

### 6) Routing waste
- Fixed single-model serving applies expensive models to easy queries.
- No early-exit or cheap-first routing creates unnecessary energy burn.
- Escalation logic is often missing or crude in local stacks.

### 7) Thermal throttling
- Sustained sessions on laptops/phones hit thermal limits.
- Throughput drops over time despite good cold-start benchmarks.
- Most evaluations ignore long-horizon thermal behavior.

### 8) Battery constraints
- Performance-per-watt is more relevant than raw throughput on mobile/portable devices.
- Runtime policies rarely adapt behavior to battery state or discharge budget.

### 9) Latency vs energy tradeoff
- Aggressive low-latency modes can increase average power sharply.
- Energy-minimizing modes can violate UX latency bounds.
- Practical systems need controllable Pareto policies.

### 10) Decode inefficiency
- Autoregressive decode is inherently sequential.
- Even with speculative decoding, gains depend on acceptance rates and model pairing.
- Poorly tuned decode strategies can waste compute without net benefit.

## Four-layer view of optimization opportunities

### A. Infrastructure / kernel-level
Examples:
- optimized attention kernels,
- fused operators,
- better quantized GEMM kernels,
- memory layout optimization.

Strength:
- large raw speedups.

Limits for solo researchers:
- high hardware-specific engineering burden,
- difficult cross-device generalization,
- strong competition from vendor/runtime teams.

### B. System orchestration / control-layer
Examples:
- model routing/cascades,
- context-budget adaptation,
- prefix reuse policies,
- speculative decode gating,
- thermal-aware scheduling.

Strength:
- high leverage by combining existing primitives,
- easier reproducibility with open runtimes,
- strong fit for solo independent projects.

Main gap:
- little principled unification of these knobs under energy-quality objectives.

### C. Model architecture-level
Examples:
- new efficient attention designs,
- sparse or recurrent hybrids,
- lightweight MoE variants.

Strength:
- potentially large step changes.

Limits:
- often requires substantial training resources and architecture experiments.

### D. Deployment/runtime-level
Examples:
- cache/offload policy tuning,
- server/client-side telemetry loops,
- scheduler and batching improvements.

Strength:
- practical impact and direct product relevance.

Limit:
- can become ad hoc without formal control objectives.

## Solved vs partially solved vs open vs moonshot

## Solved (relatively mature)
- Basic post-training quantization (INT8/INT4 families) for mainstream models.
- High-performance attention kernels on major accelerators.
- Prefix caching in modern serving frameworks for repeated prefixes.
- Continuous batching and paged KV management in server-class engines.

Caveat:
“solved” means technique availability, not universal optimal deployment on all consumer devices.

## Partially solved
- KV cache compression/eviction policies with acceptable quality retention.
- Quantized KV caches in production-grade local setups.
- Speculative decoding in heterogeneous local environments.
- Model cascades with reliable confidence gating across diverse tasks.
- Thermal/power-aware policy adaptation for sustained interactive sessions.

## Open practical problems (highest relevance)
1. Unified adaptive control of multiple efficiency knobs under quality constraints.
2. Request-level difficulty estimation for cheap-first local routing.
3. Context budget optimization tied to retrieval utility-per-token cost.
4. Joint optimization of TTFT and decode energy in mixed workload traces.
5. Thermal-aware policy switching to preserve sustained performance.
6. Agentic workflow cost shaping (tool-call and memory policy co-design).

## Unrealistic moonshot problems (for solo scope)
- Training a brand-new frontier foundation model architecture from scratch.
- Designing custom silicon or bespoke NPU stacks.
- End-to-end pretraining-scale architecture search for edge-first model families.

## Key diagnosis
The field has many strong point solutions but lacks practical, reproducible, cross-device controllers that decide:
- when to use which model,
- how much context to keep,
- when to reuse/prefetch KV,
- when to switch decode strategy,
- how to adapt to thermal and battery state.

This control gap is the main practical bottleneck for local AI efficiency in real user workflows.

## Implications for a solo researcher
Highest leverage lies in orchestration and control-layer research that:
- reuses open runtimes and models,
- is benchmarkable on accessible hardware,
- yields novel findings through policy design and rigorous evaluation,
- can produce publishable empirical contributions without pretraining scale.
