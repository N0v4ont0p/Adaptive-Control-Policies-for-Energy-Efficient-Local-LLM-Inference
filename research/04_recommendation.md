# 04 Final Recommendation

## Final recommendation
Pursue:
**JouleRoute-LM: A unified adaptive control layer for local LLM inference that maximizes task success per joule under latency and quality constraints.**

## Exact problem statement
Current local LLM deployments use mostly static inference policies (fixed model size, fixed context strategy, fixed decode mode, fixed cache policy), despite highly variable:
- query difficulty,
- context reuse opportunity,
- retrieval utility,
- device thermal and battery state.

This mismatch causes avoidable compute and energy waste, and often harms sustained performance.

Formalized objective (high level):
At each request step, select an inference plan that minimizes expected energy cost while satisfying quality and latency constraints.

Where plan includes:
- model route (small vs larger model escalation),
- context budget and pruning policy,
- prefix/KV reuse policy,
- decode policy (standard vs speculative),
- optional thermal-protective mode.

## Research gap
The literature has strong point optimizations but weak cross-layer orchestration:
- Quantization work is mature but usually static.
- KV methods optimize memory but do not jointly optimize quality-energy-latency under changing workloads.
- Cascades/routing reduce average cost but usually ignore local thermal/battery dynamics.
- Benchmarks rarely represent sustained local agentic traces.

Missing contribution:
A practical, reproducible, telemetry-aware controller that coordinates these knobs jointly in local settings.

## Why this beats obvious alternatives

## Why not “just improve quantization”
- Quantization is already crowded and mature with strong baselines (GPTQ, AWQ, SmoothQuant).
- Incremental quantization improvements often require heavy kernel co-design and can be hardware-specific.
- Quantization alone cannot solve context inflation, routing waste, or thermal collapse in long sessions.
- Even perfect static quantization still wastes energy on easy queries and unnecessary context.

## Why this beats isolated KV-cache work
- KV optimization is important but only one bottleneck.
- In many traces, routing and context decisions dominate total cost variation.
- A unified controller can incorporate KV policy as one actuator, preserving broader impact.

## Why this beats pure thermal scheduling as primary project
- Thermal adaptation is valuable, but narrower in research novelty unless integrated with quality-aware inference policy.
- Combining thermal signals with route/context/decode decisions creates stronger publishable contribution.

## Why this beats kernel-level optimization for this context
- Solo feasibility is lower due to deep hardware/backend specialization.
- Competing against runtime teams on kernels is difficult.
- Control-layer innovation can leverage existing optimized kernels and still produce major practical gains.

## Likely contribution profile
1. A unified optimization objective for local AI utility under constraints.
2. A practical policy algorithm (for example contextual bandit + confidence safeguards).
3. An open evaluation harness for multi-turn local workloads with energy/thermal telemetry.
4. Empirical evidence that adaptive cross-layer control outperforms strong static baselines.
5. Failure-mode analysis clarifying when adaptation helps or hurts.

## Realistic implementation scope (solo)
Minimum viable contribution:
- 2 model tiers (small + medium),
- 3-4 control knobs (routing, context budget, prefix cache strategy, speculative decode toggle),
- 2 device classes,
- 3 workload families (chat, RAG, tool/agent trace),
- full quality/latency/energy reporting.

Stretch contribution:
- add thermal-predictive policy,
- add adaptive KV eviction mode switching,
- add cross-device transfer calibration.

## Why publishable
The project can generate publishable findings if it includes:
- clear hypotheses,
- principled baselines,
- statistically valid experiments,
- ablations isolating each policy knob,
- robust reporting of tradeoffs rather than cherry-picked speedups.

This is not a demo-only direction; it naturally yields generalizable systems insights about local AI efficiency control.

## Why completable by a solo builder
- Reuses existing open runtimes and model artifacts.
- Requires integration and policy design, not expensive pretraining.
- Supports iterative milestones with early measurable wins.
- Allows rigorous evaluation on accessible hardware.

## Decision
Select the unified adaptive controller direction as the primary research project.
Treat quantization, KV optimization, and speculative decode as controllable components inside that system, not separate end goals.
