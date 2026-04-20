# 07 Implementation Plan

## Implementation objective
Build JouleRoute-LM as a reproducible research system that can replay workloads, apply adaptive inference policies, and produce publishable quality-latency-energy analyses.

## System architecture

### Layer 1: Workload runner
- Replays standardized traces (chat, RAG, agent/tool).
- Produces request metadata and expected outputs.

### Layer 2: Runtime adapters
- Unified API wrappers over selected local inference runtimes.
- Exposes controllable knobs:
  - model route,
  - context budget/pruning,
  - prefix/KV policy,
  - speculative decode toggle.

### Layer 3: Telemetry collector
- Collects latency, power/energy proxies, thermal metrics, and memory signals.
- Synchronizes telemetry with request IDs and timestamps.

### Layer 4: Policy engine
- Receives request features + telemetry state.
- Outputs action plan (which knobs to set for current request).
- Supports heuristic and learned policies for ablation.

### Layer 5: Quality guardrails
- Confidence estimation, escalation logic, rollback/fallback behavior.
- Prevents persistent quality collapse from aggressive optimization.

### Layer 6: Evaluation and reporting
- Computes metrics, confidence intervals, and plots.
- Generates per-device and per-workload comparison reports.

## Candidate technology stack
- Language: Python for orchestration and analysis.
- Runtime backends: llama.cpp and/or vLLM adapters (choose based on device fit).
- Data + metrics: parquet/csv logs plus lightweight experiment metadata in YAML/JSON.
- Plotting/reporting: pandas + seaborn/matplotlib, or equivalent.
- Optional policy training: contextual bandit libraries or custom lightweight implementation.

## Repository structure (proposed)
- `src/core/`
  - orchestration loop, request lifecycle, shared types.
- `src/adapters/`
  - runtime adapters and backend-specific controls.
- `src/policy/`
  - heuristic policies, learned policies, guardrails.
- `src/telemetry/`
  - collectors, samplers, synchronization utilities.
- `src/workloads/`
  - trace formats, generators, replay engine.
- `src/eval/`
  - metrics, statistical tests, report builders.
- `configs/`
  - device configs, model configs, policy configs, experiment manifests.
- `scripts/`
  - run_experiment, replay_trace, aggregate_results, plot_figures.
- `results/`
  - raw logs and processed summaries (gitignored as needed).
- `notebooks/` (optional)
  - exploratory analysis and figure prototyping.

## Module-level plan

### M1. Runtime control abstraction
- Define a backend-agnostic control interface:
  - `set_model_route(...)`
  - `set_context_budget(...)`
  - `set_cache_policy(...)`
  - `set_decode_policy(...)`
- Implement at least one robust backend first, then optional second backend.

### M2. Telemetry integration
- Build unified telemetry schema:
  - request_id, timestamps,
  - latency breakdown,
  - energy/power sample windows,
  - thermal snapshots,
  - memory stats.
- Implement synchronized sampling and interpolation utilities.

### M3. Baseline policies
- Static tuned baseline.
- Single-knob adaptive baselines.
- Simple cascade baseline.

### M4. Unified adaptive policy
- Start with deterministic heuristic controller.
- Add learned controller variant (for example contextual bandit).
- Integrate confidence-aware guardrails.

### M5. Experiment harness
- Reproducible run manifests.
- Seed control, warmup handling, and auto-retry for unstable runs.
- Standardized output artifacts.

### M6. Analysis pipeline
- Aggregate and validate results.
- Produce:
  - main comparison tables,
  - ablation charts,
  - robustness plots,
  - failure-case summaries.

## Milestones and timeline (suggested)

### Phase 1 (Week 1-2): Foundations
- finalize workloads and metric schema,
- implement core runner,
- implement first runtime adapter,
- basic telemetry logging.

Deliverable:
- baseline end-to-end run with raw logs.

### Phase 2 (Week 3-4): Baselines + instrumentation hardening
- static and single-knob baselines,
- telemetry synchronization verification,
- first reproducibility checks.

Deliverable:
- baseline benchmark report on one device.

### Phase 3 (Week 5-6): Unified controller MVP
- heuristic unified policy,
- quality guardrails,
- preliminary ablations.

Deliverable:
- evidence of positive gains on at least one workload family.

### Phase 4 (Week 7-8): Multi-device validation
- run full matrix on second device,
- stress tests (thermal, long-session, workload shift),
- finalize statistical analysis.

Deliverable:
- consolidated results and robustness summary.

### Phase 5 (Week 9+): Paper-packaging
- tighten claims,
- refine figures/tables,
- document limitations and negative results,
- prepare reproducibility artifacts.

Deliverable:
- submission-ready draft package.

## Risk management and fallback options
- If telemetry APIs are unstable:
  - fallback to externally sampled power estimates with careful caveats.
- If second runtime integration is too heavy:
  - complete strong results on one runtime and reserve cross-runtime as future work.
- If learned policy underperforms:
  - publish with heuristic policy + negative finding on learning overhead/instability.
- If quality regressions spike:
  - strengthen guardrails and use conservative policy envelope.

## Definition of done (engineering)
- One-command experiment execution from config.
- Reproducible results across reruns with bounded variance.
- Full logs linking decisions to outcomes.
- Automated report generation for all core comparisons.
- Clear mapping from research questions to produced artifacts.
