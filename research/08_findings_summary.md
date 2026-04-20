# 08 Findings Summary

## Scope reminder
This document summarizes findings from the first-stage investigation (landscape + literature + candidate ranking).
It does not claim experimental validation of the proposed method yet.

## Core findings

### Finding 1: Local LLM inefficiency is multi-factor, not single-knob
Evidence across systems and papers indicates practical inefficiency arises from interaction of:
- model over-provisioning for easy queries,
- context inflation and low-value tokens,
- cache/KV policy mismatch,
- decode strategy mismatch,
- thermal and battery drift over session time.

Implication:
- Single-technique improvements cannot reliably optimize end-to-end utility.

### Finding 2: Quantization is necessary but no longer sufficient as a research center
Quantization methods are mature and impactful, but mostly static and often optimized independently from workload dynamics.

Implication:
- New practical value likely comes from policy-level orchestration of existing optimized components.

### Finding 3: Cache/prefix reuse offers major but highly workload-dependent gains
Prefix caching and KV reuse can produce large wins when structure repeats.
However, gains diminish under divergent or cache-miss-heavy traces.

Implication:
- Dynamic prediction and policy selection are required.

### Finding 4: Decode and routing adaptations are context-sensitive
Speculative and cascade methods can save significant cost in favorable regimes but can backfire when acceptance/confidence conditions fail.

Implication:
- Guardrailed adaptive control is preferable to always-on heuristics.

### Finding 5: Benchmarking practice is incomplete for local agentic reality
Standard benchmarks often underrepresent long, heterogeneous, stateful local workloads and sustained thermal behavior.

Implication:
- A publishable contribution must include a stronger workload and measurement protocol.

## Strategic conclusion
The highest-leverage, solo-feasible, and publishable direction is:
- **Unified adaptive inference control for local LLM systems**
with explicit quality and latency constraints and telemetry-aware decisions.

This direction dominates alternatives in combined impact, originality, and execution feasibility.

## What is now well established vs still uncertain

### Established from current evidence
- Point optimizations (quantization, kernel attention, KV methods) are strong and usable.
- Runtime knobs exist today to operationalize adaptive policy without training new base models.
- There is a credible and underexplored gap in cross-layer orchestration.

### Uncertain until experimentation
- Magnitude of net gains after policy overhead.
- Stability of gains across device classes.
- Best policy family (heuristic vs learned) under constrained data.
- Reliability of telemetry signals for real-time decision quality.

## Deliverables completed in stage 1
- Problem landscape and bottleneck taxonomy.
- Thematic literature synthesis with critical gaps.
- Candidate direction ranking.
- Single final recommendation with rationale.
- Testable research questions and hypotheses.
- Methodology and implementation plans.

## Stage 2 readiness statement
The project is ready to transition from research scan to implementation and controlled experimentation.
The next decisive evidence will come from reproducible multi-device benchmark runs and ablation analysis.
