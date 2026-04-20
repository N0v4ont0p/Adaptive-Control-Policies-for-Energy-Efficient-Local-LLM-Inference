# Edge LLM Efficiency Research Brief

## Summary
This repository contains a first-stage, high-rigor research investigation into open practical problems for making local AI and on-device LLM workloads dramatically more energy-efficient and compute-efficient on consumer hardware.

The investigation spans model compression, KV-cache/memory bottlenecks, context efficiency, dynamic compute, model cascades, runtime scheduling, and thermal/battery-aware adaptation. It converges to a single recommended project direction designed for a solo developer-researcher with no large cluster access.

## Why this repo exists
Most local AI optimization work is fragmented:
- one paper improves quantization,
- another improves KV cache,
- another improves routing,
- another improves serving throughput.

In real consumer devices, these knobs interact under RAM, thermal, and battery constraints. The main practical gap is not another isolated optimization, but a system-level controller that decides which optimization strategy to apply per request and per device state.

This repo exists to:
- map the landscape,
- identify open practical gaps,
- rank realistic research directions,
- pick one best direction,
- provide a concrete path to implementation and later paper writing.

## Research focus
Primary question:
How can local/edge LLM systems increase task success per joule and latency-normalized quality on consumer devices, without training a new model family from scratch?

Core framing:
- Focus on practical, measurable, reproducible interventions.
- Prioritize solo-build feasibility.
- Treat quality, latency, and energy jointly.
- Distinguish kernel-level wins from orchestration-level wins.

## Main finding
The strongest practical and publishable opportunity is:

Adaptive cross-layer inference control for local LLM agents: a runtime controller that jointly optimizes model routing, context budget, prefix/KV reuse policy, decode strategy, and thermal/energy constraints to maximize task success per joule under user-visible latency bounds.

This beats a pure quantization-only project because quantization is already mature, while decision policies that coordinate multiple existing optimizations on constrained devices remain underexplored and highly impactful.

## Final recommended project direction
Project concept (working title):
**JouleRoute-LM: A Device-Aware Adaptive Inference Controller for Local LLM Agents**

High-level objective:
Given a request, conversation state, and live device telemetry, choose the cheapest inference plan that preserves target quality.

Research contribution target:
- A unified control policy and execution framework.
- A benchmark suite for realistic local agentic workloads.
- Empirical Pareto fronts over quality, latency, and energy.
- Ablations that reveal when and why adaptive control outperforms static baselines.

## Suggested implementation path
1. Build a baseline local inference harness with energy + thermal telemetry.
2. Integrate controllable knobs (model cascade, context budgeting, prefix cache policy, speculative decode toggle).
3. Implement a lightweight policy (bandit/RL-lite + confidence estimation).
4. Evaluate against strong static baselines across laptops and at least one edge/mobile-like environment.
5. Produce statistical analysis and failure-mode taxonomy suitable for paper writing.

## Repository structure
- `research/01_problem_landscape.md`: Field map and bottleneck taxonomy.
- `research/02_literature_review.md`: Detailed prior-work synthesis with gaps.
- `research/03_candidate_problem_areas.md`: Ranked candidate directions.
- `research/04_recommendation.md`: Final selected direction and rationale.
- `research/05_research_questions_and_hypotheses.md`: Testable research questions.
- `research/06_methodology_plan.md`: Experimental design and validity plan.
- `research/07_implementation_plan.md`: Concrete architecture and milestones.
- `research/08_findings_summary.md`: Condensed conclusions from the review.
- `research/09_open_questions.md`: Uncertainties and verification backlog.
- `research/references.md`: Curated source list grouped by topic.
- `docs/project_charter.md`: Internal charter, scope, and success criteria.

## How to use this repo
- Start at `research/04_recommendation.md` for the chosen project.
- Use `research/06_methodology_plan.md` and `research/07_implementation_plan.md` as the execution blueprint.
- Use `research/02_literature_review.md` and `research/references.md` when drafting an eventual paper.
