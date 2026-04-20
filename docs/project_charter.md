# Project Charter

## Project name
JouleRoute-LM: Device-Aware Adaptive Inference Control for Local LLM Agents

## Mission
Design and validate a practical control-layer system that improves local LLM task utility per joule while preserving response quality and acceptable latency.

## Why this project exists
Local AI efficiency work is currently fragmented across isolated optimizations (quantization, caching, kernels). Real user workloads are heterogeneous and non-stationary, requiring adaptive orchestration rather than static tuning.

## In scope
- Adaptive control over multiple inference knobs:
  - model routing/escalation,
  - context budget management,
  - cache/prefix/decode policy selection.
- Telemetry-aware decisions using latency/thermal/energy signals.
- Reproducible multi-workload, multi-device evaluation.
- Quality safeguard mechanisms and failure analysis.

## Out of scope
- Training new foundation models from scratch.
- Deep kernel reimplementation as primary contribution.
- Cloud-distributed serving optimization as main target.
- Product UI and commercial packaging.

## Success criteria
1. Demonstrate statistically meaningful improvement in task-success-per-joule over strong static baselines.
2. Maintain quality within predefined tolerance and avoid severe failure inflation.
3. Maintain or improve p95 latency in at least two workload families.
4. Replicate positive gains across at least two distinct device classes.
5. Provide reproducible artifacts (configs, traces, scripts, logs schema).

## Non-goals
- Chasing state-of-the-art single-model benchmark scores.
- Claiming universal gains for all hardware and all tasks.
- Replacing runtime-level engineering advances from major infrastructure teams.

## Target deliverables
- Adaptive controller implementation.
- Workload replay and telemetry harness.
- Baseline and ablation experiment suite.
- Results report with statistical analysis and failure taxonomy.
- Paper-ready narrative and artifact package.

## Primary stakeholders
- Solo researcher/developer (owner).
- Local AI practitioners seeking practical efficiency guidance.
- Research audience in systems and efficient LLM deployment.

## Risks and mitigations
- Risk: telemetry noise undermines conclusions.
  - Mitigation: repeated runs, synchronized sampling, confidence intervals.
- Risk: policy overhead offsets gains.
  - Mitigation: overhead accounting and simplified policy fallback.
- Risk: quality regressions under aggressive optimization.
  - Mitigation: confidence-based guardrails and escalation paths.
- Risk: device-specific overfitting.
  - Mitigation: multi-device validation and transparent limitations.

## Operating principles
- Evidence over hype.
- Practical reproducibility over fragile peak numbers.
- Report negative results and tradeoffs explicitly.
- Prioritize decisions that a solo builder can complete rigorously.
