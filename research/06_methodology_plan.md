# 06 Methodology Plan

## Goal
Evaluate whether a unified adaptive local inference controller improves task-success-per-joule while preserving latency and quality.

## Experimental design overview
Study type: controlled comparative systems evaluation.

Independent variable:
- policy type: static baseline, single-knob adaptive, unified adaptive controller.

Dependent variables:
- task success,
- quality score,
- latency (TTFT, median, p95),
- throughput (tokens/s where applicable),
- energy (joules/task, joules/token),
- thermal behavior (temperature trend, throttling events),
- memory behavior (peak/resident and KV-related metrics).

## Device matrix
Minimum:
- Device A: laptop-class with integrated GPU or Apple Silicon.
- Device B: desktop or laptop with discrete GPU, or another distinct class.

Preferred extension:
- Device C: lower-power edge-like device (if available).

Rationale:
- At least two device classes are needed to avoid overfitting conclusions to one hardware profile.

## Model matrix
Tiered model set:
- Small tier: strong local model in ~3B-8B class.
- Medium tier: ~7B-13B class (or equivalent practical local target).

Optional extension:
- Third model with different architecture family to test policy robustness.

Quantization settings:
- include at least one high-quality setting and one aggressive compression setting.
- Keep quantization fixed for core comparisons unless quantization-control is itself an actuator.

## Workload suite
Use three workload families with fixed seeds and replayable traces:

1. Conversational multi-turn tasks
- mixed easy/hard prompts,
- varying context carryover requirements.

2. RAG-like tasks
- retrieval-dependent QA with controllable corpus and gold answers.
- include distractor-heavy conditions to test context budgeting.

3. Tool/agent trace tasks
- multi-step traces requiring plan-execute-observe loops.
- measure failure cascades and recovery behavior.

Trace design requirements:
- include workload heterogeneity,
- include long-session sequences (30-60 minutes equivalent replay),
- include repeated-prefix opportunities and prefix-divergent cases.

## Baselines
Strong baselines are mandatory:

B1. Best static configuration (per device, tuned once)
- fixed model,
- fixed context budget,
- fixed cache/decode policy.

B2. Single-knob adaptive baselines
- routing-only adaptive,
- context-only adaptive,
- speculative-toggle-only adaptive.

B3. Cost-oriented cascade baseline
- simple confidence-threshold escalation.

B4. Optional runtime-native heuristic baseline
- if runtime exposes built-in adaptive heuristics.

## Proposed controller variants
C1. Unified adaptive controller (primary)
- policy inputs: prompt/task features, cache signals, latency trend, thermal/battery telemetry.
- actions: model route, context budget, cache/decode mode.

C2. Unified controller without telemetry
- ablation to isolate telemetry value.

C3. Unified controller without quality guardrails
- ablation to quantify safety mechanism importance.

## Metrics and instrumentation

### Quality and task success
- Objective tasks: exact match / graded rubric.
- Subjective tasks: model-graded rubric with human spot checks.
- Track severe failure rates separately from minor quality drift.

### Latency
- TTFT,
- end-to-end response latency,
- p50/p95 and tail instability over session time.

### Energy and power
- sample platform power telemetry synchronized with request IDs.
- report:
  - joules/task,
  - joules/token,
  - energy-delay style composites where relevant.

### Thermal and memory
- temperature trend and throttling markers,
- memory peaks and KV-related footprint proxies.

### Overhead accounting
- controller decision latency and CPU overhead must be measured.
- net gains must include policy overhead.

## Statistical protocol
- multiple random seeds and shuffled trace order.
- paired comparison where possible (same prompts/traces across methods).
- report confidence intervals and effect sizes, not only means.
- use non-parametric tests when distribution assumptions fail.

Minimum reporting:
- aggregate metrics,
- per-workload breakdown,
- per-device breakdown,
- tail behavior (not only averages).

## Ablation plan
A1. Remove each actuator one at a time:
- no routing,
- no context adaptation,
- no decode adaptation,
- no cache-policy adaptation.

A2. Remove telemetry inputs:
- no thermal signals,
- no battery signals.

A3. Remove quality safeguards:
- no confidence escalation,
- no rollback.

A4. Policy class sensitivity:
- heuristic policy vs learned policy (for example contextual bandit).

## Robustness and stress tests
- sudden workload shift (easy to hard burst),
- low battery condition,
- rising thermal condition,
- cache-miss-heavy sessions,
- long context outlier prompts.

## Reproducibility protocol
- pin model versions, quantization variants, and runtime commits.
- log full configuration per run.
- publish trace definitions and seed lists.
- provide scripts for replay and plotting.

## Internal validity risks and mitigations
- Confound: runtime warmup effects.
  - Mitigation: standardized warmup phase before measurement.
- Confound: noisy energy telemetry.
  - Mitigation: repeated trials and smoothing with synchronized windows.
- Confound: benchmark leakage or overfitting.
  - Mitigation: held-out workload traces and cross-trace validation.
- Confound: evaluator bias in quality scoring.
  - Mitigation: objective metrics first; blind spot-checking for subjective subsets.

## External validity risks and mitigations
- Risk: limited hardware diversity.
  - Mitigation: include clearly different device classes and report hardware constraints.
- Risk: workload mismatch to real users.
  - Mitigation: blend synthetic and trace-inspired tasks; release workload generator.
- Risk: runtime-specific gains.
  - Mitigation: test at least two serving stacks where feasible.

## Success thresholds (example, to finalize later)
- >=20% improvement in task-success-per-joule over strongest static baseline.
- Quality drop within pre-registered tolerance.
- p95 latency non-inferior or improved in at least two workload families.
- Gains remain positive after controller overhead and across both primary devices.
