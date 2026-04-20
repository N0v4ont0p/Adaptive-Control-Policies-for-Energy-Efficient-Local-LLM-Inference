# 05 Research Questions and Hypotheses

## Primary research question
Can a unified adaptive inference controller for local LLM systems improve task success per joule while maintaining acceptable latency and quality, relative to strong static baselines?

## Secondary research questions

### RQ1: Cross-layer adaptation value
How much additional efficiency does joint adaptation (routing + context + cache/decode policy) provide over single-knob adaptation?

- H1: Joint adaptation improves median task-success-per-joule by at least 20% over the best static configuration under matched quality constraints.
- H1 null: No significant improvement over best static baseline.

### RQ2: Quality safety under aggressive efficiency
Can quality-preserving guardrails prevent failure cascades when cost-reduction policies become too aggressive?

- H2: Confidence-aware escalation and rollback reduces severe quality failures by at least 30% versus unconstrained adaptive policy at similar energy budget.
- H2 null: Guardrails provide no meaningful reduction in severe failures.

### RQ3: Workload heterogeneity
Does adaptive control provide larger gains on heterogeneous mixed workloads than homogeneous single-task workloads?

- H3: Relative gains of adaptation are significantly higher on mixed traces (chat + RAG + tool use) than on single-task traces.
- H3 null: Gains do not differ by workload heterogeneity.

### RQ4: Thermal and sustained-session behavior
Can telemetry-aware adaptation maintain better sustained performance during long sessions compared with static settings tuned for cold-start benchmarks?

- H4: Over 30-60 minute traces, adaptive policy yields lower latency drift and lower thermal throttling incidence at equal or better quality.
- H4 null: No sustained-session advantage.

### RQ5: Component contribution
Which actuators contribute most to efficiency under different workload regimes?

- H5: Model routing and context budget control contribute the largest share of gains on mixed workloads; speculative decode contributes most on long-generation tasks.
- H5 null: Contribution ranking is inconsistent or not statistically separable.

### RQ6: Generalization across devices
Can a policy trained/calibrated on one device class transfer with light adaptation to another device class?

- H6: A lightweight calibration phase (for example <200 requests) recovers at least 70% of source-device gains on target device.
- H6 null: Transfer fails to recover substantial gains.

## Operational definitions

### Efficiency target
Primary metric: task-success-per-joule.
- Task success defined per benchmark task rubric.
- Joules measured via platform telemetry/profiling tools with synchronized logging.

### Constraint targets
- Quality floor: no more than predefined drop from high-quality baseline (for example <=2-3% on aggregate quality score).
- Latency ceiling: p95 latency within acceptable bound per workload class.

### Failure taxonomy
- Severe quality failure: hallucinated tool action, incorrect final answer on objective tasks, or safety-critical retrieval miss.
- Mild quality degradation: stylistic decline or small score drop not violating task success.

## Expected negative findings (important for rigor)
- Some tasks with low variability may not benefit from adaptation.
- On very small models, policy overhead may reduce net gains.
- Poor telemetry quality can destabilize controller decisions.
- Aggressive context pruning can silently degrade retrieval-heavy tasks.

## Decision criteria for project success
The research is considered successful if all are true:
1. Significant gain in task-success-per-joule over strongest static baseline.
2. Quality and latency constraints are met on aggregate and at least two workload families.
3. Ablations show gains are not from a single trivial knob.
4. Results replicate across at least two device classes.
