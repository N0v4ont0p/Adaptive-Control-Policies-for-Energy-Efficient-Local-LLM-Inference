# JouleRoute-LM: Evidence-Grounded Draft

## Authoring constraints
- Use only evidence from this repository.
- For each quantitative claim, cite exact file and value.
- If evidence is missing, insert TODO instead of inventing.
- Do not add uncited references.

## 1. Introduction
Local on-device LLM inference is constrained by latency, energy, and thermal stability, not just model quality. This project evaluates whether a unified adaptive control policy can increase task-success-per-joule versus static policy choices under reproducible conditions.

Scope:
- compare `static_tuned`, `routing_only`, and `unified_adaptive` on chat/rag/agent traces,
- report effect sizes and uncertainty,
- include stress scenarios and reproducibility checks.

Non-goals:
- proving universal gains across all hardware,
- claiming improvements beyond measured artifacts in this repository,
- presenting uncited external benchmarks.

## 2. Method
Policy variants evaluated:
- `static_tuned`: fixed medium model and fixed control settings.
- `routing_only`: route-based adaptation only.
- `unified_adaptive`: route + context + cache + decode adaptation with guardrails.

Runtime path:
- primary experiments in this manuscript use `simulator` backend outputs from `evidence/research_suite_summary.csv`.
- backend integration tests for `llamacpp` execution path exist in `tests/test_backend_integration.py`.

Statistical protocol:
- report 95% CI per policy from seed-level summaries (`evidence/pilot_analysis.md`),
- report unified-minus-static bootstrap CI, paired Cohen d, and paired permutation p-value (`evidence/pilot_analysis.md`).

## 3. Experimental Setup
Workloads:
- `chat_trace.jsonl`, `rag_trace.jsonl`, `agent_trace.jsonl`.

Seed set:
- multi-seed suite with 9 seeds (configured in `scripts/run_research_suite.py`).

Primary metrics:
- success rate,
- average latency (ms),
- average energy (J),
- task-success-per-joule.

Canonical artifact sources for this draft:
- `evidence/research_suite_summary.csv`
- `evidence/pilot_analysis.md`
- `evidence/stress_suite_summary.json`
- `evidence/repro_manifest.json`

## 4. Results
Using `simulator` backend summaries, unified adaptive shows mixed but mostly positive efficiency outcomes relative to static baseline:

- Chat: task-success-per-joule delta `+14.43%`, 95% CI for unified `[0.091662, 0.093812]`, unified-static delta bootstrap95 `[0.010763, 0.012659]`, paired Cohen d `7.4865`, paired permutation p-value `0.004666` (`evidence/pilot_analysis.md`).
- Agent: task-success-per-joule delta `+2.66%`, unified-static delta bootstrap95 `[0.000944, 0.001729]`, paired Cohen d `2.0455`, paired permutation p-value `0.004666` (`evidence/pilot_analysis.md`).
- RAG: task-success-per-joule delta `+0.44%`, unified-static delta bootstrap95 `[-0.000067, 0.000561]`, paired Cohen d `0.4431`, paired permutation p-value `0.208465` (`evidence/pilot_analysis.md`).

Interpretation:
- chat and agent improvements are statistically supported in this dataset,
- rag improvements are small and not statistically supported by permutation test in this run.

Mean metrics table source:
- `paper/tables/results_table.md` generated from `evidence/research_suite_summary.csv`.

## 5. Ablations
Current ablation proxy is policy-level comparison:
- `routing_only` vs `static_tuned` vs `unified_adaptive`.

Findings:
- In chat, `routing_only` improves efficiency `+3.54%` while `unified_adaptive` improves `+14.43%` (`evidence/pilot_analysis.md`).
- In agent and rag, `routing_only` is negative (`-4.96%`, `-2.28%`), while `unified_adaptive` is positive (`+2.66%`, `+0.44%`) (`evidence/pilot_analysis.md`).

TODO:
- Add per-actuator ablations (route-only/context-only/cache-only/decode-only) as separate artifact before submission.

## 6. Robustness
Stress suite results from `evidence/stress_suite_summary.json`:
- `thermal_spike`: unified task-success-per-joule `0.0500` vs static `0.0534` (delta `-6.36%`), unified success rate `0.8900` vs static `0.9967`.
- `retrieval_heavy`: unified `0.0552` vs static `0.0557` (delta `-0.99%`), unified success rate `0.9583` vs static `1.0000`.
- `long_context`: unified `0.0308` vs static `0.0279` (delta `+10.47%`), unified success rate `0.8367` vs static `0.7900`.

Robustness interpretation:
- Unified policy is beneficial in long-context stress,
- near-parity in retrieval-heavy,
- weaker under thermal spikes in this configuration.

## 7. Limitations
- External validity: results are from repository-defined traces and stress generators, not live production traces.
- Backend scope: primary evidence in this draft is simulator backend; live backend path exists and is integration-tested, but this manuscript’s main quantitative claims are simulator-derived.
- Statistical scope: rag effect is weak in this run (`p=0.208465`), so strong claims on rag improvement are not justified.
- Missing ablations: per-actuator decomposition is marked TODO.

## 8. Reproducibility
Reproducibility evidence:
- fixed-seed golden manifest at `evidence/repro_manifest.json`,
- validation script at `evidence/validate_publication_grade.py`,
- automated tests including statistical, robustness, reproducibility, and backend integration checks in `tests/`.

Artifact map:
- primary outcomes: `evidence/pilot_analysis.md`
- seed-level summaries: `evidence/research_suite_summary.csv`
- stress outcomes: `evidence/stress_suite_summary.json`
- generated presentation artifacts: `paper/tables/results_table.md`, `paper/figures/efficiency_by_trace.svg`

## 9. Conclusion
Within this repository’s controlled experiments, unified adaptive control improves task-success-per-joule strongly on chat and modestly on agent while showing near-parity on rag, and it improves long-context stress efficiency but degrades under thermal spikes. The evidence supports a targeted claim: cross-knob adaptation can improve efficiency under specific workload regimes, but gains are not universal across all robustness scenarios.

## Abstract (write last)
This study evaluates whether a unified adaptive inference controller improves local LLM efficiency under reproducible workloads. We compare static, routing-only, and unified-adaptive policies across chat, rag, and agent traces with multi-seed analysis and paired statistical tests. Unified adaptive improves task-success-per-joule by +14.43% on chat and +2.66% on agent, while rag gains are small (+0.44%) and not statistically supported in this run (`p=0.208465`). Stress tests show mixed robustness: +10.47% efficiency in long-context scenarios but degradation under thermal spikes (-6.36%). These results support conditional, workload-dependent benefits rather than universal gains.

## Claim Audit Checklist (run after each section)
1. Every quantitative statement mapped in paper/claim_registry.md.
2. Every quantitative statement has exact value + artifact path.
3. Any mixed/negative result explicitly stated.
4. Any unsupported sentence replaced with TODO.
