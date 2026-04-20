# 09 Open Questions

## Purpose
Track unresolved technical and methodological questions that could materially change implementation choices or interpretation of results.

## Open questions by category

### A. Objective and policy design
1. What is the most stable optimization objective in practice?
- Should primary objective be task-success-per-joule, energy-delay product with quality floor, or constrained multi-objective optimization?

2. Which policy class is most reliable under limited data?
- Heuristic controller, contextual bandit, or lightweight RL-style policy?

3. How frequently should policy decisions be updated?
- Per request, per turn, or per token segment for best tradeoff between responsiveness and overhead?

### B. Feature engineering and telemetry
4. Which telemetry features are most predictive of efficiency outcomes?
- Thermal slope, battery drain rate, cache hit ratio, prompt entropy proxies, or combined indicators?

5. What is the minimum telemetry set needed for robust gains?
- Can most benefit be achieved without high-frequency power sampling?

6. How noisy are available energy proxies on target devices?
- Is external instrumentation required for publishable confidence?

### C. Actuator-level decisions
7. Which actuators provide the highest marginal utility first?
- Route, context budget, decode mode, or cache policy?

8. How aggressive can context pruning be before hidden quality failures spike?

9. Under what regimes does speculative decoding become net-negative locally?

10. Which KV policy-switching strategy is practical without deep runtime modifications?

### D. Quality safeguards
11. What uncertainty signal best triggers safe escalation?
- Token-level entropy, self-consistency checks, retrieval confidence, or hybrid criteria?

12. How should fallback logic balance user latency against failure prevention?

13. Can safety guardrails remain effective under domain shift?

### E. Generalization and external validity
14. How portable is a learned policy across devices?
- Does quick calibration recover most gains, or is per-device training necessary?

15. How sensitive are results to model family and quantization variant?

16. Do gains persist in real interactive user sessions vs synthetic traces?

### F. Evaluation and publication rigor
17. What constitutes a meaningful effect size for practical deployment decisions?

18. Which statistical tests best handle heavy-tailed latency and non-normal energy distributions?

19. How to avoid benchmark overfitting while still optimizing policy parameters?

20. What negative results must be explicitly reported to make claims credible?

## Decision gates before full implementation freeze
- Gate 1: finalize primary objective and constraint formulation.
- Gate 2: lock telemetry schema and measurement reliability plan.
- Gate 3: choose initial actuator subset for MVP controller.
- Gate 4: pre-register key hypotheses, metrics, and statistical protocol.
- Gate 5: finalize baseline set and reproducibility checklist.

## Priority unknowns (highest risk)
1. Net gains after controller overhead and guardrails.
2. Telemetry reliability for energy-aware adaptation.
3. Cross-device transfer of policy behavior.
4. Failure modes under long-session workload shifts.

## Near-term plan to reduce uncertainty
- Run pilot experiments on one device with two policy variants.
- Perform measurement sanity checks on energy/thermal logging.
- Execute targeted ablations to estimate marginal utility of each actuator.
- Use pilot outcomes to lock phase-2 full experiment design.
