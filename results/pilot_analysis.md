# Pilot Analysis from Executed Research Suite

Comparisons are mean values across seeds from results/research_suite_summary.csv.
Confidence intervals use normal-approx 95% CI over seed-level summaries.

## agent_trace.jsonl [simulator]

Baseline: static_tuned
- static_tuned task_success_per_joule 95% CI: [0.050810, 0.051241]
- routing_only task_success_per_joule 95% CI: [0.047929, 0.049062]
- unified_adaptive task_success_per_joule 95% CI: [0.051974, 0.052794]
- routing_only task_success_per_joule delta: -4.96%
- unified_adaptive task_success_per_joule delta: 2.66%
- unified_adaptive latency delta: -4.93%
- unified_adaptive energy delta: -5.47%
- unified_adaptive success rate delta: -2.95%
- unified-static delta (task_success_per_joule): mean=0.001359, bootstrap95=[0.000944, 0.001729]
- paired effect size (Cohen d): 2.0455
- paired permutation p-value: 0.004666

## chat_trace.jsonl [simulator]

Baseline: static_tuned
- static_tuned task_success_per_joule 95% CI: [0.080731, 0.081354]
- routing_only task_success_per_joule 95% CI: [0.082632, 0.085185]
- unified_adaptive task_success_per_joule 95% CI: [0.091662, 0.093812]
- routing_only task_success_per_joule delta: 3.54%
- unified_adaptive task_success_per_joule delta: 14.43%
- unified_adaptive latency delta: -18.69%
- unified_adaptive energy delta: -23.35%
- unified_adaptive success rate delta: -12.29%
- unified-static delta (task_success_per_joule): mean=0.011694, bootstrap95=[0.010763, 0.012659]
- paired effect size (Cohen d): 7.4865
- paired permutation p-value: 0.004666

## rag_trace.jsonl [simulator]

Baseline: static_tuned
- static_tuned task_success_per_joule 95% CI: [0.050500, 0.051016]
- routing_only task_success_per_joule 95% CI: [0.049102, 0.050097]
- unified_adaptive task_success_per_joule 95% CI: [0.050618, 0.051349]
- routing_only task_success_per_joule delta: -2.28%
- unified_adaptive task_success_per_joule delta: 0.44%
- unified_adaptive latency delta: -0.42%
- unified_adaptive energy delta: -0.35%
- unified_adaptive success rate delta: 0.09%
- unified-static delta (task_success_per_joule): mean=0.000225, bootstrap95=[-0.000067, 0.000561]
- paired effect size (Cohen d): 0.4431
- paired permutation p-value: 0.208465

