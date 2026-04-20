# References

## How to read this file
- Grouped by topic.
- Each entry includes link and a short note on relevance to this project.
- This is a working bibliography for stage-1 and stage-2 execution.

## A. Quantization and compression

1. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers
- Link: https://arxiv.org/abs/2210.17323
- Relevance: foundational low-bit PTQ baseline for local serving.

2. SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models
- Link: https://arxiv.org/abs/2211.10438
- Relevance: key W8A8 activation-aware scaling method.

3. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration
- Link: https://arxiv.org/abs/2306.00978
- Relevance: practical 4-bit quality/efficiency tradeoff and deployment relevance.

4. AQLM: Additive Quantization of Large Language Models
- Link: https://arxiv.org/abs/2401.06118
- Relevance: extreme compression regime reference.

## B. KV cache and long-context memory

5. Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)
- Link: https://arxiv.org/abs/2309.06180
- Relevance: critical memory management foundation and runtime baseline.

6. H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models
- Link: https://arxiv.org/abs/2306.14048
- Relevance: selective KV retention policy inspiration.

7. Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time
- Link: https://arxiv.org/abs/2305.17118
- Relevance: KV compression strategy for ablation candidates.

8. StreamingLLM: Efficient Streaming Language Models with Attention Sinks
- Link: https://arxiv.org/abs/2309.17453
- Relevance: long-stream context retention mechanism.

## C. Prefix reuse and structured serving

9. vLLM Documentation (Automatic Prefix Caching)
- Link: https://docs.vllm.ai/en/stable/
- Relevance: practical APC behavior and controls in production-style runtime.

10. SGLang and RadixAttention overview
- Link: https://lmsys.org/blog/2024-01-17-sglang/
- Relevance: generalized reuse in multi-call structured programs.

11. SGLang Technical Report
- Link: https://arxiv.org/abs/2312.07104
- Relevance: architecture and benchmark details for structured generation.

## D. Decode acceleration and routing

12. Fast Inference from Transformers via Speculative Decoding
- Link: https://arxiv.org/abs/2211.17192
- Relevance: draft-verify decoding mechanism; key actuator candidate.

13. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance
- Link: https://arxiv.org/abs/2305.05176
- Relevance: routing/cascade framework precedent.

## E. Dynamic compute and edge memory systems

14. PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU
- Link: https://arxiv.org/abs/2312.12456
- Relevance: sparse activation and systems-level local serving insights.

15. LLM in a Flash: Efficient Large Language Model Inference with Limited Memory
- Link: https://arxiv.org/abs/2312.11514
- Relevance: memory-constrained edge deployment strategy.

## F. Attention kernel and IO optimization

16. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
- Link: https://arxiv.org/abs/2205.14135
- Relevance: core attention efficiency baseline.

17. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning
- Link: https://arxiv.org/abs/2307.08691
- Relevance: improved kernel throughput and modern baseline assumptions.

## G. Benchmarks and evaluation standards

18. MLPerf Inference (official site)
- Link: https://mlcommons.org/benchmarks/inference-datacenter/
- Relevance: benchmark methodology norms and reporting structure.

19. MLPerf Inference v5.0 announcement/news
- Link: https://mlcommons.org/2025/01/mlperf-inference-v5-0/
- Relevance: up-to-date benchmark ecosystem context.

## H. Runtime/project documentation

20. vLLM Project
- Link: https://github.com/vllm-project/vllm
- Relevance: runtime features and implementation baseline.

21. llama.cpp Project
- Link: https://github.com/ggerganov/llama.cpp
- Relevance: local deployment and practical edge tuning reference.

22. TinyChat 2.0 (AWQ ecosystem practical deployment)
- Link: https://hanlab.mit.edu/projects/awq
- Relevance: empirical edge deployment practices for quantized models.

## Notes on evidence quality
- Highest confidence sources for this project class: PagedAttention/vLLM, AWQ, FlashAttention family, speculative decoding foundations.
- Medium confidence for direct transfer: some KV compression methods and edge-memory systems with hardware-specific assumptions.
- Practical docs (runtime repositories and docs) are crucial for implementation realism, even when not peer-reviewed.
