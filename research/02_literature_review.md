# 02 Literature Review

## Reading strategy and standards
This review prioritizes work with one or more of:
- open code or widely adopted implementations,
- strong experimental protocols,
- direct relevance to local/edge deployment,
- measurable implications for energy and memory efficiency.

Evidence strength labels used below:
- Strong: broad benchmarks, clear baselines, reproducible implementations or major downstream adoption.
- Medium: promising method with narrower settings or incomplete practical validation.
- Weak: limited scope, sparse evaluation, or unclear transfer to local edge scenarios.

## Theme A: Quantization

### A1. GPTQ (Frantar et al., 2022, ICLR 2023)
- Citation-like metadata: arXiv:2210.17323, one-shot post-training quantization for GPT-style models.
- Core idea: second-order approximate error minimization to enable low-bit weight quantization without full retraining.
- Problem solved: reduces weight memory and can improve inference speed.
- Evidence strength: Strong for feasibility of 3-4 bit weight quantization.
- Limitations: quality can degrade on harder tasks/model families; kernel support and deployment ergonomics vary.
- Unsolved: robust auto-selection of bitwidth by task difficulty and device state.
- Relevance: baseline compression knob; should be treated as one actuator, not full solution.

### A2. SmoothQuant (Xiao et al., 2022/2024)
- Citation-like metadata: arXiv:2211.10438, ICML 2023.
- Core idea: migrate activation outliers into weights via equivalent transform to make W8A8 practical.
- Problem solved: enables broad INT8 activation+weight serving with limited accuracy loss.
- Evidence strength: Strong across many model families.
- Limitations: mostly throughput/memory framing; less direct end-user edge telemetry analysis.
- Unsolved: dynamic, online precision adaptation under thermal and battery constraints.
- Relevance: demonstrates mature quantization pipeline but not cross-layer adaptation.

### A3. AWQ (Lin et al., 2023/2024)
- Citation-like metadata: arXiv:2306.00978, MLSys 2024 best paper.
- Core idea: activation-aware protection of salient channels for weight-only low-bit quantization.
- Problem solved: practical 4-bit deployment with strong quality retention; mobile/desktop acceleration in TinyChat.
- Evidence strength: Strong for deployment relevance.
- Limitations: still mostly static policy; no workload-adaptive precision control.
- Unsolved: coupling AWQ-like quantization with runtime policy for request-dependent efficiency.
- Relevance: key candidate baseline in local experiments.

### A4. AQLM (Egiazarian et al., 2024)
- Citation-like metadata: arXiv:2401.06118, ICML 2024.
- Core idea: additive quantization/codebook approach targeting extreme (2-3 bit) compression.
- Problem solved: improved accuracy-size tradeoff in extreme compression regime.
- Evidence strength: Medium-Strong.
- Limitations: practical deployment complexity and hardware support can be higher than simpler PTQ schemes.
- Unsolved: stability for diverse local workloads and interactive sessions.
- Relevance: informs lower-bound memory experiments, but likely not first solo target.

### Quantization synthesis
- Quantization is no longer the primary open gap by itself.
- Main practical gap has shifted to when/how to apply precision choices and combine with cache/context/routing policies in real workloads.

## Theme B: KV-cache compression and management

### B1. PagedAttention / vLLM (Kwon et al., 2023)
- Citation-like metadata: arXiv:2309.06180, SOSP 2023.
- Core idea: OS-inspired paging for KV memory with low waste and dynamic allocation.
- Problem solved: fragmentation and throughput limits due to KV management.
- Evidence strength: Strong and operationally validated.
- Limitations: server-oriented framing; not primarily energy-aware for consumer devices.
- Unsolved: integrated quality-energy optimization under device telemetry.
- Relevance: foundational memory manager and benchmark baseline.

### B2. H2O (Zhang et al., 2023)
- Citation-like metadata: arXiv:2306.14048.
- Core idea: retain heavy-hitter tokens plus recency in KV eviction policy.
- Problem solved: large KV memory footprint during long generation.
- Evidence strength: Medium-Strong.
- Limitations: transferability to diverse modern models and practical integration in mainstream runtimes remains uneven.
- Unsolved: robust online eviction policy under changing task types.
- Relevance: candidate actuator in adaptive controller.

### B3. Scissorhands (Liu et al., 2023)
- Citation-like metadata: arXiv:2305.17118.
- Core idea: persistence-of-importance hypothesis for token retention in KV compression.
- Problem solved: fixed-budget KV with quality preservation.
- Evidence strength: Medium.
- Limitations: assumptions may not hold uniformly across long-chain reasoning and tool-heavy traces.
- Unsolved: confidence-aware fallback when compression harms quality.
- Relevance: useful ablation candidate.

### B4. StreamingLLM / Attention Sinks (Xiao et al., 2023/2024)
- Citation-like metadata: arXiv:2309.17453, ICLR 2024.
- Core idea: keep sink tokens plus sliding window to extend effective context length for streaming.
- Problem solved: fixed-window collapse on long streams.
- Evidence strength: Strong for streaming scenarios.
- Limitations: specific assumptions about sink behavior; not full replacement for semantic context management.
- Unsolved: combining sink policies with retrieval pruning and task-aware routing.
- Relevance: directly relevant for long-session local assistants.

### KV-cache synthesis
- Many point methods exist; none consistently solve energy-quality tradeoffs across heterogeneous local agent workloads.
- Selecting KV policy should be conditional, not static.

## Theme C: Prompt-state reuse / prefix caching

### C1. vLLM Automatic Prefix Caching docs + implementation
- Citation-like metadata: docs.vllm.ai feature docs.
- Core idea: reuse prefix KV for shared request prefixes.
- Problem solved: redundant prefill compute and TTFT inflation.
- Evidence strength: Strong in production-serving contexts.
- Limitations: benefits collapse when prefixes diverge or decode dominates.
- Unsolved: forecast cache hit probability and choose policy accordingly.
- Relevance: crucial signal for runtime controller.

### C2. SGLang RadixAttention (LMSYS blog + report)
- Citation-like metadata: LMSYS blog (2024-01-17), arXiv:2312.07104.
- Core idea: radix-tree KV reuse across complex multi-call programs.
- Problem solved: generalized prefix sharing patterns in chained workflows.
- Evidence strength: Medium-Strong.
- Limitations: benchmark and runtime assumptions may not map identically to every local single-user workload.
- Unsolved: interaction with thermal caps and battery-aware scheduling.
- Relevance: strong design inspiration for agentic local traces.

### Prompt reuse synthesis
- Prompt reuse is a major practical win but highly workload-dependent.
- Open problem: dynamic prediction of reuse opportunity and policy adaptation.

## Theme D: Dynamic compute and sparse execution

### D1. PowerInfer (Song et al., 2023/2024)
- Citation-like metadata: arXiv:2312.12456, SOSP 2024.
- Core idea: exploit hot/cold neuron activation locality with hybrid CPU-GPU execution.
- Problem solved: running larger models on consumer GPUs with reduced transfer overhead.
- Evidence strength: Strong for specific hardware setup.
- Limitations: complex systems engineering; may be sensitive to architecture/runtime differences.
- Unsolved: generalized controller for deciding sparse/hybrid mode by request and device condition.
- Relevance: excellent systems insight, high implementation complexity.

### D2. LLM in a Flash (Alizadeh et al., 2023/2024)
- Citation-like metadata: arXiv:2312.11514, ACL 2024.
- Core idea: flash-aware loading, windowing, and bundling to run models beyond DRAM capacity.
- Problem solved: strict memory limits on edge devices.
- Evidence strength: Medium-Strong.
- Limitations: assumes specific storage-performance characteristics and careful engineering.
- Unsolved: orchestration with routing and context control in interactive sessions.
- Relevance: strong for memory-constrained settings; good optional extension.

### Dynamic compute synthesis
- Strong potential gains, but implementation burden is high for solo researchers if done at low kernel level.
- Better solo strategy: use available sparse/hybrid features via runtime knobs and learn policy control.

## Theme E: Attention bandwidth optimization

### E1. FlashAttention (Dao et al., 2022)
- Citation-like metadata: arXiv:2205.14135.
- Core idea: IO-aware exact attention reducing HBM-SRAM traffic.
- Problem solved: memory-traffic bottleneck in attention.
- Evidence strength: Strong and foundational.
- Limitations: low-level kernel innovation largely matured in popular stacks.
- Unsolved: mapping kernel-level wins to end-to-end energy on consumer devices.
- Relevance: baseline assumption; not ideal as primary novelty target.

### E2. FlashAttention-2 (Dao, 2023)
- Citation-like metadata: arXiv:2307.08691.
- Core idea: better work partitioning and occupancy for higher practical utilization.
- Problem solved: underutilization in prior attention kernels.
- Evidence strength: Strong.
- Limitations: similar to above; heavy kernel engineering and strong competition.
- Unsolved: controller-level adaptation of when/where these kernels matter in mixed workloads.
- Relevance: confirms that kernel-level headroom exists but is not best solo novelty route.

## Theme F: Model routing, cascades, and adaptive inference

### F1. FrugalGPT (Chen et al., 2023)
- Citation-like metadata: arXiv:2305.05176.
- Core idea: route requests across model options and prompts to reduce cost while preserving accuracy.
- Problem solved: one-model-fits-all inefficiency.
- Evidence strength: Medium-Strong.
- Limitations: API-centric and cloud-oriented setup; not tightly coupled with on-device telemetry constraints.
- Unsolved: routing policies that jointly optimize energy, thermal state, and local latency.
- Relevance: central conceptual precedent for cheap-first local cascades.

### F2. Speculative decoding family (Leviathan et al., 2022+)
- Citation-like metadata: arXiv:2211.17192 and derivatives.
- Core idea: draft-and-verify to reduce sequential decode overhead.
- Problem solved: decode latency bottleneck.
- Evidence strength: Strong for algorithmic validity.
- Limitations: gains depend heavily on acceptance rate, model pair, and implementation overhead.
- Unsolved: when to enable or disable speculative mode under changing requests.
- Relevance: key controllable knob for adaptive systems.

### Routing synthesis
- Adaptive inference is promising but often studied in isolation from memory and thermal constraints.
- Open practical gap: cross-layer policy learning that unifies routing with cache/context/decode decisions.

## Theme G: Mobile/edge scheduling and energy-aware serving

### G1. MLPerf Inference Mobile and Datacenter methodology
- Citation-like metadata: MLCommons benchmark suites, current rounds through v6.0 references.
- Core idea: standardized scenarios, latency constraints, and optional power reporting.
- Problem solved: comparability of inference systems.
- Evidence strength: Strong as benchmarking standard.
- Limitations: benchmark tasks may not capture interactive agentic local workflows; power tooling overhead and variability remain practical issues.
- Unsolved: benchmark traces that reflect real personal assistant behavior over sustained sessions.
- Relevance: informs methodological rigor and reporting structure.

### G2. Runtime operational guides (llama.cpp and similar docs)
- Citation-like metadata: runtime docs and performance troubleshooting guides.
- Core idea: practical tuning of threads, offload, backend settings.
- Problem solved: gross misconfiguration and avoidable performance collapse.
- Evidence strength: Medium (engineering-practice evidence).
- Limitations: heuristic and static tuning; not adaptive control.
- Unsolved: closed-loop optimization with telemetry and quality safeguards.
- Relevance: useful baseline and engineering guardrails.

## Theme H: Retrieval budget and context efficiency

### H1. Context budget as systems cost (cross-cutting evidence)
- Citation-like metadata: inferred from prefix-caching docs, long-context systems papers, and RAG serving practices.
- Core idea: every additional token has compute, memory, and energy cost; utility per token is highly uneven.
- Problem solved: reframes prompt inflation as measurable systems inefficiency.
- Evidence strength: Medium (strong intuition, uneven direct benchmarking in edge-local settings).
- Limitations: scarce public datasets linking token-level utility to on-device energy.
- Unsolved: online context pruning under quality constraints.
- Relevance: central for proposed controller.

## Theme I: Memory-efficient architectures and edge-first inspirations

### I1. Small effective models and quality-per-parameter trend
- Citation-like metadata: open model ecosystem trends and edge-first deployment efforts.
- Core idea: smaller models with strong tuning can dominate in practical local settings when paired with better system policies.
- Problem solved: overreliance on large dense models for all requests.
- Evidence strength: Medium.
- Limitations: architecture-level claims often mixed with proprietary training data/processes.
- Unsolved: robust policy for choosing model scale per query under local constraints.
- Relevance: strengthens cheap-first routing argument.

## Cross-theme synthesis

### What is well established
- Quantization and attention-kernel optimization are mature and necessary.
- Prefix/KV reuse can produce major wins when workload structure permits.
- Decode acceleration methods can materially reduce latency in the right regime.

### What remains practically underexplored
- Unified, telemetry-aware decision policies that orchestrate these methods jointly.
- Evaluation protocols that include sustained thermal/battery behavior and task-level utility.
- Confidence-aware guardrails preventing quality collapse under aggressive efficiency modes.

### Why this gap is high impact
Real user sessions are non-stationary:
- prompt lengths change,
- query difficulty varies,
- cache hit opportunities fluctuate,
- device temperature and battery state drift over time.

Static policies cannot track this variation well, creating large avoidable waste.

## References (direct links)
Primary links are consolidated in `research/references.md` with category grouping and notes.
