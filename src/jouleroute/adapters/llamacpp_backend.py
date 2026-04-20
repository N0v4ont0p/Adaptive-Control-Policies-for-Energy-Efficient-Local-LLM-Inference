from __future__ import annotations

import subprocess
import time
from pathlib import Path

from ..simulator import simulate_request
from ..types import ActionPlan, Observation, Request
from .base import InferenceBackend


class LlamaCppBackend(InferenceBackend):
    """Best-effort real backend via llama.cpp CLI with safe simulator fallback.

    Expected config keys:
    - binary_path: path to llama-cli (or main) executable
    - model_path: path to GGUF model
    - timeout_sec: optional subprocess timeout (default 60)
    """

    name = "llamacpp"

    def run_request(self, req: Request, action: ActionPlan, seed: int) -> Observation:
        binary_path = self.config.get("binary_path")
        model_path = self.config.get("model_path")
        timeout_sec = int(self.config.get("timeout_sec", 60))

        if not binary_path or not model_path:
            return simulate_request(req=req, action=action, seed=seed)

        if not Path(binary_path).exists() or not Path(model_path).exists():
            return simulate_request(req=req, action=action, seed=seed)

        prompt = self._build_prompt(req)
        n_predict = max(16, min(512, req.output_tokens))
        threads = int(self.config.get("threads", 4))

        cmd = [
            str(binary_path),
            "-m",
            str(model_path),
            "-p",
            prompt,
            "-n",
            str(n_predict),
            "-t",
            str(threads),
            "--temp",
            "0.2",
        ]

        start = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except Exception:
            return simulate_request(req=req, action=action, seed=seed)

        elapsed_s = max(0.001, time.perf_counter() - start)

        if proc.returncode != 0:
            return simulate_request(req=req, action=action, seed=seed)

        # Real runtime latency from wall-clock; energy and quality are lightweight proxies.
        latency_ms = elapsed_s * 1000.0
        token_total = req.prompt_tokens + req.output_tokens
        tier_mult = 1.4 if action.model_tier == "medium" else 1.0
        energy_j = 0.18 + (token_total / 100.0) * 0.22 * tier_mult * (elapsed_s / 2.0)

        out_len = len(proc.stdout.strip())
        quality = 0.62 + min(0.28, out_len / max(1, req.output_tokens * 3) * 0.25)
        if req.difficulty > 0.75 and action.model_tier == "small":
            quality -= 0.08
        if req.retrieval_need > 0.8 and action.context_budget < req.prompt_tokens:
            quality -= 0.05
        quality = max(0.0, min(1.0, quality))
        success = 1 if quality >= 0.63 else 0

        thermal_out = min(1.0, req.thermal_state * 0.92 + 0.045 * tier_mult)

        return Observation(
            request_id=req.request_id,
            workload=req.workload,
            policy_name=action.policy_name,
            model_tier=action.model_tier,
            context_budget=action.context_budget,
            cache_mode=action.cache_mode,
            speculative_decode=action.speculative_decode,
            latency_ms=round(latency_ms, 4),
            energy_j=round(energy_j, 6),
            quality_score=round(quality, 6),
            task_success=success,
            thermal_out=round(thermal_out, 6),
        )

    def _build_prompt(self, req: Request) -> str:
        topic = {
            "chat": "general assistant dialog",
            "rag": "question answering with retrieval context",
            "agent": "tool-using planning task",
        }.get(req.workload, "assistant task")
        return (
            f"You are solving a {topic}. "
            f"Difficulty={req.difficulty:.2f}. "
            f"Respond concisely with a correct final answer."
        )
