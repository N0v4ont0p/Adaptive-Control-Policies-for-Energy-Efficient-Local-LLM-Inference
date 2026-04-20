from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.jouleroute.adapters.llamacpp_backend import LlamaCppBackend
from src.jouleroute.policies import policy_from_name, PolicyContext
from src.jouleroute.types import Observation, Request


class BackendIntegrationTests(unittest.TestCase):
    def test_llamacpp_backend_uses_subprocess_when_binary_and_model_exist(self) -> None:
        req = Request(
            request_id="int1",
            workload="chat",
            difficulty=0.4,
            prompt_tokens=700,
            output_tokens=120,
            reuse_score=0.7,
            retrieval_need=0.3,
            thermal_state=0.4,
            battery_state=0.8,
        )
        action = policy_from_name("unified_adaptive").choose(req, PolicyContext())

        with tempfile.TemporaryDirectory() as d:
            dpath = Path(d)
            binary = dpath / "fake_llama.py"
            model = dpath / "fake_model.gguf"
            binary.write_text(
                "#!/usr/bin/env /opt/homebrew/bin/python3\n"
                "import sys\n"
                "print('synthetic output from fake llama')\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            binary.chmod(0o755)
            model.write_text("fake", encoding="utf-8")

            backend = LlamaCppBackend(
                config={
                    "binary_path": str(binary),
                    "model_path": str(model),
                    "timeout_sec": 5,
                }
            )

            with patch("src.jouleroute.adapters.llamacpp_backend.simulate_request") as fallback:
                obs = backend.run_request(req=req, action=action, seed=7)
                fallback.assert_not_called()

            self.assertGreater(obs.latency_ms, 0.0)
            self.assertGreater(obs.energy_j, 0.0)
            self.assertTrue(0.0 <= obs.quality_score <= 1.0)

    def test_llamacpp_backend_falls_back_when_paths_missing(self) -> None:
        req = Request(
            request_id="int2",
            workload="chat",
            difficulty=0.4,
            prompt_tokens=700,
            output_tokens=120,
            reuse_score=0.7,
            retrieval_need=0.3,
            thermal_state=0.4,
            battery_state=0.8,
        )
        action = policy_from_name("unified_adaptive").choose(req, PolicyContext())

        backend = LlamaCppBackend(config={"binary_path": "/missing/bin", "model_path": "/missing/model"})

        with patch("src.jouleroute.adapters.llamacpp_backend.simulate_request") as fallback:
            fallback.return_value = Observation(
                request_id=req.request_id,
                workload=req.workload,
                policy_name=action.policy_name,
                model_tier=action.model_tier,
                context_budget=action.context_budget,
                cache_mode=action.cache_mode,
                speculative_decode=action.speculative_decode,
                latency_ms=1.0,
                energy_j=1.0,
                quality_score=0.7,
                task_success=1,
                thermal_out=0.5,
            )
            obs = backend.run_request(req=req, action=action, seed=7)
            fallback.assert_called_once()
            self.assertEqual(obs.task_success, 1)


if __name__ == "__main__":
    unittest.main()
