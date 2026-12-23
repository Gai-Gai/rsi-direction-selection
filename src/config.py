"""Experiment configuration, DeepSeek pricing, and hard budget limits."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path("/workspace/rsi-paper")
ENV_PATH = ROOT_DIR / ".env"
HARNESS_INIT_DIR = ROOT_DIR / "harness_init"
RESULTS_DIR = ROOT_DIR / "results"
SNAPSHOTS_DIR = RESULTS_DIR / "snapshots"

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

# Conservative DeepSeek-V3/chat CNY pricing per 1M tokens (official API rates)
PRICE_INPUT_MISS_CNY_PER_M = 2.0
PRICE_INPUT_HIT_CNY_PER_M = 0.2
PRICE_OUTPUT_CNY_PER_M = 3.0

# Hard budget circuit breaker (strictly <= 5.0 CNY total across all runs)
HARD_BUDGET_CAP_CNY = 4.80

SANDBOX_TIMEOUT_S = 6.0


@dataclass(frozen=True)
class RunConfig:
    model: str = DEFAULT_MODEL
    target_temperature: float = 0.0
    worker_temperature: float = 0.2
    max_tokens_target: int = 1400
    max_tokens_worker: int = 1200
    n_rounds: int = 4
    dev_batch_size: int = 4
    n_candidates: int = 2
    budget_cap_cny: float = HARD_BUDGET_CAP_CNY
