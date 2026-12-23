"""DeepSeek OpenAI-compatible HTTP client with Target/Worker token accounting and hard budget breaker."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Literal

import requests
from dotenv import dotenv_values

from src.config import (
    DEEPSEEK_BASE_URL,
    DEFAULT_MODEL,
    ENV_PATH,
    HARD_BUDGET_CAP_CNY,
    PRICE_INPUT_HIT_CNY_PER_M,
    PRICE_INPUT_MISS_CNY_PER_M,
    PRICE_OUTPUT_CNY_PER_M,
)

RoleType = Literal["target", "worker"]


class BudgetExceededError(RuntimeError):
    """Raised when cumulative estimated CNY spend reaches the hard budget cap."""


@dataclass
class UsageBucket:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    estimated_cny: float = 0.0
    wall_time_s: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cache_hit_tokens: int,
        cache_miss_tokens: int,
        cny: float,
        wall_time_s: float,
    ) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.cache_hit_tokens += cache_hit_tokens
        self.cache_miss_tokens += cache_miss_tokens
        self.estimated_cny += cny
        self.wall_time_s += wall_time_s

    def snapshot_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_tokens"] = self.total_tokens
        return d


@dataclass
class UsageTracker:
    budget_cap_cny: float = HARD_BUDGET_CAP_CNY
    target: UsageBucket = field(default_factory=UsageBucket)
    worker: UsageBucket = field(default_factory=UsageBucket)
    prior_spent_cny: float = 0.0

    @property
    def total_cny(self) -> float:
        return self.prior_spent_cny + self.target.estimated_cny + self.worker.estimated_cny

    @property
    def session_cny(self) -> float:
        return self.target.estimated_cny + self.worker.estimated_cny

    @property
    def total_tokens(self) -> int:
        return self.target.total_tokens + self.worker.total_tokens

    def check_budget(self) -> None:
        if self.total_cny >= self.budget_cap_cny:
            raise BudgetExceededError(
                f"Hard budget cap reached: {self.total_cny:.4f} CNY >= {self.budget_cap_cny:.2f} CNY"
            )

    def record(
        self,
        role: RoleType,
        prompt_tokens: int,
        completion_tokens: int,
        cache_hit_tokens: int,
        cache_miss_tokens: int,
        wall_time_s: float,
    ) -> float:
        cny = (
            (cache_miss_tokens / 1_000_000.0) * PRICE_INPUT_MISS_CNY_PER_M
            + (cache_hit_tokens / 1_000_000.0) * PRICE_INPUT_HIT_CNY_PER_M
            + (completion_tokens / 1_000_000.0) * PRICE_OUTPUT_CNY_PER_M
        )
        bucket = self.target if role == "target" else self.worker
        bucket.add(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_hit_tokens=cache_hit_tokens,
            cache_miss_tokens=cache_miss_tokens,
            cny=cny,
            wall_time_s=wall_time_s,
        )
        return cny

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_cap_cny": self.budget_cap_cny,
            "prior_spent_cny": round(self.prior_spent_cny, 6),
            "session_cny": round(self.session_cny, 6),
            "total_cny": round(self.total_cny, 6),
            "total_tokens": self.total_tokens,
            "target": self.target.snapshot_dict(),
            "worker": self.worker.snapshot_dict(),
        }


def _load_api_key(env_path: Path = ENV_PATH) -> str:
    vals = dotenv_values(env_path)
    key = vals.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError(f"DEEPSEEK_API_KEY not found in {env_path}")
    return key.strip()


class DeepSeekClient:
    """Thin, transparent client for DeepSeek chat completions with budget enforcement."""

    def __init__(
        self,
        tracker: UsageTracker | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str = DEEPSEEK_BASE_URL,
        env_path: Path = ENV_PATH,
    ) -> None:
        self._api_key = _load_api_key(env_path)
        self.model = model
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.tracker = tracker or UsageTracker()
        self._session = requests.Session()

    def chat(
        self,
        messages: list[dict[str, str]],
        role: RoleType,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        retries: int = 3,
    ) -> dict[str, Any]:
        self.tracker.check_budget()
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        last_err: Exception | None = None
        for attempt in range(retries):
            t0 = time.perf_counter()
            try:
                resp = self._session.post(
                    self.endpoint,
                    headers=headers,
                    data=json.dumps(payload),
                    timeout=90,
                )
                elapsed = time.perf_counter() - t0
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                    time.sleep(min(2.0 * (attempt + 1), 8.0))
                    continue
                resp.raise_for_status()
                data = resp.json()
                usage = data.get("usage", {})
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
                hit = int(usage.get("prompt_cache_hit_tokens", 0))
                miss = int(usage.get("prompt_cache_miss_tokens", max(0, prompt_tokens - hit)))
                cny = self.tracker.record(
                    role=role,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cache_hit_tokens=hit,
                    cache_miss_tokens=miss,
                    wall_time_s=elapsed,
                )
                content = data["choices"][0]["message"]["content"] or ""
                return {
                    "content": content,
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "cache_hit_tokens": hit,
                        "cache_miss_tokens": miss,
                        "estimated_cny": cny,
                        "wall_time_s": elapsed,
                    },
                }
            except requests.RequestException as exc:
                last_err = exc
                time.sleep(min(2.0 * (attempt + 1), 8.0))

        raise RuntimeError(f"DeepSeek API call failed after {retries} retries: {last_err}")
