"""OpenAI-compatible chat calls to partner providers with a spend ledger and hard spend caps.

Every call is priced from the token usage the provider returns, appended to a JSONL ledger, and
refused before it is sent once the provider's cap for this run is reached. Prices are USD per token
as each provider's ``/v1/models`` listed them on 2026-12-04 (see ``marc/MODELS.md``).
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROVIDER_URLS = {
    "nebius": ("https://api.tokenfactory.nebius.com/v1/chat/completions", "NEBIUS_API_KEY"),
    "baseten": ("https://inference.baseten.co/v1/chat/completions", "BASETEN_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
}

# (input, output) USD per 1M tokens.
PRICES_PER_M = {
    ("nebius", "Qwen/Qwen3-30B-A3B-Instruct-2507"): (0.10, 0.30),
    ("nebius", "openai/gpt-oss-120b"): (0.15, 0.60),
    ("nebius", "zai-org/GLM-5.3-Flash"): (0.15, 0.50),
    ("nebius", "deepseek-ai/DeepSeek-V4.1-Flash-1017"): (0.30, 1.20),
    ("nebius", "Qwen/Qwen3.8-27B"): (0.45, 3.00),
    ("nebius", "moonshotai/Kimi-K3"): (3.00, 15.00),
    ("baseten", "openai/gpt-oss-120b"): (0.10, 0.50),
    ("baseten", "deepseek-ai/DeepSeek-V4-Flash-0731"): (0.13, 0.26),
    ("baseten", "zai-org/GLM-5.3-Flash"): (0.15, 0.50),
    ("baseten", "deepseek-ai/DeepSeek-V4.1-Flash-1017"): (0.30, 1.20),
    ("mistral", "mistral-large-2512"): (0.50, 1.50),
    ("mistral", "ministral-14b-2512"): (0.20, 0.20),
    ("openrouter", "openai/gpt-6.1-terra:batch"): (0.50, 2.50),
    ("openrouter", "openai/gpt-6.1-terra"): (1.00, 5.00),
    # round 6 frontier comparison (OpenRouter /api/v1/models and Nebius /v1/models?verbose=true on 2026-12-05;
    # Mistral Large 4 at OpenRouter's listed price for the same model)
    ("openrouter", "anthropic/claude-opus-5.5"): (4.00, 20.00),
    ("openrouter", "anthropic/claude-sonnet-5.5"): (2.00, 10.00),
    ("openrouter", "anthropic/claude-haiku-5.5"): (0.10, 0.50),
    ("openrouter", "google/gemini-4-argon"): (4.00, 20.00),
    ("openrouter", "google/gemini-3.8-flash"): (0.825, 4.125),
    ("openrouter", "x-ai/grok-4.7"): (2.00, 6.00),
    ("openrouter", "qwen/qwen3.8-max-0902"): (2.00, 6.00),
    ("mistral", "mistral-large-4-0"): (0.70, 2.10),
    ("nebius", "deepseek-ai/DeepSeek-V4-Pro-0813"): (1.32, 3.96),
    ("nebius", "zai-org/GLM-5.4"): (1.40, 4.40),
}


# Concurrent requests allowed per provider; Baseten's model APIs returned 429 at 12 parallel calls.
MAX_CONCURRENCY = {"baseten": 5, "nebius": 6, "mistral": 6, "openrouter": 6}
_SEMAPHORES = {p: threading.BoundedSemaphore(n) for p, n in MAX_CONCURRENCY.items()}


def set_concurrency(limits: dict[str, int]) -> None:
    """Override per-provider limits for this process (call before any request is sent)."""
    for provider, n in limits.items():
        if provider not in PROVIDER_URLS or n < 1:
            raise ValueError(f"bad concurrency {provider}={n}")
        MAX_CONCURRENCY[provider] = n
        _SEMAPHORES[provider] = threading.BoundedSemaphore(n)


class SpendCapReached(RuntimeError):
    """Raised before a call that would run past a provider's cap."""


@dataclass
class SpendLedger:
    """Thread-safe per-provider spend tracker backed by an append-only JSONL file."""

    path: Path
    caps_usd: dict[str, float]
    spent_usd: dict[str, float] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)
    since: str = ""  # when set, caps count every ledger line since this ISO time, from any process
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _synced: float = 0.0

    def _resync(self) -> None:
        """Recompute spend from the shared ledger file so parallel processes respect one set of caps."""
        totals: dict[str, float] = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("ts", "") >= self.since:
                        totals[r["provider"]] = totals.get(r["provider"], 0.0) + float(r["cost_usd"])
        self.spent_usd = totals
        self._synced = time.time()

    def check(self, provider: str) -> None:
        with self._lock:
            if self.since and time.time() - self._synced > 60:
                self._resync()
            cap = self.caps_usd.get(provider, 0.0)
            if self.spent_usd.get(provider, 0.0) >= cap:
                raise SpendCapReached(f"{provider}: spent ${self.spent_usd.get(provider, 0.0):.4f} of cap ${cap:.2f}")

    def record(self, provider: str, model: str, usage: dict[str, Any], tag: str) -> float:
        price_in, price_out = PRICES_PER_M[(provider, model)]
        tokens_in = int(usage.get("prompt_tokens") or 0)
        tokens_out = int(usage.get("completion_tokens") or 0)
        cost = (tokens_in * price_in + tokens_out * price_out) / 1e6
        with self._lock:
            self.spent_usd[provider] = self.spent_usd.get(provider, 0.0) + cost
            self.calls[provider] = self.calls.get(provider, 0) + 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                            "provider": provider,
                            "model": model,
                            "tag": tag,
                            "prompt_tokens": tokens_in,
                            "completion_tokens": tokens_out,
                            "cost_usd": round(cost, 6),
                        }
                    )
                    + "\n"
                )
        return cost

    def summary(self) -> dict[str, dict[str, float]]:
        return {p: {"calls": self.calls.get(p, 0), "usd": round(v, 4)} for p, v in self.spent_usd.items()}


def chat(
    provider: str,
    model: str,
    messages: list[dict[str, str]],
    ledger: SpendLedger,
    *,
    max_tokens: int,
    temperature: float = 0.7,
    json_mode: bool = True,
    tag: str = "",
    timeout: int = 120,
    retries: int = 2,
    extra: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Send one chat completion; return (content, usage). At most ``retries`` retries on 429/5xx/timeouts."""
    if (provider, model) not in PRICES_PER_M:
        raise KeyError(f"no price recorded for {provider}/{model}; add it to PRICES_PER_M first")
    url, key_env = PROVIDER_URLS[provider]
    body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if extra:
        body.update(extra)
    payload = json.dumps(body).encode("utf-8")
    headers = {"Authorization": f"Bearer {os.environ[key_env]}", "Content-Type": "application/json"}

    last_error: Exception | None = None
    for attempt in range(retries + 1):
        ledger.check(provider)
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with _SEMAPHORES[provider], urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8", "ignore"))
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else 0.0
                time.sleep(max(wait, (15.0 if exc.code == 429 else 4.0) * (attempt + 1)))
                continue
            detail = exc.read().decode("utf-8", "ignore")[:300]
            raise RuntimeError(f"{provider}/{model} HTTP {exc.code}: {detail}") from exc
        except (TimeoutError, urllib.error.URLError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(4.0 * (attempt + 1))
                continue
            raise
        usage = raw.get("usage") or {}
        ledger.record(provider, model, usage, tag)
        content = raw["choices"][0]["message"].get("content") or ""
        if isinstance(content, list):  # Mistral reasoning models return typed chunks; keep the answer text only
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
        return content, usage
    raise RuntimeError(f"{provider}/{model} failed after {retries + 1} attempts: {last_error}")


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model text, tolerating a fenced block or leading prose."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start : end + 1])
