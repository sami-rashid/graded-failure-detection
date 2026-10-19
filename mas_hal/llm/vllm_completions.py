"""Minimal client for vLLM's raw ``/v1/completions`` endpoint, prompts sent as token ids.

The Granite PRM and the Gemma judge both need things the chat endpoint does not give cleanly:
per-position prompt logprobs (PRM), and exact control of the thinking channel plus next-token
logprobs at a chosen position (judge). Both detectors therefore render the chat template locally
with the model's own tokenizer and send **token ids**, so the server never re-tokenizes or
re-templates anything and the prompt the model sees is exactly the one built and tested here.

vLLM-specific request fields used (all in vLLM 0.25.1's ``CompletionRequest``): ``prompt_logprobs``,
``return_token_ids``, ``stop_token_ids``, ``skip_special_tokens``.

``post`` is the injectable seam: tests pass a fake ``(payload) -> dict`` and need no server.
"""
from __future__ import annotations

import time
from collections.abc import Callable

import httpx

__all__ = ["CompletionsClient", "Post"]

Post = Callable[[dict], dict]


class CompletionsClient:
    """POST a completions payload to ``{base_url}/completions`` with retries on connection errors / 5xx."""

    def __init__(self, base_url: str, *, timeout: float = 600.0, retries: int = 3) -> None:
        self.url = base_url.rstrip("/") + "/completions"
        self.timeout = timeout
        self.retries = retries

    def __call__(self, payload: dict) -> dict:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                r = httpx.post(self.url, json=payload, timeout=self.timeout)
                if r.status_code < 500:
                    r.raise_for_status()  # 4xx = our request is wrong: fail loudly, no retry
                    return r.json()
                last = RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
            except (httpx.TransportError, httpx.TimeoutException) as e:
                last = e
            time.sleep(2 ** attempt)
        raise RuntimeError(f"completions call failed after {self.retries + 1} attempts: {last}")
