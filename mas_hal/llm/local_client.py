"""OpenAI-compatible local LLM client (Ollama / vLLM) with an on-disk response cache.

The detectors (self-consistency, cross-family judge) need
to call a local model. Both Ollama and vLLM expose the **OpenAI chat-completions schema**, so this
client speaks that one schema via the official ``openai`` SDK pointed at a local ``/v1`` endpoint —
the path both projects document, and one that brings retries/backoff/timeouts for free.

Three design pieces:

* **`openai` SDK under the hood.** We call ``client.chat.completions.create`` rather than hand-rolled
  HTTP, so transient local-serving hiccups are retried with backoff (``max_retries``) instead of
  raising on the first blip — the robustness a report-card run fanning thousands of calls needs.
* **Deterministic on-disk cache** keyed on ``(model, messages, generation params)``. Report-card runs
  replay the same trace through the same detector repeatedly; caching makes reruns free and, at
  ``temperature=0``, reproducible. The cache key excludes the endpoint URL and any non-generation
  field, and each response's ``raw`` body is stored as a plain dict (``model_dump``) so it round-trips
  through JSON.
* **Injectable transport.** :class:`LocalClient` takes a ``transport`` callable at the **request
  level** — ``(model, messages, params) -> response_dict``. The default wraps the SDK; tests (and
  offline replay) inject a fake, so the cache + request-building logic is graded with no live server
  and without importing the SDK at all.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "ChatResponse",
    "LocalClient",
    "LocalClientError",
    "DEFAULT_BASE_URL",
]

#: Default endpoint — Ollama's OpenAI-compatible surface. Override via ctor or ``MAS_HAL_LLM_BASE_URL``.
DEFAULT_BASE_URL = "http://localhost:11434/v1"

#: Transport contract: ``(model, messages, params) -> parsed_response_dict`` (OpenAI schema).
Transport = Callable[[str, Sequence[Mapping[str, str]], Mapping[str, object]], dict]


class LocalClientError(RuntimeError):
    """Raised when the endpoint call fails (SDK error, missing model, or malformed response)."""


@dataclass
class ChatResponse:
    """One chat completion, plus whether it came from cache.

    Args:
        content: The assistant message text (``choices[0].message.content``).
        model: The model the server reported (falls back to the requested model).
        cached: ``True`` iff served from the on-disk cache (no endpoint call was made).
        usage: Token-usage dict if the server returned one, else ``None``.
        raw: The full response body as a plain dict (for detectors that need logprobs/finish_reason).
    """

    content: str
    model: str
    cached: bool = False
    usage: Mapping[str, object] | None = None
    raw: Mapping[str, object] = field(default_factory=dict)


class _OpenAISDKTransport:
    """Default transport: the ``openai`` SDK pointed at a local ``/v1`` endpoint.

    Constructed lazily (only when no transport is injected), so the SDK is never imported in tests
    that supply their own fake. Building the client makes no network call; retries/backoff on
    429/5xx/connection errors are handled by the SDK via ``max_retries``.
    """

    def __init__(self, base_url: str, api_key: str, timeout: float, max_retries: int) -> None:
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover - openai is in environment.yml
            raise LocalClientError(
                "openai SDK not importable; add `openai` to environment.yml or pass transport=..."
            ) from e
        self._client = OpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries
        )

    def __call__(
        self, model: str, messages: Sequence[Mapping[str, str]], params: Mapping[str, object]
    ) -> dict:
        from openai import OpenAIError

        try:
            resp = self._client.chat.completions.create(
                model=model, messages=list(messages), **params  # type: ignore[arg-type]
            )
        except OpenAIError as e:
            raise LocalClientError(f"openai call failed: {e}") from e
        return resp.model_dump()


class LocalClient:
    """OpenAI-compatible chat client (SDK-backed) with a deterministic on-disk cache.

    Args:
        base_url: ``/v1`` endpoint base. Defaults to ``MAS_HAL_LLM_BASE_URL`` env or
            :data:`DEFAULT_BASE_URL`.
        model: Default model tag (e.g. ``"qwen3.5:9b"``). Defaults to ``MAS_HAL_LLM_MODEL`` env; may
            be overridden per :meth:`chat` call.
        cache_dir: Directory for cached responses. Defaults to ``MAS_HAL_LLM_CACHE`` env or
            ``~/.cache/mas_hal/llm``. To disable caching entirely pass ``use_cache=False``.
        api_key: Bearer token. Defaults to ``MAS_HAL_LLM_API_KEY`` env or ``"ollama"`` (Ollama ignores
            it; some vLLM deployments require one).
        timeout: Per-request timeout (seconds) passed to the SDK.
        max_retries: SDK retry count on 429/5xx/connection errors (exponential backoff).
        transport: Injectable ``(model, messages, params) -> dict``. Defaults to the SDK transport.
        use_cache: Master switch for the on-disk cache.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        cache_dir: str | Path | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        transport: Transport | None = None,
        use_cache: bool = True,
    ) -> None:
        self.base_url = (base_url or os.environ.get("MAS_HAL_LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.environ.get("MAS_HAL_LLM_MODEL")
        self.api_key = api_key or os.environ.get("MAS_HAL_LLM_API_KEY") or "ollama"
        self.timeout = timeout
        self.max_retries = max_retries
        self._transport = transport or _OpenAISDKTransport(
            self.base_url, self.api_key, timeout, max_retries
        )
        self.use_cache = use_cache
        if cache_dir is None:
            cache_dir = os.environ.get("MAS_HAL_LLM_CACHE") or (Path.home() / ".cache" / "mas_hal" / "llm")
        self.cache_dir = Path(cache_dir)
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -- cache key ---------------------------------------------------------------------------

    @staticmethod
    def _cache_key(model: str, messages: Sequence[Mapping[str, str]], params: Mapping[str, object]) -> str:
        """Stable sha256 over the output-affecting inputs (endpoint URL deliberately excluded)."""
        material = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "params": {k: params[k] for k in sorted(params)},
        }
        blob = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _read_cache(self, key: str) -> dict | None:
        if not self.use_cache:
            return None
        p = self._cache_path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):  # corrupt entry → treat as miss
            return None

    def _write_cache(self, key: str, payload: dict) -> None:
        if not self.use_cache:
            return
        p = self._cache_path(key)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)  # atomic — never leaves a half-written entry a reader can see

    # -- request -----------------------------------------------------------------------------

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        seed: int | None = None,
        **extra_params: object,
    ) -> ChatResponse:
        """Send a chat-completion request (or serve it from cache).

        ``messages`` is the OpenAI list of ``{"role", "content"}`` dicts. Generation params
        (``temperature``, ``max_tokens``, ``seed``, ``top_p``, ``stop``, ...) are folded into both the
        request and the cache key; ``temperature=0`` is the deterministic default detectors use.
        """
        model = model or self.model
        if not model:
            raise LocalClientError("no model given (pass model=... or set MAS_HAL_LLM_MODEL)")

        params: dict[str, object] = {"temperature": temperature}
        if max_tokens is not None:
            params["max_tokens"] = max_tokens
        if seed is not None:
            params["seed"] = seed
        for k, v in extra_params.items():
            if v is not None:
                params[k] = v

        key = self._cache_key(model, messages, params)
        hit = self._read_cache(key)
        if hit is not None:
            r = hit["response"]
            return ChatResponse(
                content=r["content"], model=r.get("model", model), cached=True,
                usage=r.get("usage"), raw=r.get("raw", {}),
            )

        data = self._transport(model, [dict(m) for m in messages], params)
        content = _extract_content(data)
        resp = ChatResponse(
            content=content, model=data.get("model", model), cached=False,
            usage=data.get("usage"), raw=data,
        )
        self._write_cache(key, {"request": {"model": model, "messages": [dict(m) for m in messages],
                                            "params": params},
                                "response": {"content": content, "model": resp.model,
                                             "usage": resp.usage, "raw": data}})
        return resp

    def complete(self, prompt: str, *, system: str | None = None, **kwargs: object) -> str:
        """Convenience: single-turn completion → the assistant text.

        Wraps ``prompt`` (and optional ``system``) into a messages list and returns just the content.
        """
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, **kwargs).content  # type: ignore[arg-type]


def _extract_content(data: Mapping[str, object]) -> str:
    """Pull ``choices[0].message.content`` from an OpenAI-schema response, with clear errors."""
    try:
        choices = data["choices"]
        msg = choices[0]["message"]  # type: ignore[index]
        content = msg["content"]  # type: ignore[index]
    except (KeyError, IndexError, TypeError) as e:
        raise LocalClientError(f"malformed chat response (no choices[0].message.content): {data!r}") from e
    return content if isinstance(content, str) else str(content)
