"""vLLM serving backend — launch an OpenAI-compatible server pinned to one GPU with the
best-practice flags for *this* workload, plus a transport that maps the reasoning-model
``think`` knob onto vLLM's chat-template control.

Why vLLM over the Ollama path in :mod:`mas_hal.llm.ollama_admin`: a report-card run is
hundreds–thousands of short, independent generations (resample fan-out + per-step
self-check). vLLM's **continuous batching** and **automatic prefix caching** are the right
fit — the ``n_samples`` resample draws for one task share a long common prefix (the task
text), so prefix caching alone is a large win — and its OpenAI ``/v1`` surface honors the
standard sampling params directly. That means :class:`~mas_hal.llm.local_client.LocalClient`'s
default SDK transport already works against vLLM, and the native-``/api/chat`` workaround Ollama
needed (``num_gpu``/``think`` were silently dropped by Ollama's ``/v1``) is gone.

Pieces:

* :func:`build_serve_command` — a **pure** function returning ``(argv, env)`` for
  ``vllm serve`` with our tuned flags. The GPU is pinned via ``CUDA_VISIBLE_DEVICES`` in the
  returned env (never a device flag that could grab another GPU), tensor-parallel is forced
  to 1, and a **device guard** refuses any device in ``forbid_devices`` (GPU 1 by default, so
  a shared box's other card is never touched). Unit-tested offline.
* :class:`VLLMChatTransport` — a ``LocalClient`` transport speaking vLLM's OpenAI ``/v1`` via
  the ``openai`` SDK, translating the detector-facing ``think: bool|None`` param into
  ``extra_body={"chat_template_kwargs": {"enable_thinking": ...}}`` (Qwen3.5's toggle) so
  think-on and think-off are distinct cache entries and think-off always terminates. Every
  other param passes straight through.
* :func:`launch_server` / :func:`wait_for_healthy` / :class:`VLLMServerHandle` — spawn the
  server (with the device guard), poll ``/v1/models`` until it answers, and stop it cleanly.

Stdlib-only except the ``openai`` SDK inside :class:`VLLMChatTransport` (reused from
``local_client``), so the command builder / health poll add no dependency.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from mas_hal.llm.local_client import DEFAULT_BASE_URL, Transport, _OpenAISDKTransport

__all__ = [
    "DEFAULT_VLLM_BASE_URL",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_SERVED_NAME",
    "VLLMAdminError",
    "build_serve_command",
    "wait_for_healthy",
    "launch_server",
    "VLLMServerHandle",
    "VLLMChatTransport",
]

#: vLLM's OpenAI-compatible endpoint (its default port is 8000, vs Ollama's 11434).
DEFAULT_VLLM_BASE_URL = "http://127.0.0.1:8000/v1"

#: The default agent model this backend serves.
DEFAULT_MODEL_PATH = "Qwen/Qwen3.5-9B"

#: Alias the server answers to, so callers keep using the short Ollama-era tag ``qwen3.5:9b``.
DEFAULT_SERVED_NAME = "qwen3.5:9b"


class VLLMAdminError(RuntimeError):
    """Raised when a serve command is invalid (e.g. a forbidden GPU) or the server never turns healthy."""


def _default_vllm_bin() -> str:
    """The ``vllm`` console script next to the running interpreter, if present, else bare ``"vllm"``.

    A background launch (or any shell that hasn't ``conda activate``-d the env) often lacks the env's
    ``bin/`` on ``PATH``, so a bare ``"vllm"`` fails with ``FileNotFoundError``. The console script
    lives in the same directory as ``sys.executable`` and carries a shebang pointing at that exact
    interpreter, so invoking it by absolute path is robust regardless of ``PATH``. Falls back to the
    bare name (let ``PATH`` resolve it) when no adjacent script exists, e.g. an unusual install layout.
    """
    candidate = os.path.join(os.path.dirname(sys.executable), "vllm")
    return candidate if os.path.exists(candidate) else "vllm"


# --------------------------------------------------------------------------------------------------
# Serve command (pure) + device guard
# --------------------------------------------------------------------------------------------------

def build_serve_command(
    model: str = DEFAULT_MODEL_PATH,
    *,
    device: int = 0,
    forbid_devices: Sequence[int] = (1,),
    port: int = 8000,
    host: str = "127.0.0.1",
    served_model_name: str = DEFAULT_SERVED_NAME,
    quantization: str | None = "fp8",
    dtype: str | None = None,
    kv_cache_dtype: str | None = None,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.90,
    max_num_seqs: int | None = None,
    enable_prefix_caching: bool = True,
    generation_config: str | None = "vllm",
    seed: int = 0,
    reasoning_parser: str | None = None,
    trust_remote_code: bool = False,
    download_dir: str | None = None,
    hf_home: str | None = None,
    vllm_bin: str | None = None,
    extra_args: Sequence[str] = (),
    base_env: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Return ``(argv, env)`` to launch ``vllm serve`` for this workload — pure, no side effects.

    The flag choices encode the best-practice defaults for a fan-out report-card run:

    * ``--quantization fp8`` — near-lossless 8-bit, hardware-accelerated on the L40S (Ada FP8),
      cast from the bf16 weights at load (no pre-quantized repo needed). Pass ``None`` for bf16.
    * ``--enable-prefix-caching`` — reuse the KV of the shared task prefix across the resample
      draws and the self-check; a large win when many prompts share the same task text.
    * ``--generation-config vllm`` — ignore any sampling defaults baked into the model repo so
      the **per-request** ``temperature``/``seed`` the detectors send are authoritative
      (self-check must be greedy; resample must be exactly its own temperature).
    * ``--max-model-len 8192`` — far below the model's 262 K, because KV cache is reserved for
      this length and a smaller cap buys much higher batch concurrency. Our GSM8K/MATH prompts
      plus the answer budget are well under it.
    * ``--tensor-parallel-size 1`` and ``CUDA_VISIBLE_DEVICES=<device>`` — a single, explicitly
      chosen GPU; TP is never widened (which could recruit a second, forbidden card).
    * ``--seed`` — server-level reproducibility to go with the per-request seeds.

    Args:
        model: HF repo id or local path vLLM loads.
        device: The GPU ordinal to expose (set as ``CUDA_VISIBLE_DEVICES``).
        forbid_devices: Ordinals that must never be used; ``device`` in this set raises. Defaults
            to ``(1,)`` so a shared box's other card is protected by construction.
        served_model_name: The name clients pass as ``model=`` (aliases the repo to a short tag).
        quantization: vLLM ``--quantization`` value (``"fp8"``; ``None`` = no quantization / dtype).
        dtype / kv_cache_dtype: optional overrides; ``None`` leaves vLLM's default.
        max_model_len / gpu_memory_utilization / max_num_seqs: capacity knobs (see above).
        enable_prefix_caching: emit ``--enable-prefix-caching`` (default on).
        generation_config: ``--generation-config`` value (``"vllm"`` = ignore repo sampling defaults).
        seed: server ``--seed``.
        reasoning_parser: ``--reasoning-parser`` value — only needed for think-*on* runs (to split
            ``<think>`` into ``reasoning_content``); left off for the think-off default.
        trust_remote_code / download_dir: passed through when set.
        hf_home: value for ``HF_HOME`` in the returned env (keep the cache off a full root disk).
        vllm_bin: the ``vllm`` entrypoint. ``None`` (default) auto-resolves to the console script next
            to ``sys.executable`` (robust when the env's ``bin/`` isn't on ``PATH``, e.g. a background
            launch); pass an explicit path/name to override.
        extra_args: appended verbatim (escape hatch for one-off flags).
        base_env: the environment to copy (defaults to ``os.environ``).

    Raises:
        VLLMAdminError: if ``device`` is in ``forbid_devices``.
    """
    if device in tuple(forbid_devices):
        raise VLLMAdminError(
            f"refusing to serve on GPU {device}: it is in forbid_devices={tuple(forbid_devices)} "
            f"(this box reserves GPU 1 for another user). Pick an allowed device."
        )

    argv: list[str] = [
        vllm_bin if vllm_bin is not None else _default_vllm_bin(), "serve", model,
        "--host", host,
        "--port", str(port),
        "--served-model-name", served_model_name,
        "--tensor-parallel-size", "1",
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--seed", str(seed),
    ]
    if quantization:
        argv += ["--quantization", quantization]
    if dtype:
        argv += ["--dtype", dtype]
    if kv_cache_dtype:
        argv += ["--kv-cache-dtype", kv_cache_dtype]
    if max_num_seqs is not None:
        argv += ["--max-num-seqs", str(max_num_seqs)]
    if enable_prefix_caching:
        argv += ["--enable-prefix-caching"]
    if generation_config:
        argv += ["--generation-config", generation_config]
    if reasoning_parser:
        argv += ["--reasoning-parser", reasoning_parser]
    if trust_remote_code:
        argv += ["--trust-remote-code"]
    if download_dir:
        argv += ["--download-dir", download_dir]
    argv += list(extra_args)

    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    if hf_home:
        env["HF_HOME"] = hf_home
    # vLLM 0.25+'s flashinfer sampler JIT-compiles a kernel on first use, which needs both `nvcc`
    # (resolved via CUDA_HOME/CUDA_PATH, else `which nvcc` on PATH, else the nonexistent
    # /usr/local/cuda default) and `ninja` (resolved purely via PATH — no env-var override exists
    # for it) — see mas-hal-vllm025-machine-compat-and-specdecode. A background launch of this
    # env's python by absolute path (no `conda activate`) has neither the env's bin/ on PATH nor
    # CUDA_HOME set, even though both tools are installed at $CONDA_PREFIX/bin/{nvcc,ninja}. Fix
    # the whole class of "subprocess tool lookup" problem at once — same root cause
    # _default_vllm_bin() already works around just for the vllm console script — by prepending
    # the env's bin/ to PATH and pinning CUDA_HOME. Deliberately derived from sys.executable, NOT
    # an inherited CONDA_PREFIX/base_env value: the caller's shell may have a *different* conda
    # env active (e.g. `base`) than the one this interpreter actually belongs to (we always invoke
    # mas_hal's python by absolute path, ignoring ambient activation) — trusting a stray
    # CONDA_PREFIX here previously pointed this at the wrong env's already-on-PATH bin/, silently
    # skipping the prepend this was meant to do.
    env_prefix = os.path.dirname(os.path.dirname(sys.executable))
    env_bin = os.path.join(env_prefix, "bin")
    if env_bin not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = env_bin + os.pathsep + env.get("PATH", "")
    if "CUDA_HOME" not in env and "CUDA_PATH" not in env:
        env["CUDA_HOME"] = env_prefix
    return argv, env


# --------------------------------------------------------------------------------------------------
# Health poll + process handle
# --------------------------------------------------------------------------------------------------

def wait_for_healthy(
    base_url: str = DEFAULT_VLLM_BASE_URL,
    *,
    timeout: float = 600.0,
    interval: float = 2.0,
    proc: "subprocess.Popen[bytes] | None" = None,
) -> dict:
    """Poll ``GET {base_url}/models`` until it returns 200, then return the parsed body.

    A fresh vLLM server spends a while loading + quantizing weights and profiling KV cache before
    it serves, so ``timeout`` is generous. If ``proc`` is given and it exits before the endpoint
    is healthy, we fail immediately (with its exit code) rather than wait out the full timeout.

    Raises:
        VLLMAdminError: on timeout, or if ``proc`` died first.
    """
    url = base_url.rstrip("/") + "/models"
    deadline = time.time() + timeout
    last_err: str | None = None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise VLLMAdminError(
                f"vLLM server process exited (code {proc.returncode}) before becoming healthy; "
                f"last probe error: {last_err}"
            )
        try:
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last_err = f"{type(e).__name__}: {e}"
        time.sleep(interval)
    raise VLLMAdminError(f"vLLM server at {url} not healthy after {timeout:.0f}s (last: {last_err})")


@dataclass
class VLLMServerHandle:
    """A launched ``vllm serve`` process plus the endpoint it serves.

    Use as a context manager (stops the server on exit) or call :meth:`stop` explicitly.
    """

    proc: "subprocess.Popen[bytes]"
    base_url: str
    argv: list[str] = field(default_factory=list)

    def __enter__(self) -> "VLLMServerHandle":
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def stop(self, timeout: float = 30.0) -> None:
        """SIGTERM the server, wait, then SIGKILL if it is still alive."""
        if self.proc.poll() is not None:
            return
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=timeout)


def launch_server(
    model: str = DEFAULT_MODEL_PATH,
    *,
    wait: bool = True,
    health_timeout: float = 600.0,
    log_file: str | os.PathLike[str] | None = None,
    **serve_kwargs: object,
) -> VLLMServerHandle:
    """Spawn ``vllm serve`` (device-guarded) and, by default, block until it is healthy.

    ``serve_kwargs`` are forwarded to :func:`build_serve_command` (``device``, ``port``,
    ``quantization``, ``max_model_len``, ``hf_home``, …). Server stdout/stderr go to ``log_file``
    if given, else to the parent's streams.

    Raises:
        VLLMAdminError: from the device guard, or if ``wait`` and the server never turns healthy.
    """
    argv, env = build_serve_command(model, **serve_kwargs)  # type: ignore[arg-type]
    port = int(serve_kwargs.get("port", 8000))  # type: ignore[arg-type]
    host = str(serve_kwargs.get("host", "127.0.0.1"))
    base_url = f"http://{host}:{port}/v1"

    out = open(log_file, "ab") if log_file is not None else None
    proc = subprocess.Popen(argv, env=env, stdout=out, stderr=out)
    handle = VLLMServerHandle(proc=proc, base_url=base_url, argv=argv)
    if wait:
        try:
            wait_for_healthy(base_url, timeout=health_timeout, proc=proc)
        except VLLMAdminError:
            handle.stop()
            raise
    return handle


# --------------------------------------------------------------------------------------------------
# Transport: think -> chat_template_kwargs.enable_thinking
# --------------------------------------------------------------------------------------------------

class VLLMChatTransport:
    """A :class:`~mas_hal.llm.local_client.LocalClient` transport for vLLM's OpenAI ``/v1``.

    Drop-in for the default SDK transport — same ``(model, messages, params) -> dict`` contract —
    but it translates the detector-facing ``think`` param (a reasoning-model CoT switch) into
    vLLM's ``extra_body={"chat_template_kwargs": {"enable_thinking": ...}}``. For Qwen3.5,
    ``enable_thinking=False`` makes the chat template emit an empty ``<think></think>`` so the
    model answers directly — fast, bounded, always-terminating — while ``True`` lets it reason.
    ``think=None`` sends no override (the template's own default). Every other param (``temperature``,
    ``max_tokens``, ``seed``, an explicit caller ``extra_body``) passes straight through.

    ``think`` stays in the ``params`` LocalClient hashes for the cache key, so think-on and
    think-off are distinct cache entries even though the wire only carries ``extra_body``.

    Args:
        base_url: vLLM ``/v1`` endpoint.
        api_key: bearer token (vLLM ignores it unless launched with ``--api-key``); ``"EMPTY"`` default.
        timeout / max_retries: forwarded to the underlying SDK client.
        inner: an injectable inner transport (defaults to the real SDK transport); tests pass a fake
            to assert the ``think`` → ``extra_body`` translation without a live server.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_VLLM_BASE_URL,
        *,
        api_key: str = "EMPTY",
        timeout: float = 120.0,
        max_retries: int = 2,
        inner: Transport | None = None,
    ) -> None:
        self.base_url = base_url
        self._inner = inner or _OpenAISDKTransport(base_url, api_key, timeout, max_retries)

    @staticmethod
    def translate_params(params: Mapping[str, object]) -> dict[str, object]:
        """Pop ``think`` and fold it into ``extra_body.chat_template_kwargs.enable_thinking`` (pure)."""
        out = dict(params)
        think = out.pop("think", None)
        if think is None:
            return out
        extra_body = dict(out.get("extra_body") or {})  # type: ignore[arg-type]
        ct = dict(extra_body.get("chat_template_kwargs") or {})
        ct["enable_thinking"] = bool(think)
        extra_body["chat_template_kwargs"] = ct
        out["extra_body"] = extra_body
        return out

    def __call__(
        self, model: str, messages: Sequence[Mapping[str, str]], params: Mapping[str, object]
    ) -> dict:
        return self._inner(model, messages, self.translate_params(params))
