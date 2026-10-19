"""Bring up the vLLM OpenAI-compatible server for the agent model, pinned to one GPU.

Run this in one terminal -- it loads the model and then stays up, streaming vLLM's logs -- and run
the experiment scripts in another; they connect to ``http://127.0.0.1:8000/v1`` by default. Keeping the
server persistent pays the ~1-2 min load once.

Best-practice flags (FP8, prefix caching, capped context, neutral sampling defaults, single pinned
GPU) live in :func:`mas_hal.llm.vllm_admin.build_serve_command`; this script only exposes the knobs
worth changing and enforces the GPU guard (--forbid-devices).

    python scripts/serve_vllm.py                      # Qwen3.5-9B, FP8, GPU 0, port 8000
    python scripts/serve_vllm.py --quantization none  # bf16 instead of FP8
    python scripts/serve_vllm.py --print-only         # just show the argv+env, launch nothing
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

# Run as a plain script (`python scripts/serve_vllm.py`) without an editable install: a direct script
# invocation puts scripts/ on sys.path, not the project root, so add the root so `mas_hal` imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mas_hal.llm.vllm_admin import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SERVED_NAME,
    build_serve_command,
    launch_server,
)

DEFAULT_HF_HOME = os.path.expanduser("~/.cache/huggingface")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL_PATH, help="HF repo id or local path")
    ap.add_argument("--served-model-name", default=DEFAULT_SERVED_NAME,
                    help="name clients pass as model= (aliases the repo to a short tag)")
    ap.add_argument("--device", type=int, default=0,
                    help="GPU ordinal (GPU 1 is guarded off by default — reserved for another user)")
    ap.add_argument("--forbid-devices", default="1",
                    help="comma-separated ordinals refused as --device (default '1'). Pass '' to "
                         "lift the guard for a session where the other user's card is confirmed "
                         "free (always re-check nvidia-smi first).")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--quantization", default="fp8",
                    help="'fp8' (default, near-lossless on L40S) or 'none'/'bf16' for full precision")
    ap.add_argument("--max-model-len", type=int, default=8192,
                    help="context cap (far below the model's 262K; smaller = higher batch concurrency)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80,
                    help="fraction of the card's *total* VRAM to reserve. Default 0.80, not vLLM's "
                         "usual 0.90: this box is a vGPU (L40S-48Q) whose hypervisor reserves ~5.4 GiB "
                         "of the 48 GiB framebuffer, so 0.90 (42.9 GiB) exceeds the ~42.3 GiB actually "
                         "free and the engine aborts. 0.80 (~38 GiB) is still enormous KV headroom for a "
                         "9B FP8 model and leaves margin. Raise it on a dedicated (non-vGPU) card.")
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="max concurrent sequences. Leave unset: vLLM V1 auto-derives this from KV "
                         "cache headroom (confirmed default None = auto on this box's 0.19.1), so an "
                         "explicit value can only lower the ceiling, never raise it. The actual "
                         "concurrency lever is the scorer's --concurrency (how many requests are sent "
                         "at once) — see DETECTOR_RUN_CHOICES.md.")
    ap.add_argument("--kv-cache-dtype", default=None,
                    help="e.g. 'fp8' or 'fp8_e5m2' to roughly halve per-token KV memory (more headroom "
                         "for long think-on decodes at very high --concurrency). Default (unset) = "
                         "'auto'/model dtype; not needed at the concurrency levels tried so far — see "
                         "DETECTOR_RUN_CHOICES.md before enabling.")
    ap.add_argument("--reasoning-parser", default=None,
                    help="only needed for think-ON runs (splits <think> into reasoning_content)")
    ap.add_argument("--hf-home", default=DEFAULT_HF_HOME,
                    help="HF_HOME for the server (keep the weight cache on /data, not the full root disk)")
    ap.add_argument("--health-timeout", type=float, default=900.0)
    ap.add_argument("--print-only", action="store_true", help="print the argv+env and exit (launch nothing)")
    args = ap.parse_args()

    quant: str | None = None if args.quantization.lower() in ("none", "bf16", "bfloat16") else args.quantization
    dtype = "bfloat16" if quant is None else None

    forbid_devices = tuple(int(x) for x in args.forbid_devices.split(",") if x.strip())

    serve_kwargs = dict(
        device=args.device, forbid_devices=forbid_devices, port=args.port, host=args.host,
        served_model_name=args.served_model_name, quantization=quant, dtype=dtype,
        max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs, kv_cache_dtype=args.kv_cache_dtype,
        reasoning_parser=args.reasoning_parser, hf_home=args.hf_home,
    )

    argv, env = build_serve_command(args.model, **serve_kwargs)
    print("=" * 88)
    print("vLLM serve command:")
    print("  CUDA_VISIBLE_DEVICES=%s HF_HOME=%s \\\n  %s"
          % (env["CUDA_VISIBLE_DEVICES"], env.get("HF_HOME", ""), " ".join(shlex.quote(a) for a in argv)))
    print("=" * 88, flush=True)
    if args.print_only:
        return

    handle = launch_server(args.model, wait=True, health_timeout=args.health_timeout, **serve_kwargs)
    print(f"\n>>> vLLM READY at {handle.base_url}  (model alias: {args.served_model_name}, GPU {args.device})")
    print(">>> leave this running; Ctrl-C to stop.", flush=True)
    try:
        handle.proc.wait()
    except KeyboardInterrupt:
        print("\nstopping vLLM server...", flush=True)
        handle.stop()
        sys.exit(0)


if __name__ == "__main__":
    main()
