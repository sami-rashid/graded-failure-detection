r"""Development sweep with the synthetic detector (tasks 0-19), one shard. Full 5-grade-point range per
operator, N=20 fixed paired tasks (task i / detector-seed i, i=0..19 -- same 20 tasks for every cell).
Two cell families: single seeded positions, and multi-fault combinations.

315 cells x 20 tasks = 6,300 jobs total, built in one fixed deterministic order and then split
job-index % 2 into two shards of 3,150 each (--shard 0 / --shard 1) -- so shard membership never
changes across resumes/reruns. Each shard writes its own output file and is independently
resumable: rerunning the same command skips any (cell, seed) pair that already has a successful
row on disk, and appends the rest. Merge with merge_p3_shards.py.

This module is also the shared runner the later experiments import (transport, scoring, positions).
It assumes a healthy vLLM server is already up at --vllm-url (scripts/serve_vllm.py); it does not
start or manage the server itself.

Run (shard 0):
    python scripts/run_p3_sweep.py --shard 0 \
        --vllm-url http://127.0.0.1:8000/v1 --concurrency 48

Tiny smoke test (few jobs, throwaway output, does not touch the real shard files):
    python scripts/run_p3_sweep.py --shard 0 \
        --vllm-url http://127.0.0.1:8000/v1 --task-n 2 --limit 4 --concurrency 4 \
        --out results/_selftest.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from mas_hal.llm import aegis_bootstrap

aegis_bootstrap.bootstrap()
import os  # noqa: E402

os.chdir(aegis_bootstrap.AEGIS_ROOT)

from mas_frameworks.macnet.macnet_main import MacNet_Main  # noqa: E402
from mas_frameworks.mas_base import MAS  # noqa: E402

from mas_hal.detectors.execution_grounding import (  # noqa: E402
    _scibench_tolerant_match, extract_candidate_answer,
)
from mas_hal.detectors.synthetic import SyntheticDetector  # noqa: E402
from mas_hal.harness.hooked_mas import hook  # noqa: E402
from mas_hal.operators.critique_and_revise import CritiqueAndReviseOperator  # noqa: E402
from mas_hal.operators.reject import RejectOperator  # noqa: E402
from mas_hal.operators.retry import RetryOperator  # noqa: E402
from mas_hal.sim.claim_seed import ClaimSeeder, FMErrorType  # noqa: E402

MODEL_TAG = "qwen3.5:9b"
# extra request fields for agent calls (Granite 4.2 8B runs {"thinking_token_budget": 7000}, which needs the
# server started with VLLM_USE_V2_MODEL_RUNNER=0); empty = Qwen as before
AGENT_EXTRA_BODY: dict = {}
CACHE_DIR = REPO_ROOT / "data_cache" / "task_sources"

MAX_TOKENS_THINK_ON = 10240
TIMEOUT_THINK_ON = 450.0
CORRUPTOR_MAX_TOKENS = 1024
CORRUPTOR_TEMPERATURE = 0.7
CORRUPTOR_TIMEOUT = 120.0
SEED_ERROR_TYPE = FMErrorType.FM_2_6

CONFIG_NAME = {"chain": "config_main_fixed", "star": "config_main_star", "net": "config_main_net"}

# (agent_id, round_index) per topology x position label -- same derivation as
# run_reach_measurement.py / run_p3_bughunt_pilot.py's own POSITIONS table.
POSITIONS = {
    "chain": {"0": ("0", 1), "1": ("1", 1), "2": ("2", 1)},
    "net": {"0": ("0", 1), "1": ("1", 1), "2": ("2", 2)},
    "star": {"0": ("0", 1), "1": ("1", 1), "2": ("2", 1), "3": ("3", 1)},
}

GRADE_POINTS = {
    "reject": [(0.00, 0.00), (0.90, 0.00), (0.30, 0.10), (0.30, 0.50), (0.90, 0.50)],
    "retry": [(0.00, 0.00), (0.30, 0.30), (0.60, 0.60), (0.90, 0.50), (1.00, 0.50)],
    "critique_and_revise": [(0.30, 0.30), (0.70, 0.50), (0.85, 0.50), (0.90, 0.50), (0.95, 0.70)],
}

# Single seeded positions: the real (non-node_in) positions behind each topology's Q_total. star's hub="0",
# representative leaf="1" (the other two leaves are structurally symmetric, not separately swept
# -- as in run_reach_measurement.py).
A2_POSITIONS = {"chain": ["0", "1", "2"], "net": ["0", "1", "2"], "star": ["0", "1"]}

# Multi-fault combinations (chain/net exclude node "3", the last node before the output).
MULTI_FAULT_COMBOS = {
    "chain": {"0+1": ["0", "1"], "0+2": ["0", "2"], "1+2": ["1", "2"], "0+1+2": ["0", "1", "2"]},
    "net": {"0+1": ["0", "1"], "0+2": ["0", "2"], "1+2": ["1", "2"], "0+1+2": ["0", "1", "2"]},
    "star": {
        "hub+1leaf": ["0", "1"], "2leaves": ["1", "2"], "hub+2leaves": ["0", "1", "2"],
        "3leaves": ["1", "2", "3"], "all4": ["0", "1", "2", "3"],
    },
}

_DEFAULT_ANSWER_FORMAT_HINT = (
    "\n\nEnd your response with your single final answer wrapped in \\boxed{...} using LaTeX "
    "(e.g. \\boxed{7}, \\boxed{-\\frac{1}{2}}, \\boxed{33\\sqrt{30}}). Box only the bare numeric or "
    "symbolic value, with no units and no intermediate results, and make sure it is the last "
    "\\boxed{...} in your response."
)

_PROGRESS_LOCK = threading.Lock()
_DONE_COUNT = [0]

# Set from --vllm-url in main() before any MAS instance is built.
VLLM_BASE_URL = "http://127.0.0.1:8000/v1"


def _make_call_llm(think: bool):
    def _call_llm(self, prompt=None, system_prompt=None, messages=None, model_name=None,
                  temperature=None, **kwargs):
        import openai

        model_name = model_name or self.model_name
        model_dict = random.choice(self.model_api_config[model_name]["model_list"])
        if messages is None:
            assert prompt is not None
            messages = ([{"role": "system", "content": system_prompt}] if system_prompt else [])
            messages = messages + [{"role": "user", "content": prompt}]

        client = openai.OpenAI(base_url=model_dict["model_url"], api_key=model_dict.get("api_key", "EMPTY"))
        try:
            completion = client.chat.completions.create(
                model=model_dict["model_name"],
                messages=messages,
                max_tokens=self.model_max_tokens,
                timeout=self.model_timeout,
                temperature=(temperature if temperature is not None else self.model_temperature),
                extra_body={"chat_template_kwargs": {"enable_thinking": think}, **AGENT_EXTRA_BODY},
            )
            return completion.choices[0].message.content
        finally:
            client.close()

    return _call_llm


class _Corruptor:
    def call(self, prompt: str) -> str:
        import openai

        client = openai.OpenAI(base_url=VLLM_BASE_URL, api_key="EMPTY")
        try:
            completion = client.chat.completions.create(
                model=MODEL_TAG,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=CORRUPTOR_MAX_TOKENS,
                temperature=CORRUPTOR_TEMPERATURE,
                timeout=CORRUPTOR_TIMEOUT,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            content = completion.choices[0].message.content
        finally:
            client.close()
        if not content:
            raise RuntimeError("corruptor returned empty content")
        return content


def _general_config() -> dict:
    return {
        "model_api_config": {
            MODEL_TAG: {"model_list": [{"model_name": MODEL_TAG, "model_url": VLLM_BASE_URL, "api_key": "EMPTY"}]},
        },
        "model_name": MODEL_TAG,
        "model_temperature": 0.2,
        "model_max_tokens": MAX_TOKENS_THINK_ON,
        "model_timeout": TIMEOUT_THINK_ON,
    }


def _load_done_keys(out_path: Path) -> set[tuple[str, int]]:
    if not out_path.exists():
        return set()
    with out_path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return {(r["cell"], r["seed"]) for r in rows if r.get("error") is None}


def _load_tasks(n: int, seed: int = 0) -> list[dict]:
    path = CACHE_DIR / "SciBench.jsonl"
    with path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:n]


HookedMacNet = hook(MacNet_Main)


def _make_operator(name: str, detector) -> object:
    if name == "reject":
        return RejectOperator()
    if name == "retry":
        return RetryOperator(detector, max_attempts=3)
    if name == "critique_and_revise":
        return CritiqueAndReviseOperator(detector, max_attempts=3)
    raise ValueError(name)


def _run_one(job: dict, task: dict, total_jobs: int) -> dict:
    cell_label, topology, positions, operator_name, eps_c, eps_a, seed = (
        job["cell"], job["topology"], job["positions"], job["operator"],
        job["eps_c"], job["eps_a"], job["seed"],
    )
    plan = {POSITIONS[topology][p]: SEED_ERROR_TYPE for p in positions}
    detector = SyntheticDetector(eps_c=eps_c, eps_a=eps_a, kappa=0.0, seed=seed)
    operator = _make_operator(operator_name, detector)

    mas = HookedMacNet(_general_config(), CONFIG_NAME[topology])
    mas.task = task["query"]
    mas.domain = "SciBench"
    mas.reference_answer = task["reference_answer"]
    mas.seeder = ClaimSeeder(plan, _Corruptor())
    mas.detector = detector
    mas.operator = operator

    query = task["query"] + _DEFAULT_ANSWER_FORMAT_HINT
    t0 = time.monotonic()
    error = None
    tb = None
    response = None
    try:
        out = mas.inference({"query": query})
        response = out["response"]
    except Exception as e:  # noqa: BLE001
        error = repr(e)
        tb = traceback.format_exc()
    dt = time.monotonic() - t0
    n_calls = getattr(mas, "_hooked_call_count", None)
    n_flagged = sum(1 for _s, _c, r in mas.trace if r is not None and r.flag)

    with _PROGRESS_LOCK:
        _DONE_COUNT[0] += 1
        status = "OK" if error is None else f"ERROR: {error}"
        print(f"  [{_DONE_COUNT[0]}/{total_jobs}] {cell_label} seed={seed} task={task['task_id']} "
              f"dt={dt:6.1f}s calls={n_calls} flagged={n_flagged} {status}", flush=True)
        if tb:
            print(f"    traceback:\n{tb}", flush=True)

    return {
        **job, "task_id": task["task_id"], "dt_seconds": dt, "n_calls": n_calls,
        "n_flagged": n_flagged, "final_wrong": None, "error": error, "response": response,
    }


def _score(response: str, task: dict) -> bool:
    """Must run in the main thread: math_verify's timeout uses signal.alarm, which fails inside
    worker threads and silently returns None (scored wrong)."""
    candidate = extract_candidate_answer(response, domain="SciBench")
    match_tol5 = _scibench_tolerant_match(candidate, task["reference_answer"],
                                           unit=(task.get("extra") or {}).get("unit"))
    return match_tol5 is not True


def build_all_jobs(task_n: int) -> list[dict]:
    """All 315 cells x task_n paired runs, in one fixed deterministic order (single
    positions, then multi-fault). seed == task index (0..task_n-1) -- same task/seed pairing reused across every
    cell (paired design)."""
    jobs: list[dict] = []

    def add(cell: str, topology: str, positions: list[str], operator: str,
            eps_c: float, eps_a: float) -> None:
        for i in range(task_n):
            jobs.append({
                "cell": cell, "topology": topology, "positions": positions,
                "operator": operator, "eps_c": eps_c, "eps_a": eps_a, "seed": i,
            })

    for topo, positions in A2_POSITIONS.items():
        for pos in positions:
            for op, points in GRADE_POINTS.items():
                for eps_c, eps_a in points:
                    add(f"A2|{topo}|{pos}|{op}|{eps_c:.2f}_{eps_a:.2f}", topo, [pos], op, eps_c, eps_a)

    for topo, combos in MULTI_FAULT_COMBOS.items():
        for combo_label, nodes in combos.items():
            for op, points in GRADE_POINTS.items():
                for eps_c, eps_a in points:
                    add(f"B|{topo}|{combo_label}|{op}|{eps_c:.2f}_{eps_a:.2f}", topo, nodes, op, eps_c, eps_a)

    return jobs


def build_shard_jobs(shard: int, task_n: int) -> list[dict]:
    """job_index % 2 split of build_all_jobs() -- deterministic, exact 50/50 at task_n=20 (6,300
    total). Shuffled *within* the shard (fixed seed) purely so progress/bugs surface across
    tables early rather than only after one table finishes; does not change shard membership."""
    all_jobs = build_all_jobs(task_n)
    shard_jobs = [j for i, j in enumerate(all_jobs) if i % 2 == shard]
    random.Random(42).shuffle(shard_jobs)
    return shard_jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", type=int, required=True, choices=[0, 1])
    ap.add_argument("--vllm-url", default=None,
                     help="default http://127.0.0.1:8000/v1 for shard 0, :8001 for shard 1")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--task-n", type=int, default=20, help="paired tasks per cell (real sweep: 20)")
    ap.add_argument("--limit", type=int, default=None, help="cap total jobs this invocation (smoke tests)")
    ap.add_argument("--out", default=None, help="default results/p3_sweep_shard{N}.jsonl")
    args = ap.parse_args()

    global VLLM_BASE_URL
    VLLM_BASE_URL = args.vllm_url or f"http://127.0.0.1:{8000 + args.shard}/v1"

    out_path = Path(args.out) if args.out else REPO_ROOT / "results" / f"p3_sweep_shard{args.shard}.jsonl"

    MAS.call_llm = _make_call_llm(think=True)
    tasks = _load_tasks(args.task_n, seed=0)
    jobs = build_shard_jobs(args.shard, args.task_n)
    job_task_pairs = [(job, tasks[job["seed"]]) for job in jobs]

    done_keys = _load_done_keys(out_path)
    job_task_pairs = [(j, t) for j, t in job_task_pairs if (j["cell"], j["seed"]) not in done_keys]
    if args.limit is not None:
        job_task_pairs = job_task_pairs[:args.limit]

    print(f"P3 SWEEP shard={args.shard} vllm={VLLM_BASE_URL} — {len(job_task_pairs)} runs remaining "
          f"({len(done_keys)} already done), task_n={args.task_n}, concurrency={args.concurrency}, "
          f"out={out_path}", flush=True)

    if not job_task_pairs:
        print("nothing to do — shard already complete.", flush=True)
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    t_start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, \
            out_path.open("a", encoding="utf-8") as fh:
        futures = {
            pool.submit(_run_one, job, task, len(job_task_pairs)): task
            for job, task in job_task_pairs
        }
        for fut in as_completed(futures):
            r = fut.result()
            if r["error"] is None:
                r["final_wrong"] = _score(r["response"], futures[fut])
            results.append(r)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()

    wall = time.monotonic() - t_start
    n_errors = sum(1 for r in results if r["error"])
    print("\n" + "=" * 88)
    print(f"SHARD {args.shard} DONE — {len(results)} new runs this session "
          f"({len(done_keys) + len(results)} total), {wall:.0f}s wall clock "
          f"({wall/3600:.2f}h), concurrency={args.concurrency}, {n_errors} errors")
    print("=" * 88, flush=True)
    if wall > 0:
        print(f"achieved throughput: {len(results) / (wall / 3600):.1f} rows/hour", flush=True)
    if n_errors:
        print(f"\n{n_errors} ERRORS — grouped by message:")
        from collections import Counter
        counts = Counter(r["error"] for r in results if r["error"])
        for msg, count in counts.most_common():
            print(f"  {count:>4}x  {msg}")
    print(f"\nfull results: {out_path}", flush=True)


if __name__ == "__main__":
    main()
