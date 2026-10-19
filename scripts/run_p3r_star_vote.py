r"""Star vote replays: the star's vote curve.

Star's final answer is node_out's aggregate call over the three leaf answers (nodes 1, 2, 3). This
replays that one call with each leaf slot set to one of:
    G = the leaf's own clean answer from a clean run (results/p3r_baseline.jsonl)
    B = the same answer corrupted with FM-2.6 via ClaimSeeder (what the sweeps inject at a seeded leaf)
    E = "" (what reject leaves behind when it removes a leaf's answer)
All 10 multisets of size 3 over {G, B, E} are run for every star clean run (40 tasks x 3
repeats). Which slots get which letter is shuffled per (task, repeat, mix) with a fixed seed.

The aggregate prompt, system prompt and temperature are taken verbatim from the clean run's
own recorded node_out aggregate call; only the leaf answers inside the prompt change. So mix GGG in
the original slot order is an exact replay of the clean call (checked in the summary).

Leaf corruptions are cached to results/p3r_star_leaf_corruptions.jsonl so reruns reuse them.
Scoring in the main thread. Resumable on (task_id, repeat, mix).

    python -u scripts/run_p3r_star_vote.py \
        --vllm-url http://127.0.0.1:8001/v1 --concurrency 48
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_p3_sweep as sw  # noqa: E402 -- bootstrap/chdir, transport, corruptor, tasks, _score
from mas_frameworks.macnet.prompt_main import CC_PROMPT  # noqa: E402
from mas_hal.detectors.base import TraceContext, TraceStep  # noqa: E402
from mas_hal.sim.claim_seed import ClaimSeeder, FMErrorType  # noqa: E402

BASELINE = REPO_ROOT / "results" / "p3r_baseline.jsonl"
CORRUPTIONS = REPO_ROOT / "results" / "p3r_star_leaf_corruptions.jsonl"
OUT = REPO_ROOT / "results" / "p3r_star_vote.jsonl"
LEAVES = ("1", "2", "3")
MIXES = ["".join(m) for m in itertools.combinations_with_replacement("GBE", 3)]  # 10


def _leaf_texts(calls: list[dict]) -> dict[str, str]:
    """The leaf actor outputs node_out aggregated: each leaf's last call before node_out's first."""
    first_out = next(i for i, c in enumerate(calls) if c["node_id"] == -2)
    return {leaf: [c["content"] for c in calls[:first_out] if str(c["node_id"]) == leaf][-1]
            for leaf in LEAVES}


def _out_aggregate(calls: list[dict]) -> dict:
    return next(c for c in calls if c["node_id"] == -2 and c["prompt"].startswith(CC_PROMPT))


def _corrupt(task: dict, leaf: str, text: str) -> str | None:
    seeder = ClaimSeeder({(leaf, 1): FMErrorType.FM_2_6}, sw._Corruptor())
    step = seeder.maybe_seed(TraceStep(agent_id=leaf, round_index=1, content=text),
                             TraceContext(task=task["query"]))
    return step.content if step.metadata.get("is_faulty") else None


def _aggregate(agg_call: dict, slots: dict[str, str]) -> str:
    prompt = CC_PROMPT + "".join(f"[Node {leaf}'s answer:]\n{slots[leaf]}\n\n" for leaf in LEAVES)
    mas = sw.MAS.__new__(sw.MAS)  # call_llm only reads these three attributes
    mas.model_name = sw.MODEL_TAG
    mas.model_api_config = sw._general_config()["model_api_config"]
    mas.model_max_tokens, mas.model_timeout = sw.MAX_TOKENS_THINK_ON, sw.TIMEOUT_THINK_ON
    mas.model_temperature = 0.2
    return sw._make_call_llm(think=True)(mas, prompt=prompt, system_prompt=agg_call["system_prompt"],
                                        temperature=agg_call["temperature"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--thinking-budget", type=int, default=None,
                    help="agent calls send thinking_token_budget=N (P4R.7 Granite 4.2 8B: 7000; server needs V1 runner)")
    ap.add_argument("--model-tag", default=sw.MODEL_TAG,
                    help="served model name of the agents and the corruptor (P4R.7: Granite 4.2 8B)")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--baseline", default=str(BASELINE))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--corruptions", default=str(CORRUPTIONS))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1, help="split star runs across GPUs")
    args = ap.parse_args()
    sw.VLLM_BASE_URL = args.vllm_url
    sw.AGENT_EXTRA_BODY = {"thinking_token_budget": args.thinking_budget} if args.thinking_budget else {}
    sw.MODEL_TAG = args.model_tag  # read at call time by _general_config (agents) and the corruptor

    tasks = {t["task_id"]: t for t in sw._load_tasks(40, seed=0)}
    runs = [r for r in map(json.loads, open(args.baseline, encoding="utf-8"))
            if r["topology"] == "star" and r["error"] is None]
    runs = runs[args.shard::args.nshards]
    print(f"{len(runs)} star baseline runs", flush=True)

    # 1. FM_2_6 corruption of every leaf answer (cached).
    corr_path = Path(args.corruptions)
    corr = {}
    if corr_path.exists():
        for r in map(json.loads, corr_path.open(encoding="utf-8")):
            corr[(r["task_id"], r["repeat"], r["leaf"])] = r["corrupted"]
    todo = [(r, leaf, text) for r in runs for leaf, text in _leaf_texts(r["calls"]).items()
            if (r["task_id"], r["repeat"], leaf) not in corr]
    print(f"corrupting {len(todo)} leaf answers", flush=True)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, corr_path.open("a", encoding="utf-8") as fh:
        futs = {pool.submit(_corrupt, tasks[r["task_id"]], leaf, text): (r, leaf) for r, leaf, text in todo}
        for fut in as_completed(futs):
            r, leaf = futs[fut]
            try:
                c = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  corrupt error {r['task_id']} rep={r['repeat']} leaf={leaf}: {e!r}", flush=True)
                continue
            if c is None:
                continue  # seed failed; retried on the next invocation
            corr[(r["task_id"], r["repeat"], leaf)] = c
            fh.write(json.dumps({"task_id": r["task_id"], "repeat": r["repeat"], "leaf": leaf,
                                 "corrupted": c}, ensure_ascii=False) + "\n")
            fh.flush()

    # 2. Aggregate call per (run, mix).
    out_path = Path(args.out)
    done = set()
    if out_path.exists():
        done = {(r["task_id"], r["repeat"], r["mix"]) for r in map(json.loads, out_path.open(encoding="utf-8"))
                if r["error"] is None}
    jobs = []
    for r in runs:
        good = _leaf_texts(r["calls"])
        if any((r["task_id"], r["repeat"], leaf) not in corr for leaf in LEAVES):
            print(f"  skip {r['task_id']} rep={r['repeat']}: missing corruption", flush=True)
            continue
        for mix in MIXES:
            if (r["task_id"], r["repeat"], mix) in done:
                continue
            letters = list(mix)
            random.Random(f"{r['task_id']}|{r['repeat']}|{mix}").shuffle(letters)
            assign = dict(zip(LEAVES, letters))
            slots = {leaf: {"G": good[leaf], "B": corr[(r["task_id"], r["repeat"], leaf)], "E": ""}[x]
                     for leaf, x in assign.items()}
            jobs.append((r, mix, assign, slots))
    print(f"{len(jobs)} aggregate calls to do ({len(done)} done)", flush=True)

    t_start, n_err = time.monotonic(), 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, out_path.open("a", encoding="utf-8") as fh:
        futs = {pool.submit(_aggregate, _out_aggregate(r["calls"]), slots): (r, mix, assign)
                for r, mix, assign, slots in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            r, mix, assign = futs[fut]
            try:
                response, error = fut.result(), None
            except Exception as e:  # noqa: BLE001
                response, error = None, repr(e)
                n_err += 1
            row = {"task_id": r["task_id"], "repeat": r["repeat"], "mix": mix, "assign": assign,
                   "baseline_final_wrong": r["final_wrong"], "error": error, "response": response,
                   "final_wrong": None if error else sw._score(response or "", tasks[r["task_id"]])}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} ({time.monotonic() - t_start:.0f}s)", flush=True)
    print(f"DONE {len(jobs)} calls in {(time.monotonic() - t_start)/3600:.2f}h, {n_err} errors", flush=True)


if __name__ == "__main__":
    main()
