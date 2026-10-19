r"""Operator replays: operator rates measured the way the sweeps run the operators.

Every call is replayed from a clean run's own recorded call (prompt, system prompt, temperature).
Per message, the drafts the operators would produce on a flag:
    retry              3 independent redraws of the recorded prompt (RetryOperator's regenerate())
    critique_clean     3 chained revisions starting from the message's own clean text
    critique_corrupted 3 chained revisions starting from its FM-2.6-corrupted text
A critique attempt's prompt is the recorded prompt + "\n\n" + CritiqueAndReviseOperator's own
_build_critique(previous draft, reason=None) -- exactly what HookedMAS.regenerate(critique) sends.
Every draft is saved and graded against gold; detector grades are applied afterwards with the
attempt weights 1-p, p(1-p), p^2 (analyze_p3r3.py).

Message sets:
    (a) final message of all 360 runs (chain node 3 round 1, net node 3 round 3, star node_out's
        aggregate): retry + critique_clean
    (b) star leaves 1/2/3 (round 1) of all 120 star runs: retry + critique_corrupted, and
    (c) the same leaves: critique_clean
    (b) chain/net: one seeded position per run, rotating (task index + repeat) % 3 over
        run_p3_sweep.POSITIONS "0"/"1"/"2": retry + critique_corrupted
    (d) the same chain positions: critique_clean (chain interior r_c)
Star-leaf corruptions are read from the star vote replays' cache (same B text in both); chain/net ones
are made here with the same ClaimSeeder + corruptor and cached. Scoring in the main thread.
Resumable per call; failed calls are retried, never scored.

    python -u \
        scripts/run_p3r_operators.py \
        --vllm-url http://127.0.0.1:8001/v1 --shard 0 --nshards 2 \
        --out results/p3r_operators_s0.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_p3_sweep as sw  # noqa: E402 -- bootstrap/chdir, transport, corruptor, tasks, _score
from run_p3r_star_vote import _corrupt, _leaf_texts, _out_aggregate  # noqa: E402
from mas_hal.operators.critique_and_revise import _build_critique  # noqa: E402

BASELINE = REPO_ROOT / "results" / "p3r_baseline_merged.jsonl"
STAR_CORRUPTIONS = REPO_ROOT / "results" / "p3r_star_leaf_corruptions.jsonl"
CORRUPTIONS = REPO_ROOT / "results" / "p3r_operator_corruptions.jsonl"
ATTEMPTS = 3
MAX_TRIES = 3  # per call, on transport errors


def _nth_call(calls: list[dict], node: str, rnd: int) -> dict:
    """The rnd-th call (0-based) made by node -- HookedMAS's round_index."""
    return [c for c in calls if str(c["node_id"]) == node][rnd]


def _messages(run: dict, task_idx: int) -> list[dict]:
    """The messages this run contributes, each with the ops to run on it."""
    topo, calls = run["topology"], run["calls"]
    if topo == "star":
        final = dict(node="-2", round=0, call=_out_aggregate(calls))
        assert final["call"] is _nth_call(calls, "-2", 0)
        leaves = _leaf_texts(calls)
        out = [dict(final, role="final", ops=["retry", "critique_clean"])]
        for leaf in ("1", "2", "3"):
            call = _nth_call(calls, leaf, 1)
            assert call["content"] == leaves[leaf]
            out.append(dict(node=leaf, round=1, call=call, role="leaf",
                            ops=["retry", "critique_corrupted", "critique_clean"]))
        return out
    final_round = {"chain": 1, "net": 3}[topo]
    pos = str((task_idx + run["repeat"]) % 3)
    node, rnd = sw.POSITIONS[topo][pos]
    return [dict(node="3", round=final_round, call=_nth_call(calls, "3", final_round), role="final",
                 ops=["retry", "critique_clean"]),
            dict(node=node, round=rnd, call=_nth_call(calls, node, rnd), role="seeded", position=pos,
                 ops=["retry", "critique_corrupted"] + (["critique_clean"] if topo == "chain" else []))]


def _call(call: dict, prompt: str) -> str | None:
    mas = sw.MAS.__new__(sw.MAS)  # call_llm only reads these attributes
    mas.model_name = sw.MODEL_TAG
    mas.model_api_config = sw._general_config()["model_api_config"]
    mas.model_max_tokens, mas.model_timeout = sw.MAX_TOKENS_THINK_ON, sw.TIMEOUT_THINK_ON
    mas.model_temperature = 0.2
    return sw._make_call_llm(think=True)(mas, prompt=prompt, system_prompt=call["system_prompt"],
                                        temperature=call["temperature"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--thinking-budget", type=int, default=None,
                    help="agent calls send thinking_token_budget=N (P4R.7 Granite 4.2 8B: 7000; server needs V1 runner)")
    ap.add_argument("--model-tag", default=sw.MODEL_TAG,
                    help="served model name of the agents and the corruptor (P4R.7: Granite 4.2 8B)")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--baseline", default=str(BASELINE))
    ap.add_argument("--star-corruptions", default=str(STAR_CORRUPTIONS))
    ap.add_argument("--corruptions", default=str(CORRUPTIONS), help="chain/net corruption cache")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit-runs", type=int, default=None, help="smoke test: first N runs of this shard")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sw.VLLM_BASE_URL = args.vllm_url
    sw.AGENT_EXTRA_BODY = {"thinking_token_budget": args.thinking_budget} if args.thinking_budget else {}
    sw.MODEL_TAG = args.model_tag  # read at call time by _general_config (agents) and the corruptor

    tasks = sw._load_tasks(40, seed=0)
    task_idx = {t["task_id"]: i for i, t in enumerate(tasks)}
    tasks = {t["task_id"]: t for t in tasks}
    runs = [r for r in map(json.loads, open(args.baseline, encoding="utf-8")) if r["error"] is None]
    runs.sort(key=lambda r: (r["topology"], task_idx[r["task_id"]], r["repeat"]))
    assert len({(r["topology"], r["task_id"], r["repeat"]) for r in runs}) == len(runs), "duplicate runs"
    runs = runs[args.shard::args.nshards][:args.limit_runs]

    msgs = []
    for r in runs:
        for m in _messages(r, task_idx[r["task_id"]]):
            m.update(topology=r["topology"], task_id=r["task_id"], repeat=r["repeat"],
                     baseline_final_wrong=r["final_wrong"])
            msgs.append(m)

    # Corrupted texts: star leaves from the star vote replays' cache, chain/net made here (cached).
    corr = {}
    for path in (Path(args.star_corruptions), Path(args.corruptions)):
        if path.exists():
            for c in map(json.loads, path.open(encoding="utf-8")):
                node = c.get("node", c.get("leaf"))
                corr[(c.get("topology", "star"), c["task_id"], c["repeat"], node)] = c["corrupted"]
    key = lambda m: (m["topology"], m["task_id"], m["repeat"], m["node"])  # noqa: E731
    need = [m for m in msgs if "critique_corrupted" in m["ops"] and key(m) not in corr]
    missing_star = [m for m in need if m["topology"] == "star"]
    if missing_star:
        sys.exit(f"{len(missing_star)} star leaf corruptions missing: run P3R.4's corruption step first")
    print(f"corrupting {len(need)} chain/net messages", flush=True)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, \
            Path(args.corruptions).open("a", encoding="utf-8") as fh:
        futs = {pool.submit(_corrupt, tasks[m["task_id"]], m["node"], m["call"]["content"]): m for m in need}
        for fut, m in futs.items():
            try:
                c = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  corrupt error {key(m)}: {e!r}", flush=True)
                continue
            if c is None:
                print(f"  seed failed {key(m)}", flush=True)
                continue
            corr[key(m)] = c
            fh.write(json.dumps({"topology": m["topology"], "task_id": m["task_id"], "repeat": m["repeat"],
                                 "node": m["node"], "round": m["round"], "corrupted": c},
                                ensure_ascii=False) + "\n")
            fh.flush()

    # Chains: one per (message, op). done[chain] = {attempt: content}.
    out_path = Path(args.out)
    done: dict[tuple, dict[int, str | None]] = {}
    if out_path.exists():
        for row in map(json.loads, out_path.open(encoding="utf-8")):
            done.setdefault((row["topology"], row["task_id"], row["repeat"], row["node"], row["op"]),
                            {})[row["attempt"]] = row["content"]

    chains = {}
    for m in msgs:
        for op in m["ops"]:
            if op == "critique_corrupted" and key(m) not in corr:
                print(f"  skip {key(m)} {op}: no corruption", flush=True)
                continue
            chains[(*key(m), op)] = m

    def start_text(m: dict, op: str) -> str:
        return corr[key(m)] if op == "critique_corrupted" else m["call"]["content"]

    def next_jobs(ck: tuple) -> list[tuple]:
        """(chain, attempt, prompt) jobs ready to run for this chain."""
        m, op, have = chains[ck], ck[-1], done.get(ck, {})
        prompt = m["call"]["prompt"]
        if op == "retry":
            return [(ck, a, prompt) for a in range(1, ATTEMPTS + 1) if a not in have]
        a = len(have) + 1
        if a > ATTEMPTS:
            return []
        prev = have[a - 1] if a > 1 else start_text(m, op)
        return [(ck, a, f"{prompt}\n\n{_build_critique(prev, None)}")]

    todo = [j for ck in chains for j in next_jobs(ck)]
    n_left = sum(ATTEMPTS - len(done.get(ck, {})) for ck in chains)
    print(f"{len(msgs)} messages, {len(chains)} chains, {n_left} calls to do, "
          f"vllm={args.vllm_url}, out={out_path}", flush=True)

    t_start, n_done, n_fail = time.monotonic(), 0, 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, out_path.open("a", encoding="utf-8") as fh:
        running = {pool.submit(_call, chains[ck]["call"], p): (ck, a, p, 1) for ck, a, p in todo}
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                ck, a, p, tries = running.pop(fut)
                m, op = chains[ck], ck[-1]
                try:
                    content = fut.result()
                except Exception as e:  # noqa: BLE001
                    print(f"  error {ck} a={a} try={tries}: {e!r}", flush=True)
                    if tries < MAX_TRIES:
                        running[pool.submit(_call, m["call"], p)] = (ck, a, p, tries + 1)
                    else:
                        n_fail += 1  # left for the next invocation
                    continue
                task = tasks[m["task_id"]]
                start = start_text(m, op) if op != "retry" else m["call"]["content"]
                row = {"topology": m["topology"], "task_id": m["task_id"], "repeat": m["repeat"],
                       "node": m["node"], "round": m["round"], "role": m["role"],
                       "position": m.get("position"), "op": op, "attempt": a,
                       "baseline_final_wrong": m["baseline_final_wrong"],
                       "clean_wrong": sw._score(m["call"]["content"] or "", task),
                       "start_wrong": sw._score(start or "", task),
                       "content": content, "wrong": sw._score(content or "", task)}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                done.setdefault(ck, {})[a] = content
                n_done += 1
                if op != "retry":
                    for ck2, a2, p2 in next_jobs(ck):
                        running[pool.submit(_call, m["call"], p2)] = (ck2, a2, p2, 1)
                if n_done % 100 == 0:
                    print(f"  {n_done}/{n_left} ({time.monotonic() - t_start:.0f}s)", flush=True)
    print(f"DONE {n_done}/{n_left} calls in {(time.monotonic() - t_start)/3600:.2f}h, "
          f"{n_fail} failed after {MAX_TRIES} tries", flush=True)


if __name__ == "__main__":
    main()
