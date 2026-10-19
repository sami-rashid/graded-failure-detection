r"""Clean runs: no seeded fault, no detector, no operator.

3 topologies x the first 40 tasks of the seed-0 SciBench shuffle (development tasks 0-19 + held-out
tasks 20-39) x 3 repeats = 360 runs. Gives each task's own no-intervention wrong rate w_t.

Every LLM call's inputs and output are saved (node_id, prompt, system_prompt, temperature,
content), so the same runs also supply the in-situ message texts that the star vote replays (leaf
answers) and the operator replays (sound final-answer / aggregate messages) reuse.

Same transport, config and HookedMacNet code path as run_p3_sweep.py; scoring in the main thread.
Resumable: (topology, task_id, repeat) rows already on disk without error are skipped.

    python -u scripts/run_p3r_baseline.py \
        --vllm-url http://127.0.0.1:8001/v1 --concurrency 48
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_p3_sweep as sw  # noqa: E402 -- bootstrap/chdir, HookedMacNet, config, tasks, _score
from mas_frameworks.mas_base import MAS  # noqa: E402

OUT = REPO_ROOT / "results" / "p3r_baseline.jsonl"
TOPOLOGIES = ("chain", "net", "star")


def _make_recording_call_llm():
    """run_p3_sweep's think-on transport, plus a per-instance record of every call."""
    inner = sw._make_call_llm(think=True)

    def _call_llm(self, prompt=None, system_prompt=None, messages=None, model_name=None,
                  temperature=None, **kwargs):
        t0 = time.monotonic()
        content = inner(self, prompt=prompt, system_prompt=system_prompt, messages=messages,
                        model_name=model_name, temperature=temperature, **kwargs)
        self.__dict__.setdefault("_p3r_calls", []).append({
            "node_id": kwargs.get("node_id"), "prompt": prompt, "system_prompt": system_prompt,
            "temperature": temperature, "content": content, "seconds": time.monotonic() - t0,
        })
        return content

    return _call_llm


def _run_one(topology: str, task: dict, repeat: int) -> dict:
    mas = sw.HookedMacNet(sw._general_config(), sw.CONFIG_NAME[topology])
    mas.task, mas.domain, mas.reference_answer = task["query"], "SciBench", task["reference_answer"]
    t0 = time.monotonic()
    response, error = None, None
    try:
        response = mas.inference({"query": task["query"] + sw._DEFAULT_ANSWER_FORMAT_HINT})["response"]
    except Exception as e:  # noqa: BLE001
        error = repr(e)
    return {
        "topology": topology, "task_id": task["task_id"], "repeat": repeat,
        "dt_seconds": time.monotonic() - t0, "error": error, "final_wrong": None,
        "response": response, "calls": getattr(mas, "_p3r_calls", []),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--task-n", type=int, default=40)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--topology", nargs="+", default=list(TOPOLOGIES), choices=TOPOLOGIES)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--thinking-budget", type=int, default=None,
                    help="agent calls send thinking_token_budget=N (P4R.7 Granite 4.2 8B: 7000; server needs V1 runner)")
    ap.add_argument("--model-tag", default=sw.MODEL_TAG,
                    help="served model name of the agents (P4R.7: the Granite 4.2 8B server's alias)")
    ap.add_argument("--skip-from", nargs="*", default=[],
                    help="other output files whose finished runs are also skipped (second-GPU helper)")
    ap.add_argument("--reverse", action="store_true",
                    help="work the job list from the end (second-GPU helper meeting the main run halfway)")
    args = ap.parse_args()

    sw.VLLM_BASE_URL = args.vllm_url
    sw.AGENT_EXTRA_BODY = {"thinking_token_budget": args.thinking_budget} if args.thinking_budget else {}
    sw.MODEL_TAG = args.model_tag  # read at call time by _general_config (agents) and the corruptor
    MAS.call_llm = _make_recording_call_llm()
    out_path = Path(args.out)

    done = set()
    for path in [out_path, *map(Path, args.skip_from)]:
        if not path.exists():
            continue
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            if r["error"] is None:
                done.add((r["topology"], r["task_id"], r["repeat"]))

    tasks = sw._load_tasks(args.task_n, seed=0)
    jobs = [(topo, t, rep) for rep in range(args.repeats) for topo in args.topology for t in tasks
            if (topo, t["task_id"], rep) not in done]
    if args.reverse:
        jobs.reverse()
    print(f"P3R baseline: {len(jobs)} runs to do ({len(done)} already done), "
          f"model={sw.MODEL_TAG}, vllm={args.vllm_url}, concurrency={args.concurrency}, out={out_path}", flush=True)

    t_start, n_err = time.monotonic(), 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, out_path.open("a", encoding="utf-8") as fh:
        futures = {pool.submit(_run_one, *job): job[1] for job in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            if r["error"] is None:
                r["final_wrong"] = sw._score(r["response"], futures[fut])
            else:
                n_err += 1
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"  [{i}/{len(jobs)}] {r['topology']} {r['task_id']} rep={r['repeat']} "
                  f"dt={r['dt_seconds']:.0f}s calls={len(r['calls'])} wrong={r['final_wrong']} "
                  f"{r['error'] or ''}", flush=True)
    wall = time.monotonic() - t_start
    print(f"DONE {len(jobs)} runs in {wall/3600:.2f}h, {n_err} errors", flush=True)


if __name__ == "__main__":
    main()
