r"""Granite runs for the emptied-message reach s_E,v (chain/net) and s_hub (star).

Design: development tasks 0-19 without SciBench-588 (19 tasks), operator reject, rule interior-only
(the final message is never flagged, so no run is lost to an emptied final), synthetic detector kappa = 0 at
(eps_c, eps_a) = (0.5, 0.5). chain and net: one seeded position p in {0, 1, 2}, 3 repeats each; star: leaf "1"
seeded, 9 repeats. 19 tasks x 9 = 171 runs per topology, 513 runs. Same run code as the held-out sweep
(run_p3r_confirm._run_one: HookedMacNet, ClaimSeeder FM-2.6 written by the agent model, SyntheticDetector,
MonitoredDetector, main-thread scoring). Detector seed per run = 100*task_index + 10*p + repeat (star: p = 1),
saved with the row so the flag replay (p3r5a_flag_replay.replay) can rebuild every flag.
--check verifies, on the rows written so far, that the replay reproduces each run's recorded flag count
(final call drawn but not applied, as MonitoredDetector does). Resumable on (cell, seed). Estimate with
p4r7_se_estimate.py.

    python -u scripts/run_p4r7_se.py \
        --vllm-url http://127.0.0.1:8006/v1 --model-tag granite-4.2-8b --thinking-budget 7000 --concurrency 24 \
        --out results/p4r7_granite_se.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import run_p3r_confirm as rc  # noqa: E402 -- imports run_p3_sweep (chdir into AEGIS): use absolute paths
from run_p3r_confirm import MAS, sw  # noqa: E402

EPS = 0.5


def build_jobs(tasks: list[dict]) -> list[dict]:
    jobs = []
    for i in range(20):
        if tasks[i]["task_id"] == "SciBench-588":
            continue
        for topo in ("chain", "net", "star"):
            slots = [("1", r) for r in range(9)] if topo == "star" else [(str(p), r) for p in range(3) for r in range(3)]
            for p, rep in slots:
                jobs.append({"cell": f"se|{topo}|{p}", "rule": "interior", "topology": topo, "seeding": "one",
                             "positions": [p], "operator": "reject", "eps_c": EPS, "eps_a": EPS,
                             "seed": 100 * i + 10 * int(p) + rep, "task_index": i, "repeat": rep})
    return jobs


def check(out_path: Path) -> None:
    """Replay every written run's detector draws; the final call's draw is made but not applied."""
    ns = {}
    src = (REPO_ROOT / "scripts" / "p3r5a_flag_replay.py").read_text().split("def ols(")[0]
    exec(src.replace('R = Path(__file__).resolve().parents[1] / "results"', f'R = Path("{REPO_ROOT}/results")')
         .replace("(Path(__file__).parent /", f'(Path("{REPO_ROOT}/scripts") /'), ns)
    rows = [json.loads(line) for line in out_path.open()]
    rows = [r for r in rows if r["error"] is None]
    bad = 0
    for r in rows:
        f = ns["replay"](r)
        n = sum(v[0] for k, v in f.items() if k != ns["TERMINAL"][r["topology"]])
        bad += n != r["n_flagged"]
    print(f"check: {len(rows)} runs, flag count reproduced in {len(rows) - bad}, mismatched {bad}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vllm-url", required=True)
    ap.add_argument("--thinking-budget", type=int, default=None)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="cap runs this invocation (first-runs check)")
    ap.add_argument("--check", action="store_true", help="only run the flag-replay check on --out")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_path = Path(args.out)
    if args.check:
        check(out_path)
        return

    sw.VLLM_BASE_URL = args.vllm_url
    sw.AGENT_EXTRA_BODY = {"thinking_token_budget": args.thinking_budget} if args.thinking_budget else {}
    sw.MODEL_TAG = args.model_tag
    MAS.call_llm = sw._make_call_llm(think=True)
    tasks = sw._load_tasks(40, seed=0)

    jobs = [j for i, j in enumerate(build_jobs(tasks)) if i % args.nshards == args.shard]
    random.Random(42).shuffle(jobs)
    done = sw._load_done_keys(out_path)
    jobs = [j for j in jobs if (j["cell"], j["seed"]) not in done][:args.limit]
    print(f"P4R.7 s_E: {len(jobs)} runs to do ({len(done)} done), vllm={args.vllm_url}, "
          f"concurrency={args.concurrency}, out={out_path}", flush=True)

    t_start, n_err = time.monotonic(), 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, out_path.open("a", encoding="utf-8") as fh:
        futures = {pool.submit(rc._run_one, j, tasks[j["task_index"]]): j for j in jobs}
        for k, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            if r["error"] is None:
                r["final_wrong"] = sw._score(r["response"], tasks[r["task_index"]])
            else:
                n_err += 1
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"  [{k}/{len(jobs)}] {r['cell']} {r['task_id']} seed={r['seed']} dt={r['dt_seconds']:.0f}s "
                  f"calls={r['n_calls']} flagged={r['n_flagged']} wrong={r['final_wrong']} {r['error'] or ''}",
                  flush=True)
    print(f"DONE {len(jobs)} runs in {(time.monotonic() - t_start)/3600:.2f}h, {n_err} errors", flush=True)


if __name__ == "__main__":
    main()
