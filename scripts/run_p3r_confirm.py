r"""Held-out sweep with the synthetic detector (tasks 20-39), including the placement arm.

Same code path as the development sweep (run_p3_sweep's fixed runner: HookedMacNet, ClaimSeeder FM-2.6,
SyntheticDetector kappa=0, operators with max_attempts=3, think-on transport, main-thread scoring).
Run design:
    grade points   reject (0.9,0.0) (0.3,0.1) (0.9,0.5); retry (0.3,0.3) (0.6,0.6) (0.9,0.5);
                   critique (0.3,0.3) (0.85,0.5) (0.95,0.7)
    seeding        one:  star leaf "1"; chain/net POSITIONS[(task index) % 3]
                   multi: chain/net "0"+"1"+"2"; star leaves "1"+"2"+"3"
    rules          all (every call) -- 3 topologies x 3 operators x 3 grades x {one, multi}
                   final / interior (placement arm) -- one seeded node, lowest- and highest-eps_a
                   grade per operator
    seed           task index (20..39), shared by every cell
= 54 + 36 cells x 20 tasks = 1,800 runs. final = chain node 3 round 1, net node 3 round 3, star
node_out ("-2") round 0; interior = every other call. Resumable on (cell, seed); --shard splits
jobs index % nshards (shuffled within the shard).

    python -u \
        scripts/run_p3r_confirm.py --vllm-url http://127.0.0.1:8001/v1 \
        --shard 0 --nshards 2 --out results/p3r_confirm_s0.jsonl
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

import run_p3_sweep as sw  # noqa: E402 -- bootstrap/chdir, HookedMacNet, config, tasks, _score
from mas_frameworks.mas_base import MAS  # noqa: E402
from mas_hal.detectors.monitored import MonitoredDetector  # noqa: E402
from mas_hal.detectors.base import DetectorResult, TraceContext, TraceStep  # noqa: E402
from mas_hal.detectors.execution_grounding import _last_boxed  # noqa: E402

TASKS = range(20, 40)
GRADES = {
    "reject": [(0.90, 0.00), (0.30, 0.10), (0.90, 0.50)],
    "retry": [(0.30, 0.30), (0.60, 0.60), (0.90, 0.50)],
    "critique_and_revise": [(0.30, 0.30), (0.85, 0.50), (0.95, 0.70)],
}
PLACEMENT_GRADES = {
    "reject": [(0.90, 0.00), (0.90, 0.50)],
    "retry": [(0.30, 0.30), (0.60, 0.60)],
    "critique_and_revise": [(0.30, 0.30), (0.95, 0.70)],
}
FINAL = {"chain": ("3", 1), "net": ("3", 3), "star": ("-2", 0)}
RULES = {
    "all": lambda topo: (lambda a, r: True),
    "final": lambda topo: (lambda a, r: (a, r) == FINAL[topo]),
    "interior": lambda topo: (lambda a, r: (a, r) != FINAL[topo]),
}


def _positions(topology: str, seeding: str, task_idx: int) -> list[str]:
    if seeding == "multi":
        return ["1", "2", "3"] if topology == "star" else ["0", "1", "2"]
    return ["1"] if topology == "star" else [str(task_idx % 3)]


def build_all_jobs() -> list[dict]:
    jobs = []

    def add(rule, topo, seeding, op, eps_c, eps_a):
        cell = f"{rule}|{topo}|{seeding}|{op}|{eps_c:.2f}_{eps_a:.2f}"
        for i in TASKS:
            jobs.append({"cell": cell, "rule": rule, "topology": topo, "seeding": seeding,
                         "positions": _positions(topo, seeding, i), "operator": op,
                         "eps_c": eps_c, "eps_a": eps_a, "seed": i})

    for topo in ("chain", "net", "star"):
        for op in GRADES:
            for seeding in ("one", "multi"):
                for g in GRADES[op]:
                    add("all", topo, seeding, op, *g)
            for rule in ("final", "interior"):
                for g in PLACEMENT_GRADES[op]:
                    add(rule, topo, "one", op, *g)
    return jobs


class Recorder:
    """Per-run log of every message the detector is asked about (first checks and every retry / critique redraft),
    with its verdict, so later analyses never need a rerun. It wraps the detector the operator rechecks with, so it
    also sees the seed label (run_p4r5_live: outside ``Blind``, which the real detector never gets past). ``call`` is the index of the message in ``mas.trace`` (macnet runs one call at a time per run)."""

    def __init__(self, inner, mas) -> None:
        self.inner, self.mas, self.log = inner, mas, []

    def __deepcopy__(self, memo):
        # macnet deep-copies the whole MAS (macnet_main.py:219) only to compute layers; share, never copy
        return self

    def detect(self, step: TraceStep, context: TraceContext) -> DetectorResult:
        r = self.inner.detect(step, context)
        call = self.mas._hooked_call_count - 1
        first = not self.log or self.log[-1]["call"] != call
        self.log.append({"call": call, "agent_id": step.agent_id, "round_index": step.round_index,
                         "recheck": not first, "is_faulty": bool(step.metadata.get("is_faulty")),
                         "clean_content": step.metadata.get("original_content") if first and
                         step.metadata.get("is_faulty") else None,
                         "content": step.content, "flag": bool(r.flag), "abstained": bool(r.metadata.get("abstained")),
                         "score": r.score, "reason": r.reason,
                         "det_metadata": json.loads(json.dumps(dict(r.metadata), default=str))})
        return r


def _correct(content, task):
    """True / False for a message with a boxed answer (strict live scorer), None without one. Main thread only."""
    return None if _last_boxed(content or "") is None else not sw._score(content, task)


def _run_one(job: dict, task: dict) -> dict:
    topo = job["topology"]
    plan = {sw.POSITIONS[topo][p]: sw.SEED_ERROR_TYPE for p in job["positions"]}
    inner = sw.SyntheticDetector(eps_c=job["eps_c"], eps_a=job["eps_a"], kappa=0.0, seed=job["seed"])
    detector = MonitoredDetector(inner, RULES[job["rule"]](topo))
    mas = sw.HookedMacNet(sw._general_config(), sw.CONFIG_NAME[topo])
    mas.task, mas.domain, mas.reference_answer = task["query"], "SciBench", task["reference_answer"]
    mas.seeder = sw.ClaimSeeder(plan, sw._Corruptor())
    mas.detector = rec = Recorder(detector, mas)
    mas.operator = sw._make_operator(job["operator"], rec)

    t0 = time.monotonic()
    response, error = None, None
    try:
        response = mas.inference({"query": task["query"] + sw._DEFAULT_ANSWER_FORMAT_HINT})["response"]
    except Exception as e:  # noqa: BLE001
        error = repr(e)
    steps = [[s.agent_id, s.round_index, bool(s.metadata.get("is_faulty")),
              bool(r is not None and r.flag), s.metadata.get("attempts_used"), s.content]
             for s, _c, r in mas.trace]
    return {**job, "task_id": task["task_id"], "dt_seconds": time.monotonic() - t0,
            "n_calls": len(steps), "n_flagged": sum(st[3] for st in steps),
            # [agent_id, round_index, is_faulty, flagged, attempts_used, content passed on, correct (added in main())]
            "steps": steps, "checks": rec.log,  # checks: every detector call, see Recorder
            "final_wrong": None, "error": error, "response": response}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--thinking-budget", type=int, default=None,
                    help="agent calls send thinking_token_budget=N (P4R.7 Granite 4.2 8B: 7000; server needs V1 runner)")
    ap.add_argument("--model-tag", default=sw.MODEL_TAG,
                    help="served model name of the agents and the corruptor (P4R.7: Granite 4.2 8B)")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: cap jobs this invocation")
    ap.add_argument("--cells", nargs="*", default=None, help="smoke test: only these cell labels")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sw.VLLM_BASE_URL = args.vllm_url
    sw.AGENT_EXTRA_BODY = {"thinking_token_budget": args.thinking_budget} if args.thinking_budget else {}
    sw.MODEL_TAG = args.model_tag  # read at call time by _general_config (agents) and the corruptor
    MAS.call_llm = sw._make_call_llm(think=True)
    tasks = sw._load_tasks(40, seed=0)
    out_path = Path(args.out)

    jobs = [j for i, j in enumerate(build_all_jobs()) if i % args.nshards == args.shard]
    random.Random(42).shuffle(jobs)
    if args.cells:
        jobs = [j for j in jobs if j["cell"] in args.cells]
    done = sw._load_done_keys(out_path)
    jobs = [j for j in jobs if (j["cell"], j["seed"]) not in done][:args.limit]
    print(f"P3R.5b: {len(jobs)} runs to do ({len(done)} done), vllm={args.vllm_url}, "
          f"concurrency={args.concurrency}, out={out_path}", flush=True)

    t_start, n_err = time.monotonic(), 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, out_path.open("a", encoding="utf-8") as fh:
        futures = {pool.submit(_run_one, j, tasks[j["seed"]]): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            if r["error"] is None:
                task = tasks[r["seed"]]
                r["final_wrong"] = sw._score(r["response"], task)
                for st in r["steps"]:
                    st.append(_correct(st[5], task))
                for c in r["checks"]:
                    c["correct"] = _correct(c["content"], task)
                    c["clean_correct"] = None if c["clean_content"] is None else _correct(c["clean_content"], task)
            else:
                n_err += 1
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"  [{i}/{len(jobs)}] {r['cell']} seed={r['seed']} dt={r['dt_seconds']:.0f}s "
                  f"calls={r['n_calls']} flagged={r['n_flagged']} wrong={r['final_wrong']} "
                  f"{r['error'] or ''}", flush=True)
    print(f"DONE {len(jobs)} runs in {(time.monotonic() - t_start)/3600:.2f}h, {n_err} errors", flush=True)


if __name__ == "__main__":
    main()
