r"""Real detectors in the loop on the held-out tasks 20-39.

Same code path as the held-out sweep (run_p3r_confirm: HookedMacNet, ClaimSeeder FM-2.6, operators with
max_attempts=3, think-on transport, main-thread scoring), monitor-all, seeding "one" (chain/net
POSITIONS[(task index) % 3], star leaf "1"). Only the detector changes: the synthetic detector is replaced by
one real detector, as graded offline (scripts/p4r2_score.py, scripts/p4r2_prm_variants.py at the versions in
results/p4r2_prm_select.json):

    judge         Gemma-4-12B-it blind solve (3 solves, cached bf16 solves) then compare, budget 2,048
    selfcons      Qwen3.5-9B self-consistency, think off (the agents' own server)
    prm_granite   Granite math PRM (vLLM), plain_line steps, flag iff prod < threshold
    prm_qwen      Qwen2.5-Math-PRM-7B (transformers), para, mean
    prm_versa     VersaPRM (transformers + peft), plain_line, last
    prm_llamaprm  Llama-PRM800K (transformers), para, prod

Cells: detector x 3 topologies x 3 operators = 54, 20 runs each = 1,080. One detector per invocation (each needs its
own server or device); cell labels "{detector}|{topology}|{operator}" match results/p4r4_predictions.json.

The detector sees what it saw offline and nothing else (``Blind``): the message text, its node and round, and the
task text (self-consistency: plus the answer-format hint, as the agents' query). The seed label and every other
metadata never reach it, and neither do upstream messages. A message without a ``\boxed{}`` answer (critic calls,
emptied messages) is an abstention, i.e. no flag. Rechecks under retry / critique go through the same wrapper.

    PY=python
    $PY -u scripts/run_p4r5_live.py --detector judge \
        --vllm-url http://127.0.0.1:8001/v1 --det-url http://127.0.0.1:8007/v1 \
        --out results/p4r5_live_judge.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_p3_sweep as sw  # noqa: E402 -- bootstrap/chdir, HookedMacNet, config, tasks, _score
import p4r2_prm_variants as pv  # noqa: E402 -- PRM scorers and step segmentations as graded
from run_p3r_confirm import Recorder, _correct  # noqa: E402 -- per-message log, shared with the Granite runs
from mas_frameworks.mas_base import MAS  # noqa: E402
from mas_hal.detectors import granite_prm  # noqa: E402
from mas_hal.detectors.base import DetectorResult, TraceContext, TraceStep  # noqa: E402
from mas_hal.detectors.execution_grounding import _last_boxed  # noqa: E402

R = REPO_ROOT / "results"
TASKS = range(20, 40)
TOPOS = ("chain", "net", "star")
OPS = ("reject", "retry", "critique_and_revise")
DETECTORS = ("judge", "selfcons", "prm_granite", "prm_qwen", "prm_versa", "prm_llamaprm")
JUDGE_SOLVES = R / "p4r2_judge_solves3_bf16.jsonl"  # the offline grading run's blind solves (read only, see build)
AGGS = {"mean": lambda p: sum(p) / len(p), "prod": math.prod, "last": lambda p: p[-1]}  # p4r2_prm_select.AGGS


def _abstain(name, reason):
    return DetectorResult(flag=False, score=0.0, detector=name, reason=reason, metadata={"abstained": True})


class Blind:
    """A real detector given exactly the offline inputs (p4r2_score.run): a fresh step holding only node, round and
    text, and a fresh context holding only the task text and domain. No metadata (seed label) can pass through."""

    def __init__(self, inner, name: str, task_suffix: str = "") -> None:
        self.inner, self.name, self.task_suffix = inner, name, task_suffix

    def __deepcopy__(self, memo):
        # macnet's graph builder deep-copies the whole MAS (macnet_main.py:219) only to compute layers, then drops the
        # copy; the detector (locks, HTTP clients, GPU models) is shared, never copied
        return self

    def detect(self, step: TraceStep, context: TraceContext) -> DetectorResult:
        if _last_boxed(step.content or "") is None:
            return _abstain(self.name, "no boxed answer")
        return self.inner.detect(TraceStep(agent_id=step.agent_id, round_index=step.round_index, content=step.content),
                                 TraceContext(task=context.task + self.task_suffix, domain=context.domain))


class PRMDetector:
    """One PRM at its chosen version (results/p4r2_prm_select.json): flag iff agg(step P(correct)) < threshold;
    abstain as p4r2_prm_variants.one (no box, no steps, prompt too long). Forward passes are serialised."""

    def __init__(self, prm: str, score_fn) -> None:
        sel = json.loads((R / "p4r2_prm_select.json").read_text())[prm]
        self.name, self.seg, self.agg, self.thr = f"prm_{prm}", sel["seg"], sel["agg"], sel["threshold"]
        self.score_fn, self.lock = score_fn, threading.Lock()

    def detect(self, step: TraceStep, context: TraceContext) -> DetectorResult:
        steps = pv.segment(step.content, self.seg)
        if not steps:
            return _abstain(self.name, "no steps")
        try:
            with self.lock:
                p, n = self.score_fn(context.task, steps)
        except (pv.TooLong, granite_prm._TooLong) as e:
            return _abstain(self.name, f"too long ({e.args[0]} tokens)")
        s = float(AGGS[self.agg](p))
        return DetectorResult(flag=s < self.thr, score=1.0 - s, detector=self.name,
                              reason=f"{self.agg}={s:.4f} vs {self.thr}",
                              metadata={"abstained": False, "p": p, "agg": s, "n_tokens": n})


def build_detector(args, task_idx=TASKS) -> Blind:
    d = args.detector
    if d == "judge":
        from transformers import AutoTokenizer
        from mas_hal.detectors.cross_family_judge import JUDGE_MODEL, CrossFamilyJudgeDetector
        from mas_hal.llm.vllm_completions import CompletionsClient
        import p4r2_score as sc
        tasks = sw._load_tasks(40, seed=0)
        cached = {(r["question"], r["seed"]) for r in map(json.loads, JUDGE_SOLVES.open())}
        need = {(tasks[i]["query"], s) for i in task_idx for s in range(3)}
        assert need <= cached, f"{len(need - cached)} held-out blind solves missing from {JUDGE_SOLVES}"
        inner = CrossFamilyJudgeDetector(CompletionsClient(args.det_url, timeout=3600.0),
                                         AutoTokenizer.from_pretrained(JUDGE_MODEL), served_model_name=JUDGE_MODEL,
                                         compare_budget=2048, solve_budget=16384, sampling=sc.SAMPLING["google"],
                                         solve_cache=JUDGE_SOLVES, n_solves=3, match_fn=sc.scibench_match)
        return Blind(inner, d)
    if d == "selfcons":
        from mas_hal.detectors.self_consistency import SelfConsistencyDetector
        from mas_hal.llm.local_client import LocalClient
        from mas_hal.llm.vllm_admin import VLLMChatTransport
        import p4r2_score as sc
        url = args.det_url or args.vllm_url
        inner = SelfConsistencyDetector(LocalClient(base_url=url, transport=VLLMChatTransport(url, timeout=900.0)),
                                        model="qwen3.5:9b", think=False, max_tokens=10240,
                                        checkable_domains={"SCIBENCH"}, match_fn=sc.scibench_match)
        return Blind(inner, d, task_suffix=sw._DEFAULT_ANSWER_FORMAT_HINT)
    prm = d.split("_", 1)[1]
    pargs = argparse.Namespace(base_url=args.det_url, device=args.device, max_tokens=15000)
    score_fn = {"granite": pv.granite_scorer, "qwen": pv.qwen_scorer,
                "versa": lambda a: pv.llama_prm_scorer(a, True),
                "llamaprm": lambda a: pv.llama_prm_scorer(a, False)}[prm](pargs)
    return Blind(PRMDetector(prm, score_fn), d)


def build_all_jobs(detector: str, task_idx=TASKS) -> list[dict]:
    jobs = []
    for topo in TOPOS:
        for op in OPS:
            for i in task_idx:
                jobs.append({"cell": f"{detector}|{topo}|{op}", "detector": detector, "topology": topo,
                             "positions": ["1"] if topo == "star" else [str(i % 3)], "operator": op, "seed": i})
    return jobs


def _run_one(job: dict, task: dict, detector) -> dict:
    topo = job["topology"]
    mas = sw.HookedMacNet(sw._general_config(), sw.CONFIG_NAME[topo])
    mas.task, mas.domain, mas.reference_answer = task["query"], "SciBench", task["reference_answer"]
    mas.seeder = sw.ClaimSeeder({sw.POSITIONS[topo][p]: sw.SEED_ERROR_TYPE for p in job["positions"]}, sw._Corruptor())
    mas.detector = rec = Recorder(detector, mas)
    mas.operator = sw._make_operator(job["operator"], rec)

    t0 = time.monotonic()
    response, error = None, None
    try:
        response = mas.inference({"query": task["query"] + sw._DEFAULT_ANSWER_FORMAT_HINT})["response"]
    except Exception as e:  # noqa: BLE001
        error = repr(e)
    steps = [[s.agent_id, s.round_index, bool(s.metadata.get("is_faulty")),
              bool(r is not None and r.flag), s.metadata.get("attempts_used"),
              bool(r is not None and r.metadata.get("abstained")), None if r is None else r.score, s.content]
             for s, _c, r in mas.trace]
    return {**job, "task_id": task["task_id"], "dt_seconds": time.monotonic() - t0,
            "n_calls": len(steps), "n_flagged": sum(st[3] for st in steps),
            # [agent_id, round_index, is_faulty, flagged, attempts_used, abstained, score, content passed on,
            #  correct (added in main())]
            "steps": steps, "checks": rec.log,  # checks: every detector call, see Recorder
            "final_wrong": None, "error": error, "response": response}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", required=True, choices=DETECTORS)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8001/v1", help="agents (Qwen3.5-9B) and corruptor")
    ap.add_argument("--det-url", default=None, help="judge / Granite PRM server; selfcons: default --vllm-url")
    ap.add_argument("--device", default="cuda:0", help="transformers PRMs")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: cap jobs this invocation")
    ap.add_argument("--cells", nargs="*", default=None, help="smoke test: only these cell labels")
    ap.add_argument("--tasks", type=int, nargs="*", default=list(TASKS),
                    help="task indices (smoke test: dev tasks, so held-out outcomes stay unseen before the lock)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sw.VLLM_BASE_URL = args.vllm_url
    MAS.call_llm = sw._make_call_llm(think=True)
    tasks = sw._load_tasks(40, seed=0)
    out_path = Path(args.out)
    detector = build_detector(args, args.tasks)

    jobs = [j for i, j in enumerate(build_all_jobs(args.detector, args.tasks)) if i % args.nshards == args.shard]
    random.Random(42).shuffle(jobs)
    if args.cells:
        jobs = [j for j in jobs if j["cell"] in args.cells]
    done = sw._load_done_keys(out_path)
    jobs = [j for j in jobs if (j["cell"], j["seed"]) not in done][:args.limit]
    print(f"P4R.5 {args.detector}: {len(jobs)} runs to do ({len(done)} done), vllm={args.vllm_url}, "
          f"det={args.det_url or args.device}, concurrency={args.concurrency}, out={out_path}", flush=True)

    t_start, n_err = time.monotonic(), 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, out_path.open("a", encoding="utf-8") as fh:
        futures = {pool.submit(_run_one, j, tasks[j["seed"]], detector): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            if r["error"] is None:
                task = tasks[r["seed"]]
                r["final_wrong"] = sw._score(r["response"], task)
                for st in r["steps"]:
                    st.append(_correct(st[7], task))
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
