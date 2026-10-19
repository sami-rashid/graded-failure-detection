r"""Run one real detector over the grading messages (p4r1_message_set.py); one JSON line per message (GPU).

Messages: every natural message with a detector-grading label (``wrong_grade`` not None) and every
seeded message, SciBench-588 excluded: 2,477 natural + 585 seeded. With --messages, every row of another
message file instead (the rechecks of saved redraws, p4r4_recheck_messages.py).
Output rows: id, flag, score, abstained, reason, metadata. Resumable: ids already in --out are skipped,
so an interrupted run continues where it stopped.

Detectors:
  prm       Granite-3.3-8B-Math-PRM-v2 on its own vLLM server (one request per message)
  judge     Gemma-4-12B-it on its own vLLM server (three requests per message, prefix-cached)
  selfcons  Qwen3.5-9B self-consistency (5 re-solves per task + one self-check per message), think off,
            SciBench 5%-tolerance matcher on unit-stripped answers

The PRM and judge get the task question alone; self-consistency gets the question plus the answer-format
hint, i.e. exactly the query the agents saw (its re-solves must box answers the same way), with the agents' 10,240-token output cap.

    PY=python
    $PY -u scripts/p4r2_score.py --detector prm \
        --base-url http://127.0.0.1:8003/v1 --concurrency 32 [--limit 20]
"""
import argparse
import json
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
CWD = os.getcwd()  # before run_p3_sweep chdirs into AEGIS: relative CLI paths resolve against this
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_p3_sweep as sw  # noqa: E402 -- chdirs into AEGIS; every path below is absolute
from p4r1_message_set import strip_units  # noqa: E402
from mas_hal.detectors.base import TraceContext, TraceStep  # noqa: E402
from mas_hal.detectors.execution_grounding import _scibench_tolerant_match  # noqa: E402

R = REPO_ROOT / "results"
MESSAGES = R / "p4r1_messages.jsonl"


def grading_messages(path=None):
    """The grading messages; with path, every row of that message file instead (saved redraws)."""
    if path:
        return [json.loads(line) for line in Path(path).open()]
    rows = [json.loads(line) for line in MESSAGES.open()]
    keep = [r for r in rows if r["split"] != "excluded"
            and (r["set"] == "seeded" or r["wrong_grade"] is not None)]
    n_nat = sum(r["set"] == "natural" for r in keep)
    assert (n_nat, len(keep) - n_nat) == (2477, 585), (n_nat, len(keep) - n_nat)
    return keep


def scibench_match(a, b):
    """Resample vs asserted answer: SciBench 5% tolerance on unit-stripped values."""
    return _scibench_tolerant_match(strip_units(a), strip_units(b))


# judge decoding: Gemma's recommended sampling with a fixed seed (default),
# or greedy
SAMPLING = {"greedy": {"temperature": 0.0, "seed": 0}, "google": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 0}}


def build(args):
    if args.detector in ("prm", "judge"):
        from transformers import AutoTokenizer
        from mas_hal.llm.vllm_completions import CompletionsClient
        post = CompletionsClient(args.base_url, timeout=3600.0)  # a lone 16k-token solve on bf16 runs ~610 s
    if args.detector == "prm":
        from mas_hal.detectors.granite_prm import PRM_MODEL, GranitePRMDetector
        return GranitePRMDetector(post, AutoTokenizer.from_pretrained(PRM_MODEL),
                                  served_model_name=args.served_model_name or PRM_MODEL)
    if args.detector == "judge":
        from mas_hal.detectors.cross_family_judge import JUDGE_MODEL, CrossFamilyJudgeDetector
        return CrossFamilyJudgeDetector(post, AutoTokenizer.from_pretrained(JUDGE_MODEL),
                                        served_model_name=args.served_model_name or JUDGE_MODEL,
                                        compare_budget=args.compare_budget, solve_budget=args.solve_budget,
                                        sampling=SAMPLING[args.sampling], solve_cache=args.solve_cache,
                                        n_solves=args.n_solves, match_fn=scibench_match)
    from mas_hal.detectors.self_consistency import SelfConsistencyDetector
    from mas_hal.llm.local_client import LocalClient
    from mas_hal.llm.vllm_admin import VLLMChatTransport
    client = LocalClient(base_url=args.base_url, transport=VLLMChatTransport(args.base_url, timeout=900.0))
    return SelfConsistencyDetector(client, model=args.served_model_name or "qwen3.5:9b", think=False,
                                   max_tokens=10240, checkable_domains={"SCIBENCH"},
                                   match_fn=scibench_match)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", required=True, choices=["prm", "judge", "selfcons"])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--compare-budget", type=int, default=2048, help="judge only; set from the smoke test")
    ap.add_argument("--solve-budget", type=int, default=16384, help="judge only: blind-solve thinking budget")
    ap.add_argument("--solve-cache", default=str(R / "p4r2_judge_solves.jsonl"), help="judge only")
    ap.add_argument("--sampling", choices=sorted(SAMPLING), default="google", help="judge only")
    ap.add_argument("--n-solves", type=int, default=3, help="judge only: blind solves per task, majority shown (user 2026-09-30)")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N messages only (smoke)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--messages", default=None,
                    help="score this message file instead of the P4R.1 set (P4R.4: results/p4r4_recheck_messages.jsonl)")
    args = ap.parse_args()
    out = Path(CWD, args.out) if args.out else R / f"p4r2_{args.detector}_scores.jsonl"
    args.solve_cache = os.path.join(CWD, args.solve_cache)

    tasks = {t["task_id"]: t for t in sw._load_tasks(40, seed=0)}
    msgs = grading_messages(args.messages and os.path.join(CWD, args.messages))[: args.limit]
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    todo = [m for m in msgs if m["id"] not in done]
    print(f"{args.detector}: {len(msgs)} messages, {len(done)} already scored, {len(todo)} to go -> {out}",
          flush=True)
    det = build(args)
    lock = threading.Lock()

    def run(m):
        t = tasks[m["task_id"]]
        q = t["query"] + (sw._DEFAULT_ANSWER_FORMAT_HINT if args.detector == "selfcons" else "")
        r = det.detect(TraceStep(agent_id=m["node"], round_index=m["round"], content=m["text"]),
                       TraceContext(task=q, domain="SciBench"))
        row = {"id": m["id"], "flag": r.flag, "score": r.score, "abstained": r.metadata.get("abstained"),
               "reason": r.reason, "metadata": dict(r.metadata)}
        with lock, out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    # self-consistency: one task's messages run in order, so the first warms the per-task resample
    # cache; tasks run in parallel. PRM / judge: every message is independent.
    groups = defaultdict(list)
    for m in todo:
        groups[m["task_id"] if args.detector == "selfcons" else m["id"]].append(m)
    t0, n = time.time(), 0
    with ThreadPoolExecutor(args.concurrency) as ex:
        futs = [ex.submit(lambda g: [run(m) for m in g], g) for g in groups.values()]
        for f in as_completed(futs):
            f.result()  # re-raise any failure: a crash must stop the run, never be skipped silently
            n += 1
            if n % 20 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)} groups  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
