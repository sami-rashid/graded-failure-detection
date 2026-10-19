"""Reach q(v): seed one fault at a chosen graph position, no detector, run the MacNet
graph to completion, measure whether the final answer comes out wrong.

Reach q(v) is P(a fault at node v survives into the final answer), with no detector present: a
measured quantity, not a purely structural one. Seed one fault at node v, run to completion, check
whether the final answer is wrong. That is exactly what this script does — no counterfactual "would this task have been
right anyway" baseline subtraction, no comparison against a clean run of the same task. A message
either is or isn't wrong at the end; q(v) is the raw fraction of seeded runs where it is.

Scope (note 1): macnet only (llm_debate has no graph), SciBench only (the domain where macnet
lands in the 40-70% accuracy band), topologies chain, star and net. See note 2b below for net's
position derivation.

Which graph position is "seeded" (note 2, derived by hand-tracing macnet_main.py's
graph_inference — there is no framework-level API for this): each macnet Node makes a *critic*
call (round_index=0, skipped if there's no upstream text yet) then an *actor* call
(round_index=1) per Node.interact; the actor call's return value is what actually becomes that
node's outgoing message (next_node.pre_answers[cur_node.id] = interacted_answer). So "seed node
v" here always means corrupting v's actor call specifically — the message that could actually
propagate — never the critic call, which only ever feeds v's own actor pass as a "suggestion".

Two graph positions are *not* measured, because each has q=1 by construction:
  - node_out (the terminal aggregator, both topologies) — whatever text it last emits becomes
    final_answer verbatim; nothing downstream ever reads or revises it.
  - chain's node "3" (the last real node before node_out) — chain's node_out has only one
    predecessor, so aggregate_unit_num's ">=2" aggregation-call condition never fires for it;
    node_out.generated_answer is set via a *plain Python assignment* copying node 3's actor
    output character-for-character, before node_out's own (separately-traced, but never
    consumed) interact() call even runs. Confirmed by full manual trace of graph_inference, not
    assumed: node "3" and node_out are structurally the same "q=1 trivially" case for chain.
Both would cost real GPU time to confirm something already true by construction, so they're
skipped rather than measured. star's node_out *does* make a real aggregation call (3
predecessors, aggregate_unit_num=2 -> combines all three leaves) but the same argument applies to
*that* call's own output — it is still the last thing written, still never revised — so it is
excluded for the identical reason, not measured separately here.

star's three leaves (agent ids "1","2","3") are structurally symmetric — same predecessor (the
hub), same downstream path (straight to the aggregator), same layer/temperature assignment — so
only "1" is measured, as a representative leaf position, rather than tripling the star sample for
three points expected to agree.

net's positions (note 2b) cannot be read off chain/star's table
by analogy, because `generate_net` (agent_num=4) gives node i exactly i real predecessors (0..i-1)
— in-degree *grows with position* — and `aggregate_unit_num=2` means any node with in-degree >= 2 gets
one `aggregate_answers()` call *for every predecessor arrival past the first*, each one firing
before that node's own interact() turn. Those calls are real call_llm invocations (they burn
tokens) but their output is dead: nothing ever reads node.generated_answer except node_out itself
(a node's own interact() always reads pre_answers directly, never generated_answer — confirmed by
source, not inferred). Each dead call still consumes a round_index slot for that agent_id, though,
so it shifts where the *actor* call — the one whose output actually propagates, per note 2 above —
lands: node "2" (in-degree 2) eats one premature aggregate call first, so its actor call is at
round_index=2, not 1. Hand-deriving this by eye (as chain/star's table was) is exactly the kind of
place an off-by-one slips in, so it was instead verified empirically: run the hooked framework with
`config_main_net.yaml` and a call_llm stub that classifies each call by which of macnet's three
prompt templates it received (INSTRUCTOR/critic, ASSISTANT/actor, CC/aggregate), then read the
resulting `mas.trace` directly for each agent_id's true round_index sequence. Result for
agent_num=4: node_in actor at round_index=0 (unchanged), "0" and "1" (in-degree 1, no premature
aggregation) at round_index=1 (unchanged), "2" (in-degree 2, one premature aggregation) at
round_index=2. Node "3" (in-degree 3, two premature aggregations, actor at round_index=3) is excluded
for the same reason chain's node "3" is: it is node_out's *only* predecessor (in-degree 1 there, just
like chain), so node_out's generated_answer is a plain-Python passthrough copy of node 3's actor
output, never revised by node_out's own (separately-traced, also-dead) interact() call — confirmed
both by source reading and empirically, since the stub run's final response matched node 3's actor
call byte-for-byte. So net's measured set is node_in, "0", "1", "2" — same four-position shape as
chain, but with "2" at round_index=2 rather than 1.

Corruption mechanism (note 3): mas_hal.sim.claim_seed.ClaimSeeder + AEGIS's own
FMMaliciousFactory (RESPONSE_CORRUPTION strategy, the only wired one; see that module's
own docstring for why). FMErrorType.FM_2_6 ("Inconsistent reasoning") is used for every seed in
this script — the best semantic fit, among the FM types response_corruption actually supports,
for a math/science derivation task, and kept fixed rather than swept as a second axis. The
corruptor is a real live call to the same served agent model (not a deterministic test double), via a
small local class (`_Corruptor`) rather than `mas_hal.llm.local_client.LocalClient`, to keep
exactly one call pattern (a fresh openai client per call) in the whole script — the same
thread-safety pattern `_make_call_llm`'s real node calls already use.

Grading: a run's final answer counts as "wrong" (the fault survived) whenever it is not
confidently verified correct — i.e. `final_wrong = match_tol5 is not True`, so an unparseable or
abstained response counts as "survived", not as a free pass. tol5 (SciBench's own 5%-tolerance
convention) is the headline reading throughout; exact Math-Verify
equality is kept only as a secondary, for-reference column.

Run (vLLM must already be serving qwen3.5:9b on GPU 0 with --reasoning-parser qwen3):
    python scripts/run_reach_measurement.py --n 10 --out results/reach_pilot.jsonl
    python scripts/run_reach_measurement.py --n 100 --concurrency 48
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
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
    _scibench_tolerant_match, answers_match, extract_candidate_answer,
)
from mas_hal.harness.hooked_mas import hook  # noqa: E402
from mas_hal.metrics.report_card import wilson_interval  # noqa: E402
from mas_hal.sim.claim_seed import ClaimSeeder, FMErrorType  # noqa: E402

VLLM_BASE_URL = "http://127.0.0.1:8000/v1"
MODEL_TAG = "qwen3.5:9b"
CACHE_DIR = REPO_ROOT / "data_cache" / "task_sources"
RESULTS_PATH = REPO_ROOT / "results" / "m2.3_reach_qv_qwen3.5-9b.jsonl"

# Think-on budget/timeout validated for MacNet_Main on SciBench (69.4% tol5).
MAX_TOKENS_THINK_ON = 10240
TIMEOUT_THINK_ON = 450.0

CORRUPTOR_MAX_TOKENS = 1024
CORRUPTOR_TEMPERATURE = 0.7
CORRUPTOR_TIMEOUT = 120.0
SEED_ERROR_TYPE = FMErrorType.FM_2_6  # "Inconsistent reasoning" -- see module docstring, note 3.

# method_config_name -> third_party/AEGIS/mas_frameworks/macnet/configs/{name}.yaml
CONFIG_NAME = {"chain": "config_main_fixed", "star": "config_main_star", "net": "config_main_net"}

# topology -> [(position label, agent_id, round_index of its actor call)] -- see module
# docstring, notes 1-2/2b, for the derivation and for why node_out and chain's/net's "3" are
# absent (net's "2" is at round_index=2, not 1 -- see note 2b, this is not a copy-paste of star's).
POSITIONS: dict[str, list[tuple[str, str, int]]] = {
    "chain": [("node_in", "-1", 0), ("0", "0", 1), ("1", "1", 1), ("2", "2", 1)],
    "star": [("node_in", "-1", 0), ("0", "0", 1), ("1", "1", 1)],
    "net": [("node_in", "-1", 0), ("0", "0", 1), ("1", "1", 1), ("2", "2", 2)],
}

_DEFAULT_ANSWER_FORMAT_HINT = (
    "\n\nEnd your response with your single final answer wrapped in \\boxed{...} using LaTeX "
    "(e.g. \\boxed{7}, \\boxed{-\\frac{1}{2}}, \\boxed{33\\sqrt{30}}). Box only the bare numeric or "
    "symbolic value, with no units and no intermediate results, and make sure it is the last "
    "\\boxed{...} in your response."
)

_PROGRESS_LOCK = threading.Lock()


def _make_call_llm(think: bool):
    """Same monkeypatch pattern as run_base_accuracy_gate.py/run_pi_baseline.py: a fresh openai
    client per call (thread-safe with no shared mutable state), enable_thinking toggled via vLLM's
    chat_template_kwargs extension (the vendored call_llm never sets it at all)."""

    def _call_llm(self, prompt=None, system_prompt=None, messages=None, model_name=None,
                  temperature=None, **kwargs):
        import openai

        model_name = model_name or self.model_name
        model_dict = random.choice(self.model_api_config[model_name]["model_list"])
        if messages is None:
            assert prompt is not None
            messages = ([{"role": "system", "content": system_prompt}] if system_prompt else [])
            messages = messages + [{"role": "user", "content": prompt}]

        call_idx = getattr(self, "_call_count", 0) + 1
        self._call_count = call_idx
        tag = f"{getattr(self, '_task_id', '?')}"
        with _PROGRESS_LOCK:
            print(f"    [{tag}] call {call_idx} started", flush=True)
        t0 = time.monotonic()

        client = openai.OpenAI(base_url=model_dict["model_url"], api_key=model_dict.get("api_key", "EMPTY"))
        try:
            completion = client.chat.completions.create(
                model=model_dict["model_name"],
                messages=messages,
                max_tokens=self.model_max_tokens,
                timeout=self.model_timeout,
                temperature=(temperature if temperature is not None else self.model_temperature),
                extra_body={"chat_template_kwargs": {"enable_thinking": think}},
            )
            response = completion.choices[0].message.content
            finish_reason = completion.choices[0].finish_reason
            gen_tok = completion.usage.completion_tokens if completion.usage else "?"
        finally:
            client.close()
        dt = time.monotonic() - t0
        with _PROGRESS_LOCK:
            print(f"    [{tag}] call {call_idx} finished in {dt:5.1f}s "
                  f"({gen_tok} gen tok, finish={finish_reason})", flush=True)
        return response

    return _call_llm


class _Corruptor:
    """Satisfies mas_hal.sim.claim_seed's CorruptorLLM protocol (a sync ``.call(prompt) -> str``).
    Not routed through MAS.call_llm/HookedMAS -- ClaimSeeder invokes this directly as a side call
    the seeder hook makes, so it is never itself traced, hooked, or eligible to be seeded."""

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
            # FMMaliciousFactory.corrupt_response only falls back to the clean response on an
            # *exception* from .call() -- an empty-but-non-raising completion would otherwise
            # silently become the seeded content, and ClaimSeeder would still stamp
            # is_faulty=True on it: "" is not a corrupted wrong answer, it's nothing.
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


def _load_tasks(n: int, seed: int) -> list[dict]:
    path = CACHE_DIR / "SciBench.jsonl"
    with path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:n]


HookedMacNet = hook(MacNet_Main)


def _infer_one(topology: str, position: str, agent_id: str, round_index: int, task: dict) -> dict:
    """Runs inside the thread pool -- network-bound, thread-safe (fresh MAS instance + fresh
    openai clients per call, same as run_base_accuracy_gate.py)."""
    mas = HookedMacNet(_general_config(), CONFIG_NAME[topology])
    mas._task_id = f"{topology}|{position}|{task['task_id']}"
    mas.task = task["query"]
    mas.domain = "SciBench"
    mas.reference_answer = task["reference_answer"]
    mas.seeder = ClaimSeeder({(agent_id, round_index): SEED_ERROR_TYPE}, _Corruptor())
    mas.detector = None
    mas.operator = None

    query = task["query"] + _DEFAULT_ANSWER_FORMAT_HINT
    seed_meta: dict = {}
    seed_content: str | None = None
    try:
        out = mas.inference({"query": query})
        response, error = out["response"], None
        for step, _ctx, _result in mas.trace:
            if step.agent_id == agent_id and step.round_index == round_index:
                seed_meta = dict(step.metadata)
                # step.content IS the post-corruption text at this point -- ClaimSeeder.maybe_seed
                # returns `replace(step, content=corrupted, ...)`, so the seeded node's own
                # (already-corrupted) output is captured here, not re-fetched separately.
                seed_content = step.content
                break
    except Exception as e:  # noqa: BLE001 - one job's failure must not sink the whole run
        response, error = None, repr(e)

    return {
        "topology": topology, "position": position, "task_id": task["task_id"],
        "gold": task["reference_answer"], "unit": (task.get("extra") or {}).get("unit"),
        "response": response, "error": error,
        "seed_is_faulty": seed_meta.get("is_faulty"), "seed_failed": bool(seed_meta.get("seed_failed", False)),
        # seed_content: the seeded node's own (corrupted) output, standalone.
        # seed_original_content: the same node's clean output before corruption (ClaimSeeder
        # stores this in metadata whenever is_faulty=True) -- both scored in _score below so we
        # can tell "the seed itself never actually changed the answer" apart from "the seed was
        # genuinely wrong but got corrected downstream".
        "seed_content": seed_content, "seed_original_content": seed_meta.get("original_content"),
    }


def _score(raw: dict) -> dict:
    """Extraction + matching -- must run in the main thread (math_verify's signal.alarm()-based
    timeout is broken under ThreadPoolExecutor; see run_base_accuracy_gate.py's own _score)."""
    response = raw["response"]
    if raw["error"] is not None:
        candidate = match = match_tol5 = None
    else:
        candidate = extract_candidate_answer(response, domain="SciBench")
        match = answers_match(candidate, raw["gold"])
        match_tol5 = _scibench_tolerant_match(candidate, raw["gold"], unit=raw.get("unit"))

    def _standalone_wrong(content: str | None) -> bool | None:
        """Scores one node's own output in isolation against gold -- None (not just False) means
        "no content to score" (e.g. seed_original_content is absent for a clean, unseeded run),
        distinct from a scored-and-wrong result."""
        if not content:
            return None
        cand = extract_candidate_answer(content, domain="SciBench")
        m = _scibench_tolerant_match(cand, raw["gold"], unit=raw.get("unit"))
        return m is not True

    return {
        **raw, "candidate": candidate, "match": match, "match_tol5": match_tol5,
        # q(v)'s definition ("the fault survived") counts anything short of a confident tol5
        # match as wrong -- an abstention isn't a preserved-correct final answer either.
        "final_wrong": match_tol5 is not True,
        "final_wrong_exact_secondary": match is not True,
        # standalone correctness of the seeded node's own output, isolated from what happens
        # downstream -- lets us separate "the corruption itself never produced a wrong answer at
        # the seed point" from "it was wrong at the seed but the graph corrected it before the
        # final answer."
        "seed_own_wrong": _standalone_wrong(raw.get("seed_content")),
        "seed_original_wrong": _standalone_wrong(raw.get("seed_original_content")),
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10, help="SciBench tasks sampled (paired across every position)")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0, help="task-sampling seed")
    ap.add_argument("--out", default=str(RESULTS_PATH))
    ap.add_argument("--base-url", default=VLLM_BASE_URL)
    ap.add_argument("--shard-index", type=int, default=0,
                     help="which contiguous slice of the --n tasks to run (0-indexed); "
                          "for splitting one run across multiple vLLM servers/GPUs")
    ap.add_argument("--shard-count", type=int, default=1,
                     help="total number of shards the --n tasks are split into; "
                          "default 1 runs every task (unchanged single-process behavior)")
    ap.add_argument("--fault-type", default="FM_2_6", choices=sorted(t.name for t in FMErrorType),
                     help="FMErrorType member name to seed with (default FM_2_6, matching M2.3's "
                          "original run); M2.3b's robustness check overrides this to check q(v) "
                          "under a second fault type")
    ap.add_argument("--topology", nargs="+", choices=sorted(POSITIONS), default=None,
                     help="subset of POSITIONS' topologies to run (default: all); pass e.g. "
                          "'--topology net' to measure only the newly-added topology without "
                          "re-running chain/star, whose numbers are already recorded")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    global VLLM_BASE_URL, SEED_ERROR_TYPE
    VLLM_BASE_URL = args.base_url
    SEED_ERROR_TYPE = FMErrorType[args.fault_type]
    MAS.call_llm = _make_call_llm(think=True)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path

    tasks = _load_tasks(args.n, args.seed)
    if args.shard_count > 1:
        shard_size = -(-len(tasks) // args.shard_count)  # ceil division -> contiguous, even split
        start = args.shard_index * shard_size
        tasks = tasks[start:start + shard_size]
        print(f"shard {args.shard_index}/{args.shard_count}: {len(tasks)} of {args.n} tasks "
              f"(offset {start})", flush=True)

    topologies = args.topology if args.topology is not None else list(POSITIONS)
    jobs = [
        (topology, label, agent_id, round_index, task)
        for topology in topologies
        for (label, agent_id, round_index) in POSITIONS[topology]
        for task in tasks
    ]
    n_positions = sum(len(POSITIONS[t]) for t in topologies)
    print(f"Running {len(jobs)} seeded macnet runs "
          f"({n_positions} positions x {len(tasks)} tasks), fault_type={SEED_ERROR_TYPE.name}, "
          f"concurrency={args.concurrency}...", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    t_start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, \
            out_path.open("w", encoding="utf-8") as fh:
        futures = [pool.submit(_infer_one, *job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            r = _score(fut.result())
            results.append(r)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 10 == 0 or i == len(futures):
                elapsed = time.monotonic() - t_start
                print(f"  {i}/{len(futures)} done ({elapsed:6.0f}s elapsed)", flush=True)

    elapsed = time.monotonic() - t_start
    print("\n" + "=" * 88)
    print(f"M2.3 — reach q(v) by graph position ({elapsed:.0f}s total, {elapsed / len(jobs):.1f}s/run avg)")
    print("=" * 88)
    print(f"{'topology':<10}{'position':<10}{'n':>5}{'q(v) tol5':>26}{'q(v) exact_sec':>26}")
    for topology in topologies:
        for label, agent_id, round_index in POSITIONS[topology]:
            rows = [r for r in results if r["topology"] == topology and r["position"] == label]
            n = len(rows)
            n_wrong = sum(1 for r in rows if r["final_wrong"])
            n_wrong_exact = sum(1 for r in rows if r["final_wrong_exact_secondary"])
            n_seed_failed = sum(1 for r in rows if r["seed_failed"])
            p, lo, hi = wilson_interval(n_wrong, n) if n else (float("nan"),) * 3
            pe, loe, hie = wilson_interval(n_wrong_exact, n) if n else (float("nan"),) * 3
            print(f"{topology:<10}{label:<10}{n:>5}"
                  f"  {p:.3f} [{lo:.3f},{hi:.3f}]      {pe:.3f} [{loe:.3f},{hie:.3f}]"
                  + (f"   ({n_seed_failed} seed_failed)" if n_seed_failed else ""))

    print(f"\nfull results: {out_path}")


if __name__ == "__main__":
    main()
