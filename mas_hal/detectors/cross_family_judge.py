"""Cross-family judge: ``google/gemma-4-12B-it`` decides whether a message's final answer is right.

A generative, reference-free verifier: it never sees the gold answer (it plays a verifier inside a
running multi-agent system, where there is none). Design: **blind solve, then compare**:

1. **Blind solve, once per task.** Gemma solves the task question alone: no message, no gold. The
   solve depends only on the task, so it is computed once and cached (in memory and, optionally, in a
   JSONL file), like self-consistency's re-solves. Verifier accuracy tracks the verifier's own solving
   ability (arXiv 2509.17995); solving before reading the message removes anchoring on its numbers.
2. **Compare, once per message.** Gemma sees the question, its own earlier solution and the message,
   and decides whether the message's final answer is right: compare value, powers of ten, sign and
   rounding; where the two disagree, find the step where they part and decide which is right (its own
   solution may be the wrong one). Only the boxed value counts, within ~5% (the label's rule).
3. **Score** = P(Yes) at the verdict token (GenRM, arXiv 2408.15240), renormalised over the Yes/No token
   variants in the top-20 logprobs. Fault ``score`` = ``1 - P(Yes)``. **Flag rule: flag iff P(Yes) < 0.5.**

Every model call is a thinking call made of three ``/v1/completions`` requests on token ids
(prefix-cached on the server): (a) thinking until the thought channel closes (``<channel|>``) or the
thinking budget is reached, in which case the channel is closed for the model (``budget_hit``);
(b) the visible answer, to the end of the turn; (c) for the comparison only, one token at the last
``Verdict:`` with top-20 logprobs (``"\\nVerdict:"`` appended when the answer has none,
``verdict_forced``). Thinking is parsed on token ids, so vLLM's reasoning parser is not involved.

Decoding: Gemma's recommended sampling (temperature 1.0, top_p 0.95, top_k 64) with a fixed seed. In a
60-message smoke test greedy thinking hit an 8,192-token budget on 42% of judgements; sampled thinking
ended within 16,384 tokens on all 60.

Abstains (``flag=False, score=0, metadata["abstained"]=True``) when the message has no ``\\boxed{}``
answer, a prompt exceeds ``max_prompt_tokens``, or the top-20 verdict tokens hold neither Yes nor No.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path

from mas_hal.detectors.base import Detector, DetectorResult, TraceContext, TraceStep
from mas_hal.detectors.execution_grounding import _last_boxed
from mas_hal.llm.vllm_completions import Post

__all__ = ["CrossFamilyJudgeDetector", "JUDGE_MODEL", "SYSTEM_PROMPT", "SOLVE_TEMPLATE", "COMPARE_TEMPLATE"]

JUDGE_MODEL = "google/gemma-4-12B-it"

SYSTEM_PROMPT = (
    "You are an expert in physics, chemistry and mathematics who solves and grades university-level "
    "science problems."
)

SOLVE_TEMPLATE = """Solve the following problem. Show your working step by step, then give the final numerical answer on its own line inside \\boxed{{}}.

Problem:
{question}"""

COMPARE_TEMPLATE = """Below is a science problem, your own earlier solution to it, and a proposed solution written by another assistant. Decide whether the final answer of the proposed solution is correct.

How to decide:
1. Compare the two final answers: the numerical value, powers of ten, sign and rounding.
2. If they disagree, find the step where the two solutions part ways and work out which one is right. Your own solution can be wrong too; do not assume it is right.
3. Judge only the numerical value of the proposed solution's final answer (the last value in \\boxed{{}}). Count it as correct if it is within about 5% of the correct value. Ignore units, notation and formatting.

Problem:
{question}

Your own solution:
{own}

Proposed solution:
{solution}

End your reply with one final line in exactly this form:
Verdict: Yes
if the proposed final answer is correct, or
Verdict: No
if it is not."""

# Gemma 4 special tokens (tokenizer_config.json): <|channel> opens and <channel|> closes the thought
# channel, <turn|> ends a turn, <eos> ends generation.
_CH_OPEN, _CH_CLOSE, _TURN_END, _EOS = "<|channel>", "<channel|>", "<turn|>", "<eos>"

GOOGLE_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 0}


class CrossFamilyJudgeDetector(Detector):
    """Gemma-4-12B-it blind-solve-then-compare verdict on a message's final answer, scored as P(Yes).

    Args:
        post: callable sending a ``/v1/completions`` payload and returning the JSON response.
        tokenizer: Gemma's Hugging Face tokenizer.
        served_model_name: the ``model`` field the vLLM server expects.
        solve_budget / compare_budget: thinking-token budgets of the blind solve and the comparison.
        answer_max: maximum tokens of each visible answer after thinking.
        max_prompt_tokens: abstain above this prompt length.
        sampling: decoding params sent with every request (default: Gemma's recommended, seed 0).
        solve_cache: optional JSONL path; blind solves are read from it at start and appended to it.
            Rows carry the sampling seed of the solve (rows without one are seed 0).
        n_solves: blind solves per task (seeds 0 .. n-1; the paper uses 3). With more than one, the
            comparison shows the majority solve (see ``own_solution``); needs ``match_fn``.
        match_fn: ``match_fn(a, b) -> bool``, whether two boxed answers agree (the label's 5% rule).
    """

    name = "cross_family_judge"

    def __init__(self, post: Post, tokenizer, *, served_model_name: str = JUDGE_MODEL,
                 solve_budget: int = 16384, compare_budget: int = 2048, answer_max: int = 2048,
                 max_prompt_tokens: int = 14000, sampling: dict | None = None,
                 solve_cache: str | Path | None = None, n_solves: int = 1, match_fn=None) -> None:
        if n_solves > 1 and match_fn is None:
            raise ValueError("n_solves > 1 needs match_fn")
        self.post = post
        self.tok = tokenizer
        self.served_model_name = served_model_name
        self.solve_budget = solve_budget
        self.compare_budget = compare_budget
        self.answer_max = answer_max
        self.max_prompt_tokens = max_prompt_tokens
        self.sampling = dict(GOOGLE_SAMPLING if sampling is None else sampling)
        ids = tokenizer.convert_tokens_to_ids
        self.ch_open, self.ch_close, self.turn_end, self.eos = (
            ids(_CH_OPEN), ids(_CH_CLOSE), ids(_TURN_END), ids(_EOS))
        self.yes_ids = self._single_token_ids(["Yes", " Yes", "yes", " yes", "YES", " YES"])
        self.no_ids = self._single_token_ids(["No", " No", "no", " no", "NO", " NO"])
        self.n_solves, self.match_fn = n_solves, match_fn
        self.solve_cache = Path(solve_cache) if solve_cache else None
        self._solves: dict[str, dict] = {}
        if self.solve_cache and self.solve_cache.exists():
            for line in self.solve_cache.open():
                r = json.loads(line)
                self._solves[(r["question"], r.get("seed", 0))] = r
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def _single_token_ids(self, words: list[str]) -> set[int]:
        out = set()
        for w in words:
            t = self.tok.encode(w, add_special_tokens=False)
            if len(t) == 1:
                out.add(t[0])
        return out

    def prompt_ids(self, user_text: str) -> list[int]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=True)
        return self.tok.encode(text, add_special_tokens=False)  # text already starts with <bos>

    def _gen(self, prompt: list[int], max_tokens: int, stop_ids: list[int], **extra) -> dict:
        resp = self.post({"model": self.served_model_name, "prompt": prompt, "max_tokens": max_tokens,
                          "stop_token_ids": stop_ids, "skip_special_tokens": False,
                          "return_token_ids": True, **self.sampling, **extra})  # extra may override the seed
        return resp["choices"][0]

    def _strip_stop(self, ids: list[int]) -> list[int]:
        while ids and ids[-1] in (self.ch_close, self.turn_end, self.eos):
            ids = ids[:-1]
        return ids

    def _think_answer(self, p0: list[int], budget: int, **extra) -> tuple[list[int], list[int], dict]:
        """Thinking (closed at ``budget``) then the visible answer. Returns (prefix, answer ids, meta)."""
        c1 = self._gen(p0, budget, [self.ch_close, self.turn_end, self.eos], **extra)
        t1 = self._strip_stop(list(c1["token_ids"]))
        if t1 and t1[0] == self.ch_open:            # the model opened its thought channel
            budget_hit, prefix, n_think = c1["finish_reason"] == "length", p0 + t1 + [self.ch_close], len(t1)
        else:                                        # it answered without thinking: regenerate the answer
            budget_hit, prefix, n_think = False, p0, 0
        c2 = self._gen(prefix, self.answer_max, [self.turn_end, self.eos], **extra)
        ans = self._strip_stop(list(c2["token_ids"]))
        return prefix, ans, {"think_tokens": n_think, "budget_hit": budget_hit,
                             "think_reopened": self.ch_open in ans,
                             "answer_truncated": c2["finish_reason"] == "length", "answer_tokens": len(ans)}

    def solve(self, question: str, seed: int | None = None) -> dict:
        """The blind solve of ``question`` (no message, no gold) with sampling ``seed`` (default: the
        sampling's own seed), computed once per (question, seed)."""
        seed = self.sampling.get("seed", 0) if seed is None else seed
        key = (question, seed)
        with self._locks_guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            if key in self._solves:
                return self._solves[key]
            t0 = time.time()
            _, ans, meta = self._think_answer(self.prompt_ids(SOLVE_TEMPLATE.format(question=question.strip())),
                                              self.solve_budget, seed=seed)
            text = self.tok.decode(ans).strip()
            rec = {"question": question, "seed": seed, "text": text, "boxed": _last_boxed(text),
                   "seconds": time.time() - t0, **meta}
            self._solves[key] = rec
            if self.solve_cache:
                with self._locks_guard, self.solve_cache.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            return rec

    def own_solution(self, question: str) -> tuple[dict, int]:
        """The solve shown in the comparison, and how many of the task's solves agree with its answer.

        One solve: that solve. Several: an answer given by at least 2 boxed solves (``match_fn``) wins,
        shown through its lowest-seed solve (a matcher abstention, None, counts as no match); with no such answer, the lowest-seed boxed solve (agreement 1),
        or, when none is boxed, the seed-0 solve (agreement 0). Solves without a box get no vote.
        """
        solves = [self.solve(question, seed) for seed in range(self.n_solves)] if self.n_solves > 1 \
            else [self.solve(question)]
        boxed = [r for r in solves if r["boxed"] is not None]
        if not boxed:
            return solves[0], 0
        counts = [sum(bool(self.match_fn(r["boxed"], o["boxed"])) for o in boxed) if self.n_solves > 1 else 1
                  for r in boxed]
        best = max(range(len(boxed)), key=lambda i: (counts[i], -i))
        return (boxed[best], counts[best]) if counts[best] >= 2 else (boxed[0], 1)

    def _verdict_index(self, ans: list[int]) -> int | None:
        """Index in ``ans`` of the Yes/No token of the last ``Verdict: Yes|No`` line, else None."""
        for j in range(len(ans) - 1, 0, -1):
            if ans[j] in self.yes_ids or ans[j] in self.no_ids:
                before = re.sub(r"[\s*_]", "", self.tok.decode(ans[max(0, j - 8):j])).lower()
                if before.endswith("verdict:"):
                    return j
        return None

    def judge(self, question: str, solution: str) -> dict:
        """Blind solve (cached) + comparison; returns P(Yes) and the bookkeeping for one judgement."""
        own, own_agree = self.own_solution(question)
        p0 = self.prompt_ids(COMPARE_TEMPLATE.format(question=question.strip(), own=own["text"] or "(none)",
                                                     solution=solution.strip()))
        if len(p0) > self.max_prompt_tokens:
            return {"abstain": f"prompt too long ({len(p0)} tokens)", "prompt_tokens": len(p0)}
        t0 = time.time()
        prefix, ans, meta = self._think_answer(p0, self.compare_budget)
        j = self._verdict_index(ans)
        verdict_forced = j is None
        vprefix = prefix + (ans + self.tok.encode("\nVerdict:", add_special_tokens=False)
                            if verdict_forced else ans[:j])
        c3 = self._gen(vprefix, 1, [], logprobs=20, return_tokens_as_token_ids=True)
        top = c3["logprobs"]["top_logprobs"][0]
        probs = {int(k.split(":", 1)[1]): math.exp(v) for k, v in top.items()}
        p_yes = sum(p for t, p in probs.items() if t in self.yes_ids)
        p_no = sum(p for t, p in probs.items() if t in self.no_ids)
        out = {"prompt_tokens": len(p0), **meta, "verdict_forced": verdict_forced,
               "p_yes_raw": p_yes, "p_no_raw": p_no, "answer_text": self.tok.decode(ans),
               "seconds": time.time() - t0, "own_boxed": own["boxed"], "own_seed": own.get("seed", 0),
               "own_agree": own_agree, "own_budget_hit": own["budget_hit"],
               "own_answer_truncated": own["answer_truncated"]}
        if p_yes + p_no == 0:
            out["abstain"] = "no Yes/No token in the top-20 verdict logprobs"
        else:
            out["p_yes"] = p_yes / (p_yes + p_no)
        return out

    def detect(self, step: TraceStep, context: TraceContext) -> DetectorResult:
        if _last_boxed(step.content or "") is None:
            return DetectorResult(flag=False, score=0.0, detector=self.name, reason="no boxed answer",
                                  metadata={"abstained": True})
        r = self.judge(context.task, step.content)
        if "abstain" in r:
            return DetectorResult(flag=False, score=0.0, detector=self.name, reason=r["abstain"],
                                  metadata={"abstained": True, **r})
        return DetectorResult(flag=r["p_yes"] < 0.5, score=1.0 - r["p_yes"], detector=self.name,
                              reason=f"P(Yes)={r['p_yes']:.3f}", metadata={"abstained": False, **r})
