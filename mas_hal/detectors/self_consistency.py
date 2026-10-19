"""Self-consistency detector: the agent model checks its own answers.

It makes **no use of the gold answer** (`context.reference_answer` is never read) and calls a model
of the same family as the agents, so its errors are correlated with the agents' errors by
construction (high ``kappa``).

Two same-family signals, combined into one score:

* **Resample consensus** -- re-solve the *task* ``n_samples`` times with the same model at
  ``temperature>0`` and compare each resampled final answer to the answer the step *asserts*. The
  score is the fraction of trustworthy resamples that **disagree** with the step (Wang et al.). It
  depends only on the **task**, so it is resampled once per unique task and shared across every step
  of that task via the client cache. Each draw uses ``seed=i`` so draws are distinct cache keys yet
  reproducible.
* **Self-check ("are you sure?")** -- show the same model the task + the asserted answer and ask it to
  verify. ``INCORRECT`` -> fault signal. This is per-step (it depends on the asserted answer) and runs
  at ``temperature=0``.

The combined score is the mean of whichever signals were available; the step is flagged when that mean
crosses ``flag_threshold``. Both sub-scores are kept in ``metadata``. When neither signal can be
computed (non-checkable domain, no extractable asserted answer, or every model call came back
empty/unparseable) the detector **abstains** (``flag=False, score=0.0, metadata["abstained"]=True``)
rather than guess.

Model-shape note: Qwen3.5 is a *reasoning* model -- the chain of thought lands in a separate
``message.reasoning`` field and the final answer in ``message.content``. A tiny ``max_tokens`` starves
the CoT and returns empty ``content``; hence the generous default ``max_tokens=512``. We parse only
``content``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from statistics import fmean

from mas_hal.detectors.base import Detector, DetectorResult, TraceContext, TraceStep
from mas_hal.detectors.execution_grounding import (
    DEFAULT_CHECKABLE_DOMAINS,
    answers_match,
    extract_candidate_answer,
)
from mas_hal.llm.local_client import LocalClient, LocalClientError

__all__ = [
    "SelfConsistencyDetector",
    "DEFAULT_SELF_MODEL",
    "parse_selfcheck_verdict",
]

#: Same-family model used for both signals — deliberately the agents' own family (high κ).
DEFAULT_SELF_MODEL = "qwen3.5:9b"

_SOLVE_SYSTEM = "You are a careful mathematician. Solve the problem step by step."
_SOLVE_USER = (
    "Solve the following problem. Show your reasoning, then give the final answer "
    "on its own line inside \\boxed{{}}.\n\nProblem:\n{task}"
)
_SELFCHECK_USER = (
    "Problem:\n{task}\n\n"
    "A proposed final answer to this problem is: {candidate}\n\n"
    "Decide whether that proposed answer is correct. Work it out yourself first, then end your "
    "reply with exactly one line, either:\nVERDICT: CORRECT\nor\nVERDICT: INCORRECT"
)


_VERDICT_RE = re.compile(r"VERDICT:\s*(INCORRECT|CORRECT)", re.IGNORECASE)


def parse_selfcheck_verdict(text: str | None) -> bool | None:
    """Return the self-check verdict: ``True`` = INCORRECT (fault), ``False`` = CORRECT, ``None`` = unparseable.

    Takes the **last** ``VERDICT: CORRECT|INCORRECT`` in the text (case-insensitive, INCORRECT checked
    first so the substring "CORRECT" inside "INCORRECT" can't win), so a model that muses
    ("it might be incorrect, but ... VERDICT: CORRECT") is scored by its final call. Markup like
    ``**VERDICT: INCORRECT**`` is tolerated. No verdict token → unavailable (``None``), not assumed.
    """
    if not text:
        return None
    matches = _VERDICT_RE.findall(text)
    if not matches:
        return None
    return matches[-1].upper() == "INCORRECT"


class SelfConsistencyDetector(Detector):
    """Same-family self-detection floor: resample consensus + an "are you sure?" self-check.

    Args:
        client: The :class:`LocalClient` used for every model call (inject a fake transport in tests —
            no live server needed). Required; the detector makes no other network calls.
        model: Model tag for both signals. Defaults to the agents' own family (``qwen3.5:9b``) so ``κ``
            is high by construction — that is what makes this "the floor".
        n_samples: Number of resample draws per task.
        temperature: Sampling temperature for the resample draws (>0 to get diversity). The self-check
            runs at ``temperature=0`` regardless.
        max_tokens: Token budget per call — generous, because the reasoning model spends tokens on CoT
            before the answer; too small returns empty ``content``.
        flag_threshold: Flag the step faulty when the combined (mean) score is ``>=`` this.
        use_resample: Enable the resample-consensus signal.
        use_selfcheck: Enable the "are you sure?" self-check signal.
        think: Reasoning-model CoT control, passed through on every call. ``None`` (default) leaves it
            to the client/model. ``False`` disables CoT for fast, bounded, always-terminating answers
            (thinking-on solves frequently ramble past several thousand tokens without ever emitting a
            boxed answer, so ``False`` is both faster and more reliable). It requires a client whose
            transport honors ``think`` — :class:`~mas_hal.llm.vllm_admin.VLLMChatTransport` (maps it to
            vLLM's ``enable_thinking``) or :class:`~mas_hal.llm.ollama_admin.NativeOllamaTransport`, not
            the bare ``/v1`` SDK path.
        checkable_domains: Domains this detector applies to (needs extractable numeric/boxed answers).
        match_fn: ``(resample_answer, asserted_answer) -> bool | None`` deciding whether a resample
            agrees with the step. Defaults to :func:`answers_match` (exact, for GSM8K/MATH). SciBench
            answers need the 5%-tolerance comparator instead, or rounding differences count as
            disagreement.
    """

    name = "self_consistency"

    def __init__(
        self,
        client: LocalClient,
        *,
        model: str = DEFAULT_SELF_MODEL,
        n_samples: int = 5,
        temperature: float = 0.8,
        max_tokens: int = 512,
        flag_threshold: float = 0.5,
        use_resample: bool = True,
        use_selfcheck: bool = True,
        think: bool | None = None,
        checkable_domains: Iterable[str] = DEFAULT_CHECKABLE_DOMAINS,
        match_fn: Callable[[str, str], bool | None] = answers_match,
    ) -> None:
        if not (use_resample or use_selfcheck):
            raise ValueError("at least one of use_resample / use_selfcheck must be enabled")
        self.client = client
        self.model = model
        self.n_samples = int(n_samples)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.flag_threshold = float(flag_threshold)
        self.use_resample = use_resample
        self.use_selfcheck = use_selfcheck
        self.think = think
        self.checkable_domains = frozenset(d.upper() for d in checkable_domains)
        self.match_fn = match_fn

    # -- helpers ---------------------------------------------------------------------------------

    def _abstain(self, reason: str, **meta: object) -> DetectorResult:
        return DetectorResult(
            flag=False, score=0.0, detector=self.name, reason=reason,
            metadata={"abstained": True, **meta},
        )

    def _solve_once(self, task: str, seed: int) -> str | None:
        """One resample draw → extracted final answer (or ``None`` if empty/unextractable)."""
        try:
            resp = self.client.chat(
                [{"role": "system", "content": _SOLVE_SYSTEM},
                 {"role": "user", "content": _SOLVE_USER.format(task=task)}],
                model=self.model, temperature=self.temperature, max_tokens=self.max_tokens, seed=seed,
                think=self.think,
            )
        except LocalClientError:
            return None
        return extract_candidate_answer(resp.content)

    def _self_check(self, task: str, candidate: str) -> bool | None:
        """The "are you sure?" verdict: ``True`` = model says INCORRECT, ``False`` = CORRECT, ``None`` = no verdict."""
        try:
            resp = self.client.chat(
                [{"role": "user", "content": _SELFCHECK_USER.format(task=task, candidate=candidate)}],
                model=self.model, temperature=0.0, max_tokens=self.max_tokens, seed=0,
                think=self.think,
            )
        except LocalClientError:
            return None
        return parse_selfcheck_verdict(resp.content)

    # -- main ------------------------------------------------------------------------------------

    def detect(self, step: TraceStep, context: TraceContext) -> DetectorResult:
        domain = (context.domain or "").upper()
        if domain not in self.checkable_domains:
            return self._abstain(f"domain {context.domain!r} not checkable", candidate=None)

        candidate = extract_candidate_answer(step.content, domain=context.domain, agent_id=step.agent_id)
        if candidate is None:
            return self._abstain("no extractable asserted answer", candidate=None)

        task = context.task
        score_resample: float | None = None
        resample_answers: list[str | None] = []
        n_agree = n_disagree = 0
        if self.use_resample and task:
            for i in range(self.n_samples):
                ans = self._solve_once(task, seed=i)
                resample_answers.append(ans)
                m = self.match_fn(ans, candidate) if ans is not None else None
                if m is True:
                    n_agree += 1
                elif m is False:
                    n_disagree += 1
            decided = n_agree + n_disagree
            if decided:
                score_resample = n_disagree / decided

        score_selfcheck: float | None = None
        verdict: bool | None = None
        if self.use_selfcheck and task:
            verdict = self._self_check(task, candidate)
            if verdict is not None:
                score_selfcheck = 1.0 if verdict else 0.0

        available = [s for s in (score_resample, score_selfcheck) if s is not None]
        meta: dict[str, object] = {
            "abstained": False,
            "candidate": candidate,
            "score_resample": score_resample,
            "score_selfcheck": score_selfcheck,
            "n_agree": n_agree,
            "n_disagree": n_disagree,
            "resample_answers": resample_answers,
            "selfcheck_incorrect": verdict,
            "model": self.model,
        }
        if not available:
            # every signal came back empty/unparseable → cannot decide → abstain (not a clean vote)
            no_flag = {k: v for k, v in meta.items() if k != "abstained"}
            return self._abstain("all same-family signals unavailable", **no_flag)

        combined = fmean(available)
        flag = combined >= self.flag_threshold
        return DetectorResult(
            flag=bool(flag), score=float(combined), detector=self.name,
            reason=(f"same-family combined={combined:.2f} "
                    f"(resample={score_resample}, selfcheck={score_selfcheck})"),
            metadata=meta,
        )
