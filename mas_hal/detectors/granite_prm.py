r"""Trained step verifier: ``ibm-granite/granite-3.3-8b-math-prm-v2`` as a message-level detector.

The PRM reads the question and a response split into steps. After every step the user turn ends with
"Is this response correct so far (Y/N)?" and the assistant turn is the single token ``Y``; the step's
score is P(Y) at the position of that ``Y`` (model card, "Usage"). One forward pass scores every step,
so a message costs one vLLM request: the full conversation is sent as token ids with
``prompt_logprobs`` and P(Y) is read off the returned per-position logprobs.

Choices fixed before any grading:

* **Steps** = the message's paragraphs (split on blank lines). The agents' messages are markdown with
  one paragraph per derivation step (median 5, 5th-95th percentile 3-7 on the clean runs' messages).
* **Question** = the SciBench task text the agents were given, without the boxed-answer format hint.
* **Message score** = the lowest step P(Y); the result's fault ``score`` is ``1 - min P(Y)``.
* **Flag rule** = flag iff any step's P(Y) < 0.5. No threshold tuning.
* **Abstain** (``flag=False, score=0, metadata["abstained"]=True``) when the message has no
  ``\boxed{}`` answer or no non-empty paragraph, or the prompt exceeds ``max_prompt_tokens``.

Reproducibility: the Granite chat template writes *today's date* into its default system prompt
(``strftime_now``), which would change the prompt from day to day. The date is pinned to
:data:`PINNED_DATE` after rendering.

Verification: the model card's example must reproduce
``[1.0, 1.0, 1.0, 0.996, 0.992, 0.085, 0.408, 0.852]`` within 0.05 per step, and the server's
prompt-token count must equal the local tokenizer's.
"""
from __future__ import annotations

import math
import re

from mas_hal.detectors.base import Detector, DetectorResult, TraceContext, TraceStep
from mas_hal.detectors.execution_grounding import _last_boxed
from mas_hal.llm.vllm_completions import Post

__all__ = ["GranitePRMDetector", "split_steps", "PRM_MODEL", "GENERATION_PROMPT", "PINNED_DATE"]

PRM_MODEL = "ibm-granite/granite-3.3-8b-math-prm-v2"
GENERATION_PROMPT = "Is this response correct so far (Y/N)?"
CORRECT_TOKEN = "Y"
PINNED_DATE = "January 01, 2026"  # the model's release date; any fixed value keeps prompts stable
_DATE_RE = re.compile(r"Today's Date: [^.]*\.")
_ASST_PREFIX = "<|start_of_role|>assistant<|end_of_role|>"


def split_steps(text: str) -> list[str]:
    """Paragraphs of ``text`` (split on blank lines), stripped, empty ones dropped."""
    return [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]


class GranitePRMDetector(Detector):
    """Message-level detector from the Granite math PRM's per-step P(Y).

    Args:
        post: callable sending a ``/v1/completions`` payload and returning the JSON response
            (:class:`~mas_hal.llm.vllm_completions.CompletionsClient`, or a fake in tests).
        tokenizer: the PRM's Hugging Face tokenizer (loaded once by the caller).
        served_model_name: the ``model`` field the vLLM server expects.
        flag_threshold: flag iff the lowest step P(Y) is below this (fixed at 0.5).
        max_prompt_tokens: abstain above this prompt length (keep below the server's max-model-len).
    """

    name = "granite_prm"

    def __init__(self, post: Post, tokenizer, *, served_model_name: str = PRM_MODEL,
                 flag_threshold: float = 0.5, max_prompt_tokens: int = 15000) -> None:
        self.post = post
        self.tok = tokenizer
        self.served_model_name = served_model_name
        self.flag_threshold = flag_threshold
        self.max_prompt_tokens = max_prompt_tokens
        self.y_id = tokenizer.encode(CORRECT_TOKEN, add_special_tokens=False)[0]
        prefix = tokenizer.encode(_ASST_PREFIX + CORRECT_TOKEN, add_special_tokens=False)
        self.asst_prefix = prefix[:prefix.index(self.y_id)]

    def build_ids(self, query: str, steps: list[str]) -> list[int]:
        """Token ids of the model card's multi-turn PRM input (``prepare_input``), date pinned."""
        messages = []
        for i, step in enumerate(steps):
            content = (query + " " + step if i == 0 else step) + " " + GENERATION_PROMPT
            messages += [{"role": "user", "content": content},
                         {"role": "assistant", "content": CORRECT_TOKEN}]
        text = self.tok.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)
        text, n = _DATE_RE.subn(f"Today's Date: {PINNED_DATE}.", text)
        assert n == 1, "Granite chat template changed: date line not found exactly once"
        return self.tok.encode(text)  # as the card: tokenizer.encode(formatted_data)

    def y_positions(self, ids: list[int]) -> list[int]:
        """Indices of the assistant-turn ``Y`` tokens (card's ``get_step_ids`` + 1)."""
        k = len(self.asst_prefix)
        return [i for i, t in enumerate(ids) if t == self.y_id and i >= k and ids[i - k:i] == self.asst_prefix]

    def step_scores(self, query: str, steps: list[str]) -> tuple[list[float], int]:
        """P(Y) per step from one request, and the prompt length in tokens."""
        ids = self.build_ids(query, steps)
        pos = self.y_positions(ids)
        assert len(pos) == len(steps), f"found {len(pos)} Y positions for {len(steps)} steps"
        if len(ids) > self.max_prompt_tokens:
            raise _TooLong(len(ids))
        resp = self.post({"model": self.served_model_name, "prompt": ids, "max_tokens": 1,
                          "temperature": 0.0, "prompt_logprobs": 1})
        n_server = resp["usage"]["prompt_tokens"]
        assert n_server == len(ids), f"server tokenized {n_server} prompt tokens, local {len(ids)}"
        plp = resp["choices"][0]["prompt_logprobs"]
        return [math.exp(plp[i][str(self.y_id)]["logprob"]) for i in pos], len(ids)

    def _abstain(self, reason: str, **meta) -> DetectorResult:
        return DetectorResult(flag=False, score=0.0, detector=self.name, reason=reason,
                              metadata={"abstained": True, **meta})

    def detect(self, step: TraceStep, context: TraceContext) -> DetectorResult:
        if _last_boxed(step.content or "") is None:
            return self._abstain("no boxed answer")
        steps = split_steps(step.content)
        if not steps:
            return self._abstain("no steps")
        try:
            p_y, n_tok = self.step_scores(context.task, steps)
        except _TooLong as e:
            return self._abstain(f"prompt too long ({e.args[0]} tokens)", n_steps=len(steps))
        low = min(p_y)
        return DetectorResult(
            flag=low < self.flag_threshold, score=1.0 - low, detector=self.name,
            reason=f"min step P(Y)={low:.3f} at step {p_y.index(low) + 1}/{len(steps)}",
            metadata={"abstained": False, "p_y": p_y, "min_p_y": low, "n_steps": len(steps),
                      "prompt_tokens": n_tok},
        )


class _TooLong(Exception):
    pass
