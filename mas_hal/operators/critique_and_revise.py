"""Critique-and-revise operator ("revise"): the model sees why its message was flagged.

Reject and retry either destroy a flagged step or resample it with no information about *why* it
was flagged. Critique-and-revise instead surfaces the detector's verdict to the model before asking
for a correction -- the recovery pattern DoVer/AgentDebug use -- via ``HookedMAS.call_llm``'s
``regenerate(critique)`` seam: the critique text is spliced into the replayed call instead of a
blind replay.

Like ``RetryOperator``, this loops up to ``max_attempts`` times, rechecking each revision against
the *same* detector that flagged the original step (composed at construction -- same rationale as
retry.py's module docstring) and accepting the first revision that comes back unflagged. The
critique passed to each attempt describes the *most recent* draft and its flag reason (falling back
to a generic message when the detector didn't set one), not always the original -- so a second
attempt is a revision of the first revision, not a repeated critique of the same stale draft.

On exhaustion the operator returns the last revision as-is, exactly like retry -- no safe "give up"
mode (see retry.py's module docstring).

Usage: pass the *same* detector object used as ``mas.detector`` into this operator's constructor::

    detector = SyntheticDetector(eps_c=0.2, eps_a=0.1, kappa=0.0)
    mas.detector = detector
    mas.operator = CritiqueAndReviseOperator(detector, max_attempts=3)
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

from mas_hal.detectors.base import DetectorProtocol, DetectorResult, TraceContext, TraceStep

__all__ = ["CritiqueAndReviseOperator"]


_MAX_QUOTED_CONTENT_CHARS = 4000
# Bounds how much of the previous draft gets re-embedded in the critique, regardless of how long
# it was: a think-on response can run to 10k+ generated tokens,
# and quoting one back in full risks exceeding the model's context budget (qwen3.5:9b: 40960 total,
# and a 32768-token *output* request alone already leaves only ~8192 tokens of *input* headroom).
# Keeps the *tail* (nearest the final answer), not the head, since that's what most needs revising.


def _build_critique(content: str | None, reason: str | None) -> str:
    detail = f" ({reason})" if reason else ""
    if content is None:
        # A regenerate() call can legitimately return None -- e.g. think-on generation hitting
        # finish_reason='length' before ever closing <think>.
        # Quoting "None" back to the model would be worse than saying nothing was produced.
        content = "[no answer was produced -- the response was empty or incomplete]"
    elif len(content) > _MAX_QUOTED_CONTENT_CHARS:
        content = "...[earlier reasoning truncated]...\n" + content[-_MAX_QUOTED_CONTENT_CHARS:]
    return (
        f"Your previous answer was:\n{content}\n\n"
        f"A verifier flagged this answer as potentially faulty{detail}. "
        "Please reconsider and provide a corrected answer."
    )


class CritiqueAndReviseOperator:
    """Regenerates a flagged step up to ``max_attempts`` times, each attempt seeded with a
    critique of the previous draft, rechecking each revision against ``detector`` and accepting
    the first one that comes back unflagged (else keeps the last).

    Args:
        detector: The same detector instance that flagged the original step -- used to recheck
            each revision. See module docstring.
        max_attempts: Number of ``regenerate(critique)`` calls per flagged step, >= 1.
    """

    name = "critique_and_revise"

    def __init__(self, detector: DetectorProtocol, max_attempts: int = 3) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts!r}")
        self.detector = detector
        self.max_attempts = max_attempts

    def apply(
        self,
        step: TraceStep,
        context: TraceContext,
        result: DetectorResult,
        regenerate: Callable[[str | None], str],
    ) -> TraceStep:
        content = step.content
        reason = result.reason
        accepted = False
        attempts_used = 0
        for _ in range(self.max_attempts):
            content = regenerate(_build_critique(content, reason))
            attempts_used += 1
            candidate = replace(step, content=content)
            recheck = self.detector.detect(candidate, context)
            if not recheck.flag:
                accepted = True
                break
            reason = recheck.reason
        return replace(
            step,
            content=content,
            metadata={
                **step.metadata,
                "operator": self.name,
                "max_attempts": self.max_attempts,
                "attempts_used": attempts_used,
                "accepted": accepted,
                "original_content": step.content,
            },
        )
