"""Retry operator ("regenerate"): designed to keep r_c high, via a detector recheck loop.

Retry re-issues the flagged call up to ``max_attempts`` times via the ``regenerate`` primitive
(the exact same prompt/system_prompt/messages/temperature/kwargs -- see
``HookedMAS.call_llm``). Critically, it does **not** just keep the last draw: each redraw is
re-checked against the *same* detector that flagged the original step (composed at construction,
not threaded through ``OperatorProtocol.apply()`` -- that signature stays unchanged), and the loop accepts as soon as a redraw comes back unflagged. Only if all ``max_attempts``
redraws are also flagged does it give up and keep the last one.

This recheck is not optional polish: a version that just kept the last of k *unchecked* draws
would make k inert. Each ``regenerate()`` call is an i.i.d. sample from the same distribution, so
"the 3rd of 3 draws" and "the 1st of 1 draw" have identical marginal distributions -- k can only
matter through a selection step, and the recheck loop is that step.

The recheck candidate reuses ``step.metadata`` unchanged. For a real detector this is inert
(``detectors/base.py``'s protocol deliberately withholds the ground-truth label from detectors).
For ``SyntheticDetector`` specifically, ``detect()`` reads ``metadata["is_faulty"]`` to fabricate
its prescribed grade -- inheriting it here is a documented modeling simplification: the redraw's
true fault status is not re-graded against gold mid-loop (no such hook exists inside the online
harness), so this loop tracks only "does the detector still flag it," not "is it now actually
correct." That is honest, not circular -- an operator's real (r_f, r_c) are measured empirically
against ground truth downstream (scripts/run_p3r_operators.py), which this loop's internal
mechanism makes no attempt to shortcut.

For a fixed-grade detector (eps_c, eps_a) independent across redraws (kappa=0), the probability
the loop finds an unflagged redraw within k tries (``accepted``) has a closed form, starting from
a wrongly-flagged sound step:
    P(accepted) = 1 - eps_a**k
since every one of k independent redraws must again false-alarm for the loop to exhaust. This is
a real, testable property of the *loop's own bookkeeping* (see this file's test for the Monte
Carlo check against a real ``SyntheticDetector``) -- **it is not r_c itself.** r_c is defined
against ground truth, and the operator returns the last draft's content regardless of
whether the loop accepted or exhausted (see below), so the returned content's true soundness
depends on how the underlying model actually resamples, not on whether the detector's own opinion
happened to flip. A detector that flagged at random would still drive this exact P(accepted)
formula while telling you nothing about whether the content it approved is any good.

On exhaustion (``accepted=False``), the operator does not fall back to reject or to the original
content -- it returns the last redraw exactly as if the detector had approved it. Worth being
explicit about, since it is symmetric in a way that could surprise: for a wrongly-flagged sound
step, the rare eps_a**k tail where every redraw is again false-alarmed still lets its (actually
sound) content through unharmed -- retry never destroys a sound step regardless of the detector's
persistence. For a correctly-flagged faulty step that stays faulty across all k redraws, that same
unconditional pass-through means the last (still-faulty) attempt propagates downstream unchanged
from what no intervention at all would have produced -- retry has no "give up safely" mode; a
budget-exhausted step is exactly as exposed as an undetected one.

Usage: pass the *same* detector object used as ``mas.detector`` into this operator's constructor::

    detector = SyntheticDetector(eps_c=0.2, eps_a=0.1, kappa=0.0)
    mas.detector = detector
    mas.operator = RetryOperator(detector, max_attempts=3)
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

from mas_hal.detectors.base import DetectorProtocol, DetectorResult, TraceContext, TraceStep

__all__ = ["RetryOperator"]


class RetryOperator:
    """Regenerates a flagged step up to ``max_attempts`` times, rechecking each redraw against
    ``detector`` and accepting the first one that comes back unflagged (else keeps the last).

    Args:
        detector: The same detector instance that flagged the original step -- used to recheck
            each redraw. See module docstring for why this is composed here rather than passed
            through ``OperatorProtocol.apply()``.
        max_attempts: Number of ``regenerate()`` calls per flagged step, >= 1 (3 in all
            experiments).
    """

    name = "retry"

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
        accepted = False
        attempts_used = 0
        for _ in range(self.max_attempts):
            content = regenerate()
            attempts_used += 1
            candidate = replace(step, content=content)
            if not self.detector.detect(candidate, context).flag:
                accepted = True
                break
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
