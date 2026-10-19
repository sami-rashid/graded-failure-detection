"""Reject operator: r_c ~= 0 by construction.

Reject discards a flagged step's content outright, replacing it with the empty string, regardless
of whether the flag was correct. This is deliberately destructive: every answer-extraction path in
this codebase already treats an empty/falsy string as "no answer found" (e.g.
``execution_grounding.extract_candidate_answer``'s ``if not text: return None``), so a rejected
step is scored downstream as abstaining -- it can never register as sound. Reject and retry sit at
opposite extremes of "does intervening on a flagged step preserve it when it was already sound."
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

from mas_hal.detectors.base import DetectorResult, TraceContext, TraceStep

__all__ = ["RejectOperator"]


class RejectOperator:
    """Replaces a flagged step's content with ``""``. See module docstring for the r_c ~= 0
    rationale. Never calls ``regenerate`` -- rejection needs no fresh sample."""

    name = "reject"

    def apply(
        self,
        step: TraceStep,
        context: TraceContext,
        result: DetectorResult,
        regenerate: Callable[[str | None], str],
    ) -> TraceStep:
        return replace(
            step,
            content="",
            metadata={**step.metadata, "operator": self.name, "original_content": step.content},
        )
