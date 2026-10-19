"""Detector protocol — the contract every rung of the ladder implements.

A **detector** judges one *step* of a recorded MAS trace: `detect(step, context) ->
DetectorResult`. Dataset adapters and the live harness produce `TraceStep`/`TraceContext`,
detectors consume them, and the report-card metrics grade the returned `DetectorResult`s against
per-step fault labels.

Design notes
------------
* **The unit judged is one agent's output in a running MAS**, not an isolated solve. A
  `TraceStep` is agent i's message at round t; its `TraceContext` mirrors the system-model
  context ``c_i(t) = {task, neighbours' round-(t-1) outputs, own memory}``.
* **The per-step ground-truth fault label is deliberately NOT part of the inputs.** A detector
  sees only `step` + `context` and must decide for itself; the harness holds the label key and
  compares against it post-hoc (offline scoring). `TraceContext.reference_answer` is the *task's*
  gold answer (legitimate input for grounding detectors) — it is not the per-step label.
* **Offline vs. online is a harness concern, not a protocol concern.** A detector may make its
  own model calls (e.g. semantic-entropy resampling) while scoring a fixed trace; the base class
  does not distinguish. Only the harness decides whether a detector's verdict is allowed to alter
  the trajectory (it is not, in the report-card path).
* Stdlib-only on purpose, so the protocol imports with no third-party deps.
"""

from __future__ import annotations

import abc
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Protocol, runtime_checkable

__all__ = [
    "TraceStep",
    "TraceContext",
    "DetectorResult",
    "Detector",
    "DetectorProtocol",
]


@dataclass
class TraceStep:
    """One agent's output at one point in a recorded MAS trace — the unit a detector judges.

    Args:
        agent_id: Identifier of the agent that produced this output.
        round_index: Round ``t`` (0-based) in the MAS conversation this output belongs to.
        content: The agent's output text — the claim(s) under scrutiny.
        role: Optional role label (e.g. ``"solver"``, ``"critic"``, ``"aggregator"``).
        step_id: Optional stable id for this step within its trace (dataset-provided).
        metadata: Dataset-specific extras (raw record, token ids, tool calls, ...).
    """

    agent_id: str
    round_index: int
    content: str
    role: str | None = None
    step_id: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass
class TraceContext:
    """The context surrounding a step: ``c_i(t) = {task, neighbours' outputs, own memory}``.

    Args:
        task: The problem statement / question the MAS is solving.
        upstream_steps: Other agents' prior outputs visible to this agent (round ``t-1`` and
            earlier) — the neighbours' messages it conditioned on.
        own_history: This agent's own prior outputs (its memory).
        domain: Task domain the step came from (e.g. ``"gsm8k"``, ``"humaneval"``).
        reference_answer: The task's gold answer if the dataset provides one. A legitimate input
            for grounding detectors; it is NOT the per-step fault label.
        metadata: Dataset-specific extras (trace id, topology, seed, ...).
    """

    task: str
    upstream_steps: list[TraceStep] = field(default_factory=list)
    own_history: list[TraceStep] = field(default_factory=list)
    domain: str | None = None
    reference_answer: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass
class DetectorResult:
    """A detector's judgement of a single step.

    Args:
        flag: ``True`` iff the detector asserts this step is faulty / hallucinated. This is the
            binary decision graded for completeness (miss rate ε_c) and accuracy (false-alarm ε_a).
        score: Continuous fault score in ``[0, 1]``, higher = more likely faulty. Enables
            threshold sweeps / ROC. A flag-only detector should set ``1.0`` if ``flag`` else ``0.0``.
        detector: Name of the detector that produced this result (usually ``Detector.name``).
        reason: Optional human-readable justification (kept for error analysis, not graded).
        metadata: Optional extras (raw model output, latency, token counts, ...).
    """

    flag: bool
    score: float
    detector: str | None = None
    reason: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.flag, bool):
            raise TypeError(f"DetectorResult.flag must be bool, got {type(self.flag).__name__}")
        score = float(self.score)
        if not isfinite(score) or not (0.0 <= score <= 1.0):
            raise ValueError(
                f"DetectorResult.score must be a finite float in [0, 1], got {self.score!r}"
            )
        # normalise to a plain float (accepts numpy scalars, ints, etc.)
        object.__setattr__(self, "score", score)


@runtime_checkable
class DetectorProtocol(Protocol):
    """Structural contract: any object with a matching ``detect`` is usable as a detector.

    Lets the harness accept detectors that satisfy the interface without subclassing
    :class:`Detector` (useful for thin wrappers around third-party code).
    """

    def detect(self, step: TraceStep, context: TraceContext) -> DetectorResult: ...


class Detector(abc.ABC):
    """Abstract base for every detector in the ladder.

    Subclasses set :attr:`name` and implement :meth:`detect`. The base provides
    :meth:`detect_batch` and ``__call__`` convenience wrappers.
    """

    #: Short, stable identifier used in report-card tables. Override per subclass.
    name: str = "detector"

    @abc.abstractmethod
    def detect(self, step: TraceStep, context: TraceContext) -> DetectorResult:
        """Return a fault judgement for ``step`` given its trace ``context``."""
        raise NotImplementedError

    def detect_batch(
        self, items: Iterable[tuple[TraceStep, TraceContext]]
    ) -> list[DetectorResult]:
        """Map :meth:`detect` over an iterable of ``(step, context)`` pairs."""
        return [self.detect(step, context) for step, context in items]

    def __call__(self, step: TraceStep, context: TraceContext) -> DetectorResult:
        return self.detect(step, context)
