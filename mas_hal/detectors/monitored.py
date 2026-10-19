"""Placement wrapper: a detector that only watches a chosen set of messages.

``HookedMAS`` asks its one detector about every call. To test *where* a detector should sit
(final-only vs interior-only monitoring), this wrapper passes the inner detector's verdict through
for messages the rule monitors and returns "not flagged" for all others.

The inner detector is asked about every message regardless, so its random stream advances once
per message exactly as in a monitor-all run of the same seed. Draws stay aligned message by message
until the first flag that the rule suppresses (a suppressed flag triggers no operator rechecks, so
later draws shift); pairing across rules is therefore by task and seed.

The operator must be built with this wrapper (not the inner detector), so its rechecks of a
monitored message go through the same rule.
"""

from __future__ import annotations

from mas_hal.detectors.base import DetectorResult, TraceContext, TraceStep

__all__ = ["MonitoredDetector"]


class MonitoredDetector:
    """Wraps ``inner``; flags only steps for which ``monitors(agent_id, round_index)`` is true."""

    def __init__(self, inner, monitors) -> None:
        self.inner = inner
        self.monitors = monitors
        self.name = f"monitored({inner.name})"

    def detect(self, step: TraceStep, context: TraceContext) -> DetectorResult:
        result = self.inner.detect(step, context)
        if self.monitors(step.agent_id, step.round_index):
            return result
        return DetectorResult(flag=False, score=0.0, detector=self.name)
