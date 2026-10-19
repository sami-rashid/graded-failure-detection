"""Synthetic detector at prescribed (eps_c, eps_a, kappa).

Not a real classifier: a programmable stand-in that fabricates flag decisions at an exactly
prescribed grade, used to sweep the (eps_c, eps_a) plane and to dial kappa 0->1 at a fixed nominal
grade. It reuses Proposition 3's latent-shared-blind-spot machinery (``mas_hal/sim/theory.py``)
rather than a second correlation model.

Two independent mechanisms:

* **``detect()`` realizes (eps_c, eps_a) directly.** Given the step's ground-truth fault label
  (read from ``step.metadata["is_faulty"]`` -- the one place a synthetic stand-in is allowed to
  see the label base.py otherwise withholds from real detectors, since fabricating a prescribed
  grade is its job), it draws ``miss ~ Bernoulli(eps_c)`` on faulty steps and
  ``false_alarm ~ Bernoulli(eps_a)`` on sound ones. This alone exactly recovers the prescribed
  grade, for any kappa, with no coupling at all.

* **``own_solve_error()`` realizes kappa**, separately, as an auxiliary "detector's own
  independent solve-error" stream -- the same quantity ``mas_hal/metrics/report_card.py``'s
  ``kappa()`` expects for a *real* detector (a cross-family judge solving the task itself,
  scored against gold, independently of the agent). It is deliberately NOT derived from
  ``detect()``'s flag/miss decisions: tying the two together (e.g. ``flag = agent_error XOR
  detector_error``) over-determines the system once (eps_c, eps_a, and the population's fault
  prevalence pi) are all fixed -- report_card.py's own docstring names exactly this confound
  ("a detector that flags at random would still score kappa ~= 0.37, double-counting its miss
  rate"). Untangling that requires a second, separately-drawn stream.

  The construction is the latent-B copula: flip ``B ~ Bernoulli(kappa)`` per message; if B=1,
  copy the agent's own error exactly (kappa=1 collapses to self-detection: the detector's error
  pattern IS the agent's); if B=0, draw a fresh error independent of the agent at the
  population's own fault prevalence pi (kappa=0: the detector fails independently of the agents
  it checks). Matching the fresh branch's rate to pi (the agent stream's own marginal) makes the
  Pearson/phi correlation between the two streams equal exactly kappa in expectation, so valid
  joints come by construction with no Frechet-bound search.
"""

from __future__ import annotations

import numpy as np

from mas_hal.detectors.base import Detector, DetectorResult, TraceContext, TraceStep

__all__ = ["SyntheticDetector"]


class SyntheticDetector(Detector):
    """Fabricates a flag at exactly the prescribed grade; see module docstring for kappa.

    Args:
        eps_c: Prescribed miss rate -- P(no flag | step is faulty). In ``[0, 1]``.
        eps_a: Prescribed false-alarm rate -- P(flag | step is sound). In ``[0, 1]``.
        kappa: Prescribed detector-agent correlation, realized by :meth:`own_solve_error` (not
            by ``detect()`` itself -- see module docstring). In ``[0, 1]``.
        seed: Seeds this instance's own RNG, independent of any other randomness in the run.
    """

    name = "synthetic"

    def __init__(self, eps_c: float, eps_a: float, kappa: float, seed: int = 0) -> None:
        for label, value in (("eps_c", eps_c), ("eps_a", eps_a), ("kappa", kappa)):
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{label} must be in [0, 1], got {value!r}")
        self.eps_c = eps_c
        self.eps_a = eps_a
        self.kappa = kappa
        self._rng = np.random.default_rng(seed)

    def detect(self, step: TraceStep, context: TraceContext) -> DetectorResult:
        if "is_faulty" not in step.metadata:
            raise KeyError(
                "SyntheticDetector requires step.metadata['is_faulty'] (bool ground truth) -- "
                "it fabricates a prescribed grade, it has no detection mechanism of its own"
            )
        is_faulty = bool(step.metadata["is_faulty"])
        if is_faulty:
            missed = self._rng.random() < self.eps_c
            flag = not missed
        else:
            flag = bool(self._rng.random() < self.eps_a)
        flag = bool(flag)
        return DetectorResult(flag=flag, score=1.0 if flag else 0.0, detector=self.name)

    def own_solve_error(
        self, agent_error, fault_prevalence: float | None = None
    ) -> np.ndarray:
        """Auxiliary "detector's own independent solve-error" stream, correlated with
        ``agent_error`` at exactly this instance's ``kappa`` (in expectation) -- see module
        docstring for the copy-or-fresh latent-B construction and its exact-phi derivation.

        Args:
            agent_error: Aligned bool/0-1 array, one entry per message: did the agent err.
            fault_prevalence: The population's true P(agent_error=1) (pi). Passing the known
                generative pi (rather than leaving it to default) gives an exact expected
                correlation; the empirical mean of ``agent_error`` is a reasonable fallback for
                real (non-synthetic) error streams where pi is only ever a sample estimate.
        """
        agent_error = np.asarray(agent_error, dtype=bool)
        pi = float(agent_error.mean()) if fault_prevalence is None else float(fault_prevalence)
        copy = self._rng.random(agent_error.shape) < self.kappa
        fresh = self._rng.random(agent_error.shape) < pi
        return np.where(copy, agent_error, fresh)
