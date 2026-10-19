"""Report-card metrics — how every detector on the ladder is graded.

Given per-step ground-truth fault labels and a detector's per-step flags, this computes the
grading quantities from the Chandra-Toueg reframing, each with a confidence interval:

* **ε_c — miss rate** (completeness deficit): fraction of *faulty* steps the detector fails to
  flag, ``P(flag=0 | faulty=1) = FN / (FN + TP)``. Completeness = ``1 − ε_c``. Wilson CI.
* **ε_a — false-alarm rate** (accuracy deficit): fraction of *clean* steps the detector wrongly
  flags, ``P(flag=1 | faulty=0) = FP / (FP + TN)``. Accuracy = ``1 − ε_a``. Wilson CI.
* **κ — detector–agent error correlation**: the phi (Pearson) correlation between **two
  independently-measured binary error streams** — the monitored agent-model's solve-errors and the
  detector-model's solve-errors, each scored against gold. This is the detector–agent analogue of
  the fault-coupling coefficient in the concept note (``P[both] = P[i]P[j] + κ·√(Var·Var)``).
  Crucially κ is a *separate axis* from ε_c: identical error streams (self-detection, the detector
  IS the agent) → κ = 1, recovering the self-detection floor (Target 1), exactly as Target 4
  requires ``ε_c^eff(κ=1)`` to hit that floor; two independent models → κ ≈ 0; same-family models
  land in between. Bootstrap CI.

  **Why not just ``corr(is_faulty, flag≠is_faulty)``?** Because that error stream is built *from*
  the label, so it is mechanically correlated with it: a detector that flags at random (no shared
  blind spot at all) would still score κ ≈ 0.37, double-counting its miss rate. κ must be measured
  from two error streams where neither is defined in terms of the other; this module provides the
  estimator + CIs.

Depends on numpy (+ scipy only for uncommon confidence levels) — both in environment.yml. Run tests
with the project env: ``conda run -n mas_hal python -m pytest``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isnan, sqrt

import numpy as np

__all__ = [
    "Estimate",
    "ReportCard",
    "wilson_interval",
    "phi_coefficient",
    "miss_rate",
    "false_alarm_rate",
    "kappa",
    "grade",
]

# Pre-computed two-sided normal quantiles for the common confidence levels, so the usual path
# needs numpy only. Uncommon levels fall back to scipy (in environment.yml).
_Z = {
    0.80: 1.2815515594457831,
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
    0.99: 2.5758293035489004,
}


def _z_for(confidence: float) -> float:
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
    if confidence in _Z:
        return _Z[confidence]
    from scipy.stats import norm  # lazy: only for non-standard confidence levels

    return float(norm.ppf(1.0 - (1.0 - confidence) / 2.0))


@dataclass
class Estimate:
    """A point estimate with a confidence interval and the sample size behind it."""

    value: float
    lo: float
    hi: float
    n: int
    confidence: float
    method: str  # "wilson" | "bootstrap"

    def __repr__(self) -> str:  # compact, table-friendly
        if isnan(self.value):
            return f"Estimate(nan, n={self.n})"
        return (
            f"Estimate({self.value:.4f} [{self.lo:.4f}, {self.hi:.4f}], "
            f"n={self.n}, {int(self.confidence * 100)}% {self.method})"
        )


@dataclass
class ReportCard:
    """The graded scorecard for one detector on one corpus (or slice).

    ``kappa`` is ``nan`` unless :func:`grade` was given the paired error streams; a lone
    detector graded on (labels, flags) has a well-defined ε_c / ε_a but no κ.
    """

    epsilon_c: Estimate  # miss rate
    epsilon_a: Estimate  # false-alarm rate
    kappa: Estimate  # detector–agent error correlation (nan if not supplied)
    n_faulty: int
    n_clean: int
    detector: str | None = None

    @property
    def completeness(self) -> float:
        """1 − ε_c (recall on faulty steps)."""
        return float("nan") if isnan(self.epsilon_c.value) else 1.0 - self.epsilon_c.value

    @property
    def accuracy(self) -> float:
        """1 − ε_a (1 − false-positive rate)."""
        return float("nan") if isnan(self.epsilon_a.value) else 1.0 - self.epsilon_a.value

    def to_dict(self) -> dict:
        d = {
            "detector": self.detector,
            "n_faulty": self.n_faulty,
            "n_clean": self.n_clean,
            "completeness": self.completeness,
            "accuracy": self.accuracy,
        }
        for key in ("epsilon_c", "epsilon_a", "kappa"):
            d[key] = asdict(getattr(self, key))
        return d


def _as_binary(arr, name: str) -> np.ndarray:
    """Coerce a sequence of bools/{0,1} into an int8 array, validating contents."""
    a = np.asarray(arr)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} is empty")
    if a.dtype == bool:
        return a.astype(np.int8)
    if not np.issubdtype(a.dtype, np.number):
        raise ValueError(f"{name} must be numeric 0/1 or bool, got dtype {a.dtype}")
    # check membership on the ORIGINAL values (before any truncating cast) so 0.5 is rejected
    if not bool(np.all(np.isin(a, (0, 1)))):
        found = sorted(set(np.unique(a).tolist()))
        raise ValueError(f"{name} must contain only 0/1 (or bools), found {found}")
    return a.astype(np.int8)


def _check_pair(a: np.ndarray, b: np.ndarray, na: str, nb: str) -> None:
    if a.size != b.size:
        raise ValueError(f"{na} and {nb} must match in length, got {a.size} and {b.size}")


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float, float]:
    """Wilson score interval for a binomial proportion.

    Returns ``(p_hat, lo, hi)`` with the interval clipped to ``[0, 1]``. If ``n == 0`` the
    proportion is undefined and ``(nan, nan, nan)`` is returned.
    """
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"require 0 <= successes <= n, got successes={successes}, n={n}")
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    z = _z_for(confidence)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (p, max(0.0, center - half), min(1.0, center + half))


def phi_coefficient(a, b) -> float:
    """Phi (Pearson correlation for two binary variables). ``nan`` if either has zero variance."""
    x = _as_binary(a, "a").astype(np.float64)
    y = _as_binary(b, "b").astype(np.float64)
    _check_pair(x, y, "a", "b")
    if x.std() == 0.0 or y.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def miss_rate(labels, flags, confidence: float = 0.95) -> Estimate:
    """ε_c: among faulty steps (label==1), fraction the detector missed (flag==0)."""
    y = _as_binary(labels, "labels")
    f = _as_binary(flags, "flags")
    _check_pair(y, f, "labels", "flags")
    faulty = y == 1
    n = int(faulty.sum())
    missed = int(((f == 0) & faulty).sum())
    p, lo, hi = wilson_interval(missed, n, confidence)
    return Estimate(p, lo, hi, n, confidence, "wilson")


def false_alarm_rate(labels, flags, confidence: float = 0.95) -> Estimate:
    """ε_a: among clean steps (label==0), fraction the detector wrongly flagged (flag==1)."""
    y = _as_binary(labels, "labels")
    f = _as_binary(flags, "flags")
    _check_pair(y, f, "labels", "flags")
    clean = y == 0
    n = int(clean.sum())
    false_pos = int(((f == 1) & clean).sum())
    p, lo, hi = wilson_interval(false_pos, n, confidence)
    return Estimate(p, lo, hi, n, confidence, "wilson")


def kappa(
    error_a,
    error_b,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
) -> Estimate:
    """κ: phi correlation between two aligned binary ERROR streams (1 = erred), + bootstrap CI.

    ``error_a`` is the monitored agent-model's error stream and ``error_b`` the detector-model's,
    each scored independently against ground truth (neither defined in terms of the other). This is
    the fault-coupling coefficient of the concept note. Identical streams (self-detection) → κ = 1;
    independent models → κ ≈ 0; anti-correlated → negative.

    Degenerate inputs: if either stream has zero variance the correlation is undefined → ``nan``.
    """
    a = _as_binary(error_a, "error_a")
    b = _as_binary(error_b, "error_b")
    _check_pair(a, b, "error_a", "error_b")
    n = int(a.size)

    if a.std() == 0.0 or b.std() == 0.0:
        return Estimate(float("nan"), float("nan"), float("nan"), n, confidence, "bootstrap")

    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    point = float(np.corrcoef(af, bf)[0, 1])

    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    valid = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xs = af[idx]
        ys = bf[idx]
        if xs.std() == 0.0 or ys.std() == 0.0:
            continue  # degenerate resample — skip
        boot[valid] = np.corrcoef(xs, ys)[0, 1]
        valid += 1

    if valid == 0:
        return Estimate(point, point, point, n, confidence, "bootstrap")
    alpha = 1.0 - confidence
    lo, hi = np.percentile(boot[:valid], [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Estimate(point, float(lo), float(hi), n, confidence, "bootstrap")


def grade(
    labels,
    flags,
    *,
    agent_error=None,
    detector_error=None,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
    detector: str | None = None,
) -> ReportCard:
    """Compute the full report card (ε_c, ε_a, and κ if error streams are supplied) for one detector.

    ε_c / ε_a come from ``(labels, flags)``. κ is computed only when both ``agent_error`` and
    ``detector_error`` are given; otherwise κ is
    ``nan`` — a lone detector graded on labels has no independent second error stream to correlate.
    """
    y = _as_binary(labels, "labels")
    f = _as_binary(flags, "flags")
    _check_pair(y, f, "labels", "flags")

    if (agent_error is None) != (detector_error is None):
        raise ValueError("agent_error and detector_error must be supplied together (or neither)")

    if agent_error is not None:
        k = kappa(agent_error, detector_error, confidence, n_boot, seed)
    else:
        k = Estimate(float("nan"), float("nan"), float("nan"), 0, confidence, "bootstrap")

    return ReportCard(
        epsilon_c=miss_rate(y, f, confidence),
        epsilon_a=false_alarm_rate(y, f, confidence),
        kappa=k,
        n_faulty=int((y == 1).sum()),
        n_clean=int((y == 0).sum()),
        detector=detector,
    )
