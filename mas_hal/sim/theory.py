"""Closed forms of Propositions 1, 2a, 2b and 3.

Every closed form here has a matching Monte-Carlo simulator of the *same* generative process in
tests/test_theory.py, which checks the closed form against simulation within CI.

Unit throughout is the message (one agent's output in one round). A node is
"unsound" if its message is faulty after whatever detector+operator intervention was applied to
it (identical to "sound" = not faulty).

------------------------------------------------------------------------------------------------
Proposition 1 (per-node containment gain)
------------------------------------------------------------------------------------------------
One node, fault prob pi, detector graded (eps_c, eps_a), operator (r_f, r_c). Without a detector
the node is sound w.p. (1-pi). With detector+operator:
    P(sound | with) = pi*(1-eps_c)*r_f + (1-pi)*[1 - eps_a*(1-r_c)]
      - pi*(1-eps_c)*r_f            : faulty, caught (prob 1-eps_c), repaired (prob r_f)
      - (1-pi)*(1-eps_a)            : sound, not flagged
      - (1-pi)*eps_a*r_c            : sound, flagged, preserved anyway
Delta = P(sound|with) - P(sound|without) reduces algebraically to the two-term form below.

------------------------------------------------------------------------------------------------
Proposition 2a (network law)
------------------------------------------------------------------------------------------------
rho(v) = P(node v unsound after detector+operator) = 1 - P(sound|with) from Prop 1. Treat node
outcomes as independent and let each unsound node "reach" (corrupt) the final answer independently
with probability q(v) (its measured reach). Then:
    exact:        P(final wrong) = 1 - prod_v (1 - rho(v)*q(v))
    union bound:  P(final wrong) <= sum_v rho(v)*q(v)                          (Boole's inequality)
rho is affine in eps_c (slope pi*r_f > 0), so solving the union bound for eps_c under a uniform
deployment (pi, eps_a, r_f, r_c) and a target sum_v q(v) = Q gives a closed-form admissible ceiling
that *shrinks* as Q grows -- "denser communication demands a stronger detector," no spectral
radius involved.

------------------------------------------------------------------------------------------------
Proposition 2b (placement law)
------------------------------------------------------------------------------------------------
Full-DAG cascade: a node's pre-intervention state is unsound if it originates a fault (prob pi) OR
inherits unsoundness from any predecessor, each inheritance edge firing independently with
propagation probability p_prop (this is what makes q(v) a genuine measured probability rather than
a 0/1 structural fact). Monitored nodes then get Prop 1's local detector+operator process applied
to that pre-intervention state. When two source nodes share a downstream node, monitoring the
shared node cuts off both paths at once -- so the marginal gain of monitoring one source is smaller
once the shared node is already monitored than when it isn't. That diminishing-returns pattern is
submodularity; it has no Chandra-Toueg analogue because CT has no notion of graph placement at all.

------------------------------------------------------------------------------------------------
Proposition 3 (correlation degradation)
------------------------------------------------------------------------------------------------
Latent shared-blind-spot variable B ~ Bernoulli(kappa'). Conditional on B=b: fault prob p_b, and
(only relevant when faulty) detector miss prob m_b. Then eps_c^eff = P(miss | fault) works out to
the ratio below by Bayes. Requires m1 >= m0 (the blind spot is where detector and agent share a
failure mode) for eps_c^eff to be nondecreasing in kappa'; at kappa'=1 it collapses to m1, the
self-detection floor.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

__all__ = [
    "prop1_delta",
    "prop1_threshold_ratio",
    "residual_corruption",
    "simulate_node",
    "prop2a_union_bound",
    "prop2a_exact",
    "prop2a_admissible_eps_c",
    "simulate_independent_reach",
    "simulate_cascade",
    "measure_reach",
    "prop3_eps_c_eff",
    "simulate_prop3",
]


# ==================================================================================================
# Proposition 1 -- per-node containment gain
# ==================================================================================================

def prop1_delta(pi: float, eps_c: float, eps_a: float, r_f: float, r_c: float) -> float:
    """Closed-form containment gain: Delta = pi*(1-eps_c)*r_f - (1-pi)*eps_a*(1-r_c)."""
    return pi * (1 - eps_c) * r_f - (1 - pi) * eps_a * (1 - r_c)


def prop1_threshold_ratio(pi: float, r_f: float, r_c: float) -> float:
    """RHS of Delta>0 <=> (1-eps_c)/eps_a > this: [(1-pi)/pi] * [(1-r_c)/r_f]."""
    return ((1 - pi) / pi) * ((1 - r_c) / r_f)


def residual_corruption(pi: float, eps_c: float, eps_a: float, r_f: float, r_c: float) -> float:
    """rho = P(node unsound after detector+operator) = 1 - P(sound|with detector).

    rho = pi*(1 - (1-eps_c)*r_f) + (1-pi)*eps_a*(1-r_c)
    """
    return pi * (1 - (1 - eps_c) * r_f) + (1 - pi) * eps_a * (1 - r_c)


def simulate_node(
    pi: float, eps_c: float, eps_a: float, r_f: float, r_c: float, n: int, rng: np.random.Generator
) -> tuple[float, float]:
    """Monte Carlo (P(sound|with detector), P(sound|without)) over n iid node draws."""
    faulty = rng.random(n) < pi
    sound_without = float((~faulty).mean())

    caught = rng.random(n) < (1 - eps_c)
    repaired = rng.random(n) < r_f
    false_alarmed = rng.random(n) < eps_a
    preserved = rng.random(n) < r_c

    sound_with = np.where(
        faulty,
        caught & repaired,                       # faulty: sound afterward only if caught & repaired
        (~false_alarmed) | (false_alarmed & preserved),  # sound: stays sound unless flagged & not preserved
    )
    return float(sound_with.mean()), sound_without


# ==================================================================================================
# Proposition 2a -- network law
# ==================================================================================================

def prop2a_union_bound(rho: np.ndarray, q: np.ndarray) -> float:
    """Boole's-inequality upper bound on P(final wrong): sum(rho_v * q_v)."""
    return float(np.sum(np.asarray(rho) * np.asarray(q)))


def prop2a_exact(rho: np.ndarray, q: np.ndarray) -> float:
    """Exact P(final wrong) under independent per-node reach: 1 - prod(1 - rho_v*q_v)."""
    return float(1 - np.prod(1 - np.asarray(rho) * np.asarray(q)))


def prop2a_admissible_eps_c(
    eta: float, pi: float, eps_a: float, r_f: float, r_c: float, q_total: float
) -> float:
    """Max eps_c admissible under the union-bound sufficiency condition for target reliability 1-eta,
    with a uniform (pi, eps_a, r_f, r_c) deployment and total reach mass q_total = sum_v q(v).

    rho(eps_c) is affine in eps_c with slope pi*r_f, so sum_v rho(eps_c)*q_v <= eta solves to:
        eps_c <= [eta/q_total - pi*(1-r_f) - (1-pi)*eps_a*(1-r_c)] / (pi*r_f)
    Clipped to [0, 1]; 0 means no eps_c suffices at this reach mass (deployment infeasible for eta).
    """
    raw = (eta / q_total - pi * (1 - r_f) - (1 - pi) * eps_a * (1 - r_c)) / (pi * r_f)
    return float(np.clip(raw, 0.0, 1.0))


def simulate_independent_reach(
    rho: np.ndarray, q: np.ndarray, n: int, rng: np.random.Generator
) -> float:
    """Monte Carlo P(final wrong): each node independently unsound w.p. rho_v, and independently
    'reaches' the final answer w.p. q_v given unsound; final wrong iff any node both.
    """
    rho = np.asarray(rho)
    q = np.asarray(q)
    unsound = rng.random((n, len(rho))) < rho[None, :]
    reaches = rng.random((n, len(q))) < q[None, :]
    final_wrong = np.any(unsound & reaches, axis=1)
    return float(final_wrong.mean())


# ==================================================================================================
# Proposition 2b -- placement law (full-DAG cascade, for submodularity from overlapping paths)
# ==================================================================================================

def simulate_cascade(
    edges: Sequence[tuple[int, int]],
    n_nodes: int,
    pi: float,
    eps_c: float,
    eps_a: float,
    r_f: float,
    r_c: float,
    monitored: Iterable[int],
    p_prop: float,
    n: int,
    rng: np.random.Generator,
    origin: int | None = None,
) -> np.ndarray:
    """Monte Carlo the full-DAG cascade. `edges` must be topologically ordered (u < v for every
    (u, v)). A node's pre-intervention state is unsound if it originates a fault (prob `pi`, or
    deterministically at `origin` if given and nowhere else -- used by `measure_reach`) OR any
    predecessor's post-intervention message is unsound and propagates across that edge (prob
    `p_prop`, independently per edge draw). Nodes in `monitored` get Prop 1's local detector+
    operator process applied on top of that pre-intervention state; unmonitored nodes pass it
    through unchanged.

    Returns an (n, n_nodes) boolean array of post-intervention unsound states.
    """
    monitored = set(monitored)
    preds: dict[int, list[int]] = {v: [] for v in range(n_nodes)}
    for u, v in edges:
        assert u < v, "edges must be topologically ordered (u < v)"
        preds[v].append(u)

    if origin is not None:
        originates = np.zeros((n, n_nodes), dtype=bool)
        originates[:, origin] = True
    else:
        originates = rng.random((n, n_nodes)) < pi

    catches = rng.random((n, n_nodes)) < (1 - eps_c)
    repairs = rng.random((n, n_nodes)) < r_f
    false_alarms = rng.random((n, n_nodes)) < eps_a
    preserves = rng.random((n, n_nodes)) < r_c

    post = np.zeros((n, n_nodes), dtype=bool)
    for v in range(n_nodes):
        pre = originates[:, v].copy()
        for u in preds[v]:
            propagates = rng.random(n) < p_prop
            pre |= post[:, u] & propagates
        if v in monitored:
            post[:, v] = np.where(
                pre,
                ~(catches[:, v] & repairs[:, v]),
                false_alarms[:, v] & ~preserves[:, v],
            )
        else:
            post[:, v] = pre
    return post


def measure_reach(
    edges: Sequence[tuple[int, int]],
    n_nodes: int,
    terminal: int,
    v: int,
    p_prop: float,
    n: int,
    rng: np.random.Generator,
) -> float:
    """q(v): P(a fault seeded at v alone, no detector anywhere, reaches `terminal`),
    reproduced here as a simulator rather than derived structurally (reach is a measured quantity,
    not a purely structural one).
    """
    post = simulate_cascade(
        edges, n_nodes, pi=0.0, eps_c=0.0, eps_a=0.0, r_f=0.0, r_c=0.0,
        monitored=(), p_prop=p_prop, n=n, rng=rng, origin=v,
    )
    return float(post[:, terminal].mean())


# ==================================================================================================
# Proposition 3 -- correlation degradation
# ==================================================================================================

def prop3_eps_c_eff(kappa: float, p0: float, p1: float, m0: float, m1: float) -> float:
    """eps_c^eff = [kappa*p1*m1 + (1-kappa)*p0*m0] / [kappa*p1 + (1-kappa)*p0].

    Requires m1 >= m0 for monotonicity in kappa. At kappa=1, collapses to m1 (self-detection floor).
    """
    num = kappa * p1 * m1 + (1 - kappa) * p0 * m0
    den = kappa * p1 + (1 - kappa) * p0
    return num / den


def simulate_prop3(
    kappa: float, p0: float, p1: float, m0: float, m1: float, n: int, rng: np.random.Generator
) -> float:
    """Monte Carlo eps_c^eff: draw B~Bernoulli(kappa), fault~Bernoulli(p_B); among faulty draws
    only, miss~Bernoulli(m_B); return the empirical miss rate conditional on fault.
    """
    B = rng.random(n) < kappa
    p = np.where(B, p1, p0)
    m = np.where(B, m1, m0)
    fault = rng.random(n) < p
    miss = rng.random(n) < m
    return float(miss[fault].mean())
