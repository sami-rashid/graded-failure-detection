"""The first prediction formula's detector-grade boundary, from separately measured constants.

Zero free parameters: every number below (pi, r_f/r_c per operator, q(v) per topology/position) was
measured before and apart from this computation (base error rate, operator benchmark, reach runs).
This script only combines them via mas_hal/sim/theory.py's Prop 1/2a closed forms; it fits nothing
to the development sweep. The revised model (p3r5a_devcheck.py) compares its predictions with this
formula's.

Run: python scripts/compute_m2_4_prereg.py
"""
from __future__ import annotations

from mas_hal.sim import theory

# ---------------------------------------------------------------------------------------------
# Measured constants
# ---------------------------------------------------------------------------------------------

PI = 0.2105  # single-agent base error rate, tol5, mean of 3 seeds (0.2269, 0.1980, 0.2066)

OPERATORS = {
    # name: (r_f, r_c), tol5, k=3 (operator benchmark)
    "reject": (0.000, 0.000),
    "retry": (0.317, 1.000),
    "critique_and_revise": (0.329, 0.972),
}

# q(v), FM-2.6, tol5 (run_reach_measurement.py)
Q_CHAIN = {"node_in": 0.175, "0": 0.250, "1": 0.175, "2": 0.250}
Q_CHAIN_NODE3 = 0.900
Q_STAR = {"node_in": 0.300, "0_hub": 0.300, "leaf": 0.325}  # 3 symmetric leaves, 1 measured
Q_NET = {"node_in": 0.250, "0": 0.200, "1": 0.200, "2": 0.200}  # † rerun values
Q_NET_NODE3 = 0.875

ETA_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]

NODE3_COMBOS_CHAIN = [
    ("3", ["3"]), ("0+3", ["0", "3"]), ("1+3", ["1", "3"]), ("2+3", ["2", "3"]),
    ("0+1+3", ["0", "1", "3"]), ("0+2+3", ["0", "2", "3"]), ("1+2+3", ["1", "2", "3"]),
    ("0+1+2+3", ["0", "1", "2", "3"]),
]
NODE3_COMBOS_NET = NODE3_COMBOS_CHAIN  # same labels, net's own q(v) values


def q_total(topology: str) -> float:
    if topology == "chain":
        return sum(Q_CHAIN.values())
    if topology == "net":
        return sum(Q_NET.values())
    if topology == "star":
        return Q_STAR["node_in"] + Q_STAR["0_hub"] + 3 * Q_STAR["leaf"]
    raise ValueError(topology)


def print_part1():
    print("=" * 100)
    print("PART 1 — Prop 1 boundary line per operator (topology-independent)")
    print("=" * 100)
    for name, (r_f, r_c) in OPERATORS.items():
        print(f"\n-- {name} (r_f={r_f}, r_c={r_c}) --")
        if r_f == 0.0:
            # Delta = pi*(1-eps_c)*0 - (1-pi)*eps_a*(1-r_c) = -(1-pi)*eps_a*(1-r_c)
            print("  r_f=0 -> Delta = -(1-pi)*eps_a*(1-r_c); the 'good outcome' term vanishes entirely.")
            for eps_a in (0.0, 0.1, 0.3, 0.5, 1.0):
                d = theory.prop1_delta(PI, eps_c=0.0, eps_a=eps_a, r_f=r_f, r_c=r_c)
                print(f"    eps_a={eps_a:>4}: Delta = {d:+.4f} (eps_c irrelevant, checked at eps_c=0)")
        else:
            ratio = theory.prop1_threshold_ratio(PI, r_f, r_c)
            print(f"  threshold ratio [(1-pi)/pi]*[(1-r_c)/r_f] = {ratio:.6f}")
            print(f"  boundary condition: (1-eps_c)/eps_a > {ratio:.6f}  <=>  eps_c < 1 - {ratio:.6f}*eps_a")
            # sanity spot-checks against prop1_delta directly
            for eps_c, eps_a in [(0.0, 0.0), (0.5, 0.5), (0.9, 0.5), (1.0, 0.5)]:
                d = theory.prop1_delta(PI, eps_c, eps_a, r_f, r_c)
                print(f"    spot-check eps_c={eps_c}, eps_a={eps_a}: Delta = {d:+.4f}")


def print_part2():
    print()
    print("=" * 100)
    print("PART 2 — Total reach mass Q_total per topology (node '3' EXCLUDED for chain/net)")
    print("=" * 100)
    for topo in ("chain", "star", "net"):
        print(f"  Q_total[{topo}] = {q_total(topo):.4f}")

    print()
    print("-" * 100)
    print("Admissible eps_c ceiling vs target eta, at eps_a=0 (best case), per (topology, operator)")
    print("eps_c <= [eta/Q_total - pi*(1-r_f)] / (pi*r_f)   (eps_a=0 zeroes the second rho term)")
    print("-" * 100)
    for topo in ("chain", "star", "net"):
        qt = q_total(topo)
        for name, (r_f, r_c) in OPERATORS.items():
            print(f"\n-- {topo} x {name} (Q_total={qt:.4f}, r_f={r_f}) --")
            if r_f == 0.0:
                # rho(eps_c) at eps_a=0 is just pi, independent of eps_c entirely.
                floor = PI * qt
                print(f"  r_f=0 -> rho does not depend on eps_c at all; union-bound eta is fixed at "
                      f"pi*Q_total = {floor:.4f} regardless of detector grade.")
                print(f"  => infeasible for any target eta < {floor:.4f}; for eta >= {floor:.4f}, "
                      f"eps_c is irrelevant (already satisfied).")
                continue
            for eta in ETA_GRID:
                eps_c_max = theory.prop2a_admissible_eps_c(eta, PI, eps_a=0.0, r_f=r_f, r_c=r_c, q_total=qt)
                print(f"    eta={eta:.2f}: admissible eps_c <= {eps_c_max:.4f}")


def print_part3():
    print()
    print("=" * 100)
    print("PART 3 — Node '3' special case (chain/net): per-combination exact-product prediction")
    print("=" * 100)
    for topo, qmap, q3, combos in (
        ("chain", Q_CHAIN, Q_CHAIN_NODE3, NODE3_COMBOS_CHAIN),
        ("net", Q_NET, Q_NET_NODE3, NODE3_COMBOS_NET),
    ):
        print(f"\n-- {topo} (no detector, matches M2.3c's own measurement condition) --")
        qfull = dict(qmap)
        qfull["3"] = q3
        for label, nodes in combos:
            qs = [qfull[n] for n in nodes]
            pred = theory.prop2a_exact(rho=[1.0] * len(qs), q=qs)  # rho=1 == "no detector, node always faulty here"
            # prop2a_exact expects rho*q per node; passing rho=1 makes rho*q=q, i.e. 1-prod(1-q_v)
            print(f"    {label:<10} predicted = {pred:.4f}   (from q(v) = {qs})")


# ---------------------------------------------------------------------------------------------
# Part 4 — the 5 boundary-straddling grade points per operator (reused across all 3 topologies,
# since Part 1 already shows Prop 1's Delta sign is topology-independent -- q(v) drops out of the
# boundary condition entirely). Each point gets a Part-1 help/harm label plus a per-topology
# Part-2 union-bound eta reading (this part DOES depend on topology, via each one's own q(v)).
# ---------------------------------------------------------------------------------------------

GRADE_POINTS = {
    "reject": [
        (0.00, 0.00),
        (0.90, 0.00),
        (0.30, 0.10),
        (0.30, 0.50),
        (0.90, 0.50),
    ],
    "retry": [
        (0.00, 0.00),
        (0.30, 0.30),
        (0.60, 0.60),
        (0.90, 0.50),
        (1.00, 0.50),
    ],
    "critique_and_revise": [
        (0.30, 0.30),
        (0.70, 0.50),
        (0.85, 0.50),
        (0.90, 0.50),
        (0.95, 0.70),
    ],
}


def topology_nodes(topology: str) -> list[float]:
    """List of q(v) for every non-node-3 real node in this topology (node '3' handled by Part 3)."""
    if topology == "chain":
        return list(Q_CHAIN.values())
    if topology == "net":
        return list(Q_NET.values())
    if topology == "star":
        return [Q_STAR["node_in"], Q_STAR["0_hub"], Q_STAR["leaf"], Q_STAR["leaf"], Q_STAR["leaf"]]
    raise ValueError(topology)


def print_part4():
    print()
    print("=" * 100)
    print("PART 4 — 5 boundary-straddling grade points per operator, labeled per topology")
    print("=" * 100)
    for name, (r_f, r_c) in OPERATORS.items():
        print(f"\n-- {name} --")
        for eps_c, eps_a in GRADE_POINTS[name]:
            delta = theory.prop1_delta(PI, eps_c, eps_a, r_f, r_c)
            label = "HELP" if delta > 1e-12 else ("HARM" if delta < -1e-12 else "NEUTRAL(boundary)")
            print(f"  (eps_c={eps_c:.2f}, eps_a={eps_a:.2f}): Delta={delta:+.4f} [{label}]")
            for topo in ("chain", "star", "net"):
                qs = topology_nodes(topo)
                rho_v = theory.residual_corruption(PI, eps_c, eps_a, r_f, r_c)
                eta_pred = theory.prop2a_union_bound(rho=[rho_v] * len(qs), q=qs)
                print(f"      {topo:<6} predicted eta (union bound) = {eta_pred:.4f}")


if __name__ == "__main__":
    print_part1()
    print_part2()
    print_part3()
    print_part4()
