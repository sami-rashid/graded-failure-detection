"""Operator rates from the operator replays: per-draft accuracy and grade-weighted operator rates
from results/p3r_operators_s{0,1}.jsonl (scripts/run_p3r_operators.py).

Given a flag, the operator keeps attempt 1 w.p. 1-p, attempt 2 w.p. p(1-p), attempt 3 w.p. p^2, where p is
the recheck's flag probability: 1-eps_c for a seeded message, eps_a for a sound one (kappa=0).
Groups (success = kept draft correct):
    r_c    sound message whose clean text is correct   (finals, star leaves, chain interior)
    fix    sound message whose clean text is wrong     (naturally wrong)
    r_f    seeded message: critique from the corrupted text; retry = clean-prompt redraws (the corrupted
           text never reaches a retry), shown for all and for runs whose corruption made the answer wrong

    python scripts/analyze_p3r3.py
Other agent model (Granite): pass the operator files as arguments, e.g. p4r7_granite_operators.jsonl.
"""
import collections
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
FILES = tuple(sys.argv[1:]) or ("p3r_operators_s0.jsonl", "p3r_operators_s1.jsonl")
CRITIQUE_GRADES = [(0.30, 0.30), (0.70, 0.50), (0.85, 0.50), (0.90, 0.50), (0.95, 0.70)]  # the development sweep's


def kept(d, p):
    """P(kept draft correct) for one chain's drafts d = {attempt: wrong}."""
    return sum(w * (1 - d[a]) for w, a in zip((1 - p, p * (1 - p), p * p), (1, 2, 3)))


def main():
    rows = [json.loads(l) for f in FILES for l in open(RESULTS / f)]
    chains, meta, null = collections.defaultdict(dict), {}, collections.defaultdict(int)
    for r in rows:
        k = (r["topology"], r["task_id"], r["repeat"], r["node"], r["op"])
        chains[k][r["attempt"]] = r["wrong"]
        meta[k] = r
        null[k] += r["content"] is None
    assert all(len(d) == 3 for d in chains.values()), "incomplete chains"
    print(f"{len(rows)} drafts, {len(chains)} chains, {sum(null.values())} empty drafts")

    corrupted_wrong = {k[:4]: m["start_wrong"] for k, m in meta.items() if m["op"] == "critique_corrupted"}
    groups = collections.defaultdict(list)
    for k, d in chains.items():
        m = meta[k]
        where = {"final": f"{m['topology']} final", "leaf": "star leaf",
                 "seeded": f"{m['topology']} interior"}[m["role"]]
        if m["op"] == "critique_corrupted":
            kinds = ["r_f"] + (["r_f|corrupted wrong"] if m["start_wrong"] else [])
        elif m["op"] == "retry" and m["role"] in ("leaf", "seeded"):
            # a clean-prompt redraw serves as retry's r_f (the corrupted text never reaches a retry) and,
            # split by the clean text's own correctness, as its r_c / fix on that sound message
            kinds = (["r_f"] + (["r_f|corrupted wrong"] if corrupted_wrong[k[:4]] else [])
                     + (["fix"] if m["clean_wrong"] else ["r_c"]))
        else:
            kinds = ["fix" if m["clean_wrong"] else "r_c"]
        op = "retry" if m["op"] == "retry" else "critique"
        for kind in kinds:
            groups[(op, where, kind)].append(k)

    print("\nP(draft correct) at attempt 1 / 2 / 3; empty-draft share; n chains")
    for g in sorted(groups):
        ks = groups[g]
        acc = [sum(1 - chains[k][a] for k in ks) / len(ks) for a in (1, 2, 3)]
        emp = sum(null[k] for k in ks) / (3 * len(ks))
        print(f"  {g[0]:8} {g[1]:15} {g[2]:20} {acc[0]:.3f} / {acc[1]:.3f} / {acc[2]:.3f}   "
              f"empty {emp:.2f}   n={len(ks)}")

    print("\ncritique, grade-weighted P(kept draft correct) at P3's grade points")
    crit = sorted(g for g in groups if g[0] == "critique")
    print("  (eps_c, eps_a)  " + "  ".join(f"{g[1]}:{g[2]}" for g in crit))
    for eps_c, eps_a in CRITIQUE_GRADES:
        vals = []
        for g in crit:
            p = (1 - eps_c) if g[2].startswith("r_f") else eps_a
            vals.append(sum(kept(chains[k], p) for k in groups[g]) / len(groups[g]))
        print(f"  ({eps_c:.2f}, {eps_a:.2f})    " + "  ".join(f"{v:.3f}" for v in vals))


if __name__ == "__main__":
    main()
