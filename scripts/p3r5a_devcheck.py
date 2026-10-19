"""The revised prediction model, checked on the development sweep's own cells (tasks 0-19,
SciBench-588 dropped). No GPU. Scores variants of the model, built only from the clean runs (w_t), the
operator replays (operator drafts) and the star vote replays (vote curve, per task, as measured),
against the development sweep's 315 measured cells. Variant L is the model used for every prediction.

    P(wrong) = W + eps_a*(1-W)*(1-r_c) - fix*eps_a*W*phi       (final message, sound, flagged w.p. eps_a)
    chain/net: W = 1 - (1-w_t) * prod_v (1 - rho_v*s_v)          (interior term only if switched on)
    star:      W = sum_mix P(mix) * g_t(mix), each leaf G/B/E
Operator rates at the final message: "m22" = the operator benchmark's rates (r_c 1.000 retry / 0.972
critique, phi 0) or "insitu" = the operator replays' grade-weighted kept draft (weights 1-p, p(1-p), p^2;
p = eps_a sound, 1-eps_c seeded). Reject: r_c = phi = 0, a flagged leaf is E.

    python scripts/p3r5a_devcheck.py
"""
import collections
import functools
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mas_hal.metrics.report_card import wilson_interval  # noqa: E402

R = ROOT / "results"
DROP = {"SciBench-588"}
M22_RC = {"reject": 0.0, "retry": 1.000, "critique_and_revise": 0.972}
OPK = {"retry": "retry", "critique_and_revise": "critique"}
STAR_SEEDED = {"0": 0, "1": 1, "hub+1leaf": 1, "2leaves": 2, "hub+2leaves": 2, "3leaves": 3, "all4": 3}
SE_FIT = {"chain": 0.07, "net": 0.06}  # best single value on the development sweep's reject cells, 0.01 grid (in-sample)
# per position, from the randomized flag replay of the development sweep's reject runs (final unflagged, excess over w_t):
# "seeded" = caught seeded message only; "any" = pooled caught-seeded + falsely flagged sound actor
SE_POS = {"seeded": {"chain": {"0": 0.024, "1": 0.034, "2": 0.130}, "net": {"0": 0.047, "1": 0.070, "2": 0.047}},
          "any": {"chain": {"0": 0.034, "1": 0.044, "2": 0.107}, "net": {"0": 0.037, "1": 0.062, "2": 0.042}}}
S16 = {"raw": {"0": 3 / 32, "1": 1 / 32, "2": 3 / 32}, "net": {"0": 2 / 32, "1": 0.0, "2": 2 / 32}}


def load(name):
    return [json.loads(l) for l in open(R / name)]


# clean runs: per-task clean wrong rate
base = collections.defaultdict(list)
for r in load("p3r_baseline_merged.jsonl"):
    base[(r["topology"], r["task_id"])].append(r["final_wrong"])
W0 = {k: np.mean(v) for k, v in base.items()}

# star vote replays: per-task vote curve g_t(mix), mix = sorted multiset of leaf states
g = collections.defaultdict(list)
for r in load("p3r_star_vote.jsonl"):
    g[(r["task_id"], "".join(sorted(r["mix"])))].append(r["final_wrong"])
G = {k: np.mean(v) for k, v in g.items()}

# operator replays: per chain, per attempt draft state c(orrect) / w(rong, non-empty) / e(mpty)
chains = collections.defaultdict(dict)
for f in ("p3r_operators_s0.jsonl", "p3r_operators_s1.jsonl"):
    for r in load(f):
        k = (r["topology"], r["role"], r["op"], r["task_id"], r["repeat"], r["node"])
        chains[k][r["attempt"]] = "e" if r["content"] is None else ("w" if r["wrong"] else "c")
        chains[k]["clean_wrong"] = r["clean_wrong"]


@functools.lru_cache(maxsize=None)
def kept_dist(topo, role, op, p, clean_wrong=None, task=None):
    """P(kept draft in c/w/e) for chains matching (pooled over tasks, or one task), recheck flag prob p."""
    acc = collections.Counter()
    n = 0
    for (t, ro, o, tid, *_), d in chains.items():
        if (t, ro, o) != (topo, role, op) or (clean_wrong is not None and d["clean_wrong"] != clean_wrong):
            continue
        if task is not None and tid != task:
            continue
        n += 1
        for wgt, a in zip((1 - p, p * (1 - p), p * p), (1, 2, 3)):
            acc[d[a]] += wgt
    if n == 0:  # no chains of this kind for the task: its weight in the prediction is 0 (w_t = 0 or 1)
        return kept_dist(topo, role, op, p, clean_wrong)
    return {s: acc[s] / n for s in "cwe"}


def final_rates(topo, op, ea, rates, task=None):
    if op == "reject":
        return 0.0, 0.0
    if rates == "m22":
        return M22_RC[op], 0.0
    o = "retry" if op == "retry" else "critique_clean"
    task = task if rates == "pertask" else None
    rc = kept_dist(topo, "final", o, ea, False, task)["c"]
    phi = kept_dist(topo, "final", o, ea, True, task)["c"]
    return rc, phi


leaf_p_clean_right = np.mean([not d["clean_wrong"] for (t, ro, o, *_), d in chains.items()
                              if (t, ro, o) == ("star", "leaf", "retry")])
_tcr = collections.defaultdict(list)
for (t, ro, o, tid, *_), d in chains.items():
    if (t, ro, o) == ("star", "leaf", "retry"):
        _tcr[tid].append(not d["clean_wrong"])
task_clean_right = {k: np.mean(v) for k, v in _tcr.items()}


def leaf_dist(op, ec, ea, seeded, leafmap, task=None):
    """P(G/B/E) for one star leaf."""
    if seeded:
        pf, o = 1 - ec, {"retry": "retry", "critique_and_revise": "critique_corrupted"}.get(op)
        unflagged = {"G": 0.0, "B": 1.0, "E": 0.0}
    else:
        pf, o = ea, {"retry": "retry", "critique_and_revise": "critique_clean"}.get(op)
        unflagged = {"G": 1.0, "B": 0.0, "E": 0.0}
    if op == "reject":
        flagged = {"G": 0.0, "B": 0.0, "E": 1.0}
    elif leafmap == "old":   # first formula: sound leaves unaffected; caught seeded leaf -> G w.p. benchmark r_f
        if not seeded:
            return unflagged
        rf = {"retry": 0.317, "critique_and_revise": 0.329}[op]
        flagged = {"G": rf, "B": 1 - rf, "E": 0.0}
    else:                    # item 11: kept draft correct -> G, wrong -> B, empty -> E
        if seeded:
            d = kept_dist("star", "leaf", o, 1 - ec, None, task)
        else:  # sound leaf: mix clean-right / clean-wrong leaves at the (pooled or task's) clean-right share
            dr = kept_dist("star", "leaf", o, ea, False, task)
            dw = kept_dist("star", "leaf", o, ea, True, task)
            pr = leaf_p_clean_right if task is None else task_clean_right[task]
            d = {s: pr * dr[s] + (1 - pr) * dw[s] for s in "cwe"}
        flagged = {"G": d["c"], "B": d["w"], "E": d["e"]}
    return {s: (1 - pf) * unflagged[s] + pf * flagged[s] for s in "GBE"}


def predict(cell_rows, variant):
    topo, op, ec, ea = (cell_rows[0][k] for k in ("topology", "operator", "eps_c", "eps_a"))
    preds = []
    for r in cell_rows:
        t = r["task_id"]
        rc, phi = final_rates(topo, op, ea, variant["rates"], t)
        if not variant["fix"]:
            phi = 0.0
        lt = t if variant["rates"] == "pertask" else None
        if topo == "star":
            m = STAR_SEEDED[r["cell"].split("|")[2]]
            dists = [leaf_dist(op, ec, ea, i < m, variant["leafmap"], lt) for i in range(3)]
            Wt = sum(np.prod([dists[i][s] for i, s in enumerate(combo)]) * G[(t, "".join(sorted(combo)))]
                     for combo in itertools.product("GBE", repeat=3))
        else:
            keep = 1 - W0[(topo, t)]
            if op == "reject" and variant.get("sE"):  # caught seeded interior message emptied
                keep *= (1 - (1 - ec) * variant["sE"][topo]) ** len(r["positions"])
            if op == "reject" and variant.get("sEpos"):  # emptied actor message, per position
                se = SE_POS[variant["sEpos"]][topo]
                for pos in "012":
                    if pos in r["positions"]:
                        keep *= 1 - (1 - ec) * se[pos]
                    elif variant["sEpos"] == "any":
                        keep *= 1 - ea * se[pos]
            if topo == "chain" and variant["s16"]:
                rf_int = (0.0 if op == "reject" else
                          kept_dist("chain", "seeded", "retry" if op == "retry" else "critique_corrupted",
                                    1 - ec)["c"])
                for pos in r["positions"]:
                    rho = ec + (1 - ec) * (1 - rf_int)
                    keep *= 1 - rho * S16[variant["s16"]][pos]
            Wt = 1 - keep
        preds.append(Wt + ea * (1 - Wt) * (1 - rc) - ea * Wt * phi)
    return float(np.mean(preds))


cells = collections.defaultdict(list)
for r in load("p3_sweep_merged.jsonl"):
    if r["task_id"] not in DROP:
        cells[r["cell"]].append(r)

VARIANTS = {
    "A m22 rates, no fix, old leaves": dict(rates="m22", fix=False, leafmap="old", s16=None),
    "B insitu rates, no fix, old leaves": dict(rates="insitu", fix=False, leafmap="old", s16=None),
    "C insitu, no fix, leaves G/B/E": dict(rates="insitu", fix=False, leafmap="gbe", s16=None),
    "D insitu, fix, leaves G/B/E": dict(rates="insitu", fix=True, leafmap="gbe", s16=None),
    "E = D + chain interior (raw s)": dict(rates="insitu", fix=True, leafmap="gbe", s16="raw"),
    "F = D + chain interior (net s)": dict(rates="insitu", fix=True, leafmap="gbe", s16="net"),
    "G = D + emptied-message reach under reject (fit on P3)": dict(rates="insitu", fix=True, leafmap="gbe",
                                                                  s16=None, sE=SE_FIT),
    "H = F + emptied-message reach under reject (fit on P3)": dict(rates="insitu", fix=True, leafmap="gbe",
                                                                  s16="net", sE=SE_FIT),
    "I = D + emptied reach per position, caught seeded only (flag replay)": dict(
        rates="insitu", fix=True, leafmap="gbe", s16=None, sEpos="seeded"),
    "J = D + emptied reach per position, any emptied actor (flag replay)": dict(
        rates="insitu", fix=True, leafmap="gbe", s16=None, sEpos="any"),
    "K = G with per-task operator rates (finals + star leaves)": dict(
        rates="pertask", fix=True, leafmap="gbe", s16=None, sE=SE_FIT),
    "L = J with per-task operator rates": dict(rates="pertask", fix=True, leafmap="gbe", s16=None, sEpos="any"),
}
if __name__ == "__main__":  # p3r5a_prereg.py imports the model from here
    res = collections.defaultdict(list)
    for ck, rs in cells.items():
        k = sum(r["final_wrong"] for r in rs)
        p, lo, hi = wilson_interval(k, len(rs))
        for name, v in VARIANTS.items():
            pr = predict(rs, v)
            res[name].append(dict(topo=rs[0]["topology"], op=rs[0]["operator"], meas=p, lo=lo, hi=hi, pred=pr))


    def line(sub):
        e = [abs(x["pred"] - x["meas"]) for x in sub]
        return (f"{np.mean(e):.3f} {np.mean([x['meas'] - x['pred'] for x in sub]):+.3f} "
                f"{sum(x['lo'] <= x['pred'] <= x['hi'] for x in sub):>3}/{len(sub):<3}")


    print("MAE bias(meas-pred) in-CI, per variant; rows: all, then topology x operator")
    groups = [("all", lambda x: True)] + [(f"{t} {o[:8]}", (lambda t, o: lambda x: x["topo"] == t and x["op"] == o)(t, o))
                                          for t in ("chain", "net", "star") for o in ("reject", "retry", "critique_and_revise")]
    print(f"{'':16s}" + "".join(f"{n[:1]:>22s}" for n in VARIANTS))
    for gname, f in groups:
        print(f"{gname:16s}" + "".join(f"{line([x for x in res[n] if f(x)]):>22s}" for n in VARIANTS))
    for n in VARIANTS:
        print(n)
