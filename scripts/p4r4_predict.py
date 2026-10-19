"""Predicted error for the real detectors in the loop: 6 detectors x 3 topologies x 3 operators = 54 cells. No GPU.

The pre-registered prediction is the revised model (p3r5a_devcheck variant L) fed each real detector's grade
(eps_c, eps_a) = (1 - pooled s, pooled a) -- "unext_pred" / "unext_per_task" below. The noise floor is computed
for that model, criteria 1-3 (criterion 3: topology x operator groups, |bias| <= 0.09). An extended model's
predictions ("pred" / "per_task") are also computed and saved; they are not the pre-registered ones.

Cells: monitor-all, tasks 20-39, one seeded message per run as in the held-out sweep (chain/net position
task_idx mod 3, star leaf "1").

Detector inputs, per detector and task, from the grading set (3,062 messages, tasks 0-39, SciBench-588 out)
and the detector scores; an abstention counts as no flag:
    a_t  flag rate on sound natural messages        h_t  flag rate on naturally wrong messages
    s_t  flag rate on seeded messages               (no messages of a kind in the task: the detector's pooled rate)
u_t,v (interior, chain/net) = share of position v's natural messages in task t that are wrong (wrong_grade).
u_t,leaf (star) = 1 - p3r5a_devcheck.task_clean_right, the share the revised model already uses.

Extended model, on top of the revised model:
    final:   P_t = W_t*(1 - h_t*phi_t) + (1 - W_t)*a_t*(1 - r_c,t)
    chain/net reject: W_t = 1 - (1 - w_t) * prod_v (1 - e_v*s_E,v),  e_v = s_t seeded, (1-u)*a_t + u*h_t otherwise
    star:    leaf G/B/E mix through the vote curve; unseeded leaf flagged w.p. (1-u)*a_t + u*h_t
Kept draft under retry / critique: recheck = "measured": attempt 1 if its measured verdict is no flag,
else attempt 2 if no flag, else attempt 3 (scores: results/p4r4_recheck_*.jsonl); or "label": every recheck flags
with one probability p (1 - eps_c seeded, eps_a sound), which is the revised model. Label mode is checked to
reproduce the pre-registered synthetic-detector predictions; the unextended model is label mode fed each
detector's pooled (eps_c,seeded, eps_a) = (1 - pooled s, pooled a).

    python -u scripts/p4r4_predict.py
"""
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3r5a_devcheck as dc  # noqa: E402 -- revised model (variant L) and its inputs

R = dc.R
OUT = R / "p4r4_predictions.json"
N_SIM = 20000
TASKS = range(20, 40)
TOPOS, OPS = ("chain", "net", "star"), ("reject", "retry", "critique_and_revise")
POSITIONS = {"chain": {"0": ("0", 1), "1": ("1", 1), "2": ("2", 1)},  # = run_p3_sweep.POSITIONS (importing it chdirs)
             "net": {"0": ("0", 1), "1": ("1", 1), "2": ("2", 2)}}
AGGS = {"mean": np.mean, "prod": np.prod, "last": lambda p: p[-1]}  # the ones p4r2_prm_select.json uses
PRM = {k: (v["seg"], AGGS[v["agg"]], v["threshold"]) for k, v in json.load(open(R / "p4r2_prm_select.json")).items()}
DETS = ["judge", "selfcons"] + [f"prm_{k}" for k in PRM]
GRADING = {"judge": "p4r2_judge_scores.jsonl", "selfcons": "p4r2_selfcons_scores.jsonl",
           **{f"prm_{k}": f"p4r2_prmv_{k}_{v[0]}.jsonl" for k, v in PRM.items()}}
RECHECK = {"judge": "p4r4_recheck_judge_merged.jsonl", "selfcons": "p4r4_recheck_selfcons.jsonl",
           **{f"prm_{k}": f"p4r4_recheck_prm_{k}.jsonl" for k in PRM}}


def flags(det, name):
    """{message id: flag}, an abstention counted as no flag."""
    out = {}
    for r in map(json.loads, open(R / name)):
        if r["abstained"]:
            out[r["id"]] = False
        elif det.startswith("prm_"):
            out[r["id"]] = bool(PRM[det[4:]][1](r["p"]) < PRM[det[4:]][2])
        else:
            out[r["id"]] = bool(r["flag"])
    return out


# ---- grading set and per-task detector rates
msgs = [m for m in map(json.loads, open(R / "p4r1_messages.jsonl"))
        if m["task_id"] not in dc.DROP and (m["set"] == "seeded" or m["wrong_grade"] is not None)]
assert len(msgs) == 3062
KIND = {m["id"]: "s" if m["set"] == "seeded" else ("h" if m["wrong_grade"] else "a") for m in msgs}
TASK_IDS = sorted({m["task_id"] for m in msgs})
TIDX = {m["task_id"]: m["task_idx"] for m in msgs}


def rates(fl):
    """{"a"/"h"/"s": {task: rate}} plus "pooled"; fallback to the pooled rate where a task has no such message."""
    assert all(m["id"] in fl for m in msgs)
    by = collections.defaultdict(list)
    for m in msgs:
        by[(KIND[m["id"]], m["task_id"])].append(fl[m["id"]])
    pooled = {k: float(np.mean([fl[i] for i in fl if KIND.get(i) == k])) for k in "ahs"}
    out = {k: {t: float(np.mean(by[(k, t)])) if by[(k, t)] else pooled[k] for t in TASK_IDS} for k in "ahs"}
    out["pooled"] = pooled
    out["n_fallback"] = {k: sum(not by[(k, t)] for t in TASK_IDS) for k in "ahs"}
    return out


# u_t,v: share of the task's natural actor messages at chain/net position v that are wrong
U = {}
for topo, pos in POSITIONS.items():
    for p, (node, rnd) in pos.items():
        sel = [m for m in msgs if m["set"] == "natural" and m["topology"] == topo and m["node"] == node
               and m["round"] == rnd]
        assert sel and all(m["role"] == "interior" for m in sel), (topo, p)
        pooled = np.mean([m["wrong_grade"] for m in sel])
        for t in TASK_IDS:
            ws = [m["wrong_grade"] for m in sel if m["task_id"] == t]
            U[(topo, p, t)] = float(np.mean(ws)) if ws else float(pooled)


# ---- kept draft under retry / critique
def kept(topo, role, op, recheck, clean_wrong=None, task=None):
    """P(kept draft c/w/e) over the matching operator-replay chains. recheck: a float p (label mode: every recheck flags
    w.p. p) or {draft id: flag} (measured mode). No chains for the task: pooled over tasks (as dc.kept_dist)."""
    acc, n = collections.Counter(), 0
    for (t, ro, o, tid, rep, node), d in dc.chains.items():
        if (t, ro, o) != (topo, role, op) or (clean_wrong is not None and d["clean_wrong"] != clean_wrong):
            continue
        if task is not None and tid != task:
            continue
        if not isinstance(recheck, float) and tid in dc.DROP:  # 588: no measured verdicts (label mode keeps it, as pre-registered)
            continue
        n += 1
        f1, f2 = (recheck if isinstance(recheck, float) else float(recheck[f"{t}|{tid}|{rep}|{node}|{o}|{a}"])
                  for a in (1, 2))
        for wgt, a in zip((1 - f1, f1 * (1 - f2), f1 * f2), (1, 2, 3)):
            acc[d[a]] += wgt
    if n == 0:
        return kept(topo, role, op, recheck, clean_wrong)
    return {s: acc[s] / n for s in "cwe"}


def predict_task(topo, op, t, positions, a, h, s, recheck):
    """P(final wrong) for task t. recheck(seeded) -> float p (label mode) or the measured verdict dict."""
    if op == "reject":
        rc_, phi = 0.0, 0.0
    else:
        o = "retry" if op == "retry" else "critique_clean"
        rc_ = kept(topo, "final", o, recheck(False), False, t)["c"]
        phi = kept(topo, "final", o, recheck(False), True, t)["c"]
    if topo == "star":
        u = 1 - dc.task_clean_right[t]
        dists = []
        for leaf in "123":
            if leaf in positions:
                pf, unfl = s, {"G": 0.0, "B": 1.0, "E": 0.0}
                if op != "reject":
                    k = kept("star", "leaf", "retry" if op == "retry" else "critique_corrupted", recheck(True), None, t)
            else:
                pf, unfl = (1 - u) * a + u * h, {"G": 1.0, "B": 0.0, "E": 0.0}
                if op != "reject":
                    o = "retry" if op == "retry" else "critique_clean"
                    kr, kw = kept("star", "leaf", o, recheck(False), False, t), kept("star", "leaf", o, recheck(False), True, t)
                    wr = (1 - u) * a / pf if pf > 0 else 1 - u
                    k = {x: wr * kr[x] + (1 - wr) * kw[x] for x in "cwe"}
            fl = {"G": 0.0, "B": 0.0, "E": 1.0} if op == "reject" else {"G": k["c"], "B": k["w"], "E": k["e"]}
            dists.append({x: (1 - pf) * unfl[x] + pf * fl[x] for x in "GBE"})
        W = sum(np.prod([d[x] for d, x in zip(dists, combo)]) * dc.G[(t, "".join(sorted(combo)))]
                for combo in itertools.product("GBE", repeat=3))
    else:
        keep = 1 - dc.W0[(topo, t)]
        if op == "reject":
            for pos, se in dc.SE_POS["any"][topo].items():
                e = s if pos in positions else (1 - U[(topo, pos, t)]) * a + U[(topo, pos, t)] * h
                keep *= 1 - e * se
        W = 1 - keep
    return W * (1 - h * phi) + (1 - W) * a * (1 - rc_)


def label(ec, ea):
    """Confirmed model's inputs: a = h = eps_a, s = 1 - eps_c, every recheck label-based."""
    return dict(a=ea, h=ea, s=1 - ec, recheck=lambda seeded: (1 - ec) if seeded else ea)


def positions_of(topo, t):
    return ["1"] if topo == "star" else [str(TIDX[t] % 3)]


# check: label mode reproduces the pre-registered synthetic-detector predictions of every monitor-all, one-seeded cell
locked = json.load(open(R / "p3r5a_predictions.json"))["cells"]
n_chk = 0
for ck, c in locked.items():
    if c["rule"] != "all" or c["seeding"] != "one":
        continue
    for t, v in c["per_task"].items():
        assert abs(predict_task(c["topology"], c["operator"], t, positions_of(c["topology"], t),
                                **label(c["eps_c"], c["eps_a"])) - v) < 1e-12, (ck, t)
        n_chk += 1
print(f"label mode reproduces the locked P3R.5a per-task predictions ({n_chk} task-cells)")

# ---- detector inputs
held = [t for t in TASK_IDS if TIDX[t] in TASKS]
assert len(held) == 20
missing = [d for d in DETS if not (R / RECHECK[d]).exists()]
if missing:
    print(f"\n*** recheck scores missing for {missing}: those detectors are skipped; NOT a final run ***")
dets = [d for d in DETS if d not in missing]
INP, VERD = {}, {}
for d in dets:
    INP[d] = rates(flags(d, GRADING[d]))
    VERD[d] = flags(d, RECHECK[d])
    assert len(VERD[d]) == 4680, (d, len(VERD[d]))

print("\npooled detector inputs (grading set, abstention = no flag) and tasks using the pooled fallback:")
for d in dets:
    p, nf = INP[d]["pooled"], INP[d]["n_fallback"]
    print(f"  {d:14s} a {p['a']:.3f}  h {p['h']:.3f}  s {p['s']:.3f}   fallback a/h/s {nf['a']}/{nf['h']}/{nf['s']} of 39")

# ---- predictions
cells = {}
for d, topo, op in itertools.product(dets, TOPOS, OPS):
    I = INP[d]
    ext = {t: predict_task(topo, op, t, positions_of(topo, t), I["a"][t], I["h"][t], I["s"][t],
                           lambda seeded, v=VERD[d]: v) for t in held}
    un = {t: predict_task(topo, op, t, positions_of(topo, t), **label(1 - I["pooled"]["s"], I["pooled"]["a"]))
          for t in held}
    cells[f"{d}|{topo}|{op}"] = dict(detector=d, topology=topo, operator=op, pred=float(np.mean(list(ext.values()))),
                                     unext_pred=float(np.mean(list(un.values()))), per_task=ext, unext_per_task=un)

print(f"\npredicted P(final wrong), extended (record) / revised (pre-registered), mean over the 20 held-out tasks:")
print(f"  {'':14s}" + "".join(f"{t + ' ' + o[:8]:>20s}" for t in TOPOS for o in OPS))
for d in dets:
    print(f"  {d:14s}" + "".join(f"{cells[f'{d}|{t}|{o}']['pred']:>10.3f} /{cells[f'{d}|{t}|{o}']['unext_pred']:.3f}"
                                 for t in TOPOS for o in OPS))

# ---- noise floor (as p3r5a_prereg.py) for the pre-registered revised model: outcomes
# Bernoulli(per-task revised prediction), 20 runs per cell
keys = list(cells)
P = np.array([[cells[k]["unext_per_task"][t] for t in held] for k in keys])
preds = P.mean(1)
# criterion 3 groups: topology x operator
groups = [[i for i, k in enumerate(keys) if (cells[k]["topology"], cells[k]["operator"]) == g]
          for g in itertools.product(TOPOS, OPS)]
WIL = np.array([dc.wilson_interval(k, 20)[1:] for k in range(21)])
rng = np.random.default_rng(0)
K = (rng.random((N_SIM,) + P.shape) < P).sum(-1)
m = K / 20
mae = np.abs(m - preds).mean(-1)
inci = ((WIL[K, 0] <= preds) & (preds <= WIL[K, 1])).mean(-1)
gbias = np.max([np.abs((m - preds)[:, idx].mean(-1)) for idx in groups], axis=0)
passes = dict(mae=mae <= 0.07, inci=inci >= 0.85, gbias=gbias <= 0.09)
passes["all three"] = np.all(list(passes.values()), axis=0)


def q(x):
    return f"mean {x.mean():.3f}  5-95% [{np.quantile(x, 0.05):.3f}, {np.quantile(x, 0.95):.3f}]"


floor = {"MAE": q(mae), "share in CI": q(inci), "max |group bias|": q(gbias)}
p_pass = {k: float(v.mean()) for k, v in passes.items()}
print(f"\nnoise floor, {len(keys)} cells x 20 tasks, {len(groups)} topology x operator groups, if the revised (pre-registered) "
      "model were exactly right:")
for k, v in floor.items():
    print(f"  {k:18s} {v}")
print("P(criterion passes | model exactly right):", {k: round(v, 3) for k, v in p_pass.items()})
print(f"extended (record) vs revised prediction, mean |difference|: "
      f"{np.mean([abs(c['pred'] - c['unext_pred']) for c in cells.values()]):.3f}")

json.dump(dict(model="P4R4_model_extension_draft.md section 3 (option (b) rechecks); scripts/p4r4_predict.py",
               final_run=not missing, detectors=dets, tasks=held,
               inputs={d: dict(a=INP[d]["a"], h=INP[d]["h"], s=INP[d]["s"], pooled=INP[d]["pooled"],
                               n_fallback=INP[d]["n_fallback"]) for d in dets},
               u_interior={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in U.items()},
               cells=cells, noise_floor=floor, p_pass_if_model_exact=p_pass),
          open(OUT, "w"), indent=1)
print(f"\nwrote {OUT}")
