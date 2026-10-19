"""Pre-registered predictions: the revised model's predicted error for all 90 cells of the held-out
sweep (tasks 20-39), the first formula's predictions for the same cells, and the simulated noise floor
of the confirmation criteria. No GPU.

Revised model = variant L of p3r5a_devcheck.py (imported, not copied; checked below to reproduce L on
the development sweep's 315 cells). Placement cells switch on only the monitored messages' terms:
final-only drops the interior terms (star leaves stay unflagged, no emptied messages); interior-only
drops the final term. First formula = 1 - prod_v(1 - rho*q_v), rho = 1-(1-eps_c)*r_f with the operator
benchmark's r_f and the reach runs' q(v); an unmonitored seeded node has rho = 1.

Noise floor: outcomes drawn Bernoulli(per-run revised prediction), i.e. the spread of each criterion
if the model were exactly right (outcome noise only; input noise from w_t, the operator replays and the
vote curve not included).

    python -u scripts/p3r5a_prereg.py
"""
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3r5a_devcheck as dc  # noqa: E402 -- revised model (variant L) and its inputs
import run_p3r_confirm as rc  # noqa: E402 -- the held-out sweep's job list and task order
from scripts.compute_m2_4_prereg import OPERATORS, Q_CHAIN, Q_NET, Q_STAR  # noqa: E402

OUT = dc.ROOT / "results" / "p3r5a_predictions.json"
L = dc.VARIANTS["L = J with per-task operator rates"]
OLD_Q = {"chain": Q_CHAIN, "net": Q_NET, "star": {p: Q_STAR["leaf"] for p in "123"}}
N_SIM = 20000


def revised(topo, op, ec, ea, t, positions, rule):
    interior, final = rule != "final", rule != "interior"
    rc_, phi = dc.final_rates(topo, op, ea, "pertask", t)
    if topo == "star":
        if interior:
            dists = [dc.leaf_dist(op, ec, ea, leaf in positions, "gbe", t) for leaf in "123"]
        else:
            dists = [{"G": 0.0, "B": 1.0, "E": 0.0} if leaf in positions else {"G": 1.0, "B": 0.0, "E": 0.0}
                     for leaf in "123"]
        W = sum(np.prod([d[s] for d, s in zip(dists, combo)]) * dc.G[(t, "".join(sorted(combo)))]
                for combo in itertools.product("GBE", repeat=3))
    else:
        keep = 1 - dc.W0[(topo, t)]
        if op == "reject" and interior:  # item 14: emptied actor message at position v
            for pos, se in dc.SE_POS["any"][topo].items():
                keep *= 1 - ((1 - ec) if pos in positions else ea) * se
        W = 1 - keep
    return W + ea * (1 - W) * (1 - rc_) - ea * W * phi if final else W


def old(topo, op, ec, positions, rule):
    rho = 1.0 if rule == "final" else 1 - (1 - ec) * OPERATORS[op][0]
    return 1 - np.prod([1 - rho * OLD_Q[topo][p] for p in positions])


# check: revised(rule="all") == devcheck variant L on every development cell
for rs in dc.cells.values():
    mine = np.mean([revised(r["topology"], r["operator"], r["eps_c"], r["eps_a"], r["task_id"], r["positions"], "all")
                    for r in rs])
    assert abs(mine - dc.predict(rs, L)) < 1e-12, rs[0]["cell"]
print(f"revised model reproduces devcheck variant L on all {len(dc.cells)} P3 cells")

tasks = rc.sw._load_tasks(40, seed=0)
cells = collections.defaultdict(list)
for j in rc.build_all_jobs():
    cells[j["cell"]].append(j)
assert len(cells) == 90 and all(len(v) == 20 for v in cells.values())

pred = {}
for ck, js in cells.items():
    j0 = js[0]
    per_task = {tasks[j["seed"]]["task_id"]: revised(j["topology"], j["operator"], j["eps_c"], j["eps_a"],
                                                     tasks[j["seed"]]["task_id"], j["positions"], j["rule"])
                for j in js}
    pred[ck] = dict(rule=j0["rule"], topology=j0["topology"], seeding=j0["seeding"], operator=j0["operator"],
                    eps_c=j0["eps_c"], eps_a=j0["eps_a"], pred=float(np.mean(list(per_task.values()))),
                    old_pred=float(np.mean([old(j["topology"], j["operator"], j["eps_c"], j["positions"], j["rule"])
                                            for j in js])),
                    per_task={k: float(v) for k, v in per_task.items()})

# placement comparisons: topology x operator x grade, gap = final-only - interior-only
comps = []
for ck, c in pred.items():
    if c["rule"] == "final":
        ik = ck.replace("final|", "interior|", 1)
        comps.append((ck, ik, c["pred"] - pred[ik]["pred"]))
assert len(comps) == 18
scored_comps = [(f, i, g) for f, i, g in comps if abs(g) >= 0.10]
# criterion 5: pass if at most one scored comparison has the wrong sign
# (with 4 scored, ">= 80%" would demand 4/4, which an exactly right model meets only ~75% of the time)
PLACE_MIN = len(scored_comps) - 1


def criteria(meas, preds, oldp, groups):
    """meas = simulated wrong counts out of 20 (N_SIM x 90), aligned with preds/oldp; groups = index lists."""
    lo, hi = WIL[meas, 0], WIL[meas, 1]
    m = meas / 20
    mae = np.abs(m - preds).mean(-1)
    inci = ((lo <= preds) & (preds <= hi)).mean(-1)
    gbias = np.max([np.abs((m - preds)[..., idx].mean(-1)) for idx in groups], axis=0)
    mae_old = np.abs(m - oldp).mean(-1)
    return mae, inci, gbias, mae_old


WIL = np.array([dc.wilson_interval(k, 20)[1:] for k in range(21)])
keys = list(pred)
P = np.array([[pred[k]["per_task"][t] for t in sorted(pred[k]["per_task"])] for k in keys])  # 90 x 20
preds = np.array([pred[k]["pred"] for k in keys])
oldp = np.array([pred[k]["old_pred"] for k in keys])
groups = [[i for i, k in enumerate(keys) if (pred[k]["topology"], pred[k]["operator"]) == g]
          for g in itertools.product(("chain", "net", "star"), OPERATORS)]
rng = np.random.default_rng(0)
K = (rng.random((N_SIM,) + P.shape) < P).sum(-1)  # N_SIM x 90 simulated wrong counts
mae, inci, gbias, mae_old = criteria(K, preds, oldp, groups)
kidx = {k: i for i, k in enumerate(keys)}
sign_ok = np.array([np.sign(K[:, kidx[f]] - K[:, kidx[i]]) == np.sign(g) for f, i, g in scored_comps]).mean(0)
passes = dict(mae=mae <= 0.07, inci=inci >= 0.85, gbias=gbias <= 0.08, old=mae < mae_old, place=sign_ok * len(scored_comps) >= PLACE_MIN - 1e-9)
passes["all five"] = np.all(list(passes.values()), axis=0)


def q(x):
    return f"mean {x.mean():.3f}  5-95% [{np.quantile(x, 0.05):.3f}, {np.quantile(x, 0.95):.3f}]"


floor = {"MAE": q(mae), "share in CI": q(inci), "max |group bias|": q(gbias), "old formula MAE": q(mae_old),
         "placement sign match": q(sign_ok)}
p_pass = {k: float(v.mean()) for k, v in passes.items()}
print("\nnoise floor, tasks 20-39, if the revised model were exactly right:")
for k, v in floor.items():
    print(f"  {k:22s} {v}")
print(f"placement: {len(scored_comps)} scored comparisons, pass if >= {PLACE_MIN} match")
print("P(criterion passes | model exactly right):", {k: round(v, 3) for k, v in p_pass.items()})
print(f"old formula vs revised prediction, MAE between them: {np.abs(oldp - preds).mean():.3f}")

# same floor on the development cells (19 tasks), for reading their MAE against it
Pd = [np.array([dc.predict([r], L) for r in rs]) for rs in dc.cells.values()]
md = np.array([p.mean() for p in Pd])
sims = np.array([np.abs((rng.random((2000, len(p))) < p).mean(-1) - m) for p, m in zip(Pd, md)]).mean(0)
print(f"P3 dev cells (315 x 19 tasks) floor MAE: {q(sims)}  (measured 0.053)")

print("\nplacement comparisons (final-only - interior-only), predicted gap:")
for f, i, g in comps:
    print(f"  {'SCORED ' if abs(g) >= 0.10 else '       '}{f.split('|', 1)[1]:42s} {g:+.3f}")
print("\ncell predictions (revised / old):")
for k in keys:
    print(f"  {k:48s} {pred[k]['pred']:.3f} / {pred[k]['old_pred']:.3f}")

json.dump(dict(model="variant L (p3r5a_devcheck.py); PIVOT_PLAN.md P3R.5a items 8-14",
               tasks=[t["task_id"] for t in tasks[20:40]], cells=pred,
               placement_comparisons=[dict(final=f, interior=i, pred_gap=g, scored=abs(g) >= 0.10) for f, i, g in comps],
               placement_pass_min_matches=PLACE_MIN, noise_floor=floor, p_pass_if_model_exact=p_pass),
          open(OUT, "w"), indent=1)
print(f"\nwrote {OUT}")
