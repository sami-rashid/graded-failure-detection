"""Predicted error for Granite 4.2 8B agents: 3 topologies x 3 operators x the held-out sweep's 3 grades
per operator, one seeded message, monitor-all, held-out tasks 20-39 = 27 cells
(run_p3r_confirm cells "all|{topo}|one|{op}|{eps_c}_{eps_a}"). No GPU.

Model: the revised model (p3r5a_devcheck.py variant L; p3r5a_prereg.revised, copied below because that script
runs on import). Only its inputs change, all Granite's own:
    w_t           results/p4r7_granite_baseline.jsonl (3 clean runs per topology x task; error rows dropped)
    g_t(mix)      results/p4r7_granite_star_vote.jsonl
    draft chains  results/p4r7_granite_operators.jsonl
    s_E,v         p4r7_se_estimate.py, clipped at 0: chain 0/0/0, net 0/0.040/0.080
Sensitivity versions: s_E,v all zero; s_E,v = Qwen's. A further version adds a star hub term with Granite's
s_hub 0.040 (the revised model has no hub term).

Checks: with Qwen's inputs the code reproduces the 27 pre-registered Qwen per-task predictions to 1e-12.

Noise floor: 20,000 simulated sweeps, outcomes Bernoulli(per-run prediction), criteria 1-3 (no first-formula
criterion, no placement cells), criterion 3 at 0.08 / 0.09 / 0.10.

    python -u scripts/p4r7_predict.py
"""
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3r5a_devcheck as dc  # noqa: E402 -- revised model (variant L); loads Qwen's inputs on import
import run_p3r_confirm as rc  # noqa: E402 -- the held-out sweep's job list and task order (the Granite runs reuse it)

OUT = dc.R / "p4r7_predictions.json"
N_SIM = 20000
SE = {"clipped": {"chain": {"0": 0.0, "1": 0.0, "2": 0.0}, "net": {"0": 0.0, "1": 0.040, "2": 0.080}},
      "zero": {"chain": {"0": 0.0, "1": 0.0, "2": 0.0}, "net": {"0": 0.0, "1": 0.0, "2": 0.0}},
      "qwen": dc.SE_POS["any"]}
S_HUB = 0.040


def revised(topo, op, ec, ea, t, positions, hub=0.0):
    """p3r5a_prereg.revised, rule "all"; hub > 0 adds the star hub term (p3r6_hubterm.py) under reject."""
    rc_, phi = dc.final_rates(topo, op, ea, "pertask", t)
    if topo == "star":
        dists = [dc.leaf_dist(op, ec, ea, leaf in positions, "gbe", t) for leaf in "123"]
        W = sum(np.prod([d[s] for d, s in zip(dists, combo)]) * dc.G[(t, "".join(sorted(combo)))]
                for combo in itertools.product("GBE", repeat=3))
    else:
        keep = 1 - dc.W0[(topo, t)]
        if op == "reject":
            for pos, se in dc.SE_POS["any"][topo].items():
                keep *= 1 - ((1 - ec) if pos in positions else ea) * se
        W = 1 - keep
    P = W + ea * (1 - W) * (1 - rc_) - ea * W * phi
    if hub and topo == "star" and op == "reject":
        P = 1 - (1 - P) * (1 - ea * hub)
    return P


tasks = rc.sw._load_tasks(40, seed=0)
cells = collections.defaultdict(list)
for j in rc.build_all_jobs():
    if j["rule"] == "all" and j["seeding"] == "one":
        cells[j["cell"]].append(j)
assert len(cells) == 27 and all(len(v) == 20 for v in cells.values())


def predict_all(hub=0.0):
    return {ck: {tasks[j["seed"]]["task_id"]: float(revised(j["topology"], j["operator"], j["eps_c"], j["eps_a"],
                                                           tasks[j["seed"]]["task_id"], j["positions"], hub))
                 for j in js} for ck, js in cells.items()}


# ---- check 1: Qwen's inputs reproduce the pre-registered Qwen predictions
locked = json.load(open(dc.R / "p3r5a_predictions.json"))["cells"]
for ck, per in predict_all().items():
    for t, v in per.items():
        assert abs(v - locked[ck]["per_task"][t]) < 1e-12, (ck, t)
print("Qwen inputs reproduce the 27 locked P3R.5a cells (540 task-cells) exactly")

# ---- swap in Granite's inputs
base = collections.defaultdict(list)
for r in dc.load("p4r7_granite_baseline.jsonl"):
    if r["error"] is None:
        base[(r["topology"], r["task_id"])].append(r["final_wrong"])
assert sum(map(len, base.values())) == 360 and all(len(v) == 3 for v in base.values())
dc.W0 = {k: np.mean(v) for k, v in base.items()}
g = collections.defaultdict(list)
for r in dc.load("p4r7_granite_star_vote.jsonl"):
    assert r["error"] is None
    g[(r["task_id"], "".join(sorted(r["mix"])))].append(r["final_wrong"])
dc.G = {k: np.mean(v) for k, v in g.items()}
chains = collections.defaultdict(dict)
for r in dc.load("p4r7_granite_operators.jsonl"):
    k = (r["topology"], r["role"], r["op"], r["task_id"], r["repeat"], r["node"])
    chains[k][r["attempt"]] = "e" if r["content"] is None else ("w" if r["wrong"] else "c")
    chains[k]["clean_wrong"] = r["clean_wrong"]
assert len(chains) == 2400 and all(len(d) == 4 for d in chains.values())
dc.chains = chains
dc.kept_dist.cache_clear()
dc.leaf_p_clean_right = np.mean([not d["clean_wrong"] for (t, ro, o, *_), d in chains.items()
                                 if (t, ro, o) == ("star", "leaf", "retry")])
_tcr = collections.defaultdict(list)
for (t, ro, o, tid, *_), d in chains.items():
    if (t, ro, o) == ("star", "leaf", "retry"):
        _tcr[tid].append(not d["clean_wrong"])
dc.task_clean_right = {k: np.mean(v) for k, v in _tcr.items()}

# ---- check 2: pooled critique rates (r_c chain / star final, fix chain final at (0.3, 0.3))
assert round(dc.kept_dist("chain", "final", "critique_clean", 0.3, False)["c"], 3) == 0.976
assert round(dc.kept_dist("star", "final", "critique_clean", 0.3, False)["c"], 3) == 0.815
assert round(dc.kept_dist("chain", "final", "critique_clean", 0.3, True)["c"], 3) == 0.120
print("Granite inputs loaded: 360 clean runs, 1,200 vote runs, 2,400 draft chains; P4R.7 C rates reproduced")

versions = {}
for name, se in SE.items():
    dc.SE_POS["any"] = se
    versions[name] = predict_all()
dc.SE_POS["any"] = SE["clipped"]
versions["clipped + hub"] = predict_all(hub=S_HUB)

# ---- noise floor of the primary version (clipped)
WIL = np.array([dc.wilson_interval(k, 20)[1:] for k in range(21)])
keys = sorted(cells)
P = np.array([[versions["clipped"][k][t] for t in sorted(versions["clipped"][k])] for k in keys])  # 27 x 20
preds = P.mean(1)
groups = [[i for i, k in enumerate(keys) if (cells[k][0]["topology"], cells[k][0]["operator"]) == gr]
          for gr in itertools.product(("chain", "net", "star"), rc.GRADES)]
rng = np.random.default_rng(0)
K = (rng.random((N_SIM,) + P.shape) < P).sum(-1)
m = K / 20
mae = np.abs(m - preds).mean(-1)
inci = ((WIL[K, 0] <= preds) & (preds <= WIL[K, 1])).mean(-1)
gbias = np.max([np.abs((m - preds)[:, idx].mean(-1)) for idx in groups], axis=0)


def q(x):
    return dict(mean=float(x.mean()), q05=float(np.quantile(x, 0.05)), q95=float(np.quantile(x, 0.95)))


floor = {"MAE": q(mae), "share in CI": q(inci), "max |group bias|": q(gbias)}
p_pass = {"MAE <= 0.07": float((mae <= 0.07).mean()), "in CI >= 0.85": float((inci >= 0.85).mean())}
for thr in (0.08, 0.09, 0.10):
    p_pass[f"group bias <= {thr:.2f}"] = float((gbias <= thr).mean())
    p_pass[f"all three at {thr:.2f}"] = float(((mae <= 0.07) & (inci >= 0.85) & (gbias <= thr)).mean())

print("\nnoise floor (clipped version, 27 cells x 20 runs, model exactly right):")
for k, v in floor.items():
    print(f"  {k:18s} mean {v['mean']:.3f}  5-95% [{v['q05']:.3f}, {v['q95']:.3f}]")
print("P(pass | model exactly right):", {k: round(v, 3) for k, v in p_pass.items()})
print(f"\n{'cell':40s} " + " ".join(f"{n:>14s}" for n in versions) + "   Qwen locked")
for k in keys:
    print(f"{k:40s} " + " ".join(f"{np.mean(list(versions[n][k].values())):14.3f}" for n in versions)
          + f"   {locked[k]['pred']:.3f}")
for n in versions:
    if n != "clipped":
        d = np.mean([abs(np.mean(list(versions[n][k].values())) - np.mean(list(versions["clipped"][k].values())))
                     for k in keys])
        print(f"mean |{n} - clipped| over cells: {d:.4f}")

json.dump(dict(model="variant L (p3r5a_devcheck.py) with Granite 4.2 8B inputs; cell set 7A (user 2026-10-03)",
               primary="clipped", s_E={k: v for k, v in SE.items()}, s_hub=S_HUB,
               tasks=[t["task_id"] for t in tasks[20:40]],
               cells={k: dict(topology=cells[k][0]["topology"], operator=cells[k][0]["operator"],
                              eps_c=cells[k][0]["eps_c"], eps_a=cells[k][0]["eps_a"],
                              **{f"pred_{n.replace(' + ', '_')}": float(np.mean(list(versions[n][k].values())))
                                 for n in versions},
                              per_task=versions["clipped"][k]) for k in keys},
               noise_floor=floor, p_pass_if_model_exact=p_pass), open(OUT, "w"), indent=1)
print(f"\nwrote {OUT}")
