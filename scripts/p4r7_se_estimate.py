"""Granite's emptied-message reach s_E,v (chain/net, per position) and s_hub (star) from
results/p4r7_granite_se.jsonl (scripts/run_p4r7_se.py). No GPU. Same method as p3r5a_flag_replay.py sections 2-3.

Every run is reject, interior-only (final never flagged), synthetic (0.5, 0.5), kappa = 0, one seeded position.
Flags are rebuilt by p3r5a_flag_replay.replay (the final call's draw is made but not applied) and checked against
each run's recorded flag count. Flags are independent random draws, so flagged vs not flagged is randomized.

chain/net: y = final_wrong - Granite w_t (clean runs, 3 repeats). Every run seeds exactly one position, so the
per-position "seeded, missed" columns replace the intercept (they sum to 1). Two fits:
    split  per position: seeded & flagged (emptied), seeded & missed, sound & flagged (emptied), plus critic/aggregate
           calls flagged (count) and node_in flagged. s_E,v = the two "emptied" coefficients at v averaged, weighted by
           their run counts -- the method used for Qwen (p3r5a_devcheck.SE_POS["any"]).
    any    (check only) one pooled "emptied" column per position instead of the two.
star: y = final_wrong - Granite vote curve at the run's realized leaf mix (leaf 1 seeded: B, others G,
any flagged leaf E). Columns: hub flagged (hub always sound here -> s_hub), critic calls flagged, node_in flagged,
intercept.

    python -u scripts/p4r7_se_estimate.py
"""
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
ns = {}
exec((ROOT / "scripts" / "p3r5a_flag_replay.py").read_text().split("\nrows = [r for r")[0]
     .replace('R = Path(__file__).resolve().parents[1] / "results"', f'R = Path("{R}")')
     .replace("(Path(__file__).parent /", f'(Path("{ROOT}/scripts") /'), ns)
replay, ols, SEQ, TERMINAL = ns["replay"], ns["ols"], ns["SEQ"], ns["TERMINAL"]


def load(name):
    return [json.loads(l) for l in open(R / name)]


rows = [r for r in load("p4r7_granite_se.jsonl") if r["error"] is None]
assert len(rows) == 513
for r in rows:
    f = replay(r)
    r["_f"] = {k: v for k, v in f.items() if k != TERMINAL[r["topology"]]}
    assert sum(v[0] for v in r["_f"].values()) == r["n_flagged"]
print(f"{len(rows)} runs replayed, n_flagged reproduced exactly")

base = collections.defaultdict(list)
for q in load("p4r7_granite_baseline.jsonl"):
    if not q.get("error"):
        base[(q["topology"], q["task_id"])].append(q["final_wrong"])
assert all(len(v) == 3 for v in base.values())
W = {k: np.mean(v) for k, v in base.items()}
out = {}


def show(names, b, se, X):
    for nm, bb, s, c in zip(names, b, se, X.T):
        print(f"    {nm:40s} {bb:+.3f} ±{s:.3f}  n={int(c.sum())}")


print("\nchain/net reject, interior-only: excess wrong over Granite w_t (flagged = emptied)")
for topo in ("chain", "net"):
    rs = [r for r in rows if r["topology"] == topo]
    y = np.array([r["final_wrong"] - W[(topo, r["task_id"])] for r in rs])
    print(f"  {topo}: {len(rs)} runs, measured {np.mean([r['final_wrong'] for r in rs]):.3f}, "
          f"w_t {np.mean([W[(topo, r['task_id'])] for r in rs]):.3f}, mean excess {y.mean():+.3f}")
    other = lambda f: [sum(v[0] for (n, k), v in f.items() if k != "a" and n != "out"),  # noqa: E731
                       float(f[("in", "a")][0])]
    for fit in ("split", "any"):
        names, X = [], []
        for p in "012":
            names += ([f"pos{p} seeded, flagged", f"pos{p} seeded, missed", f"pos{p} sound, flagged"] if fit == "split"
                      else [f"pos{p} emptied (any)", f"pos{p} seeded, missed"])
        names += ["critic/aggregate calls flagged (count)", "node_in flagged"]
        for r in rs:
            row = []
            for p in "012":
                sd, fl = p in r["positions"], r["_f"][(p, "a")][0]
                row += ([float(sd and fl), float(sd and not fl), float(not sd and fl)] if fit == "split"
                        else [float(fl), float(sd and not fl)])
            X.append(row + other(r["_f"]))
        X = np.array(X)
        b, se = ols(X, y)
        print(f"   fit {fit}")
        show(names, b, se, X)
        out[f"{topo}|{fit}"] = {nm: [float(bb), float(s), int(c.sum())] for nm, bb, s, c in zip(names, b, se, X.T)}
        if fit == "split":
            sev = {p: float((b[3 * i] * X[:, 3 * i].sum() + b[3 * i + 2] * X[:, 3 * i + 2].sum())
                            / (X[:, 3 * i].sum() + X[:, 3 * i + 2].sum())) for i, p in enumerate("012")}
            print("    s_E,v (weighted mean of the two emptied coefficients): "
                  + "  ".join(f"pos{p} {v:+.3f}" for p, v in sev.items()))
            out[f"{topo}|s_E"] = sev

print("\nstar reject, interior-only: excess wrong over the Granite vote curve at the realized leaf mix")
g = collections.defaultdict(list)
for q in load("p4r7_granite_star_vote.jsonl"):
    g[(q["task_id"], "".join(sorted(q["mix"])))].append(q["final_wrong"])
G = {k: np.mean(v) for k, v in g.items()}
X, y = [], []
for r in (r for r in rows if r["topology"] == "star"):
    f = r["_f"]
    mix = "".join(sorted("E" if f[(l, "a")][0] else ("B" if l in r["positions"] else "G") for l in "123"))
    X.append([float(f[("0", "a")][0]), sum(f[(n, "c")][0] for n in "0123"), float(f[("in", "a")][0]), 1.0])
    y.append(r["final_wrong"] - G[(r["task_id"], mix)])
X, y = np.array(X), np.array(y)
b, se = ols(X, y)
names = ["hub sound, flagged (s_hub)", "critic calls flagged (count)", "node_in flagged", "intercept"]
print(f"  {len(y)} runs, mean excess {y.mean():+.3f}")
show(names, b, se, X)
out["star"] = {nm: [float(bb), float(s), int(c.sum())] for nm, bb, s, c in zip(names, b, se, X.T)}
json.dump(out, open(R / "p4r7_se_estimate.json", "w"), indent=1)
print(f"\nwrote {R / 'p4r7_se_estimate.json'}")
