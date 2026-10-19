"""Which flagged messages actually cost accuracy in the development sweep, from an exact replay of
every run's detector draws (no GPU). SciBench-588 dropped.

SyntheticDetector draws one uniform per check from default_rng(seed), in macnet's fixed call order
(p3diag_replay_reject.SEQ); retry and critique recheck every redraw (up to 3) with the same label, one draw
each. This reproduces n_flagged/n_calls of all 6,300 development runs. Because flags are independent random
draws, "this call was flagged" vs "not flagged" is a randomized comparison.

Sections: (1) level check at grade (0,0); (2) reject, chain/net: excess wrong over the clean runs' w_t by
position and flag state (runs whose final message was not flagged; OLS); (3) reject, star: excess over the
vote curve at each run's realized leaf mix; (4) retry/critique, chain/net interior, as (2); (5) flagged
final message: measured vs the operator replays' per-attempt rates, pooled over 40 tasks / the development
tasks / per task.

    python scripts/p3r5a_flag_replay.py
"""
import collections
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
exec((Path(__file__).parent / "p3diag_replay_reject.py").read_text().split("rows = [")[0])  # SEQ, TERMINAL
OPN = {"retry": "retry", "critique_and_revise": "critique_clean"}
STAR_LEAVES = {"0": "", "1": "1", "hub+1leaf": "1", "2leaves": "12", "hub+2leaves": "12", "3leaves": "123",
               "all4": "123"}


def load(name):
    return [json.loads(l) for l in open(R / name)]


def replay(r):
    """{(node, kind): (flagged, attempts used)}; rechecks only for retry/critique."""
    rng = np.random.default_rng(r["seed"])
    out = {}
    for node, kind in SEQ[r["topology"]]:
        faulty = kind == "a" and node in r["positions"]
        draw = lambda: (rng.random() >= r["eps_c"]) if faulty else (rng.random() < r["eps_a"])  # noqa: E731
        flag, att = draw(), 0
        if flag and r["operator"] != "reject":
            for _ in range(3):
                att += 1
                if not draw():
                    break
        out[(node, kind)] = (flag, att)
    return out


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    return b, np.sqrt(np.diag(res @ res / (len(y) - X.shape[1]) * np.linalg.pinv(X.T @ X)))


rows = [r for r in load("p3_sweep_merged.jsonl") if r["task_id"] != "SciBench-588"]
for r in rows:
    r["_f"] = replay(r)
assert all(sum(v[0] for v in r["_f"].values()) == r["n_flagged"] for r in rows)
print(f"{len(rows)} P3 runs replayed, n_flagged reproduced exactly")

base = collections.defaultdict(list)
for q in load("p3r_baseline_merged.jsonl"):
    base[(q["topology"], q["task_id"])].append(q["final_wrong"])
W = {k: np.mean(v) for k, v in base.items()}

print("\n(1) grade (0,0): measured vs w_t")
for topo in ("chain", "net", "star"):
    for op in ("retry", "reject"):
        rs = [r for r in rows if r["topology"] == topo and r["operator"] == op and r["eps_c"] == r["eps_a"] == 0]
        m, w = np.mean([r["final_wrong"] for r in rs]), np.mean([W[(topo, r["task_id"])] for r in rs])
        print(f"  {topo:5s} {op:6s} n={len(rs)} measured {m:.3f} w_t {w:.3f} diff {m - w:+.3f}")


def interior_table(op, topo):
    rs = [r for r in rows if r["operator"] == op and r["topology"] == topo and not r["_f"][TERMINAL[topo]][0]]
    names = [f"pos{p} {s}" for p in "012" for s in ("seeded, flagged", "seeded, missed", "sound, flagged")]
    names += ["critic/aggregate calls flagged (count)", "node_in flagged", "intercept"]
    X = []
    for r in rs:
        f, row = r["_f"], []
        for p in "012":
            sd, fl = p in r["positions"], r["_f"][(p, "a")][0]
            row += [float(sd and fl), float(sd and not fl), float(not sd and fl)]
        row += [sum(v[0] for (n, k), v in f.items() if k != "a" and (n, k) != TERMINAL[topo] and n != "out"),
                float(f[("in", "a")][0]), 1.0]
        X.append(row)
    X = np.array(X)
    b, se = ols(X, np.array([r["final_wrong"] - W[(topo, r["task_id"])] for r in rs]))
    print(f"  {topo} ({len(rs)} runs, final not flagged)")
    for nm, bb, s, c in zip(names, b, se, X.T):
        print(f"    {nm:40s} {bb:+.3f} ±{s:.3f}  n={int(c.sum()) if nm != 'intercept' else len(rs)}")


print("\n(2) reject: excess wrong over w_t (flagged = emptied)")
for topo in ("chain", "net"):
    interior_table("reject", topo)

print("\n(3) reject, star: excess wrong over the vote curve at the realized leaf mix")
g = collections.defaultdict(list)
for q in load("p3r_star_vote.jsonl"):
    g[(q["task_id"], "".join(sorted(q["mix"])))].append(q["final_wrong"])
G = {k: np.mean(v) for k, v in g.items()}
X, y = [], []
for r in rows:
    if r["topology"] != "star" or r["operator"] != "reject" or r["_f"][TERMINAL["star"]][0]:
        continue
    f, pos = r["_f"], r["cell"].split("|")[2]
    mix = "".join(sorted("E" if f[(l, "a")][0] else ("B" if l in STAR_LEAVES[pos] else "G") for l in "123"))
    hub = "0" in r["positions"]
    X.append([float(hub and f[("0", "a")][0]), float(hub and not f[("0", "a")][0]),
              float(not hub and f[("0", "a")][0]), sum(f[(n, "c")][0] for n in "0123"), float(f[("in", "a")][0]), 1.0])
    y.append(r["final_wrong"] - G[(r["task_id"], mix)])
X, y = np.array(X), np.array(y)
b, se = ols(X, y)
print(f"  {len(y)} runs, mean excess {y.mean():+.3f}")
for nm, bb, s, c in zip(["hub seeded, flagged", "hub seeded, missed", "hub sound, flagged",
                         "critic calls flagged (count)", "node_in flagged", "intercept"], b, se, X.T):
    print(f"    {nm:40s} {bb:+.3f} ±{s:.3f}  n={int(c.sum())}")

print("\n(4) retry / critique, chain/net interior: excess wrong over w_t (flagged = redone)")
for op in OPN:
    print(f" {op}")
    for topo in ("chain", "net"):
        interior_table(op, topo)

print("\n(5) flagged final message: measured vs P3R.3 per-attempt draft correctness")
D = collections.defaultdict(list)
for f in ("p3r_operators_s0.jsonl", "p3r_operators_s1.jsonl"):
    for q in load(f):
        if q["role"] == "final":
            D[(q["topology"], q["op"], q["clean_wrong"], q["attempt"], q["task_id"])].append(not q["wrong"])
p3_tasks = sorted({r["task_id"] for r in rows})
all_tasks = sorted({k[4] for k in D})


def rate(topo, op, cw, a, tasks):
    v = [x for t in tasks for x in D.get((topo, op, cw, a, t), [])]
    return np.mean(v) if v else 0.0  # no chains: weight is w_t = 0 or 1 for that task


for op, o in OPN.items():
    for topo in ("chain", "net", "star"):
        ff = [r for r in rows if r["operator"] == op and r["topology"] == topo and r["_f"][TERMINAL[topo]][0]]
        preds = {}
        for name, tasks in (("pooled 40", all_tasks), ("P3 tasks", p3_tasks), ("per task", None)):
            pr = []
            for r in ff:
                a, t = r["_f"][TERMINAL[topo]][1], r["task_id"]
                ts, w = [t] if tasks is None else tasks, W[(topo, t)]
                pr.append(1 - ((1 - w) * rate(topo, o, False, a, ts) + w * rate(topo, o, True, a, ts)))
            preds[name] = np.mean(pr)
        print(f"  {op[:8]:8s} {topo:5s} n={len(ff):3d} measured {np.mean([r['final_wrong'] for r in ff]):.3f}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in preds.items()))
