"""Replay the SyntheticDetector's flag sequence for every reject run of the development sweep
(reject never re-queries the detector, so the RNG stream is exactly one draw per call in macnet's
fixed call order). p3r5a_flag_replay.py reuses its call sequence (SEQ, TERMINAL).
"""
import json, collections
import numpy as np

# (node, kind) call order per topology, derived from macnet_main.graph_inference. net: the two
# aggregate calls after node 1 fire in set-iteration order (3 then 2) -- verified: this order
# reproduces every reject row's recorded n_flagged/n_calls exactly.
SEQ = {
    "chain": [("in","a"),("0","c"),("0","a"),("1","c"),("1","a"),("2","c"),("2","a"),("3","c"),("3","a"),("out","c"),("out","a")],
    "net":   [("in","a"),("0","c"),("0","a"),("1","c"),("1","a"),("3","g"),("2","g"),("2","c"),("2","a"),("3","g2"),("3","c"),("3","a"),("out","c"),("out","a")],
    "star":  [("in","a"),("0","c"),("0","a"),("1","c"),("1","a"),("2","c"),("2","a"),("3","c"),("3","a"),("out","g"),("out","c"),("out","a")],
}
TERMINAL = {"chain": ("3","a"), "net": ("3","a"), "star": ("out","g")}

def replay(r):
    seq = SEQ[r["topology"]]
    rng = np.random.default_rng(r["seed"])
    flags = {}
    for node, kind in seq:
        u = rng.random()
        faulty = kind == "a" and node in r["positions"]
        flags[(node, kind)] = (u >= r["eps_c"]) if faulty else (u < r["eps_a"])
    return flags

rows = [json.loads(l) for l in open("results/p3_sweep_merged.jsonl")]
rej = [r for r in rows if r["operator"] == "reject"]
mism = 0
for r in rej:
    f = replay(r)
    r["_flags"] = f
    if sum(f.values()) != r["n_flagged"] or len(SEQ[r["topology"]]) != r["n_calls"]:
        mism += 1
print("reject rows", len(rej), "n_flagged/n_calls mismatches:", mism)

HARD = {"SciBench-185", "SciBench-588", "SciBench-110", "SciBench-271"}
for topo in ("chain", "net", "star"):
    t = TERMINAL[topo]
    tab = collections.defaultdict(lambda: [0, 0])
    for r in rej:
        if r["topology"] != topo or r["task_id"] in HARD:
            continue
        key = ("terminal flagged" if r["_flags"][t] else "terminal clean",)
        tab[key][0] += r["final_wrong"]; tab[key][1] += 1
    print(topo, {k: (v[1], round(v[0] / v[1], 3)) for k, v in tab.items()})
