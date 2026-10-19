"""Offline kappa-hat for the real detectors (Proposition 3). No GPU.

Seeded faults (FM-2.6, injected by us) sit outside the agents' blind spot, so a detector's seeded miss rate is
its miss rate m0 there; natural faults (the agents' own wrong answers) are where the blind spot lives. With
Proposition 3's latent blind spot B and a full miss inside it (m1 = 1), the share of natural faults inside the
blind spot is
    kappa_hat = (eps_c,natural - eps_c,seeded) / (1 - eps_c,seeded)
(seeded eps_c on decided messages). Coupling to task difficulty: Spearman correlation, over the tasks with
natural faults, between the detector's per-task natural miss rate and the task's message wrong rate m_t (share of
the task's natural messages that are wrong; not the final-answer wrong rate w_t used elsewhere).
For the two detectors that solve the task themselves (judge, self-consistency) also the phi correlation
between the agents' message errors and the detector's own-answer errors (report_card.kappa's definition).
95% CIs: 2,000 task-bootstrap resamples (natural and seeded messages resampled together by task).

    python -u scripts/p4r3_kappa.py
"""
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
CWD = os.getcwd()
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import p4r2_score as ps  # noqa: E402 -- chdirs into AEGIS; every path below is absolute

R = REPO_ROOT / "results"
# best version of each of the four PRMs, read from p4r2_prm_select.py's output:
# detector -> (file, message score, flag threshold). run_p4r5_live.py runs all four.
AGGS = {"min": np.min, "mean": np.mean, "prod": np.prod, "last": lambda p: p[-1],
        "geo": lambda p: float(np.exp(np.mean(np.log(np.clip(p, 1e-12, 1))))),
        "min_after_first": lambda p: np.min(p[1:]) if len(p) > 1 else p[0]}  # as p4r2_prm_select.AGGS
PRM_BEST = {f"prm_{k}": (f"p4r2_prmv_{k}_{v['seg']}.jsonl", AGGS[v["agg"]], v["threshold"])
            for k, v in json.load(open(R / "p4r2_prm_select.json")).items()}


def load_flags():
    """detector -> {message id: flag or None (abstained)}."""
    out = {}
    for det in ("judge", "selfcons"):
        out[det] = {r["id"]: None if r["abstained"] else bool(r["flag"])
                    for r in map(json.loads, open(R / f"p4r2_{det}_scores.jsonl"))}
    for det, (f, agg, thr) in PRM_BEST.items():
        out[det] = {r["id"]: None if r["abstained"] else bool(agg(r["p"]) < thr)
                    for r in map(json.loads, open(R / f))}
    return out


def own_errors(msgs, tasks):
    """detector -> {task_id: own answer wrong (bool) or None}: the judge's shown blind solve, self-consistency's
    majority re-solve (5% matcher, unit-stripped, as everywhere)."""
    gold = {t: str(tasks[t]["reference_answer"]) for t in tasks}
    wrong = lambda a, t: None if a is None else not bool(ps.scibench_match(a, gold[t]))  # noqa: E731
    judge, sc = {}, {}
    for r in map(json.loads, open(R / "p4r2_judge_scores.jsonl")):
        t = msgs[r["id"]]["task_id"]
        if not r["abstained"] and t not in judge:
            judge[t] = wrong(r["metadata"].get("own_boxed"), t)
    for r in map(json.loads, open(R / "p4r2_selfcons_scores.jsonl")):
        t = msgs[r["id"]]["task_id"]
        ans = [a for a in r["metadata"].get("resample_answers") or [] if a is not None]
        if t in sc or not ans:
            continue
        groups = []  # majority answer by the 5% matcher
        for a in ans:
            for g in groups:
                if ps.scibench_match(a, g[0]):
                    g.append(a)
                    break
            else:
                groups.append([a])
        sc[t] = wrong(max(groups, key=len)[0], t)
    return {"judge": judge, "selfcons": sc}


def kappa_gap(nat, seed):
    """nat / seed: lists of flags (decided only) on faulty messages."""
    e_nat, e_seed = 1 - np.mean(nat), 1 - np.mean(seed)
    return (e_nat - e_seed) / (1 - e_seed), e_nat, e_seed


def main():
    msgs = {m["id"]: m for m in map(json.loads, open(R / "p4r1_messages.jsonl"))}
    tasks = {t["task_id"]: t for t in ps.sw._load_tasks(40, seed=0)}
    flags = load_flags()
    nat = [m for m in msgs.values() if m["set"] == "natural" and m["split"] != "excluded" and m["wrong_grade"] is not None]
    seed = [m for m in msgs.values() if m["set"] == "seeded" and m["split"] != "excluded"]
    assert (len(nat), len(seed)) == (2477, 585)
    m_t = {t: np.mean([m["wrong_grade"] for m in nat if m["task_id"] == t]) for t in {m["task_id"] for m in nat}}
    by_task = defaultdict(lambda: ([], []))
    for m in nat:
        if m["wrong_grade"]:
            by_task[m["task_id"]][0].append(m["id"])
    for m in seed:
        by_task[m["task_id"]][1].append(m["id"])
    T = sorted({m["task_id"] for m in nat} | {m["task_id"] for m in seed})
    own = own_errors(msgs, tasks)
    rng = np.random.default_rng(0)
    boots = [rng.choice(T, len(T)) for _ in range(2000)]
    res = {}
    for det, F in flags.items():
        def stats(ts):
            n = [F[i] for t in ts for i in by_task[t][0] if F[i] is not None]
            s = [F[i] for t in ts for i in by_task[t][1] if F[i] is not None]
            return kappa_gap(n, s) if n and s else (np.nan,) * 3
        k, e_nat, e_seed = stats(T)
        bk = np.array([stats(b)[0] for b in boots])
        lo, hi = np.nanpercentile(bk, [2.5, 97.5])
        wt = [t for t in T if by_task[t][0]]
        miss_t = [1 - np.mean([F[i] for i in by_task[t][0] if F[i] is not None]) for t in wt]
        rho = spearmanr([m_t[t] for t in wt], miss_t).correlation
        row = dict(kappa_gap=k, ci=[lo, hi], eps_c_natural=e_nat, eps_c_seeded=e_seed, spearman_mt_miss=rho,
                   n_tasks_with_natural_faults=len(wt))
        if det in own:
            pairs = [(bool(m["wrong_grade"]), own[det][m["task_id"]]) for m in nat if own[det].get(m["task_id"]) is not None]
            a, b = np.array(pairs, dtype=float).T
            row["phi_own_answer"] = float(np.corrcoef(a, b)[0, 1])
            pt = defaultdict(list)
            for m in nat:
                if own[det].get(m["task_id"]) is not None:
                    pt[m["task_id"]].append((bool(m["wrong_grade"]), own[det][m["task_id"]]))
            tt = sorted(pt)
            bp = []
            for _ in range(2000):
                p = np.array([x for t in rng.choice(tt, len(tt)) for x in pt[t]], dtype=float)
                if p[:, 0].std() and p[:, 1].std():
                    bp.append(np.corrcoef(p[:, 0], p[:, 1])[0, 1])
            row["phi_ci"] = list(np.percentile(bp, [2.5, 97.5]))
            row["own_wrong_tasks"] = f"{sum(v for v in own[det].values() if v is not None)}/{sum(v is not None for v in own[det].values())}"
        res[det] = row
        print(det, json.dumps({k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in row.items()},
                              default=lambda x: [round(float(y), 3) for y in x]), flush=True)
    json.dump(res, open(R / "p4r3_kappa.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
