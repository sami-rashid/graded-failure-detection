"""PRM fitness check against a pass bar fixed before grading. No GPU.

Reads results/p4r2_prm_scores.jsonl (scripts/p4r2_score.py --detector prm) and grades it on the 2,477
natural messages of all 39 tasks (label `wrong_grade`). All three must hold; CIs are 95% percentile
intervals from 2,000 bootstrap resamples of the 39 tasks (messages cluster by task), seed 0:
  (a) coverage: scored (not abstained) messages >= 95%;
  (b) AUROC of the fault score (1 - lowest step P(Y)) on scored messages, natural-wrong vs sound,
      >= 0.60 with CI lower bound > 0.50;
  (c) J = (1 - eps_c,natural) - eps_a at the fixed rule "flag iff lowest step P(Y) < 0.5" >= 0.10 with
      CI lower bound > 0. An abstention counts as no flag (the operator would not act on it).
p4r2_prm_select.py imports its metrics.

    python -u scripts/p4r2_prm_fitness.py
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
R = REPO_ROOT / "results"


def auroc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie) (Mann-Whitney), None if a class is empty."""
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def metrics(rows):
    """rows: (wrong, abstained, score, flag). Returns coverage, AUROC, eps_c, eps_a, J."""
    wrong = np.array([r[0] for r in rows], bool)
    abst = np.array([r[1] for r in rows], bool)
    score = np.array([r[2] for r in rows], float)
    flag = np.array([r[3] for r in rows], bool) & ~abst
    sc = ~abst
    eps_c = 1 - flag[wrong].mean() if wrong.any() else np.nan
    eps_a = flag[~wrong].mean() if (~wrong).any() else np.nan
    return {"coverage": sc.mean(), "auroc": auroc(score[sc & wrong], score[sc & ~wrong]),
            "eps_c": eps_c, "eps_a": eps_a, "J": (1 - eps_c) - eps_a}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default=str(R / "p4r2_prm_scores.jsonl"))
    ap.add_argument("--out", default=str(R / "p4r2_prm_fitness.json"))
    args = ap.parse_args()
    msgs = {m["id"]: m for m in map(json.loads, (R / "p4r1_messages.jsonl").open())}
    nat = {i: m for i, m in msgs.items() if m["set"] == "natural" and m["split"] != "excluded"
           and m["wrong_grade"] is not None}
    scores = {r["id"]: r for r in map(json.loads, open(args.scores))}
    missing = nat.keys() - scores.keys()
    if missing:
        sys.exit(f"{len(missing)} of {len(nat)} natural messages have no score row; finish the scoring run first")
    by_task = defaultdict(list)
    for i, m in nat.items():
        s = scores[i]
        by_task[m["task_id"]].append((m["wrong_grade"], bool(s["abstained"]), s["score"], s["flag"]))
    tids = sorted(by_task)
    assert len(tids) == 39 and sum(map(len, by_task.values())) == 2477
    point = metrics([r for t in tids for r in by_task[t]])
    rng = np.random.default_rng(0)
    boot = defaultdict(list)
    for _ in range(2000):
        pick = rng.choice(len(tids), len(tids), replace=True)
        mb = metrics([r for k in pick for r in by_task[tids[k]]])
        for k, v in mb.items():
            if v is not None and not np.isnan(v):
                boot[k].append(v)
    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in boot.items()}
    checks = {
        "a_coverage": bool(point["coverage"] >= 0.95),
        "b_auroc": bool(point["auroc"] is not None and point["auroc"] >= 0.60 and ci["auroc"][0] > 0.50),
        "c_J": bool(point["J"] >= 0.10 and ci["J"][0] > 0),
    }
    res = {"n_messages": 2477, "n_tasks": 39, "point": {k: None if v is None else float(v) for k, v in point.items()},
           "ci95": ci, "checks": checks, "pass": all(checks.values())}
    for k in ("coverage", "auroc", "eps_c", "eps_a", "J"):
        print(f"{k:>8} {res['point'][k]:.3f}  CI [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")
    print("checks:", checks, "->", "PASS" if res["pass"] else "FAIL")
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
