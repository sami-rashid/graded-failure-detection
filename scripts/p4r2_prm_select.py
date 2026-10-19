"""PRM study: pick the best version of each PRM from the step probabilities saved by
scripts/p4r2_prm_variants.py (no GPU).

For every results/p4r2_prmv_{prm}_{seg}.jsonl and every message score
  min | mean | prod (product) | geo (geometric mean) | last | min_after_first
it reports, on the 2,477 natural messages of 39 tasks: AUROC (natural-wrong vs sound), with dev (tasks 0-19)
and held-out (20-39) separately. The version with the highest all-task AUROC is chosen per PRM; its flag
threshold is the one maximising J = (1 - eps_c,natural) - eps_a on the thresholds in a 0.01 grid, also
shown for dev-chosen threshold applied to held-out. The chosen rule then gets the fitness-bar numbers with
task-bootstrap CIs (p4r2_prm_fitness.metrics) and seeded eps_c (decided / abstentions as misses).

    python -u scripts/p4r2_prm_select.py [--prm granite qwen versa llamaprm]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from p4r2_prm_fitness import auroc, metrics  # noqa: E402

R = REPO_ROOT / "results"
AGGS = {
    "min": np.min, "mean": np.mean, "prod": np.prod, "geo": lambda p: float(np.exp(np.mean(np.log(np.clip(p, 1e-12, 1))))),
    "last": lambda p: p[-1], "min_after_first": lambda p: np.min(p[1:]) if len(p) > 1 else p[0],
}
GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path))}


def j_at(rows, thr):
    """rows: (wrong, abstained, s) with s = aggregated P(correct); flag iff s < thr (abstain = no flag)."""
    w = [(not a) and s < thr for wr, a, s in rows if wr]
    c = [(not a) and s < thr for wr, a, s in rows if not wr]
    return np.mean(w) - np.mean(c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prm", nargs="+", default=["granite", "qwen", "versa", "llamaprm"])
    ap.add_argument("--out", default=str(R / "p4r2_prm_select.json"))
    args = ap.parse_args()
    msgs = {m["id"]: m for m in map(json.loads, (R / "p4r1_messages.jsonl").open())}
    nat = {i: m for i, m in msgs.items() if m["set"] == "natural" and m["split"] != "excluded" and m["wrong_grade"] is not None}
    seeded = [i for i, m in msgs.items() if m["set"] == "seeded" and m["split"] != "excluded"]
    report = {}
    for prm in args.prm:
        files = sorted(R.glob(f"p4r2_prmv_{prm}_*.jsonl"))
        if not files:
            print(f"{prm}: no score files yet")
            continue
        cands = []
        print(f"\n=== {prm}")
        for f in files:
            seg = f.stem.split(f"p4r2_prmv_{prm}_")[1]
            S = load(f)
            if nat.keys() - S.keys():
                print(f"  {seg}: incomplete ({len(nat.keys() - S.keys())} natural messages missing), skipped")
                continue
            for agg, fn in AGGS.items():
                def rows(ids):
                    return [(nat[i]["wrong_grade"], S[i]["abstained"], 1.0 if S[i]["abstained"] else float(fn(np.array(S[i]["p"])))) for i in ids]
                au = {}
                for name, ids in (("all", list(nat)), ("dev", [i for i in nat if nat[i]["split"] == "dev"]),
                                  ("heldout", [i for i in nat if nat[i]["split"] == "heldout"])):
                    rs = [r for r in rows(ids) if not r[1]]
                    au[name] = auroc(np.array([1 - s for w, a, s in rs if w]), np.array([1 - s for w, a, s in rs if not w]))
                cands.append((au["all"], seg, agg, au))
                print(f"  {seg:10s} {agg:16s} AUROC all {au['all']:.3f}  dev {au['dev']:.3f}  held-out {au['heldout']:.3f}")
        if not cands:
            continue
        _, seg, agg, au = max(cands, key=lambda c: c[0])
        S, fn = load(R / f"p4r2_prmv_{prm}_{seg}.jsonl"), AGGS[agg]

        def agg_s(i):
            return 1.0 if S[i]["abstained"] else float(fn(np.array(S[i]["p"])))
        allrows = [(nat[i]["wrong_grade"], S[i]["abstained"], agg_s(i)) for i in nat]
        thr = float(max(GRID, key=lambda t: j_at(allrows, t)))
        devrows = [(nat[i]["wrong_grade"], S[i]["abstained"], agg_s(i)) for i in nat if nat[i]["split"] == "dev"]
        hrows = [(nat[i]["wrong_grade"], S[i]["abstained"], agg_s(i)) for i in nat if nat[i]["split"] == "heldout"]
        thr_dev = float(max(GRID, key=lambda t: j_at(devrows, t)))
        by_task = defaultdict(list)
        for i in nat:
            by_task[nat[i]["task_id"]].append((nat[i]["wrong_grade"], S[i]["abstained"], 1 - agg_s(i), agg_s(i) < thr))
        tids = sorted(by_task)
        point = metrics([r for t in tids for r in by_task[t]])
        rng, boot = np.random.default_rng(0), defaultdict(list)
        for _ in range(2000):
            pick = rng.choice(len(tids), len(tids), replace=True)
            for k, v in metrics([r for k2 in pick for r in by_task[tids[k2]]]).items():
                if v is not None and not np.isnan(v):
                    boot[k].append(v)
        ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}
        dec = [i for i in seeded if i in S and not S[i]["abstained"]]
        eps_seed_dec = 1 - np.mean([agg_s(i) < thr for i in dec])
        eps_seed_all = 1 - np.mean([(i in S and not S[i]["abstained"]) and agg_s(i) < thr for i in seeded])
        res = {"seg": seg, "agg": agg, "threshold": thr, "auroc_split": au,
               "threshold_dev_only": thr_dev, "J_heldout_at_dev_threshold": float(j_at(hrows, thr_dev)),
               "point": {k: None if v is None else float(v) for k, v in point.items()}, "ci95": ci,
               "eps_c_seeded_decided": float(eps_seed_dec), "eps_c_seeded_abstain_as_miss": float(eps_seed_all),
               "bar": {"a_coverage": bool(point["coverage"] >= .95),
                       "b_auroc": bool(point["auroc"] >= .60 and ci["auroc"][0] > .5),
                       "c_J": bool(point["J"] >= .10 and ci["J"][0] > 0)}}
        report[prm] = res
        print(f"  BEST {seg}/{agg}, flag iff score < {thr:.2f} (dev-only choice {thr_dev:.2f} -> held-out J "
              f"{res['J_heldout_at_dev_threshold']:.3f})")
        for k in ("coverage", "auroc", "eps_c", "eps_a", "J"):
            print(f"    {k:>8} {point[k]:.3f}  CI [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")
        print(f"    seeded eps_c decided {eps_seed_dec:.3f}, abstentions as misses {eps_seed_all:.3f}; bar {res['bar']}")
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
