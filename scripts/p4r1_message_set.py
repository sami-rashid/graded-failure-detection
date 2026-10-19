r"""Message set and labels for grading the real detectors offline. No GPU.

Natural set: every recorded call of the 360 clean runs (results/p3r_baseline_merged.jsonl), tagged with its
macnet role; a call whose text has a \boxed{...} answer is labelled wrong/sound by the live runs' own scorer
(run_p3_sweep._score: last boxed answer, SciBench 5% tolerance), in the main thread.
Seeded set: the FM-2.6 corruptions of clean-run messages already saved by the operator and star vote replays
with the live ClaimSeeder + corruptor (chain/net: one position per run,
results/p3r_operator_corruptions_s{0,1}.jsonl; star: leaves 1/2/3 of every run,
results/p3r_star_leaf_corruptions.jsonl) -- the same seeding the live runs apply. Labelled the same way; a
seeded message counts as a fault whatever its answer (as in the synthetic model), its answer label is kept.
Two labels per message:
  wrong        the live scorer's verdict (unparseable answer = wrong);
  wrong_grade  the detector-grading label: whether the message's answer is right. Where the live matcher
               cannot parse the boxed answer, it is retried with the unit stripped, and SciBench-549's exact
               form 1 - Phi(0.2) / Phi(-0.2) (= 0.4207, the gold) counts as right; still unparseable -> None
               (unscorable, left out of grading). Critic calls get None: their box holds a verdict
               ("<INFO>No revision needed"), not an answer.
Split: dev = task index 0-19 without SciBench-588, heldout = 20-39.

Audit (dataset-wide invariants, not sampled rows): see audit() -- any failure raises.

    python -u scripts/p4r1_message_set.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_p3_sweep as sw  # noqa: E402 -- chdirs into AEGIS; every path below is absolute
from mas_hal.detectors.execution_grounding import _last_boxed, _scibench_tolerant_match  # noqa: E402

R = REPO_ROOT / "results"
OUT = R / "p4r1_messages.jsonl"
SUMMARY = R / "p4r1_summary.json"
EXCLUDED = "SciBench-588"
PROMPT_KIND = {"As an answer quality reviewer": "critic",
               "Optimize answers based on review suggestions": "actor",
               "You are an experienced information synthesis expert": "aggregate"}
FINAL = {"chain": ("3", 1), "net": ("3", 3), "star": ("-2", 0)}  # (node, round) of the final answer


def kind(prompt):
    k = [v for p, v in PROMPT_KIND.items() if prompt.lstrip().startswith(p)]
    assert len(k) == 1, prompt[:80]
    return k[0]


def role(topo, node, rnd, k):
    if (node, rnd) == FINAL[topo]:
        return "final"
    if k == "critic":
        return "critic"
    if node == "-2":
        return "out_discarded"  # node_out's own critic/actor: never read
    if k == "aggregate":
        return "aggregate_discarded"  # net nodes 2/3: stored in generated_answer, never read
    if node == "-1":
        return "node_in"
    if topo == "star":
        return "hub" if node == "0" else "leaf"
    return "interior"


def label(text, task):
    """(boxed answer, raw match, wrong) -- wrong exactly as run_p3_sweep._score (match is not True)."""
    boxed = _last_boxed(text) if text else None
    if boxed is None:
        return None, None, None
    m = _scibench_tolerant_match(boxed, task["reference_answer"], unit=(task.get("extra") or {}).get("unit"))
    return boxed, m, m is not True


def strip_units(boxed):
    """Drop the first \\mathrm/\\text/\\operatorname unit macro and everything after it."""
    boxed = re.sub(r"\\(?:mathrm|text|operatorname)\{[^{}]*(\{[^{}]*\}[^{}]*)*\}.*$", "", boxed)
    return boxed.replace("\\,", " ").replace("~", " ").strip()


def grade_label(r, task):
    if r["kind"] == "critic" or r["boxed"] is None:
        return None
    if r["match"]:
        return False
    # right if the unit-stripped form matches, also when the raw form parsed to a wrong number
    # ("4.68 \\times 10^{-19} \\text{ N}" in SciBench-387; 8 labels)
    m = _scibench_tolerant_match(strip_units(r["boxed"]), task["reference_answer"],
                                 unit=(task.get("extra") or {}).get("unit"))
    if m is None and task["task_id"] == "SciBench-549" and re.sub(r"\s", "", r["boxed"]) in ("1-\\Phi(0.2)", "\\Phi(-0.2)"):
        m = True
    if m:
        return False
    if r["match"] is False:
        return True
    return None if m is None else not m


def main():
    tasks = sw._load_tasks(40, seed=0)
    tidx = {t["task_id"]: i for i, t in enumerate(tasks)}
    task = {t["task_id"]: t for t in tasks}
    split = {tid: ("excluded" if tid == EXCLUDED else "dev" if i < 20 else "heldout") for tid, i in tidx.items()}
    runs = [json.loads(l) for l in open(R / "p3r_baseline_merged.jsonl", encoding="utf-8")]

    rows, calls_by = [], {}
    for run in runs:
        topo, tid, rep = run["topology"], run["task_id"], run["repeat"]
        seen = Counter()
        for ci, c in enumerate(run["calls"]):
            node = str(c["node_id"])
            rnd = seen[node]
            seen[node] += 1
            k = kind(c["prompt"])
            boxed, m, wrong = label(c["content"], task[tid])
            rows.append(dict(id=f"{topo}|{tid}|{rep}|{ci}", set="natural", topology=topo, task_id=tid,
                             task_idx=tidx[tid], split=split[tid], repeat=rep, call_idx=ci, node=node,
                             round=rnd, kind=k, role=role(topo, node, rnd, k), text=c["content"],
                             boxed=boxed, match=m, wrong=wrong))
            calls_by[(topo, tid, rep, node, rnd)] = (ci, c["content"])

    seeded_src = [dict(r, topology=r["topology"]) for s in (0, 1)
                  for r in map(json.loads, open(R / f"p3r_operator_corruptions_s{s}.jsonl", encoding="utf-8"))]
    seeded_src += [dict(topology="star", task_id=r["task_id"], repeat=r["repeat"], node=r["leaf"], round=1,
                        corrupted=r["corrupted"])
                   for r in map(json.loads, open(R / "p3r_star_leaf_corruptions.jsonl", encoding="utf-8"))]
    by_id = {r["id"]: r for r in rows}
    for s in seeded_src:
        topo, tid, rep, node, rnd = s["topology"], s["task_id"], s["repeat"], str(s["node"]), s["round"]
        ci, orig = calls_by[(topo, tid, rep, node, rnd)]
        nat = by_id[f"{topo}|{tid}|{rep}|{ci}"]
        boxed, m, wrong = label(s["corrupted"], task[tid])
        rows.append(dict(nat, id=f"{nat['id']}|seeded", set="seeded", text=s["corrupted"], boxed=boxed, match=m,
                         wrong=wrong, original_wrong=nat["wrong"]))

    for r in rows:
        r["wrong_grade"] = grade_label(r, task[r["task_id"]])
    for r in rows:
        if r["set"] == "seeded":
            r["original_wrong_grade"] = by_id[r["id"].removesuffix("|seeded")]["wrong_grade"]

    audit(rows, runs, tasks, seeded_src, calls_by)

    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def tab(sel):
        c = Counter((r["topology"], r["role"]) for r in sel)
        w = Counter((r["topology"], r["role"]) for r in sel if r["wrong_grade"])
        return {f"{t}|{ro}": dict(n=n, wrong=w[(t, ro)], rate=round(w[(t, ro)] / n, 3)) for (t, ro), n in sorted(c.items())}

    summary = {}
    for sp in ("dev", "heldout"):
        allnat = [r for r in rows if r["set"] == "natural" and r["split"] == sp]
        nat = [r for r in allnat if r["wrong_grade"] is not None]
        sd = [r for r in rows if r["set"] == "seeded" and r["split"] == sp]
        summary[sp] = dict(
            n_tasks=len({r["task_id"] for r in nat}),
            natural_graded=dict(n=len(nat), wrong=sum(r["wrong_grade"] for r in nat),
                                rate=round(sum(r["wrong_grade"] for r in nat) / len(nat), 3),
                                live_scorer_rate=round(sum(r["wrong"] for r in nat) / len(nat), 3),
                                rescued_by_unit_strip_or_phi=sum(r["match"] is None for r in nat),
                                by_topology={t: sum(r["topology"] == t for r in nat) for t in ("chain", "net", "star")},
                                by_role=tab(nat)),
            natural_left_out=dict(calls=len(allnat),
                                  critic_calls=sum(r["kind"] == "critic" for r in allnat),
                                  critic_calls_with_box=sum(r["kind"] == "critic" and r["boxed"] is not None for r in allnat),
                                  answer_calls_without_box=Counter(r["role"] for r in allnat
                                                                   if r["kind"] != "critic" and r["boxed"] is None),
                                  answer_calls_unscorable=sum(r["kind"] != "critic" and r["boxed"] is not None
                                                              and r["wrong_grade"] is None for r in allnat)),
            seeded=dict(n=len(sd), answer_wrong=sum(r["wrong_grade"] is True for r in sd),
                        answer_right=sum(r["wrong_grade"] is False for r in sd),
                        no_box_or_unscorable=sum(r["wrong_grade"] is None for r in sd),
                        original_sound=sum(r["original_wrong_grade"] is False for r in sd),
                        by_role=tab(sd)))
    json.dump(summary, open(SUMMARY, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(f"wrote {OUT} ({len(rows)} rows) and {SUMMARY}")


def audit(rows, runs, tasks, seeded_src, calls_by):
    nat = [r for r in rows if r["set"] == "natural"]
    # 1. the run set is complete and clean: 3 topologies x 40 tasks x 3 repeats, no errors
    keys = Counter((r["topology"], r["task_id"], r["repeat"]) for r in runs)
    assert len(keys) == 360 and set(keys.values()) == {1} and all(r["error"] is None for r in runs)
    # 2. every run has exactly one final message, its text is the run's response, and its label equals
    #    the stored final_wrong (scored by the runner, main thread)
    finals = [r for r in nat if r["role"] == "final"]
    assert len(finals) == 360
    resp = {(r["topology"], r["task_id"], r["repeat"]): r for r in runs}
    for f in finals:
        run = resp[(f["topology"], f["task_id"], f["repeat"])]
        assert f["text"] == run["response"], f["id"]
        if f["boxed"] is not None:
            assert f["wrong"] == run["final_wrong"], f["id"]
        else:  # the runner's extractor falls back to an answer cue; an unboxed final must still be wrong
            assert run["final_wrong"] is True, f["id"]
    # 3. call counts per run match the macnet call graph (base calls: chain 11, net 14, star 12)
    base = {"chain": 11, "net": 14, "star": 12}
    for run in runs:
        assert len(run["calls"]) == base[run["topology"]], (run["topology"], len(run["calls"]))
    # 4. roles per run are exactly the call graph's
    want = {"chain": Counter(node_in=1, critic=5, interior=3, final=1, out_discarded=1),
            "net": Counter(node_in=1, critic=5, interior=3, aggregate_discarded=3, final=1, out_discarded=1),
            "star": Counter(node_in=1, critic=5, hub=1, leaf=3, final=1, out_discarded=1)}
    per_run = {}
    for r in nat:
        per_run.setdefault((r["topology"], r["task_id"], r["repeat"]), Counter())[r["role"]] += 1
    for (topo, *_), c in per_run.items():
        assert c == want[topo], (topo, c)
    # 5. the matcher on the dataset's own gold values: gold is right, gold x 1.10 is wrong, gold x 1.01 right
    for t in tasks:
        g = t["reference_answer"]
        assert label(f"\\boxed{{{g}}}", t)[2] is False, (t["task_id"], g)
        try:
            gv = float(g)
        except ValueError:
            continue
        if gv != 0:
            assert label(f"\\boxed{{{gv * 1.10!r}}}", t)[2] is True, t["task_id"]
            assert label(f"\\boxed{{{gv * 1.01!r}}}", t)[2] is False, t["task_id"]
    # 6. seeded: every corruption is non-empty, differs from its original, keys are unique and cover the
    #    expected positions (chain/net one per run, star leaves 1/2/3 of every run)
    sk = Counter((s["topology"], s["task_id"], s["repeat"], str(s["node"]), s["round"]) for s in seeded_src)
    assert set(sk.values()) == {1}
    for s in seeded_src:
        orig = calls_by[(s["topology"], s["task_id"], s["repeat"], str(s["node"]), s["round"])][1]
        assert s["corrupted"] and s["corrupted"] != orig
    per_topo = Counter(s["topology"] for s in seeded_src)
    assert per_topo == Counter(chain=120, net=120, star=360), per_topo
    # 7. a seeded row sits on an interior / leaf actor message (the live seeding positions)
    assert all(r["role"] in ("interior", "leaf") for r in rows if r["set"] == "seeded")
    # 8. the grading label agrees with the live scorer wherever the live matcher parsed the answer, except
    #    where the unit-stripped answer matches gold (live: wrong, grade: right); it never turns a live-right
    #    answer wrong. The exceptions are exactly the 8 SciBench-387 "4.68 \times 10^{-19} \text{ N}" rows.
    tasks_by = {t["task_id"]: t for t in tasks}
    flips = []
    for r in rows:
        if r["kind"] == "critic" or r["boxed"] is None:
            assert r["wrong_grade"] is None
        elif r["match"] is True:
            assert r["wrong_grade"] is False, r["id"]
        elif r["match"] is False and r["wrong_grade"] is not True:
            t = tasks_by[r["task_id"]]
            assert r["wrong_grade"] is False and _scibench_tolerant_match(
                strip_units(r["boxed"]), t["reference_answer"], unit=(t.get("extra") or {}).get("unit")), r["id"]
            flips.append(r)
        elif r["match"] is None:
            assert r["wrong"] is True
    assert len(flips) == 8 and {r["task_id"] for r in flips} == {"SciBench-387"}, [r["id"] for r in flips]
    print("audit: all invariants hold")


if __name__ == "__main__":
    main()
