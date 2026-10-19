"""Build the message file of the operator replays' saved Qwen redraws, so every real detector can
give its own verdict on each redraw (the recheck of a retry / critique draft). No GPU.

Input: results/p3r_operators_s{0,1}.jsonl (7,200 drafts). Kept: attempts 1 and 2 (attempt 3 is kept whatever its
recheck says, so its verdict never enters the model), SciBench-588 dropped. Empty drafts are kept: the detectors
abstain on them, and an abstention counts as no flag. Output rows use the p4r1_messages.jsonl fields the scorers
read (id, task_id, node, round, text) plus the draft's identity and grade.

    python -u scripts/p4r4_recheck_messages.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
OUT = R / "p4r4_recheck_messages.jsonl"


def main():
    rows = [json.loads(l) for f in ("p3r_operators_s0.jsonl", "p3r_operators_s1.jsonl") for l in open(R / f)]
    assert len(rows) == 7200
    out = []
    for r in rows:
        if r["attempt"] == 3 or r["task_id"] == "SciBench-588":
            continue
        out.append({"id": f"{r['topology']}|{r['task_id']}|{r['repeat']}|{r['node']}|{r['op']}|{r['attempt']}",
                    "task_id": r["task_id"], "node": r["node"], "round": r["round"], "text": r["content"],
                    "topology": r["topology"], "repeat": r["repeat"], "role": r["role"], "op": r["op"],
                    "attempt": r["attempt"], "clean_wrong": r["clean_wrong"], "start_wrong": r["start_wrong"],
                    "wrong": r["wrong"]})
    assert len({m["id"] for m in out}) == len(out)
    with OUT.open("w") as fh:
        for m in out:
            fh.write(json.dumps(m) + "\n")
    print(f"{len(out)} redraws ({sum(m['text'] is None or not m['text'].strip() for m in out)} empty) -> {OUT}")


if __name__ == "__main__":
    main()
