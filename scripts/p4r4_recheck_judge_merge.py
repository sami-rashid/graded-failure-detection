"""Merge the two judge shards that scored the saved redraws (p4r4_recheck_messages.py). No GPU.

Shard 1 scores results/p4r4_recheck_messages.jsonl in file order -> p4r4_recheck_judge.jsonl.
Shard 2 (same server flags) scores the drafts shard 1 had not reached, in reverse order ->
p4r4_recheck_judge_shard2.jsonl. Where both scored a draft, shard 1's row is kept; the two verdicts on
those drafts are compared as a reproducibility check. Refuses to write unless every one of the 4,680 drafts
is covered.

    python -u scripts/p4r4_recheck_judge_merge.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def load(name):
    rows = {}
    for line in open(R / name):
        r = json.loads(line)
        rows.setdefault(r["id"], r)
    return rows


ids = [json.loads(l)["id"] for l in open(R / "p4r4_recheck_messages.jsonl")]
s1, s2 = load("p4r4_recheck_judge.jsonl"), load("p4r4_recheck_judge_shard2.jsonl")
both = [i for i in ids if i in s1 and i in s2]
missing = [i for i in ids if i not in s1 and i not in s2]
print(f"shard 1 {len(s1)}, shard 2 {len(s2)}, scored by both {len(both)}, missing {len(missing)}")
if both:
    same = sum(s1[i]["flag"] == s2[i]["flag"] and s1[i]["abstained"] == s2[i]["abstained"] for i in both)
    print(f"verdict agreement on drafts scored by both: {same}/{len(both)}")
assert not missing, "not all drafts scored yet"
with open(R / "p4r4_recheck_judge_merged.jsonl", "w") as fh:
    for i in ids:
        fh.write(json.dumps(s1.get(i) or s2[i]) + "\n")
print(f"wrote {len(ids)} rows -> {R / 'p4r4_recheck_judge_merged.jsonl'}")
