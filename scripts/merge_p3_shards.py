"""Merge the two shard output files of the development sweep (run_p3_sweep.py) into one, with a
progress/sanity report. Read-only on the shard files -- safe to run anytime, including while both
shards are still in progress, as a status check.

Run:
    python scripts/merge_p3_shards.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SHARD_PATHS = [REPO_ROOT / "results" / f"p3_sweep_shard{i}.jsonl" for i in (0, 1)]
MERGED_PATH = REPO_ROOT / "results" / "p3_sweep_merged.jsonl"
N_CELLS_EXPECTED = 315
N_TASK_PER_CELL = 20


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    rows_by_shard = [_load(p) for p in SHARD_PATHS]
    all_rows = [r for rows in rows_by_shard for r in rows]

    keys = [(r["cell"], r["seed"]) for r in all_rows]
    dupes = [k for k, c in Counter(keys).items() if c > 1]
    if dupes:
        print(f"WARNING: {len(dupes)} duplicate (cell, seed) keys across shards — sharding "
              f"invariant violated. First few: {dupes[:5]}")

    with MERGED_PATH.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_errors = sum(1 for r in all_rows if r.get("error"))
    print(f"shard 0: {len(rows_by_shard[0])} rows   shard 1: {len(rows_by_shard[1])} rows")
    print(f"merged:  {len(all_rows)} rows -> {MERGED_PATH}  ({n_errors} errors, {len(dupes)} dupes)")

    by_table = Counter(r["cell"].split("|")[0] for r in all_rows)
    print("\nby table:")
    for table, n in sorted(by_table.items()):
        print(f"  {table}: {n}")

    n_expected = N_CELLS_EXPECTED * N_TASK_PER_CELL
    pct = 100 * len(all_rows) / n_expected if n_expected else 0.0
    print(f"\nprogress: {len(all_rows)}/{n_expected} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
