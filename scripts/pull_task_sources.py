"""Pull the task-source benchmarks + AFTraj, cache normalized JSONL, report unique-task counts.

Run: python scripts/pull_task_sources.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mas_hal.data.aftraj import load_aftraj
from mas_hal.data.task_sources import DOMAIN_LOADERS

CACHE_DIR = Path(__file__).resolve().parents[1] / "data_cache" / "task_sources"


def _write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")


def main() -> None:
    print("=" * 88)
    print("M0.2 — pulling task-source benchmarks")
    print("=" * 88)

    counts: dict[str, int] = {}
    for domain, loader in DOMAIN_LOADERS.items():
        print(f"\n[{domain}] loading from HF...", flush=True)
        tasks = loader()
        n_unique = len({t.task_id for t in tasks})
        counts[domain] = n_unique
        _write_jsonl(CACHE_DIR / f"{domain}.jsonl", tasks)
        print(f"[{domain}] {len(tasks)} rows, {n_unique} unique task_id -> "
              f"{CACHE_DIR / f'{domain}.jsonl'}")

    print("\n[AFTraj] loading from HF...", flush=True)
    aftraj = load_aftraj()
    aftraj_counts = {split: len({r.conv_id for r in rows}) for split, rows in aftraj.items()}
    for split, rows in aftraj.items():
        _write_jsonl(CACHE_DIR / f"aftraj_{split}.jsonl", rows)
        print(f"[AFTraj/{split}] {len(rows)} rows, {aftraj_counts[split]} unique conv_id -> "
              f"{CACHE_DIR / f'aftraj_{split}.jsonl'}")
    aftraj_total = sum(aftraj_counts.values())

    print("\n" + "=" * 88)
    print("M0.2 GATE — per-domain unique-task counts")
    print("=" * 88)
    for domain, n in counts.items():
        print(f"  {domain:<12} {n:>7,}")
    print(f"  {'TASK-SOURCE TOTAL':<12} {sum(counts.values()):>7,}")
    print()
    for split, n in aftraj_counts.items():
        print(f"  AFTraj/{split:<6} {n:>7,}")
    print(f"  {'AFTraj TOTAL':<12} {aftraj_total:>7,}")
    print()
    print(f"  AEGIS ceiling (verified fact): 400 unique non-GAIA tasks")
    verdict = "BEATS" if aftraj_total > 400 else "DOES NOT BEAT"
    print(f"  -> AFTraj ({aftraj_total:,}) {verdict} the AEGIS 400-task ceiling")


if __name__ == "__main__":
    main()
