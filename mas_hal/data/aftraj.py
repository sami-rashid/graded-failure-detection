"""AFTraj adapter -- HF `ZBox008003/AFTraj`, CC BY 4.0.

AFTraj has a clean arm (a ``safe`` split), so a detector's false-alarm rate can be measured against
sound trajectories. This module only pulls and normalizes the corpus to :class:`AFTrajRecord` (one row
per conversation), enough to count unique tasks. It does not emit per-step labels: the ``safe`` label
may be outcome-level (a trajectory that reaches the right answer can still contain wrong messages).

Corpus shape
------------
Two parquet files, no shared schema (``unsafe`` has 4 extra mistake-provenance columns), so each split
is downloaded and read directly rather than through a single ``datasets.load_dataset`` call, which
fails trying to unify the two splits' schemas.
    safe:   1,162 rows -- agentic 405 / math 396 / coding 361
    unsafe: 1,114 rows -- agentic 470 / math 397 / coding 247
All ``conv_id`` values are unique within each split (no dedup needed).
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ["AFTrajRecord", "load_aftraj_split", "load_aftraj"]

REPO_ID = "ZBox008003/AFTraj"
_FILES = {"safe": "aftraj_safe.parquet", "unsafe": "aftraj_unsafe.parquet"}


@dataclass(frozen=True)
class AFTrajRecord:
    """One AFTraj conversation, safe or unsafe.

    Args:
        conv_id: Unique id within its split.
        domain: ``"agentic"`` | ``"math"`` | ``"coding"``.
        task: The task statement.
        gold_answer: Reference answer.
        num_turns: Number of turns in ``turns``.
        turns: Raw per-turn dicts (``role``/``action``/``content``/``thought``) — the message-level
            grading unit.
        safe: ``True`` for the clean arm, ``False`` for the faulty arm.
        mistake_step: Index of the decisive error turn (``unsafe`` rows only, else ``None``).
        mistake_agent: Which agent made it (``unsafe`` rows only, else ``None``).
    """

    conv_id: str
    domain: str
    task: str
    gold_answer: str
    num_turns: int
    turns: list
    safe: bool
    mistake_step: int | None = None
    mistake_agent: str | None = None


def load_aftraj_split(split: str) -> list[AFTrajRecord]:
    """Download and normalize one split (``"safe"`` or ``"unsafe"``)."""
    if split not in _FILES:
        raise ValueError(f"split must be one of {tuple(_FILES)}, got {split!r}")

    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO_ID, _FILES[split], repo_type="dataset")
    df = pd.read_parquet(path)
    safe = split == "safe"
    records = []
    for row in df.itertuples(index=False):
        r = row._asdict()
        records.append(AFTrajRecord(
            conv_id=r["conv_id"], domain=r["domain"], task=r["task"], gold_answer=r["gold_answer"],
            num_turns=int(r["num_turns"]), turns=list(r["turns"]), safe=safe,
            mistake_step=(None if safe else int(r["mistake_step"])),
            mistake_agent=(None if safe else r["mistake_agent"]),
        ))
    return records


def load_aftraj() -> dict[str, list[AFTrajRecord]]:
    """Both splits: ``{"safe": [...], "unsafe": [...]}``."""
    return {split: load_aftraj_split(split) for split in _FILES}
