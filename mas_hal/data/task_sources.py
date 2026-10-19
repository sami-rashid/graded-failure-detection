"""Task-source benchmarks -- GSM8K, MATH, MMLU, SciBench, HumanEval, pulled from HF and
normalized to one :class:`Task` schema.

These are the raw public benchmark splits. Each loader hits the network (HF hub) and should be called
through :func:`pull_and_cache` in ``scripts/pull_task_sources.py``, not repeatedly at import time.

Dataset ids/splits:
    GSM8K     openai/gsm8k, config "main", split "test"                       -> 1,319
    MATH      EleutherAI/hendrycks_math, 7 subject configs summed, split "test" -> 5,000
    MMLU      cais/mmlu, config "all", split "test"                            -> 14,042
    SciBench  xw27/scibench, single "train" split (the whole corpus)           -> 692
    HumanEval openai/openai_humaneval, split "test"                            -> 164
"""
from __future__ import annotations

from dataclasses import dataclass, field

from mas_hal.detectors.execution_grounding import extract_candidate_answer

__all__ = [
    "Task",
    "load_gsm8k",
    "load_math",
    "load_mmlu",
    "load_scibench",
    "load_humaneval",
    "DOMAIN_LOADERS",
]


@dataclass(frozen=True)
class Task:
    """One task instance, normalized across every source domain.

    Args:
        task_id: Stable id, unique within its domain.
        domain: Canonical domain tag (``"GSM8K"``, ``"MATH"``, ...) — same vocabulary
            :func:`~mas_hal.detectors.execution_grounding.extract_candidate_answer`'s ``domain=``
            expects.
        query: The task text to hand a MAS framework as ``sample["query"]``.
        reference_answer: Gold answer already reduced to a directly comparable form (e.g. the
            ``#### N`` tail for GSM8K, the ``\\boxed{...}`` content for MATH) — ``None`` for domains
            (HumanEval) graded by execution rather than text match.
        extra: Domain-specific fields a scorer may need (MMLU's ``subject``, HumanEval's ``test``).
    """

    task_id: str
    domain: str
    query: str
    reference_answer: str | None
    extra: dict = field(default_factory=dict)


def load_gsm8k() -> list[Task]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [
        Task(f"GSM8K-{i}", "GSM8K", row["question"], row["answer"].split("####")[-1].strip())
        for i, row in enumerate(ds)
    ]


def load_math() -> list[Task]:
    from datasets import get_dataset_config_names, load_dataset

    tasks: list[Task] = []
    for cfg in get_dataset_config_names("EleutherAI/hendrycks_math"):
        ds = load_dataset("EleutherAI/hendrycks_math", cfg, split="test")
        for i, row in enumerate(ds):
            # MATH golds are a worked solution ending in \boxed{...}; reuse the same boxed-answer
            # extractor the detectors use on model output rather than re-deriving the regex.
            gold = extract_candidate_answer(row["solution"]) or row["solution"].strip()
            tasks.append(Task(
                f"MATH-{cfg}-{i}", "MATH", row["problem"], gold,
                {"level": row["level"], "type": row["type"]},
            ))
    return tasks


def load_mmlu() -> list[Task]:
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    letters = "ABCD"
    tasks: list[Task] = []
    for i, row in enumerate(ds):
        choices = "\n".join(f"{letters[j]}. {c}" for j, c in enumerate(row["choices"]))
        query = f"{row['question']}\n{choices}"
        tasks.append(Task(f"MMLU-{i}", "MMLU", query, letters[row["answer"]], {"subject": row["subject"]}))
    return tasks


def load_scibench() -> list[Task]:
    from datasets import load_dataset

    ds = load_dataset("xw27/scibench", split="train")
    tasks: list[Task] = []
    for i, row in enumerate(ds):
        gold = (row.get("answer_number") or row.get("answer_latex") or "").strip() or None
        tasks.append(Task(
            f"SciBench-{i}", "SciBench", row["problem_text"], gold,
            {"unit": row.get("unit", ""), "source": row.get("source", "")},
        ))
    return tasks


def load_humaneval() -> list[Task]:
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    return [
        Task(
            row["task_id"], "HumanEval", row["prompt"], row["canonical_solution"],
            {"test": row["test"], "entry_point": row["entry_point"]},
        )
        for row in ds
    ]


#: Registry keyed by domain tag.
DOMAIN_LOADERS = {
    "GSM8K": load_gsm8k,
    "MATH": load_math,
    "MMLU": load_mmlu,
    "SciBench": load_scibench,
    "HumanEval": load_humaneval,
}
