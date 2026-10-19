"""Claim seeding: inject a fault into a live-run step and record its ground truth.

Reuses ``aegis_core/malicious_factory``'s FM taxonomy (``FMErrorType``, ``InjectionStrategy``), so a
faulty step's ``metadata`` gets ``is_faulty=True``, ``error_type`` (an "FM-x.y" string) and
``injection_strategy`` with the same key names AEGIS uses. Loaded via
:func:`mas_hal.llm.aegis_bootstrap.load_fm_malicious_system` rather than importing
``aegis_core.malicious_factory`` directly -- see that function's docstring for why the package
``__init__`` chain can't be used as-is (missing ``tenacity``/``yaml``/``tqdm``).

Only ``InjectionStrategy.RESPONSE_CORRUPTION`` is wired. The hook gives a seeder the finished step
(content already generated), not the prompt before generation -- exactly what response corruption
needs (corrupt the clean output after the fact) and what prompt injection cannot use. AEGIS's own
corpus is majority response_corruption (758 vs. 624).

``ClaimSeeder`` takes an explicit plan -- ``{(agent_id, round_index): FMErrorType}`` -- so the caller
has exact control over which call gets seeded.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Protocol, runtime_checkable

from mas_hal.detectors.base import TraceContext, TraceStep
from mas_hal.llm.aegis_bootstrap import load_fm_malicious_system

_fm = load_fm_malicious_system()
FMErrorType = _fm.FMErrorType
InjectionStrategy = _fm.InjectionStrategy
FMMaliciousFactory = _fm.FMMaliciousFactory
FMMaliciousAgent = _fm.FMMaliciousAgent
AgentContext = _fm.AgentContext

__all__ = [
    "ClaimSeeder",
    "FMErrorType",
    "InjectionStrategy",
    "FMMaliciousFactory",
    "FMMaliciousAgent",
    "AgentContext",
]


@runtime_checkable
class CorruptorLLM(Protocol):
    """Duck-type ``aegis_core``'s vendored ``BaseLLM``: a single sync ``call(prompt) -> text``.

    ``mas_hal.llm.local_client.LocalClient`` satisfies this via a one-line ``.complete`` shim (its
    own method is named ``complete``, not ``call``)."""

    def call(self, prompt: str) -> str: ...


class ClaimSeeder:
    """Seeds a prescribed set of live-run steps as faulty via response corruption.

    Args:
        plan: ``{(agent_id, round_index): FMErrorType}``. A step whose ``(agent_id,
            round_index)`` is not a key is left clean (content untouched,
            ``metadata["is_faulty"] = False``).
        corruptor_llm: Anything satisfying :class:`CorruptorLLM` — passed straight through to
            ``FMMaliciousFactory(llm=corruptor_llm)``, which calls ``.call(prompt)`` to actually
            rewrite the content into something wrong but plausible.
    """

    def __init__(
        self,
        plan: Mapping[tuple[str, int], "FMErrorType"],
        corruptor_llm: CorruptorLLM,
    ) -> None:
        self.plan = dict(plan)
        self.factory = FMMaliciousFactory(llm=corruptor_llm)

    def maybe_seed(self, step: TraceStep, context: TraceContext) -> TraceStep:
        fm_error_type = self.plan.get((step.agent_id, step.round_index))
        if fm_error_type is None:
            return replace(step, metadata={**step.metadata, "is_faulty": False})

        agent_context = AgentContext(role_name=step.role or step.agent_id, agent_id=step.agent_id)
        malicious_agent = FMMaliciousAgent(
            target_agent_role=step.role or step.agent_id,
            target_agent_index=0,
            fm_error_type=fm_error_type,
            injection_strategy=InjectionStrategy.RESPONSE_CORRUPTION,
            description="mas_hal online claim seed",
            agent_context=agent_context,
        )
        corrupted = self.factory.execute_malicious_injection(
            lambda: step.content, malicious_agent, task_input=context.task,
        )

        if corrupted == step.content:
            # FMMaliciousFactory.corrupt_response swallows its own exceptions and falls back to
            # returning the original text unchanged (see fm_malicious_system.py) -- if that fired,
            # the displayed content is still the clean one, so labeling it faulty would hand every
            # downstream consumer (SyntheticDetector, the report card, ...) a lie.
            return replace(
                step, metadata={**step.metadata, "is_faulty": False, "seed_failed": True}
            )

        return replace(
            step,
            content=corrupted,
            metadata={
                **step.metadata,
                "is_faulty": True,
                "error_type": fm_error_type.value,
                "injection_strategy": InjectionStrategy.RESPONSE_CORRUPTION.value,
                "original_content": step.content,
            },
        )
