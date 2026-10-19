"""Hooked MAS: online detector + operator hooks on ``mas_base.MAS.call_llm``.

This does not modify third_party/AEGIS. Instead,
:class:`HookedMAS` is a mixin combined with a vendored framework class (``MacNet_Main``,
``LLM_Debate_Main``, ...) so its ``call_llm`` override wins MRO while the framework's own
``__init__``/``inference``/graph logic run completely untouched::

    from mas_hal.llm import aegis_bootstrap
    aegis_bootstrap.bootstrap()
    import os; os.chdir(aegis_bootstrap.AEGIS_ROOT)
    from mas_frameworks.macnet.macnet_main import MacNet_Main
    from mas_hal.harness.hooked_mas import hook

    HookedMacNet = hook(MacNet_Main)
    mas = HookedMacNet(general_config, "config_main_fixed")
    mas.task, mas.domain, mas.reference_answer = query, "GSM8K", gold
    mas.seeder, mas.detector, mas.operator = my_seeder, my_detector, my_operator
    mas.inference({"query": query})
    mas.trace  # -> list[(TraceStep, TraceContext, DetectorResult | None)], one per call_llm
    mas.graph  # -> GraphSnapshot | None — the DAG macnet built, captured on first call

Every ``call_llm`` invocation is wrapped: the real generation still happens via
``super().call_llm(...)`` (the vendored network call, or whatever transport that name currently
resolves to — e.g. a vLLM monkeypatch on ``MAS.call_llm`` composes with this unchanged,
since this mixin never touches the class attribute itself), then the result is packaged as a
``TraceStep``/``TraceContext`` pair, offered to an optional **seeder** (
``mas_hal.sim.claim_seed.ClaimSeeder``, which may corrupt the content and stamps the online
ground-truth ``metadata["is_faulty"]``), then to an optional detector, and — only if flagged — to
an optional operator, so offline detectors (``mas_hal/data/aegis.py``, ``who_and_when.py``) and
this online path share one protocol (``mas_hal.detectors.base``). The seeder runs before the
detector so a seeded fault is something the detector actually has a chance to catch.

Step identity is the limit of hooking without modifying AEGIS: a vendored framework's own ``call_llm``
call site is the only thing this hook can see. MacNet's ``Node.interact``/``aggregate_answers``
happen to pass ``node_id=``, which becomes ``agent_id`` directly. Frameworks that identify the
acting agent purely through call *order* (e.g. ``llm_debate_main.LLM_Debate_Main``, whose per-agent
loop calls ``self.call_llm(messages=agent_context)`` with no identifying kwarg at all) fall back to
a synthetic ``agent_id`` from a per-instance call counter — coarser, but every call stays hookable.
``round_index`` is always "how many prior steps this run already recorded under this agent_id",
0-based, matching ``TraceStep``'s own docstring.

``upstream_steps``/``own_history`` are built exactly like the offline adapters build them — the
full linear prefix of steps recorded so far this run, and that prefix filtered to the same
``agent_id`` — not a DAG-predecessor filter. Real graph structure (macnet's
``Node.predecessors``/``successors``) is graph.py's job, read directly off the framework's own graph
objects; reconstructing it here would diverge from the offline convention, not match it.
"""

from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable

from mas_hal.detectors.base import DetectorProtocol, DetectorResult, TraceContext, TraceStep
from mas_hal.harness.graph import GraphSnapshot, snapshot_macnet_graph

__all__ = ["SeederProtocol", "OperatorProtocol", "HookedMAS", "hook"]


@runtime_checkable
class SeederProtocol(Protocol):
    """Assigns online ground truth to a step.

    ``maybe_seed`` sees the step exactly as generated (before any detector runs) and returns a
    step to use from here on — either corrupted with ``metadata["is_faulty"] = True`` (plus
    ``error_type``/``injection_strategy``, matching the offline AEGIS adapter's taxonomy) or left
    alone with ``metadata["is_faulty"] = False``. The concrete implementation is
    ``mas_hal.sim.claim_seed.ClaimSeeder``.
    """

    def maybe_seed(self, step: TraceStep, context: TraceContext) -> TraceStep: ...


@runtime_checkable
class OperatorProtocol(Protocol):
    """Decides what happens to a message the detector flagged.

    ``regenerate()`` re-issues the exact same underlying call (same prompt/system_prompt/messages/
    temperature/kwargs) and returns a fresh content string — a blind i.i.d. resample, the primitive
    a retry-style operator needs. ``regenerate(critique)`` instead splices ``critique`` into the
    replayed call — appended as a trailing user turn for ``messages=``-style frameworks, appended
    to the prompt text otherwise — the primitive a critique-and-revise-style operator needs
    to surface the detector's flag/reason before requesting a correction. Implementations should
    preserve ``step.agent_id``/``round_index`` and return a (possibly content-replaced)
    ``TraceStep``; see mas_hal/operators/.
    """

    def apply(
        self,
        step: TraceStep,
        context: TraceContext,
        result: DetectorResult,
        regenerate: Callable[[str | None], str],
    ) -> TraceStep: ...


class HookedMAS:
    """Mixin: list before the framework class so its ``call_llm`` wins MRO. Do not override
    ``__init__`` here — the concrete framework's own ``__init__`` must keep running unmodified.
    """

    #: Optional claim seeder, consulted before the detector on every step.
    seeder: SeederProtocol | None = None
    #: Optional online detector; ``None`` makes the hook a pure passthrough (still traced).
    detector: DetectorProtocol | None = None
    #: Optional operator, consulted only when ``detector`` flags a step.
    operator: OperatorProtocol | None = None
    #: Set by the caller before ``.inference(...)`` — mirror TraceContext's fields.
    task: str = ""
    domain: str | None = None
    reference_answer: str | None = None

    def _ensure_trace_state(self) -> None:
        if not hasattr(self, "_hooked_steps"):
            self._hooked_steps: list[TraceStep] = []
            self._hooked_trace: list[tuple[TraceStep, TraceContext, DetectorResult | None]] = []
            self._hooked_call_count = 0
            self._hooked_graph: GraphSnapshot | None = None

    @property
    def trace(self) -> list[tuple[TraceStep, TraceContext, DetectorResult | None]]:
        """Every hooked call this instance has made so far, in call order."""
        self._ensure_trace_state()
        return self._hooked_trace

    @property
    def graph(self) -> GraphSnapshot | None:
        """The DAG macnet built for this run, or ``None`` for graph-less frameworks or
        before the first ``call_llm``. Captured once, on the first call — see graph.py's module
        docstring for why that's the only safe moment (macnet destroys the graph as it runs)."""
        self._ensure_trace_state()
        return self._hooked_graph

    def call_llm(
        self,
        prompt=None,
        system_prompt=None,
        messages=None,
        model_name=None,
        temperature=None,
        **kwargs,
    ):
        self._ensure_trace_state()
        if self._hooked_call_count == 0 and self._hooked_graph is None:
            self._hooked_graph = snapshot_macnet_graph(self)

        def regenerate(critique: str | None = None) -> str:
            call_prompt, call_messages = prompt, messages
            if critique is not None:
                if messages is not None:
                    call_messages = list(messages) + [{"role": "user", "content": critique}]
                else:
                    call_prompt = critique if prompt is None else f"{prompt}\n\n{critique}"
            return super(HookedMAS, self).call_llm(
                prompt=call_prompt,
                system_prompt=system_prompt,
                messages=call_messages,
                model_name=model_name,
                temperature=temperature,
                **kwargs,
            )

        node_id = kwargs.get("node_id")
        agent_id = str(node_id) if node_id is not None else f"call{self._hooked_call_count}"
        self._hooked_call_count += 1
        round_index = sum(1 for s in self._hooked_steps if s.agent_id == agent_id)

        step = TraceStep(agent_id=agent_id, round_index=round_index, content=regenerate())
        context = TraceContext(
            task=self.task,
            upstream_steps=list(self._hooked_steps),
            own_history=[s for s in self._hooked_steps if s.agent_id == agent_id],
            domain=self.domain,
            reference_answer=self.reference_answer,
        )

        if self.seeder is not None:
            step = self.seeder.maybe_seed(step, context)

        result: DetectorResult | None = None
        if self.detector is not None:
            result = self.detector.detect(step, context)
            if result.flag and self.operator is not None:
                step = self.operator.apply(step, context, result, regenerate)

        self._hooked_steps.append(step)
        self._hooked_trace.append((step, context, result))
        return step.content


def hook(framework_cls: type) -> type:
    """Return a new class combining :class:`HookedMAS` with ``framework_cls``: same ``__init__``
    and ``inference``, but ``call_llm`` now runs the detector/operator hook (see module docstring).

    ``__module__`` is forced to ``framework_cls``'s own — ``mas_base.MAS.__init__`` derives its
    YAML method-config path from ``self.__class__.__module__`` (relative to AEGIS_ROOT), so a
    mismatched ``__module__`` (the default: wherever ``hook()`` was called from) would make it
    look for the config next to this file instead of next to the vendored framework.
    """
    return type(
        f"Hooked{framework_cls.__name__}",
        (HookedMAS, framework_cls),
        {"__module__": framework_cls.__module__},
    )
