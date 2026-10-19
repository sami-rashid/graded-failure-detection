"""Graph snapshot: read macnet's DAG for one run.

A static, immutable snapshot of the graph macnet actually built for one run, keyed the same way
TraceStep.agent_id is (``str(node_id)``), so a caller can look up a message's graph position
directly. Reach q(v) (P(a fault at node v survives to the final answer)) is *measured*, not read
from the structure: seed a fault at v, run to completion, check the final answer
(``scripts/run_reach_measurement.py``).

Why a snapshot, not live introspection: ``MacNet_Main.graph_inference``
(third_party/AEGIS/mas_frameworks/macnet/macnet_main.py, left unmodified)
builds ``self.nodes`` / ``Node.predecessors`` / ``Node.successors`` once, then *destructively*
consumes them as execution proceeds layer by layer -- each layer's edges/nodes are
``.remove()``d / ``del``eted as soon as that layer finishes, so by the time ``inference()``
returns, ``self.nodes`` is empty. The one safe capture point is the very first ``call_llm``
invocation: the topology-build phase (and the depth/temperature-assignment pass, which runs on
a ``copy.deepcopy`` and never touches ``self``) both complete before the execution loop's first
``Node.interact()`` call, and no removal happens until *after* every node in the first layer has
already called ``interact()``. So at the first ``call_llm``, ``self.nodes`` is still exactly what
``graph_inference`` built. ``HookedMAS.call_llm`` calls :func:`snapshot_macnet_graph` there,
once, before it's too late (see hooked_mas.py).
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ["GraphSnapshot", "snapshot_macnet_graph"]


@dataclass(frozen=True)
class GraphSnapshot:
    """Static DAG structure for one macnet run, keyed by ``str(node_id)`` (matches
    ``TraceStep.agent_id``, so a step and its graph position share one identifier)."""

    predecessors: dict[str, tuple[str, ...]]
    successors: dict[str, tuple[str, ...]]

    def predecessors_of(self, node_id: str) -> tuple[str, ...]:
        return self.predecessors.get(node_id, ())

    def successors_of(self, node_id: str) -> tuple[str, ...]:
        return self.successors.get(node_id, ())

    def downstream(self, node_id: str) -> set[str]:
        """Transitive closure of successors: every node a fault at ``node_id`` could propagate
        to. Purely structural (an upper bound on where a fault *could* go) — not q(v), which is
        the measured probability it actually survives there."""
        seen: set[str] = set()
        frontier = list(self.successors.get(node_id, ()))
        while frontier:
            nid = frontier.pop()
            if nid in seen:
                continue
            seen.add(nid)
            frontier.extend(self.successors.get(nid, ()))
        return seen


def snapshot_macnet_graph(mas) -> GraphSnapshot | None:
    """Read predecessors/successors off a MacNet_Main-like instance's ``.nodes``, or ``None`` if
    it doesn't expose one (e.g. llm_debate has no graph). Duck-typed, not isinstance-checked, so it works against the real
    vendored class or any test double with the same shape.
    """
    nodes = getattr(mas, "nodes", None)
    if not nodes:
        return None
    predecessors = {
        str(node_id): tuple(str(p.id) for p in node.predecessors)
        for node_id, node in nodes.items()
    }
    successors = {
        str(node_id): tuple(str(s.id) for s in node.successors)
        for node_id, node in nodes.items()
    }
    return GraphSnapshot(predecessors=predecessors, successors=successors)
