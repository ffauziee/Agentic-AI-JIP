"""Agent entrypoint: compiles the top-level graph.

The compiled graph is exposed as ``graph`` so that ``langgraph.json`` can load it.
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver

from .desk_check.graph import build_desk_check_graph
from .desk_check.state import CompiledStateGraphType


def build_graph(
    checkpointer: BaseCheckpointSaver[str] | None = None,
) -> CompiledStateGraphType:
    """Build and compile the agent graph.

    No checkpointer is attached by default: when served by ``langgraph dev`` the
    platform injects its own, which is what enables ``interrupt``-based
    human-in-the-loop and thread persistence. Pass an ``InMemorySaver`` (or a
    durable saver) for standalone runs and tests.
    """
    graph = build_desk_check_graph()
    return graph.compile(checkpointer=checkpointer, name="agent")


graph = build_graph()

__all__ = ["graph", "build_graph"]
