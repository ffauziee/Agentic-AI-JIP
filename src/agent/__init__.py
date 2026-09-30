"""Agentic AI untuk pendukung keputusan editorial JIP."""

import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.graph import graph

__all__ = ["graph"]


def __getattr__(name: str) -> Any:
    """Load the compiled graph only when the public export is requested."""
    if name != "graph":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from agent.graph import graph

    # Import machinery first sets this attribute to the submodule; restore the API.
    globals()["graph"] = graph
    return graph


class _AgentPackage(ModuleType):
    """Keep the compiled export stable when Studio imports the submodule first."""

    def __getattribute__(self, name: str) -> Any:
        value = super().__getattribute__(name)
        if name == "graph" and isinstance(value, ModuleType):
            return value.graph
        return value


sys.modules[__name__].__class__ = _AgentPackage
