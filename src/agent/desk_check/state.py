"""Shared LangGraph state definitions."""

from __future__ import annotations

from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from typing_extensions import TypedDict

from .schemas import DeskCheckAssessment, DeskCheckReport, RuleCheckResults, Submission


class Input(TypedDict):
    """Accept manuscript data while keeping computed results internal."""

    submission: Submission


class State(TypedDict, total=False):
    """Keep Desk Check state independent from other editorial workflows."""

    submission: Submission
    rule_results: RuleCheckResults | None
    context: str
    assessment: DeskCheckAssessment | None
    report: DeskCheckReport | None
    decision: str
    notes: str
    final: DeskCheckReport | None


StateGraphType = StateGraph[State, None, Input, State]
CompiledStateGraphType = CompiledStateGraph[State, None, Input, State]
