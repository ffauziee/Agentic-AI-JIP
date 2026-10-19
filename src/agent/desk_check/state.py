"""Shared LangGraph state definitions."""

from __future__ import annotations

from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from typing_extensions import TypedDict

from .schemas import DeskCheckAssessment, DeskCheckReport, RuleCheckResults, Submission


class State(TypedDict, total=False):
    """Keep Desk Check state independent from other editorial workflows."""

    submission: Submission
    rule_results: RuleCheckResults
    context: str
    assessment: DeskCheckAssessment
    report: DeskCheckReport
    decision: str
    notes: str
    final: DeskCheckReport


StateGraphType = StateGraph[State, None, State, State]
CompiledStateGraphType = CompiledStateGraph[State, None, State, State]
