"""Shared LangGraph state definitions."""

from __future__ import annotations

from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from typing_extensions import TypedDict

from .schemas import DeskCheckAssessment, DeskCheckReport, RuleCheckResults, Submission


class State(TypedDict, total=False):
    """Top-level state for the agent.

    Currently scoped to the desk-check module; further modules will be added
    as sibling fields on the same state shape.
    """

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
