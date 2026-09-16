"""Desk-check module: a LangGraph subgraph with an explicit human-in-the-loop node."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .knowledge import get_retriever
from .llm import get_structured_runnable
from .prompts import SCOPE_ASSESSMENT_SYSTEM, build_scope_prompt
from .rules import normalize_scope_areas, run_deterministic_checks
from .schemas import (
    DeskCheckAssessment,
    DeskCheckReport,
    RuleCheckResults,
    Submission,
)
from .state import State, StateGraphType


def _submission(state: State) -> Submission:
    """Return the submission as a ``Submission`` model.

    Clients such as LangGraph Studio send plain JSON (dicts), while in-process
    callers pass Pydantic objects. Both must work, so inputs are coerced at the
    node boundary.
    """
    if "submission" not in state:
        raise ValueError(
            "Input 'submission' wajib diisi. Pada panel Input Studio, pilih "
            "'View Raw' lalu tempel JSON berbentuk {\"submission\": {...}} "
            "(contoh: src/agent/data/samples/desk_check_input.json)."
        )
    value: object = state["submission"]
    if isinstance(value, Submission):
        return value
    return Submission.model_validate(value)


def _rule_results(state: State) -> RuleCheckResults:
    """Return the rule-check results as a ``RuleCheckResults`` model."""
    value: object = state["rule_results"]
    if isinstance(value, RuleCheckResults):
        return value
    return RuleCheckResults.model_validate(value)


def _to_assessment(value: object) -> DeskCheckAssessment:
    """Coerce a raw LLM result (model or dict) into ``DeskCheckAssessment``."""
    if isinstance(value, DeskCheckAssessment):
        return value
    return DeskCheckAssessment.model_validate(value)


def _assessment(state: State) -> DeskCheckAssessment:
    """Return the LLM assessment as a ``DeskCheckAssessment`` model."""
    return _to_assessment(state["assessment"])


def _report(state: State) -> DeskCheckReport:
    """Return the desk-check report as a ``DeskCheckReport`` model."""
    value: object = state["report"]
    if isinstance(value, DeskCheckReport):
        return value
    return DeskCheckReport.model_validate(value)


def deterministic_checks(state: State) -> dict[str, Any]:
    """Run rule-based format and metadata checks."""
    submission = _submission(state)
    return {
        "submission": submission,
        "rule_results": run_deterministic_checks(submission),
    }


def retrieve_guidelines(state: State) -> dict[str, Any]:
    """Retrieve guideline context for the manuscript."""
    submission = _submission(state)
    query = f"{submission.title}\n{submission.abstract}"
    return {"context": get_retriever().retrieve(query)}


def llm_assess(state: State) -> dict[str, Any]:
    """Assess scope fit using the LLM with structured output."""
    submission = _submission(state)
    prompt = build_scope_prompt(
        guidelines=state.get("context", ""),
        title=submission.title,
        abstract=submission.abstract,
        keywords=submission.keywords,
    )
    model = get_structured_runnable(DeskCheckAssessment)
    assessment = model.invoke(
        [SystemMessage(content=SCOPE_ASSESSMENT_SYSTEM), HumanMessage(content=prompt)]
    )
    return {"assessment": _to_assessment(assessment)}


def _build_recommendation(
    assessment: DeskCheckAssessment, rule_results: RuleCheckResults
) -> str:
    """Compose a plain-language recommendation from rule and LLM findings."""
    issues: list[str] = []
    if rule_results.similarity_flag:
        issues.append("similarity melebihi 20%")
    if not assessment.scope_match:
        issues.append("di luar scope JIP")
    if rule_results.template_compliance.value != "compliant":
        issues.append("template belum lengkap")
    if not rule_results.metadata_complete:
        issues.append("metadata belum lengkap")

    if not issues:
        return "Lanjut ke tahap review."

    if "di luar scope JIP" in issues:
        return "Tolak sebelum review: " + ", ".join(issues) + "."
    return "Perbaiki: " + ", ".join(issues) + "."


def merge_report(state: State) -> dict[str, Any]:
    """Merge rule-based results and the LLM assessment into a final report."""
    submission = _submission(state)
    rules = _rule_results(state)
    assessment = _assessment(state)
    report = DeskCheckReport(
        submission_id=submission.submission_id,
        scope_match=assessment.scope_match,
        matched_areas=normalize_scope_areas(assessment.matched_areas),
        template_compliance=rules.template_compliance,
        metadata_complete=rules.metadata_complete,
        similarity_flag=rules.similarity_flag,
        reasoning=assessment.reasoning,
        missing_metadata=rules.missing_metadata,
        missing_sections=rules.missing_sections,
        recommendation=_build_recommendation(assessment, rules),
    )
    return {"report": report}


def human_review(state: State) -> dict[str, Any]:
    """Pause for an editor decision (human-in-the-loop)."""
    report = _report(state)
    decision = interrupt(
        {
            "report": report.model_dump(),
            "message": "Setujui, perbaiki, atau tolak hasil desk check ini.",
        }
    )
    if isinstance(decision, dict):
        return {
            "decision": decision.get("decision", "pending"),
            "notes": decision.get("notes", ""),
        }
    return {"decision": str(decision), "notes": ""}


def finalize(state: State) -> dict[str, Any]:
    """Lock in the editor decision and produce the final report."""
    report = _report(state)
    decision = state.get("decision", "pending")
    final = report.model_copy(update={"status": decision})
    return {"final": final}


def build_desk_check_graph() -> StateGraphType:
    """Build the desk-check subgraph (uncompiled)."""
    graph: StateGraphType = StateGraph(State)
    graph.add_node("deterministic_checks", deterministic_checks)
    graph.add_node("retrieve_guidelines", retrieve_guidelines)
    graph.add_node("llm_assess", llm_assess)
    graph.add_node("merge_report", merge_report)
    graph.add_node("human_review", human_review)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "deterministic_checks")
    graph.add_edge("deterministic_checks", "retrieve_guidelines")
    graph.add_edge("retrieve_guidelines", "llm_assess")
    graph.add_edge("llm_assess", "merge_report")
    graph.add_edge("merge_report", "human_review")
    graph.add_edge("human_review", "finalize")
    graph.add_edge("finalize", END)
    return graph
