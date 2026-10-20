"""Desk-check module: a LangGraph subgraph with an explicit human-in-the-loop node."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from ..llm import get_structured_runnable
from .knowledge import get_retriever
from .prompts import SCOPE_ASSESSMENT_SYSTEM, build_scope_prompt
from .rules import normalize_scope_areas, run_deterministic_checks
from .schemas import (
    CheckStatus,
    DeskCheckAssessment,
    DeskCheckReport,
    EditorialDecision,
    RecommendationType,
    RuleCheckResults,
    Submission,
)
from .state import Input, State, StateGraphType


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
            "(contoh: src/agent/data/samples)."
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


def prepare_input(state: State) -> State:
    """Clear active results before validating a new manuscript invocation."""
    return {
        "rule_results": None,
        "context": "",
        "assessment": None,
        "report": None,
        "decision": "pending",
        "notes": "",
        "final": None,
    }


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
) -> tuple[RecommendationType, str]:
    """Compose a non-binding recommendation from rule and LLM findings."""
    if not assessment.scope_match:
        return (
            RecommendationType.CONSIDER_DESK_REJECTION,
            "Pertimbangkan penolakan pada tahap desk review karena naskah "
            "terindikasi di luar scope JIP. Keputusan akhir berada pada editor.",
        )

    if rule_results.similarity_flag or not rule_results.metadata_complete:
        return (
            RecommendationType.REQUEST_CORRECTION,
            "Minta perbaikan atas temuan kepatuhan sebelum naskah dilanjutkan. "
            "Keputusan akhir berada pada editor.",
        )

    if rule_results.template_compliance.value != "compliant":
        return (
            RecommendationType.REQUEST_CORRECTION,
            "Minta perbaikan bagian wajib sebelum naskah dilanjutkan. "
            "Keputusan akhir berada pada editor.",
        )

    if any(
        finding.status == CheckStatus.NOT_CHECKED for finding in rule_results.findings
    ):
        return (
            RecommendationType.MANUAL_REVIEW_REQUIRED,
            "Data pemeriksaan belum lengkap; editor perlu melakukan pemeriksaan manual.",
        )

    return (
        RecommendationType.PROCEED,
        "Persyaratan yang dapat diperiksa telah terpenuhi. Editor tetap perlu menilai "
        "metodologi dan mengambil keputusan akhir.",
    )


def merge_report(state: State) -> dict[str, Any]:
    """Merge rule-based results and the LLM assessment into a final report."""
    submission = _submission(state)
    rules = _rule_results(state)
    assessment = _assessment(state)
    recommendation_type, recommendation = _build_recommendation(assessment, rules)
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
        findings=rules.findings,
        recommendation_type=recommendation_type,
        recommendation=recommendation,
    )
    return {"report": report}


def human_review(state: State) -> dict[str, Any]:
    """Pause for an editor decision (human-in-the-loop)."""
    report = _report(state)
    decision = interrupt(
        {
            "report": report.model_dump(),
            "message": "Setujui, perbaiki, tolak, atau override hasil desk check ini.",
            "allowed_decisions": [item.value for item in EditorialDecision],
            "response_example": {
                "decision": EditorialDecision.REQUEST_REVISION.value,
                "notes": "Jelaskan alasan keputusan editor.",
            },
        }
    )
    raw_decision = (
        decision.get("decision", "") if isinstance(decision, dict) else decision
    )
    try:
        editorial_decision = EditorialDecision(str(raw_decision))
    except ValueError as exc:
        allowed = ", ".join(item.value for item in EditorialDecision)
        raise ValueError(
            f"Keputusan editor tidak valid. Gunakan salah satu: {allowed}."
        ) from exc
    notes = str(decision.get("notes", "")) if isinstance(decision, dict) else ""
    return {"decision": editorial_decision.value, "notes": notes}


def finalize(state: State) -> dict[str, Any]:
    """Lock in the editor decision and produce the final report."""
    report = _report(state)
    decision = state.get("decision", "pending")
    final = report.model_copy(update={"status": decision})
    return {"final": final}


def build_desk_check_graph() -> StateGraphType:
    """Build the desk-check subgraph (uncompiled)."""
    graph: StateGraphType = StateGraph(State, input_schema=Input)
    graph.add_node("prepare_input", prepare_input)
    graph.add_node("deterministic_checks", deterministic_checks)
    graph.add_node("retrieve_guidelines", retrieve_guidelines)
    graph.add_node("llm_assess", llm_assess)
    graph.add_node("merge_report", merge_report)
    graph.add_node("human_review", human_review)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "prepare_input")
    graph.add_edge("prepare_input", "deterministic_checks")
    graph.add_edge("deterministic_checks", "retrieve_guidelines")
    graph.add_edge("retrieve_guidelines", "llm_assess")
    graph.add_edge("llm_assess", "merge_report")
    graph.add_edge("merge_report", "human_review")
    graph.add_edge("human_review", "finalize")
    graph.add_edge("finalize", END)
    return graph
