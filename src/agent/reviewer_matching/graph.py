"""Expose local reviewer ranking with an explicit prototype editor gate."""

from __future__ import annotations

import os
import sqlite3
from functools import partial
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from typing_extensions import TypedDict

from .baseline import (
    generate_report,
    generate_report_from_snapshot,
    read_ranking_snapshot,
    validate_submission,
)
from .evidence_agent import DecisionClient, run_evidence_agent
from .evidence_schemas import EvidenceLimits
from .evidence_tools import (
    build_evidence_snapshot,
    selectable_numbers,
    validate_evidence_report,
)


class Input(TypedDict):
    """Accept only submission data, not decision or filesystem configuration."""

    submission: dict[str, Any]


class State(Input, total=False):
    """Store JSON-native values; each sequential node replaces its own fields."""

    report: dict[str, Any] | None
    human_decision: dict[str, Any] | None
    final: dict[str, Any] | None
    evidence_snapshot: dict[str, Any] | None
    evidence_report: dict[str, Any] | None
    evidence_run_id: str | None


CompiledGraph = CompiledStateGraph[State, None, Input, State]


def prepare_input(state: State) -> dict[str, Any]:
    """Clear active results before validating a new manuscript invocation."""
    return {
        "report": None,
        "human_decision": None,
        "final": None,
        "evidence_snapshot": None,
        "evidence_report": None,
        "evidence_run_id": None,
    }


def prepare_evidence(state: State) -> dict[str, Any]:
    """Clear active results and identify a new agent-mode invocation."""
    return prepare_input(state) | {"evidence_run_id": uuid4().hex}


def validate_input(state: State, *, evidence_enabled: bool = False) -> dict[str, Any]:
    """Validate submission and clear old output when a thread receives new input."""
    if "submission" not in state:
        raise ValueError('Input wajib berbentuk {"submission": {"title": "..."}}.')
    normalized = validate_submission(state["submission"])
    if normalized["submission_id"] is None:
        normalized.pop("submission_id")
    result: dict[str, Any] = {
        "submission": normalized,
        "report": None,
        "human_decision": None,
        "final": None,
    }
    if not evidence_enabled and any(
        key in state
        for key in (
            "evidence_snapshot",
            "evidence_report",
            "evidence_run_id",
        )
    ):
        result.update(
            evidence_snapshot=None, evidence_report=None, evidence_run_id=None
        )
    return result


def _report(state: State) -> dict[str, Any]:
    """Require the ranking output before accepting an editor response."""
    report = state.get("report")
    if not isinstance(report, dict):
        raise ValueError("Ranking report belum tersedia.")
    return report


def _selectable(report: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Limit selections to returned candidates with a positive lexical match."""
    allowed = set(selectable_numbers(report))
    return {
        candidate["reviewer_number"]: candidate
        for candidate in report["candidates"]
        if candidate["reviewer_number"] in allowed
    }


def validate_decision(response: object, report: dict[str, Any]) -> dict[str, Any]:
    """Reject arbitrary reviewers, zero matches and ambiguous resume payloads."""
    if not isinstance(response, dict):
        raise ValueError("Respons editor harus berupa object JSON.")
    if set(response) - {"decision", "reviewer_numbers", "editor", "notes"}:
        raise ValueError("Respons editor berisi field yang tidak didukung.")
    decision = response.get("decision")
    if decision not in ("select", "manual_review"):
        raise ValueError("Gunakan decision select atau manual_review.")
    for field in ("editor", "notes"):
        value = response.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} wajib berupa string tidak kosong.")
    numbers = response.get("reviewer_numbers", [])
    if not isinstance(numbers, list) or any(
        type(number) is not int for number in numbers
    ):
        raise ValueError("reviewer_numbers harus berupa list No. SK integer.")
    if len(numbers) != len(set(numbers)):
        raise ValueError("No. SK pilihan tidak boleh duplikat.")
    if decision == "select":
        allowed = _selectable(report)
        if not numbers or any(number not in allowed for number in numbers):
            raise ValueError("Pilih minimal satu No. SK dari allowed_reviewer_numbers.")
    elif numbers:
        raise ValueError("manual_review tidak boleh berisi pilihan reviewer.")
    return {
        "decision": decision,
        "reviewer_numbers": list(numbers),
        "editor": response["editor"],
        "notes": response["notes"],
    }


def _evidence(state: State, report: dict[str, Any]) -> dict[str, Any] | None:
    """Require matching evidence for a new agent run; accept legacy missing fields."""
    result = state.get("evidence_report")
    if result is None and state.get("evidence_run_id") is None:
        return None
    snapshot = state.get("evidence_snapshot")
    if not isinstance(result, dict) or not isinstance(snapshot, dict):
        raise ValueError("Laporan bukti run ini belum tersedia atau tidak valid.")
    if result.get("run_id") != state.get("evidence_run_id"):
        raise ValueError("Laporan bukti berasal dari eksekusi yang berbeda.")
    validate_evidence_report(report, snapshot, result)
    return result


def human_review(state: State, *, evidence_enabled: bool = False) -> dict[str, Any]:
    """Pause without side effects, then validate the editor resume response."""
    report = _report(state)
    numbers = list(_selectable(report))
    allowed = ["select", "manual_review"] if numbers else ["manual_review"]
    example = {
        "decision": "select" if numbers else "manual_review",
        "reviewer_numbers": numbers[:1],
        "editor": "Nama editor",
        "notes": "Alasan pemilihan atau kebutuhan pemeriksaan manual.",
    }
    payload = {
        "report": report,
        "message": (
            "Pilihan ini hanya untuk prototipe. COI belum diperiksa; "
            "tidak ada invitation atau assignment OJS. "
            "Pilih kandidat positif atau minta pemeriksaan manual."
        ),
        "allowed_decisions": allowed,
        "allowed_reviewer_numbers": numbers,
        "response_example": example,
    }
    if evidence_enabled:
        evidence = _evidence(state, report)
        if evidence is not None:
            payload["evidence_report"] = evidence
    response = interrupt(payload)
    return {"human_decision": validate_decision(response, report)}


def finalize(state: State, *, evidence_enabled: bool = False) -> dict[str, Any]:
    """Return the human choice without changing ownership data or OJS."""
    report = _report(state)
    decision = validate_decision(state.get("human_decision"), report)
    available = _selectable(report)
    final = {
        "status": "selected_for_prototype"
        if decision["decision"] == "select"
        else "manual_review_required",
        "submission": report["submission"],
        "selected_reviewers": [
            available[number] for number in decision["reviewer_numbers"]
        ],
        "editor": decision["editor"],
        "notes": decision["notes"],
        "coi_status": "not_checked",
        "non_binding": True,
        "assignment_executed": False,
        "warnings": list(report["warnings"]),
    }
    if evidence_enabled:
        evidence = _evidence(state, report)
        if evidence is not None:
            final["evidence_report"] = evidence
    return {"final": final}


def build_graph(
    *,
    database: Path | None = None,
    top_k: int = 3,
    evidence_k: int = 3,
    reviewers: list[int] | None = None,
    checkpointer: BaseCheckpointSaver[str] | None = None,
    evidence_mode: Literal["off", "agent"] = "off",
    decision_runnable: DecisionClient | None = None,
    evidence_limits: EvidenceLimits | None = None,
) -> CompiledGraph:
    """Compile the reviewer graph with trusted local configuration and no I/O.

    Agent Server injects persistence for the module-level graph. Standalone
    callers must supply a checkpointer for interrupt/resume. The database
    override is process configuration, never a submission/state field.
    Evidence mode is opt-in and async; its injected client is never constructed
    automatically. Without a client it reports needs_review instead of calling
    a provider. The module-level Studio graph stays in baseline mode.
    """
    default = (
        Path(__file__).resolve().parents[3]
        / "document/reviewer-matching/data/publications.sqlite3"
    )
    location = (
        Path(database)
        if database is not None
        else Path(os.environ.get("REVIEWER_PUBLICATIONS_DATABASE", str(default)))
    )
    for name, value in (("top_k", top_k), ("evidence_k", evidence_k)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if reviewers is not None and (
        not isinstance(reviewers, list)
        or any(type(number) is not int for number in reviewers)
    ):
        raise ValueError("reviewers must be a list of integer No. SK identifiers")
    selected = list(reviewers) if reviewers is not None else None
    if evidence_mode not in ("off", "agent"):
        raise ValueError("evidence_mode must be off or agent")
    if decision_runnable is not None and not isinstance(
        decision_runnable, DecisionClient
    ):
        raise ValueError("decision_runnable must be an explicit trusted DecisionClient")
    if evidence_limits is not None and not isinstance(evidence_limits, EvidenceLimits):
        raise ValueError("evidence_limits must be a validated EvidenceLimits object")
    evidence_enabled = evidence_mode == "agent"
    policy = evidence_limits or EvidenceLimits()

    def rank_reviewers(state: State) -> dict[str, Any]:
        """Read the baseline snapshot without fetching or changing publications."""
        try:
            if evidence_enabled:
                snapshot = read_ranking_snapshot(location)
                report = generate_report_from_snapshot(
                    snapshot,
                    state["submission"],
                    top_k=top_k,
                    evidence_k=evidence_k,
                    reviewers=selected,
                )
                run_id = state.get("evidence_run_id") or uuid4().hex
                return {
                    "report": report,
                    "evidence_run_id": run_id,
                    "evidence_report": None,
                    "evidence_snapshot": build_evidence_snapshot(
                        snapshot, report, run_id=run_id
                    ),
                }
            report = generate_report(
                location,
                state["submission"],
                top_k=top_k,
                evidence_k=evidence_k,
                reviewers=selected,
            )
        except (OSError, sqlite3.Error, ValueError) as error:
            raise ValueError(
                "Ranking gagal. Periksa database lokal, schema, dan konfigurasi reviewer."
            ) from error
        return {"report": report}

    async def inspect_evidence(state: State) -> dict[str, Any]:
        """Inspect a frozen snapshot without touching the live database/provider factory."""
        snapshot = state.get("evidence_snapshot")
        if not isinstance(snapshot, dict):
            raise ValueError("Snapshot bukti belum tersedia.")
        result = await run_evidence_agent(
            _report(state), snapshot, decision_runnable, policy
        )
        return {"evidence_report": result}

    workflow: StateGraph[State, None, Input, State] = StateGraph(
        State, input_schema=Input
    )
    workflow.add_node(
        "validate_input", partial(validate_input, evidence_enabled=evidence_enabled)
    )
    workflow.add_node("rank_reviewers", rank_reviewers)
    workflow.add_node(
        "human_review", partial(human_review, evidence_enabled=evidence_enabled)
    )
    workflow.add_node("finalize", partial(finalize, evidence_enabled=evidence_enabled))
    if evidence_enabled:
        workflow.add_node("prepare_evidence", prepare_evidence)
        workflow.add_node("inspect_evidence", inspect_evidence)
        workflow.add_edge(START, "prepare_evidence")
        workflow.add_edge("prepare_evidence", "validate_input")
        workflow.add_edge("rank_reviewers", "inspect_evidence")
        workflow.add_edge("inspect_evidence", "human_review")
    else:
        workflow.add_node("prepare_input", prepare_input)
        workflow.add_edge(START, "prepare_input")
        workflow.add_edge("prepare_input", "validate_input")
        workflow.add_edge("rank_reviewers", "human_review")
    workflow.add_edge("validate_input", "rank_reviewers")
    workflow.add_edge("human_review", "finalize")
    workflow.add_edge("finalize", END)
    return workflow.compile(checkpointer=checkpointer, name="reviewer_matching")


graph = build_graph()
