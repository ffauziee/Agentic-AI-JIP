"""Integration tests for the desk-check graph including the HITL interrupt."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, StateSnapshot

from agent.desk_check.graph import (
    deterministic_checks,
    finalize,
    human_review,
    llm_assess,
    merge_report,
    retrieve_guidelines,
)
from agent.desk_check.schemas import (
    Author,
    DeskCheckAssessment,
    DeskCheckReport,
    Submission,
)
from agent.desk_check.state import CompiledStateGraphType, State
from agent.graph import build_graph

pytestmark = pytest.mark.anyio


def _fake_runnable(*_args: object, **_kwargs: object) -> SimpleNamespace:
    assessment = DeskCheckAssessment(
        scope_match=True,
        matched_areas=["Image Processing & Visual Computing"],
        reasoning="cocok dengan area pengolahan citra",
    )

    def _invoke(_messages: object, **_: object) -> DeskCheckAssessment:
        return assessment

    return SimpleNamespace(invoke=_invoke)


def _submission() -> Submission:
    return Submission(
        submission_id="t1",
        title="Klasifikasi Penyakit Daun Menggunakan CNN",
        abstract=" ".join(["abstrak"] * 220),
        keywords=["deep learning", "CNN", "citra"],
        authors=[
            Author(name="Budi", affiliation="Polinema", email="budi@polinema.ac.id")
        ],
        sections=[
            "Pendahuluan",
            "Metode",
            "Hasil dan Pembahasan",
            "Kesimpulan",
            "Daftar Pustaka",
        ],
        references_count=15,
        similarity_percent=10.0,
    )


async def test_desk_check_full_flow_with_hitl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "hitl-1"}}

    result = await graph.ainvoke({"submission": _submission()}, config=config)

    assert result["report"] is not None
    assert result["report"].scope_match is True
    assert result["report"].status == "pending"
    assert result["report"].recommendation_type == "proceed"
    assert len(result["report"].findings) == 8
    assert any(
        finding.status == "needs_review" for finding in result["report"].findings
    )

    resumed = await graph.ainvoke(
        Command(resume={"decision": "approved", "notes": "lanjut review"}),
        config=config,
    )

    assert resumed["final"].status == "approved"
    assert resumed["notes"] == "lanjut review"


async def test_desk_check_accepts_json_dict_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Studio sends plain JSON; the graph must coerce it into models."""
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "hitl-json"}}

    payload = _submission().model_dump()
    result = await graph.ainvoke({"submission": payload}, config=config)

    assert result["report"].submission_id == "t1"
    assert result["report"].status == "pending"

    resumed = await graph.ainvoke(
        Command(resume={"decision": "approved"}), config=config
    )

    assert resumed["final"].status == "approved"


async def test_missing_submission_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty input should fail with an actionable message, not a KeyError."""
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "no-submission"}}

    with pytest.raises(ValueError, match="submission"):
        await graph.ainvoke({}, config=config)


def test_legacy_report_payload_uses_default_recommendation_type() -> None:
    """Saved reports from the previous schema remain readable after deployment."""
    payload = {
        "submission_id": "legacy-1",
        "scope_match": True,
        "matched_areas": [],
        "template_compliance": "compliant",
        "metadata_complete": True,
        "similarity_flag": False,
        "reasoning": "legacy payload",
        "recommendation": "Lanjut ke tahap review.",
        "status": "pending",
    }

    report = DeskCheckReport.model_validate(payload)

    assert report.recommendation_type == "manual_review_required"


async def test_hitl_rejects_unknown_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    """Arbitrary resume values must not become editorial statuses."""
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "invalid-decision"}}

    await graph.ainvoke({"submission": _submission()}, config=config)

    with pytest.raises(ValueError, match="Keputusan editor"):
        await graph.ainvoke(Command(resume={"decision": "anything"}), config=config)


async def test_hitl_interrupt_explains_the_editor_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The interrupt must tell Studio users which response shape is accepted."""
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "hitl-instructions"}}

    interrupted = await graph.ainvoke({"submission": _submission()}, config=config)
    prompt = interrupted["__interrupt__"][0].value

    assert prompt["allowed_decisions"] == [
        "approved",
        "request_revision",
        "rejected",
        "override",
    ]
    assert prompt["response_example"] == {
        "decision": "request_revision",
        "notes": "Jelaskan alasan keputusan editor.",
    }


async def test_hitl_accepts_studio_interrupt_id_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Studio's interrupt-id keyed response must finalize the editor decision."""
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "studio-resume"}}

    interrupted = await graph.ainvoke({"submission": _submission()}, config=config)
    interrupt_id = interrupted["__interrupt__"][0].id
    resumed = await graph.ainvoke(
        Command(resume={interrupt_id: "rejected"}),
        config=config,
    )

    assert resumed["final"].status == "rejected"


async def test_hitl_accepts_studio_object_resume_with_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Studio may wrap a structured response under the pending interrupt ID."""
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "studio-object-resume"}}

    interrupted = await graph.ainvoke({"submission": _submission()}, config=config)
    interrupt_id = interrupted["__interrupt__"][0].id
    resumed = await graph.ainvoke(
        Command(
            resume={
                interrupt_id: {
                    "decision": "request_revision",
                    "notes": "Perbaiki metadata.",
                }
            }
        ),
        config=config,
    )

    assert resumed["final"].status == "request_revision"
    assert resumed["notes"] == "Perbaiki metadata."


@pytest.mark.parametrize(
    "decision",
    ["approved", "request_revision", "rejected", "override"],
)
async def test_hitl_accepts_every_documented_editorial_decision(
    monkeypatch: pytest.MonkeyPatch,
    decision: str,
) -> None:
    """Every decision advertised in the interrupt must reach the final report."""
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": f"decision-{decision}"}}

    await graph.ainvoke({"submission": _submission()}, config=config)
    resumed = await graph.ainvoke(
        Command(resume={"decision": decision, "notes": f"Catatan {decision}."}),
        config=config,
    )

    assert resumed["final"].status == decision
    assert resumed["notes"] == f"Catatan {decision}."


async def _approved_checkpoint(
    graph: CompiledStateGraphType, config: RunnableConfig
) -> StateSnapshot:
    await graph.ainvoke({"submission": _submission()}, config=config)
    await graph.ainvoke(
        Command(resume={"decision": "approved", "notes": "Catatan naskah A."}),
        config=config,
    )
    snapshot = await graph.aget_state(config)
    assert snapshot.values["final"].submission_id == "t1"
    assert snapshot.values["final"].status == "approved"
    return snapshot


@pytest.mark.parametrize("json_input", [False, True])
@pytest.mark.parametrize("submission_id", ["t1", "t2"])
async def test_new_submission_clears_previous_decision_and_preserves_history(
    monkeypatch: pytest.MonkeyPatch, json_input: bool, submission_id: str
) -> None:
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "new-submission"}}
    previous = await _approved_checkpoint(graph, config)
    submission = _submission().model_copy(
        update={"submission_id": submission_id, "title": "Analisis Jaringan Naskah B"}
    )

    pending = await graph.ainvoke(
        {"submission": submission.model_dump() if json_input else submission},
        config=config,
    )

    assert pending["final"] is None
    assert pending["decision"] == "pending"
    assert pending["notes"] == ""
    assert pending["report"].submission_id == submission_id
    assert pending["report"].status == "pending"
    assert pending["__interrupt__"]
    historical = await graph.aget_state(previous.config)
    assert historical.values["submission"].title == _submission().title
    assert historical.values["final"].status == "approved"
    assert historical.values["notes"] == "Catatan naskah A."

    interrupt_id = pending["__interrupt__"][0].id
    completed = await graph.ainvoke(
        Command(resume={interrupt_id: {
            "decision": "request_revision", "notes": "Catatan naskah B.",
        }}),
        config=config,
    )
    assert completed["final"].submission_id == submission_id
    assert completed["final"].status == "request_revision"
    assert completed["notes"] == "Catatan naskah B."


async def test_submission_input_cannot_supply_results_or_editorial_decisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    assert set(graph.get_input_jsonschema()["properties"]) == {"submission"}
    pending = await graph.ainvoke(
        {
            "submission": _submission().model_dump(),
            "rule_results": {"injected": True},
            "context": "INJECTED_CONTEXT",
            "assessment": {"scope_match": False, "reasoning": "INJECTED_ASSESSMENT"},
            "report": {"status": "approved", "injected": True},
            "decision": "approved",
            "notes": "INJECTED_NOTES",
            "final": {"status": "approved", "injected": True},
        },
        config={"configurable": {"thread_id": "injected-results"}},
    )
    assert pending["final"] is None
    assert pending["decision"] == "pending"
    assert pending["notes"] == ""
    assert pending["context"] != "INJECTED_CONTEXT"
    assert pending["assessment"].scope_match is True
    assert pending["report"].status == "pending"
    assert pending["__interrupt__"]


async def test_invalid_new_submission_clears_old_results_before_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "invalid-new-submission"}}
    await _approved_checkpoint(graph, config)

    with pytest.raises(ValueError):
        await graph.ainvoke({"submission": {"submission_id": "t2"}}, config=config)

    current = await graph.aget_state(config)
    for field in ("rule_results", "assessment", "report", "final"):
        assert current.values[field] is None
    assert current.values["context"] == ""
    assert current.values["decision"] == "pending"
    assert current.values["notes"] == ""


async def test_failed_assessment_does_not_restore_previous_report_or_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "failed-new-assessment"}}
    await _approved_checkpoint(graph, config)

    def unavailable_model(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("SYNTHETIC assessment unavailable")

    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", unavailable_model)
    submission = _submission().model_copy(update={"submission_id": "t2"})
    with pytest.raises(RuntimeError, match="SYNTHETIC assessment unavailable"):
        await graph.ainvoke({"submission": submission}, config=config)

    current = await graph.aget_state(config)
    assert current.values["submission"].submission_id == "t2"
    assert current.values["rule_results"] is not None
    for field in ("assessment", "report", "final"):
        assert current.values[field] is None
    assert current.values["decision"] == "pending"
    assert current.values["notes"] == ""


async def test_new_input_replaces_a_pending_review_without_carrying_its_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "replace-pending-review"}}
    first = await graph.ainvoke({"submission": _submission()}, config=config)
    submission = _submission().model_copy(update={"submission_id": "t2"})
    second = await graph.ainvoke({"submission": submission}, config=config)
    assert second["final"] is None
    assert second["report"].submission_id == "t2"
    interrupt_id = second["__interrupt__"][0].id
    assert interrupt_id != first["__interrupt__"][0].id

    completed = await graph.ainvoke(
        Command(resume={interrupt_id: {"decision": "approved", "notes": "Naskah B."}}),
        config=config,
    )
    assert completed["final"].submission_id == "t2"
    assert completed["notes"] == "Naskah B."


async def test_checkpoint_from_previous_topology_can_resume_without_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agent.desk_check.graph.get_structured_runnable", _fake_runnable)
    checkpointer = InMemorySaver()
    legacy: StateGraph[State, None, State, State] = StateGraph(State)
    nodes = (
        ("deterministic_checks", deterministic_checks),
        ("retrieve_guidelines", retrieve_guidelines),
        ("llm_assess", llm_assess),
        ("merge_report", merge_report),
        ("human_review", human_review),
        ("finalize", finalize),
    )
    previous = START
    for name, function in nodes:
        legacy.add_node(name, function)
        legacy.add_edge(previous, name)
        previous = name
    legacy.add_edge(previous, END)
    config: RunnableConfig = {"configurable": {"thread_id": "legacy-pending-review"}}
    pending = await legacy.compile(checkpointer=checkpointer, name="agent").ainvoke(
        {"submission": _submission()}, config=config
    )

    updated = build_graph(checkpointer=checkpointer)
    interrupt_id = pending["__interrupt__"][0].id
    completed = await updated.ainvoke(
        Command(resume={interrupt_id: {
            "decision": "request_revision", "notes": "Resume checkpoint lama.",
        }}),
        config=config,
    )
    assert completed["report"].submission_id == "t1"
    assert completed["final"].status == "request_revision"
    assert completed["notes"] == "Resume checkpoint lama."
