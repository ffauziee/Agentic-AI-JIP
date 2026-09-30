"""Integration tests for the desk-check graph including the HITL interrupt."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.desk_check.schemas import (
    Author,
    DeskCheckAssessment,
    DeskCheckReport,
    Submission,
)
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
