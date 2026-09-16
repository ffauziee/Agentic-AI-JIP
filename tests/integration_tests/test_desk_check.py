"""Integration tests for the desk-check graph including the HITL interrupt."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.graph import build_graph
from agent.schemas import Author, DeskCheckAssessment, Submission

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
        abstract=" ".join(["abstrak"] * 120),
        keywords=["deep learning", "CNN", "citra"],
        authors=[Author(name="Budi", affiliation="Polinema")],
        sections=["Pendahuluan", "Metode", "Hasil", "Kesimpulan", "Daftar Pustaka"],
        references_count=10,
        similarity_percent=10.0,
    )


async def test_desk_check_full_flow_with_hitl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agent.desk_check.get_structured_runnable", _fake_runnable)
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "hitl-1"}}

    result = await graph.ainvoke({"submission": _submission()}, config=config)

    assert result["report"] is not None
    assert result["report"].scope_match is True
    assert result["report"].status == "pending"

    resumed = await graph.ainvoke(
        Command(resume={"decision": "approved", "notes": "lanjut review"}),
        config=config,
    )

    assert resumed["final"].status == "approved"
    assert resumed["notes"] == "lanjut review"


async def test_desk_check_accepts_json_dict_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """Studio sends plain JSON; the graph must coerce it into models."""
    monkeypatch.setattr("agent.desk_check.get_structured_runnable", _fake_runnable)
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

