"""User-run synthetic evidence graph and legacy checkpoint compatibility cases."""

import hashlib
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.reviewer_matching.baseline import generate_report
from agent.reviewer_matching.evidence_agent import DecisionClient
from agent.reviewer_matching.graph import build_graph
from tests.unit_tests.test_reviewer_baseline import add_works
from tests.unit_tests.test_reviewer_evidence_agent import ScriptedDecision, finish, read


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "SYNTHETIC-evidence-graph.sqlite3"
    add_works(path, 24, [("W1", "vision image")])
    add_works(path, 25, [("W2", "routing network")])
    return path


def choice():
    return {"decision": "select", "reviewer_numbers": [24],
            "editor": "SYNTHETIC editor", "notes": "SYNTHETIC evidence assessed"}


@pytest.mark.anyio
async def test_evidence_graph_preserves_ranking_and_resumes_without_model_reexecution(database):
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    model = ScriptedDecision([read(), finish])
    saver = InMemorySaver()
    graph = build_graph(database=database, checkpointer=saver, evidence_mode="agent",
                        decision_runnable=DecisionClient.simulated(model))
    config = {"configurable": {"thread_id": "SYNTHETIC-evidence"}}
    paused = await graph.ainvoke({"submission": {"title": "vision image"}}, config)
    assert paused["report"] == generate_report(database, {"title": "vision image"})
    prompt = paused["__interrupt__"][0].value
    assert prompt["allowed_reviewer_numbers"] == [24]
    assert prompt["evidence_report"]["execution_kind"] == "simulation"
    assert prompt["evidence_report"]["candidates"][0]["assessment"]["status"] == "supported"
    restored = build_graph(database=database, checkpointer=saver, evidence_mode="agent")
    final = (await restored.ainvoke(Command(resume={paused["__interrupt__"][0].id: choice()}), config))["final"]
    assert final["status"] == "selected_for_prototype"
    assert final["evidence_report"] == paused["evidence_report"]
    assert final["coi_status"] == "not_checked" and final["assignment_executed"] is False
    assert len(model.inputs) == 2
    assert json.loads(json.dumps(restored.get_state(config).values, allow_nan=False))
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before


@pytest.mark.anyio
async def test_new_invalid_input_clears_active_evidence_before_validation(database):
    graph = build_graph(database=database, checkpointer=InMemorySaver(), evidence_mode="agent",
                        decision_runnable=DecisionClient.simulated(ScriptedDecision([read(), finish])))
    config = {"configurable": {"thread_id": "SYNTHETIC-reset"}}
    await graph.ainvoke({"submission": {"title": "vision image"}}, config)
    await graph.ainvoke(Command(resume=choice()), config)
    with pytest.raises(ValueError):
        await graph.ainvoke({"submission": {"title": ""}}, config)
    state = graph.get_state(config).values
    assert state["final"] is None and state["report"] is None
    assert state["evidence_report"] is None and state["evidence_snapshot"] is None


@pytest.mark.anyio
async def test_pending_legacy_human_review_can_resume_in_evidence_graph(database):
    saver = InMemorySaver()
    config = {"configurable": {"thread_id": "SYNTHETIC-legacy"}}
    legacy = build_graph(database=database, checkpointer=saver)
    legacy.invoke({"submission": {"title": "vision image"}}, config)
    graph = build_graph(database=database, checkpointer=saver, evidence_mode="agent")
    result = await graph.ainvoke(Command(resume=choice()), config)
    assert result["final"]["status"] == "selected_for_prototype"
    assert "evidence_report" not in result["final"]


@pytest.mark.anyio
async def test_input_cannot_supply_its_own_evidence_or_expand_editor_choices(database):
    graph = build_graph(database=database, checkpointer=InMemorySaver(), evidence_mode="agent")
    config = {"configurable": {"thread_id": "SYNTHETIC-injection"}}
    paused = await graph.ainvoke({
        "submission": {"title": "vision image", "evidence_mode": "off"},
        "evidence_report": {"candidates": [{"reviewer_number": 25, "status": "supported"}]},
        "evidence_snapshot": {"candidate_numbers": [25]},
    }, config)
    assert paused["__interrupt__"][0].value["allowed_reviewer_numbers"] == [24]
    assert paused["evidence_report"]["candidates"][0]["stop_reason"] == "model_not_configured"
    with pytest.raises(ValueError):
        await graph.ainvoke(Command(resume=choice() | {"reviewer_numbers": [25]}), config)
    assert graph.get_state(config).values["final"] is None
