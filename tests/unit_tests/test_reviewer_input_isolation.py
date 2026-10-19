"""Keep failed new reviewer runs separate from earlier editor results."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from agent.reviewer_matching.graph import State, build_graph
from tests.unit_tests.test_reviewer_baseline import add_works


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "SYNTHETIC-input-isolation.sqlite3"
    add_works(path, 24, [("W1", "vision image")])
    return path


def editor_response():
    return {
        "decision": "select",
        "reviewer_numbers": [24],
        "editor": "SYNTHETIC editor",
        "notes": "SYNTHETIC reviewed",
    }


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize("invalid", [{"title": ""}, None, {"title": "B", "keywords": 1}])
def test_invalid_new_input_clears_previous_results(database, completed, invalid):
    graph = build_graph(database=database, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "SYNTHETIC-invalid"}}
    graph.invoke({"submission": {"title": "vision image"}}, config)
    if completed:
        graph.invoke(Command(resume=editor_response()), config)
    previous = graph.get_state(config)

    with pytest.raises(ValueError):
        graph.invoke({"submission": invalid}, config)

    current = graph.get_state(config)
    assert current.values["submission"] == invalid
    for key in ("report", "human_decision", "final"):
        assert current.values[key] is None
    assert graph.get_state(previous.config).values == previous.values


def test_failed_new_ranking_does_not_restore_previous_selection(database, monkeypatch):
    graph = build_graph(database=database, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "SYNTHETIC-ranking-failure"}}
    graph.invoke({"submission": {"title": "vision image"}}, config)
    graph.invoke(Command(resume=editor_response()), config)

    def fail(*args, **kwargs):
        raise ValueError("SYNTHETIC unavailable database")

    monkeypatch.setattr("agent.reviewer_matching.graph.generate_report", fail)
    with pytest.raises(ValueError, match="Ranking gagal"):
        graph.invoke({"submission": {"title": "network"}}, config)
    state = graph.get_state(config).values
    assert state["report"] is None
    assert state["human_decision"] is None
    assert state["final"] is None


def test_legacy_pending_checkpoint_resumes_without_reset(database):
    saver = InMemorySaver()
    current = build_graph(database=database, checkpointer=saver)
    # Rebuild the old baseline topology without the new preparation node.
    legacy = StateGraph(State)
    previous = START
    for name in ("validate_input", "rank_reviewers", "human_review", "finalize"):
        legacy.add_node(name, current.nodes[name].bound)
        legacy.add_edge(previous, name)
        previous = name
    legacy.add_edge(previous, END)
    config = {"configurable": {"thread_id": "SYNTHETIC-legacy-baseline"}}
    pending = legacy.compile(checkpointer=saver, name="reviewer_matching").invoke(
        {"submission": {"title": "vision image"}}, config
    )
    result = current.invoke(
        Command(resume={pending["__interrupt__"][0].id: editor_response()}), config
    )
    assert result["report"] == pending["report"]
    assert result["final"]["selected_reviewers"][0]["reviewer_number"] == 24
