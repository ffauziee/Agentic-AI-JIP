"""Synthetic tests for the reviewer graph; user runs these explicitly."""

import hashlib
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.reviewer_matching.baseline import generate_report
from agent.reviewer_matching.graph import build_graph
from tests.unit_tests.test_reviewer_baseline import add_works, submission


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "SYNTHETIC-reviewer-graph.sqlite3"
    add_works(path, 24, [("W1", "vision image")])
    add_works(path, 25, [("W2", "routing network")])
    return path


def pause(database, title="vision image"):
    graph = build_graph(database=database, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "SYNTHETIC-reviewer"}}
    result = graph.invoke({"submission": submission(title)}, config)
    return graph, config, result


def test_report_matches_baseline_without_database_mutation(database):
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    _, _, result = pause(database)
    assert result["report"] == generate_report(database, submission("vision image"))
    assert result["final"] is None
    assert result["__interrupt__"][0].value["allowed_reviewer_numbers"] == [24]
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before


def test_select_resumes_with_interrupt_id_and_json_state(database):
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    graph, config, paused = pause(database)
    interrupt_id = paused["__interrupt__"][0].id
    result = graph.invoke(
        Command(
            resume={
                interrupt_id: {
                    "decision": "select",
                    "reviewer_numbers": [24],
                    "editor": "SYNTHETIC editor",
                    "notes": "SYNTHETIC topic reviewed",
                }
            }
        ),
        config,
    )
    final = result["final"]
    assert final["status"] == "selected_for_prototype"
    assert [c["reviewer_number"] for c in final["selected_reviewers"]] == [24]
    assert final["coi_status"] == "not_checked"
    assert final["assignment_executed"] is False
    assert final["non_binding"] is True
    assert final["editor"] == "SYNTHETIC editor"
    assert graph.get_state(config).next == ()
    assert json.loads(json.dumps(final, allow_nan=False)) == final
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before


def test_manual_review_is_valid_without_selection(database):
    graph, config, _ = pause(database)
    result = graph.invoke(
        Command(
            resume={
                "decision": "manual_review",
                "editor": "SYNTHETIC editor",
                "notes": "SYNTHETIC evidence insufficient",
            }
        ),
        config,
    )
    assert result["final"]["status"] == "manual_review_required"
    assert result["final"]["selected_reviewers"] == []


@pytest.mark.parametrize(
    "response",
    [
        "select",
        {"decision": "approved", "editor": "E", "notes": "N"},
        {"decision": "select", "reviewer_numbers": [999], "editor": "E", "notes": "N"},
        {"decision": "select", "reviewer_numbers": [25], "editor": "E", "notes": "N"},
        {"decision": "select", "reviewer_numbers": [], "editor": "E", "notes": "N"},
        {
            "decision": "select",
            "reviewer_numbers": [24, 24],
            "editor": "E",
            "notes": "N",
        },
        {"decision": "select", "reviewer_numbers": [True], "editor": "E", "notes": "N"},
        {"decision": "select", "reviewer_numbers": [24], "editor": "E", "notes": " "},
        {"decision": "select", "reviewer_numbers": [24], "editor": "", "notes": "N"},
        {
            "decision": "manual_review",
            "reviewer_numbers": [24],
            "editor": "E",
            "notes": "N",
        },
        {
            "decision": "select",
            "reviewer_numbers": [24],
            "editor": "E",
            "notes": "N",
            "override": True,
        },
    ],
)
def test_invalid_resume_does_not_finalize(database, response):
    graph, config, _ = pause(database)
    with pytest.raises(ValueError):
        graph.invoke(Command(resume=response), config)
    assert graph.get_state(config).values["final"] is None


def test_no_match_allows_only_manual_review(database):
    _, _, result = pause(database, "zzzzsyntheticnovocabulary")
    prompt = result["__interrupt__"][0].value
    assert result["report"]["status"] == "no_lexical_match"
    assert prompt["allowed_decisions"] == ["manual_review"]
    assert prompt["allowed_reviewer_numbers"] == []


def test_pending_only_corpus_requires_manual_review(tmp_path):
    path = tmp_path / "SYNTHETIC-pending.sqlite3"
    add_works(path, 24, [("W1", "vision image")], confirmed=False)
    _, _, result = pause(path)
    assert result["report"]["status"] == "insufficient_evidence"
    assert result["__interrupt__"][0].value["allowed_decisions"] == ["manual_review"]


def test_missing_submission_fails_before_ranking(database):
    graph = build_graph(database=database, checkpointer=InMemorySaver())
    with pytest.raises(ValueError, match="submission"):
        graph.invoke({}, {"configurable": {"thread_id": "missing"}})


def test_optional_identifier_and_plain_json_work(database):
    graph = build_graph(database=database, checkpointer=InMemorySaver())
    result = graph.invoke(
        {"submission": {"title": "vision image"}},
        {
            "configurable": {"thread_id": "no-id"},
        },
    )
    assert result["report"]["submission"]["submission_id"] is None


def test_input_cannot_supply_final_decision_or_database_path(database):
    graph = build_graph(database=database, checkpointer=InMemorySaver())
    result = graph.invoke(
        {
            "submission": {"title": "vision image", "database": "not-a-database"},
            "final": {"status": "assigned"},
            "human_decision": {"decision": "select", "reviewer_numbers": [999]},
        },
        {"configurable": {"thread_id": "injected"}},
    )
    assert result["final"] is None
    assert "database" not in result["report"]["submission"]
    assert result["__interrupt__"]


def test_new_input_same_thread_clears_previous_selection(database):
    graph, config, _ = pause(database)
    graph.invoke(
        Command(
            resume={
                "decision": "select",
                "reviewer_numbers": [24],
                "editor": "SYNTHETIC editor",
                "notes": "SYNTHETIC reviewed",
            }
        ),
        config,
    )
    next_result = graph.invoke({"submission": {"title": "routing network"}}, config)
    assert next_result["final"] is None
    assert next_result["human_decision"] is None
    assert next_result["__interrupt__"][0].value["allowed_reviewer_numbers"] == [25]


def test_default_mode_does_not_call_an_injected_evidence_client(database):
    from agent.reviewer_matching.evidence_agent import DecisionClient
    from tests.unit_tests.test_reviewer_evidence_agent import ScriptedDecision

    model = ScriptedDecision([])
    graph = build_graph(
        database=database,
        checkpointer=InMemorySaver(),
        decision_runnable=DecisionClient.simulated(model),
    )
    config = {"configurable": {"thread_id": "SYNTHETIC-default-off"}}
    result = graph.invoke({"submission": {"title": "vision image"}}, config)
    assert not model.inputs
    assert "evidence_report" not in result["__interrupt__"][0].value
    assert result["report"] == generate_report(database, {"title": "vision image"})
