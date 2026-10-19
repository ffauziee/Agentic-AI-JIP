"""Synthetic snapshot, ownership, source and quotation boundary cases."""

import copy
import json

import pytest

from agent.reviewer_matching.baseline import generate_report_from_snapshot
from agent.reviewer_matching.evidence_schemas import EvidenceAssessment, EvidenceLimits
from agent.reviewer_matching.evidence_tools import (
    EvidenceTools,
    build_evidence_snapshot,
)


def synthetic_snapshot():
    """Make a synthetic corpus with additional, pending, excluded and stale works."""
    def row(number, work, title, abstract="", **changes):
        return {
            "reviewer_number": number, "reviewer_name": f"SYNTHETIC {number}",
            "canonical_work_id": work, "title": title, "abstract": abstract,
            "abstract_status": "available" if abstract else "title_only",
            "year": 2025, "doi": None, "url": "https://openalex.org/" + work,
            "status": "confirmed", "stale": False, "examiner": "SYNTHETIC examiner",
            "human_reason": "SYNTHETIC ownership", "decided_at": "2026-10-19T00:00:00Z",
            "evidence_urls": ["https://example.org/SYNTHETIC"],
        } | changes

    rows = [
        row(24, "W1", "vision image"),
        row(24, "W3", "Convolutional diagnosis", "Convolutional networks classify medical images."),
        row(25, "W2", "routing network"),
        row(27, "W4", "vision pending", status="needs_review"),
        row(28, "W5", "vision excluded", status="excluded"),
        row(29, "W6", "vision stale", stale=True),
    ]
    return {
        "rows": rows,
        "reviewers": [{"reviewer_number": n, "reviewer_name": f"SYNTHETIC {n}"}
                      for n in (24, 25, 27, 28, 29)],
    }


def evidence_case(title="vision image", top_k=1):
    raw = synthetic_snapshot()
    report = generate_report_from_snapshot(raw, {"title": title}, top_k=top_k, evidence_k=1)
    frozen = build_evidence_snapshot(raw, report, run_id="SYNTHETIC-run")
    return report, frozen


def assessment_from_read(observation, field="title"):
    span = observation[field]
    return {
        "status": "supported", "summary": "SYNTHETIC source supports this topic",
        "findings": [{
            "requirement": "SYNTHETIC topic", "status": "supported",
            "explanation": "SYNTHETIC interpretation requires editor assessment",
            "citations": [{
                "canonical_work_id": observation["canonical_work_id"], "field": field,
                "quote": span["text"], "start": span["start"], "end": span["end"],
                "observation_id": observation["observation_id"],
                "source_fingerprint": observation["source_fingerprint"],
            }],
        }],
    }


def test_candidate_filter_does_not_shrink_baseline_idf_corpus():
    report, frozen = evidence_case()
    assert report["counts"]["unique_documents"] == 3
    assert frozen["candidate_numbers"] == [24]
    assert {p["canonical_work_id"] for p in frozen["publications"]} == {"W1", "W3"}
    tools = EvidenceTools(frozen)
    found = tools.search_publications(24, "convolutional", "obs-1")
    assert [item["canonical_work_id"] for item in found["results"]] == ["W3"]
    assert report["candidates"][0]["evidence"][0]["canonical_work_id"] == "W1"


@pytest.mark.parametrize("reviewer,work", [(25, "W2"), (24, "W2"), (27, "W4"), (24, "W5"), (24, "W6")])
def test_tools_reject_other_candidates_and_ineligible_works(reviewer, work):
    _, frozen = evidence_case()
    with pytest.raises(ValueError):
        EvidenceTools(frozen).read_publication(reviewer, work, "obs-1")


def test_missing_abstract_stays_missing_and_queries_are_bounded():
    _, frozen = evidence_case()
    tools = EvidenceTools(frozen, EvidenceLimits(query_max_chars=4))
    observation = tools.read_publication(24, "W1", "obs-1")
    assert observation["abstract"] is None
    assert observation["abstract_status"] == "title_only"
    with pytest.raises(ValueError):
        tools.search_publications(24, "vision image", "obs-2")


def test_only_observed_exact_source_spans_can_support_claims():
    _, frozen = evidence_case()
    tools = EvidenceTools(frozen)
    observation = tools.read_publication(24, "W3", "obs-1")
    assessment = EvidenceAssessment.model_validate(assessment_from_read(observation, "abstract"))
    tools.validate_assessment(24, assessment, [observation])
    for changes in ({"quote": "Invented result"}, {"observation_id": "obs-2"},
                    {"canonical_work_id": "W1"}, {"source_fingerprint": "0" * 64}):
        bad = assessment.model_dump()
        bad["findings"][0]["citations"][0].update(changes)
        with pytest.raises(ValueError):
            tools.validate_assessment(24, EvidenceAssessment.model_validate(bad), [observation])


def test_truncated_text_cannot_be_cited_beyond_observed_range():
    _, frozen = evidence_case()
    tools = EvidenceTools(frozen, EvidenceLimits(read_max_chars=6))
    observation = tools.read_publication(24, "W1", "obs-1")
    assert observation["title"] == {"text": "vision", "start": 0, "end": 6, "truncated": True}
    good = assessment_from_read(observation)
    tools.validate_assessment(24, EvidenceAssessment.model_validate(good), [observation])
    good["findings"][0]["citations"][0].update(quote="vision image", end=12)
    with pytest.raises(ValueError):
        tools.validate_assessment(24, EvidenceAssessment.model_validate(good), [observation])


def test_changed_snapshot_and_unrelated_report_are_rejected():
    report, frozen = evidence_case()
    changed = copy.deepcopy(frozen)
    changed["publications"][0]["title"] = "changed source"
    with pytest.raises(ValueError):
        EvidenceTools(changed)
    report["submission"]["title"] = "different submission"
    with pytest.raises(ValueError):
        EvidenceTools(frozen).require_report(report)
    assert json.loads(json.dumps(frozen, allow_nan=False)) == frozen


def test_snapshot_matches_database_ranking_and_survives_later_source_changes(tmp_path):
    import sqlite3

    from agent.reviewer_matching.baseline import generate_report, read_ranking_snapshot
    from tests.unit_tests.test_reviewer_baseline import add_works

    path = tmp_path / "SYNTHETIC-snapshot.sqlite3"
    add_works(path, 24, [("W1", "vision image")])
    add_works(path, 25, [("W2", "routing network")])
    raw = read_ranking_snapshot(path)
    before = generate_report_from_snapshot(raw, {"title": "vision image"})
    assert before == generate_report(path, {"title": "vision image"})
    frozen = build_evidence_snapshot(raw, before, run_id="SYNTHETIC-before-edit")
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE publications SET title='changed title' WHERE work_id='W1'")
    assert generate_report_from_snapshot(raw, {"title": "vision image"}) == before
    assert generate_report(path, {"title": "vision image"}) != before
    assert EvidenceTools(frozen).read_publication(24, "W1", "obs-1")["title"]["text"] == "vision image"
