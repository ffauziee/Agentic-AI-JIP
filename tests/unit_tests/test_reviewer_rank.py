"""Cover explicit ranking positions without changing baseline similarity."""

from agent.reviewer_matching.baseline import generate_report
from tests.unit_tests.test_reviewer_baseline import add_works, submission


def test_rank_follows_similarity_not_reviewer_number(tmp_path):
    database = tmp_path / "SYNTHETIC-rank.sqlite3"
    add_works(database, 24, [("W1", "routing network")])
    add_works(database, 25, [("W2", "vision image")])
    report = generate_report(database, submission("vision image"))
    assert [candidate["reviewer_number"] for candidate in report["candidates"]] == [25, 24]
    assert [candidate["rank"] for candidate in report["candidates"]] == [1, 2]
    assert report["candidates"][0]["score"] > report["candidates"][1]["score"]


def test_tied_scores_keep_number_tiebreak_and_sequential_positions(tmp_path):
    database = tmp_path / "SYNTHETIC-tied-rank.sqlite3"
    add_works(database, 25, [("W2", "vision image")])
    add_works(database, 24, [("W1", "vision image")])
    report = generate_report(database, submission("vision image"))
    assert [candidate["reviewer_number"] for candidate in report["candidates"]] == [24, 25]
    assert [candidate["rank"] for candidate in report["candidates"]] == [1, 2]
    assert report["candidates"][0]["score"] == report["candidates"][1]["score"]


def test_top_k_and_unranked_reviewer_do_not_create_rank_gaps(tmp_path):
    database = tmp_path / "SYNTHETIC-top-rank.sqlite3"
    add_works(database, 24, [("W1", "routing network")])
    add_works(database, 25, [("W2", "vision image")])
    add_works(database, 27, [("W3", "vision image")], confirmed=False)
    report = generate_report(database, submission("vision image"), top_k=1)
    assert len(report["candidates"]) == 1
    assert report["candidates"][0]["rank"] == 1
    assert report["candidates"][0]["reviewer_number"] == 25
    assert report["unranked_reviewers"][0]["reviewer_number"] == 27
    assert "rank" not in report["unranked_reviewers"][0]
