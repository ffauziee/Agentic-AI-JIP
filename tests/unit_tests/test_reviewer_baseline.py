import importlib.util
import json
import math

import pytest

from agent.reviewer_matching.adjudication import main as decide
from agent.reviewer_matching.storage import save_import
from tests.unit_tests.test_reviewer_adjudication import decision_args
from tests.unit_tests.test_reviewer_storage import batch, reviewer
from tests.unit_tests.test_reviewer_validation import synthetic_work


def add_works(database, number, works, *, confirmed=True):
    """Store explicitly synthetic title-only works and ownership decisions."""
    author = f"A{number}"
    raw = [
        synthetic_work(
            id=work_id,
            doi=None,
            title=title,
            abstract_inverted_index=None,
            authorships=[{"author": {"id": f"A{n}"}} for n in (24, 25, 27, 28)],
        )
        for work_id, title in works
    ]
    save_import(database, reviewer(number, author), batch(raw, author))
    if confirmed:
        for work_id, _ in works:
            assert (
                decide(decision_args(database, reviewer=str(number), work=work_id)) == 0
            )


def submission(title="vision vision image", **changes):
    result = {"submission_id": "SYNTHETIC-query", "title": title, "keywords": []}
    result.update(changes)
    return result


def test_title_only_cosine_ranks_matching_reviewer_above_unrelated(tmp_path):
    assert importlib.util.find_spec("agent.reviewer_matching.baseline") is not None
    from agent.reviewer_matching.baseline import generate_report

    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(database, 24, [("W1", "vision image")])
    add_works(database, 25, [("W2", "routing network")])
    report = generate_report(database, submission())
    candidates = report["candidates"]
    assert [c["reviewer_number"] for c in candidates] == [24, 25]
    # All four df=1 terms have identical smoothed IDF; raw TF is (2, 1).
    assert candidates[0]["score"] == pytest.approx(3 / math.sqrt(10))
    assert candidates[1]["score"] == 0.0
    assert candidates[0]["evidence"][0]["canonical_work_id"] == "W1"
    assert candidates[0]["evidence"][0]["abstract_status"] == "title_only"
    assert candidates[0]["coi_status"] == "not_checked"
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_shared_canonical_work_fits_idf_once_without_query_leakage(tmp_path):
    from agent.reviewer_matching.baseline import generate_report

    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(database, 24, [("W1", "vision image")])
    add_works(database, 25, [("W1", "vision image")])
    add_works(database, 27, [("W2", "image routing")])
    # Corpus has 2 docs, not 3 links. df(vision)=1, df(image)=2.
    report = generate_report(database, submission("vision"))
    rare = math.log(3 / 2) + 1
    assert report["candidates"][0]["score"] == pytest.approx(
        rare / math.sqrt(rare**2 + 1)
    )
    assert report["counts"]["unique_documents"] == 2
    assert report["counts"]["eligible_links"] == 3
    assert report["counts"]["title_only_documents"] == 2
    assert (
        report["corpus_scope"]
        == "selected_reviewers_unique_canonical_confirmed_publications"
    )
    assert [c["reviewer_number"] for c in report["candidates"]] == [24, 25, 27]


def test_effective_pending_stale_excluded_links_never_rank(tmp_path):
    import hashlib
    import sqlite3

    from agent.reviewer_matching.baseline import generate_report

    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(database, 24, [("W1", "vision")])
    add_works(database, 25, [("W2", "vision")], confirmed=False)
    add_works(database, 27, [("W3", "vision")])
    add_works(database, 28, [("W4", "vision")])
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE publications SET title='changed vision' WHERE work_id='W3'"
        )
        connection.execute(
            "UPDATE reviewer_publications SET status='excluded' WHERE reviewer_no_sk=28"
        )
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    report = generate_report(database, submission("vision"))
    assert [c["reviewer_number"] for c in report["candidates"]] == [24]
    assert [c["reviewer_number"] for c in report["unranked_reviewers"]] == [25, 27, 28]
    assert all(
        c["score"] is None and c["status"] == "insufficient_evidence"
        for c in report["unranked_reviewers"]
    )
    assert report["counts"] | {} == {
        "database_reviewers": 4,
        "selected_reviewers": 4,
        "database_links": 4,
        "selected_links": 4,
        "skipped_links": 0,
        "eligible_links": 1,
        "pending_links": 2,
        "excluded_links": 1,
        "stale_links": 1,
        "unique_documents": 1,
        "title_only_documents": 1,
        "ranked_reviewers": 1,
        "unranked_reviewers": 3,
        "returned_candidates": 1,
    }
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before


def test_top_evidence_mean_includes_zero_contributors_not_all_publication_sum(tmp_path):
    from agent.reviewer_matching.baseline import generate_report

    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(
        database,
        24,
        [("W4", "routing"), ("W3", "routing"), ("W2", "routing"), ("W1", "vision")],
    )
    add_works(database, 25, [("W5", "vision")])
    report = generate_report(database, submission("vision"), top_k=1, evidence_k=3)
    assert [c["reviewer_number"] for c in report["candidates"]] == [25]
    full = generate_report(database, submission("vision"), top_k=2)
    candidate = full["candidates"][1]
    assert candidate["score"] == pytest.approx(1 / 3)
    assert candidate["eligible_publications"] == 4
    assert candidate["contributing_publications"] == 3
    assert candidate["positive_contributors"] == 1
    assert [e["canonical_work_id"] for e in candidate["evidence"]] == ["W1", "W2", "W3"]
    assert [e["overlap_status"] for e in candidate["evidence"]] == [
        "matched",
        "no_overlap",
        "no_overlap",
    ]
    assert candidate["evidence"][0]["matched_terms"] == ["vision"]
    assert candidate["evidence"][0]["ownership"]["examiner"] == "SYNTHETIC examiner"
    assert (
        candidate["evidence"][0]["ownership"]["reason"]
        == "SYNTHETIC ownership evidence reviewed"
    )
    assert (
        "Recorded ownership confirmation does not establish reviewer relevance" in full["warnings"][0]
    )
    assert full["coi_status"] == "not_checked"
    assert "non-binding" in " ".join(full["warnings"])
    assert "not probabilities" in " ".join(full["warnings"])
    assert "authorships_json" not in json.dumps(full)
    assert "source_affiliation" not in json.dumps(full)


@pytest.mark.parametrize("title", ["entirelyunseen", "___ !!!", "VISION"])
def test_zero_match_is_explicit_and_ties_are_deterministic(tmp_path, title):
    from agent.reviewer_matching.baseline import generate_report

    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(database, 25, [("W2", "routing")])
    add_works(database, 24, [("W1", "routing")])
    report = generate_report(database, submission(title))
    assert report["status"] == "no_lexical_match"
    assert [c["reviewer_number"] for c in report["candidates"]] == [24, 25]
    assert all(
        c["score"] == 0 and c["status"] == "no_lexical_match"
        for c in report["candidates"]
    )
    assert all(
        c["evidence"][0]["overlap_status"] == "no_overlap" for c in report["candidates"]
    )


def test_empty_eligible_corpus_has_insufficient_evidence_not_zero_score(tmp_path):
    from agent.reviewer_matching.baseline import generate_report

    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(database, 24, [], confirmed=False)
    report = generate_report(database, submission())
    assert report["status"] == "insufficient_evidence"
    assert report["candidates"] == []
    assert report["unranked_reviewers"][0]["score"] is None


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        "query",
        {"submission": []},
        {"submission": {"title": "vision"}, "title": "ambiguous"},
        {},
        {"title": " "},
        {"title": 2},
        {"title": "x", "abstract": 2},
        {"title": "x", "keywords": "vision"},
        {"title": "x", "keywords": [" "]},
        {"title": "x", "keywords": [2]},
        {"title": "x", "submission_id": 2},
        {"title": "x", "abstract": None},
    ],
)
def test_invalid_query_fails_before_database_access(tmp_path, payload):
    from agent.reviewer_matching.baseline import generate_report

    with pytest.raises(ValueError, match="submission|title|abstract|keywords"):
        generate_report(tmp_path / "missing.sqlite3", payload)


@pytest.mark.parametrize("parameter", ["top_k", "evidence_k"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "3"])
def test_invalid_limits_fail_before_database_access(tmp_path, parameter, value):
    from agent.reviewer_matching.baseline import generate_report

    with pytest.raises(ValueError, match=parameter):
        generate_report(
            tmp_path / "missing.sqlite3", submission(), **{parameter: value}
        )


def test_plain_and_submission_envelope_have_same_validated_query(tmp_path):
    from agent.reviewer_matching.baseline import generate_report

    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(database, 24, [("W1", "café vision")])
    plain = generate_report(database, {"title": "CAFÉ", "keywords": []})
    wrapped = generate_report(
        database, {"submission": {"title": "CAFÉ", "keywords": []}}
    )
    assert plain == wrapped
    assert plain["status"] == "matched"
    assert plain["candidates"][0]["reviewer_name"] == reviewer(24).name
    assert plain["schema_version"] == "1.0"
    assert plain["method"]["idf"] == "ln((1+N)/(1+df))+1"
    assert plain["parameters"] == {"top_k": 3, "evidence_k": 3}
    assert plain["submission"] == {
        "submission_id": None,
        "title": "CAFÉ",
        "abstract": "",
        "keywords": [],
    }


def test_selected_reviewers_define_corpus_and_counts_deduplicated(tmp_path):
    from agent.reviewer_matching.baseline import generate_report

    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(database, 24, [("W1", "vision image")])
    add_works(database, 25, [("W2", "image routing")])
    report = generate_report(database, submission("vision"), reviewers=[24, 24])
    assert report["candidates"][0]["score"] == pytest.approx(1 / math.sqrt(2))
    assert [c["reviewer_number"] for c in report["candidates"]] == [24]
    assert report["counts"]["database_reviewers"] == 2
    assert report["counts"]["selected_reviewers"] == 1
    assert report["counts"]["selected_links"] == 1
    assert report["counts"]["skipped_links"] == 1
    assert report["counts"]["unique_documents"] == 1
    assert report["selected_reviewers"] == [24]
    assert (
        generate_report(database, submission(), reviewers=[])["status"]
        == "insufficient_evidence"
    )
    with pytest.raises(ValueError, match="Unknown reviewer"):
        generate_report(database, submission(), reviewers=[999])
    for invalid in ([True], ["24"], "24"):
        with pytest.raises(ValueError, match="reviewers"):
            generate_report(database, submission(), reviewers=invalid)


def baseline_child(*args):
    from tests.unit_tests.test_reviewer_cli_isolation import guarded_child

    return guarded_child(
        "import runpy; sys.argv = ['baseline'] + sys.argv[1:]; runpy.run_module('agent.reviewer_matching.baseline', run_name='__main__')",
        *map(str, args),
    )


def test_cli_stdout_is_full_json_and_never_opens_dotenv_or_network(tmp_path):
    import hashlib

    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(database, 24, [("W1", "vision")])
    query = tmp_path / "SYNTHETIC.json"
    query.write_text(json.dumps({"submission": submission("vision")}), encoding="utf-8")
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    help_result = baseline_child("--help")
    assert help_result.returncode == 0, help_result.stderr
    assert "--evidence-k" in help_result.stdout
    result = baseline_child(
        "--input", query, "--database", database, "--reviewer", 24, "--top-k", 1
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["candidates"][0]["score"] == 1
    assert report["input_filename"] == query.name
    assert report["parameters"] == {"top_k": 1, "evidence_k": 3}
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before
    query.write_text("[1,2]", encoding="utf-8")
    failed = baseline_child("--input", query, "--database", database)
    assert failed.returncode == 1
    assert json.loads(failed.stdout)["status"] == "failed"
    assert "Traceback" not in failed.stderr


def test_cli_atomic_json_output_requires_explicit_overwrite(tmp_path):
    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(database, 24, [("W1", "vision")])
    query = tmp_path / "SYNTHETIC.json"
    query.write_text(json.dumps(submission()), encoding="utf-8")
    output = tmp_path / "reports" / "ranking.json"
    args = ["--input", query, "--database", database, "--output", output]
    result = baseline_child(*args)
    assert result.returncode == 0, result.stderr
    metadata = json.loads(result.stdout)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert metadata["status"] == "complete"
    assert metadata["output"] == str(output.resolve())
    assert metadata["counts"] == report["counts"]
    assert "candidates" not in metadata
    assert report["candidates"][0]["score"] > 0
    previous = output.read_bytes()
    assert baseline_child(*args).returncode == 1
    assert output.read_bytes() == previous
    assert baseline_child(*args, "--overwrite").returncode == 0
    assert output.read_bytes() == previous
    assert sorted(p.name for p in output.parent.iterdir()) == [output.name]


@pytest.mark.parametrize(
    "target",
    ["input", "database", "db_hardlink", "input_hardlink", "symlink", "extension"],
)
def test_cli_rejects_unsafe_output_targets_even_with_overwrite(tmp_path, target):
    import os

    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(database, 24, [("W1", "vision")])
    query = tmp_path / "SYNTHETIC.json"
    query.write_text(json.dumps(submission()), encoding="utf-8")
    output = tmp_path / "unsafe.json"
    if target == "input":
        output = query
    elif target == "database":
        output = database
    elif target in ("db_hardlink", "input_hardlink"):
        os.link(database if target == "db_hardlink" else query, output)
    elif target == "symlink":
        try:
            output.symlink_to(query)
        except OSError:
            pytest.skip("OS denies symlink creation")
    else:
        output = tmp_path / "source.py"
    before = database.read_bytes(), query.read_bytes()
    result = baseline_child(
        "--input", query, "--database", database, "--output", output, "--overwrite"
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "failed"
    assert (database.read_bytes(), query.read_bytes()) == before


def test_atomic_replace_failure_preserves_existing_output_and_cleans_temporary(
    tmp_path, monkeypatch
):
    import agent.reviewer_matching.baseline as baseline

    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(database, 24, [("W1", "vision")])
    query = tmp_path / "SYNTHETIC.json"
    query.write_text(json.dumps(submission()), encoding="utf-8")
    output = tmp_path / "report.json"
    output.write_text("previous report", encoding="utf-8")

    def fail_replace(*args):
        raise OSError("SYNTHETIC failure")

    monkeypatch.setattr(baseline.os, "replace", fail_replace)
    assert (
        baseline.main(
            [
                "--input",
                str(query),
                "--database",
                str(database),
                "--output",
                str(output),
                "--overwrite",
            ]
        )
        == 1
    )
    assert output.read_text(encoding="utf-8") == "previous report"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "SYNTHETIC.json",
        "SYNTHETIC.sqlite3",
        "report.json",
    ]


@pytest.mark.parametrize(
    "topic,term", [("cv", "image"), ("nlp", "language"), ("network", "routing")]
)
def test_synthetic_samples_are_valid_queries_and_rank_the_matching_topic(
    tmp_path, topic, term
):
    from pathlib import Path

    from agent.reviewer_matching.baseline import generate_report

    path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "agent"
        / "data"
        / "samples"
        / f"reviewer_matching_{topic}.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["submission_id"].startswith("SYNTHETIC-")
    assert "not a real manuscript" in payload["abstract"]
    database = tmp_path / "SYNTHETIC.sqlite3"
    add_works(database, 24, [("W1", term)])
    add_works(database, 25, [("W2", "unrelatedtoken")])
    report = generate_report(database, payload)
    assert report["candidates"][0]["reviewer_number"] == 24
    assert term in report["candidates"][0]["evidence"][0]["matched_terms"]


@pytest.mark.parametrize(
    "invalid",
    [
        float("nan"),
        float("inf"),
        {"not_json"},
        object(),
        ("tuple",),
        {2: "numeric key"},
    ],
)
def test_non_json_query_values_are_rejected_before_database_access(tmp_path, invalid):
    from agent.reviewer_matching.baseline import generate_report

    with pytest.raises(ValueError, match="JSON"):
        generate_report(
            tmp_path / "missing.sqlite3", {"title": "vision", "extra": invalid}
        )


def test_symlink_validation_without_os_creation_privilege(tmp_path, monkeypatch):
    from pathlib import Path

    from agent.reviewer_matching.baseline import validate_output

    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "unsafe.json")
    with pytest.raises(ValueError, match="symlinks"):
        validate_output(tmp_path / "unsafe.json", (), True)
