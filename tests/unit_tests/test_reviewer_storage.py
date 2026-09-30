import importlib.util
import json
import sqlite3
from datetime import UTC, datetime

from agent.reviewer_matching.schemas import FetchBatch, Reviewer
from tests.unit_tests.test_reviewer_validation import synthetic_work


def reviewer(no_sk=24, author="A123"):
    return Reviewer(
        no_sk=no_sk,
        name="Synthetic O'Reilly; DROP TABLE reviewers;",
        affiliation="Historical university",
        sinta="-",
        scopus="-",
        orcid="-",
        openalex_source=author,
        openalex_id=author,
        registry_status="verified_public",
        notes="Historical note; tercampur",
        checked_on="2026-09-26",
    )


def batch(works, author="A123", **kwargs):
    fields = dict(
        author_id=author,
        works=works,
        expected_count=len(works),
        fetched_count=len(works),
        pages=1,
        complete=True,
        truncated=False,
        fetched_at=datetime(2026, 9, 26, tzinfo=UTC),
    )
    fields.update(kwargs)
    return FetchBatch(**fields)


def test_provenance_query_url_is_rejected_before_persistence(tmp_path):
    import pytest

    from agent.reviewer_matching.storage import save_import

    path = tmp_path / "evidence.sqlite3"
    with pytest.raises(ValueError):
        save_import(
            path,
            reviewer(),
            batch(
                [], source_url="https://api.openalex.org/works?api_key=SYNTHETIC-SECRET"
            ),
        )
    assert not path.exists()


def test_sqlite_import_roundtrip_is_idempotent_with_raw_provenance(tmp_path):
    assert importlib.util.find_spec("agent.reviewer_matching.storage") is not None
    from agent.reviewer_matching.storage import save_import

    path = tmp_path / "nested" / "evidence.sqlite3"
    raw = synthetic_work(title="Synthetic 'SQL'; DROP TABLE publications; — data")
    result = save_import(path, reviewer(), batch([raw]))
    assert result["fetched"] == result["needs_review"] == result["linked"] == 1
    assert result["excluded"] == result["skipped"] == 0
    save_import(path, reviewer(), batch([raw]))
    with sqlite3.connect(path) as connection:
        assert (
            connection.execute("SELECT count(*) FROM publications").fetchone()[0] == 1
        )
        assert (
            connection.execute("SELECT count(*) FROM reviewer_publications").fetchone()[
                0
            ]
            == 1
        )
        assert connection.execute("SELECT count(*) FROM imports").fetchone()[0] == 2
        assert connection.execute(
            "SELECT name, affiliation, notes, identity_status FROM reviewers"
        ).fetchone() == (
            reviewer().name,
            "Historical university",
            "Historical note; tercampur",
            "needs_review",
        )
        assert connection.execute(
            "SELECT title, abstract FROM publications"
        ).fetchone() == (raw["title"], "Synthetic abstract")
        record = connection.execute(
            "SELECT raw_json, work_id, doi_original FROM observations ORDER BY id LIMIT 1"
        ).fetchone()
        assert json.loads(record[0]) == raw
        assert record[1:] == ("W123", "https://doi.org/10.1234/SYNTHETIC")
        assert connection.execute(
            "SELECT author_id, complete, truncated, expected_count, fetched_count, source_url, fetched_at FROM imports LIMIT 1"
        ).fetchone() == (
            "A123",
            1,
            0,
            1,
            1,
            "https://api.openalex.org/works",
            "2026-09-26T00:00:00+00:00",
        )


def test_doi_duplicates_and_cross_reviewer_work_have_one_canonical_record(tmp_path):
    from agent.reviewer_matching.storage import save_import

    path = tmp_path / "evidence.sqlite3"
    authorships = [
        {"author": {"id": "https://openalex.org/A123"}},
        {"author": {"id": "https://openalex.org/A456"}},
    ]
    first = synthetic_work(authorships=authorships)
    alias = synthetic_work(
        id="https://openalex.org/W456", doi="10.1234/synthetic", authorships=authorships
    )
    stats = save_import(path, reviewer(), batch([first, alias, first]))
    assert stats["duplicates"] == 2
    assert stats["linked"] == 1
    save_import(path, reviewer(25, "A456"), batch([alias], "A456"))
    with sqlite3.connect(path) as connection:
        assert (
            connection.execute("SELECT count(*) FROM publications").fetchone()[0] == 1
        )
        assert (
            connection.execute("SELECT count(*) FROM reviewer_publications").fetchone()[
                0
            ]
            == 2
        )
        assert (
            connection.execute("SELECT count(*) FROM publication_aliases").fetchone()[0]
            == 2
        )
        assert set(
            connection.execute(
                "SELECT work_id, doi_original FROM observations"
            ).fetchall()
        ) == {
            ("W123", "https://doi.org/10.1234/SYNTHETIC"),
            ("W456", "10.1234/synthetic"),
        }
        assert {
            row[0]
            for row in connection.execute("SELECT status FROM reviewer_publications")
        } == {"needs_review"}


def test_excluded_and_unidentifiable_records_are_audited_not_rankable(tmp_path):
    from agent.reviewer_matching.storage import save_import

    path = tmp_path / "evidence.sqlite3"
    stats = save_import(
        path,
        reviewer(),
        batch(
            [
                synthetic_work(abstract_inverted_index=None),
                synthetic_work(id="https://openalex.org/W456", doi=None, title=None),
                None,
            ]
        ),
    )
    assert stats["fetched"] == 3 and stats["needs_review"] == 1
    assert stats["excluded"] == 2 and stats["skipped"] == 1
    assert stats["missing_abstract"] == 2
    with sqlite3.connect(path) as connection:
        assert (
            connection.execute("SELECT count(*) FROM observations").fetchone()[0] == 3
        )
        assert (
            connection.execute(
                "SELECT count(*) FROM reviewer_publications WHERE status='excluded'"
            ).fetchone()[0]
            == 1
        )
        assert connection.execute(
            "SELECT abstract, abstract_status FROM publications WHERE work_id='W123'"
        ).fetchone() == (None, "title_only")
        assert (
            connection.execute(
                "SELECT publication_id FROM observations WHERE work_id IS NULL"
            ).fetchone()[0]
            is None
        )


def test_inconsistent_batch_is_rejected_before_database_write(tmp_path):
    import pytest

    from agent.reviewer_matching.storage import save_import

    path = tmp_path / "evidence.sqlite3"
    with pytest.raises(ValueError):
        save_import(path, reviewer(), batch([synthetic_work()], "A999"))
    assert not path.exists()
    with pytest.raises(ValueError):
        save_import(path, reviewer(), batch([synthetic_work()], fetched_count=5))
    assert not path.exists()


def test_database_rolls_back_entire_import_on_observation_failure(tmp_path):
    import pytest

    from agent.reviewer_matching.storage import save_import

    path = tmp_path / "evidence.sqlite3"
    save_import(path, reviewer(), batch([]))
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TRIGGER synthetic_failure BEFORE INSERT ON observations BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        save_import(path, reviewer(25), batch([synthetic_work()]))
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT count(*) FROM reviewers").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM imports").fetchone()[0] == 1
        assert (
            connection.execute("SELECT count(*) FROM publications").fetchone()[0] == 0
        )


def test_latest_observation_refreshes_metadata_and_exclusion_is_not_overwritten(
    tmp_path,
):
    from agent.reviewer_matching.storage import save_import

    path = tmp_path / "evidence.sqlite3"
    original = synthetic_work(abstract_inverted_index=None, doi=None)
    save_import(path, reviewer(), batch([original]))
    updated = synthetic_work(title="Synthetic updated title")
    save_import(path, reviewer(), batch([updated]))
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT title, abstract, doi FROM publications"
        ).fetchone() == (
            "Synthetic updated title",
            "Synthetic abstract",
            "10.1234/synthetic",
        )
    excluded = synthetic_work(title=None)
    stats = save_import(path, reviewer(), batch([excluded, updated]))
    assert stats["excluded"] == 1 and stats["duplicates"] == 1
    with sqlite3.connect(path) as connection:
        assert (
            connection.execute("SELECT status FROM reviewer_publications").fetchone()[0]
            == "excluded"
        )
        assert (
            connection.execute("SELECT count(*) FROM observations").fetchone()[0] == 4
        )


def test_partial_import_preserves_completeness_stats(tmp_path):
    from agent.reviewer_matching.storage import save_import

    path = tmp_path / "evidence.sqlite3"
    stats = save_import(
        path,
        reviewer(),
        batch([synthetic_work()], complete=False, truncated=True, expected_count=8),
    )
    assert not stats["complete"] and stats["truncated"]
    with sqlite3.connect(path) as connection:
        row = connection.execute(
            "SELECT expected_count, complete, truncated, stats_json FROM imports"
        ).fetchone()
        assert row[:3] == (8, 0, 1)
        assert json.loads(row[3]) == stats
