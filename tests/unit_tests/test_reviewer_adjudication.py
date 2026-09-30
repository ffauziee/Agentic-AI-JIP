import importlib.util
import json
import sqlite3
from datetime import datetime

import pytest

from agent.reviewer_matching.storage import save_import
from tests.unit_tests.test_reviewer_storage import batch, reviewer
from tests.unit_tests.test_reviewer_validation import synthetic_work


def decision_args(database, **changes):
    fields = dict(
        database=str(database),
        reviewer="24",
        work="https://openalex.org/W123",
        status="confirmed",
        examiner="SYNTHETIC examiner",
        reason="SYNTHETIC ownership evidence reviewed",
        evidence="https://example.org/evidence",
    )
    fields.update(changes)
    return [token for key, value in fields.items() for token in ("--" + key, value)]


@pytest.mark.parametrize(
    "changes",
    [
        {"work": " W123"},
        {"work": "W123?x=1"},
        {"work": "W999"},
        {"reviewer": "999"},
        {"reviewer": "25"},
        {"reason": " \t"},
        {"examiner": "\n"},
        {"evidence": "javascript:alert(1)"},
        {"evidence": "https://"},
        {"evidence": "https://user:pass@example.org"},
        {"evidence": "https://example.org/a b"},
        {"evidence": "https://example.org/\n"},
        {"evidence": "https://bad..host/a"},
    ],
)
def test_invalid_human_decision_leaves_database_unchanged(tmp_path, capsys, changes):
    from agent.reviewer_matching.adjudication import main

    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([synthetic_work()]))
    before = database.read_bytes()
    assert main(decision_args(database, **changes)) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"
    assert database.read_bytes() == before


@pytest.mark.parametrize(
    "raw",
    [synthetic_work(title=None), synthetic_work(authorships=[]), synthetic_work()],
)
def test_confirmation_requires_available_target_and_technical_evidence(
    tmp_path, capsys, raw
):
    from agent.reviewer_matching.adjudication import main

    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([raw]))
    if raw.get("title") and raw.get("authorships"):
        with sqlite3.connect(database) as connection:
            connection.execute(
                "UPDATE reviewers SET registry_json=json_set(registry_json, '$.openalex_id', NULL)"
            )
    before = database.read_bytes()
    assert main(decision_args(database)) == 1
    capsys.readouterr()
    assert database.read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        "title",
        "abstract",
        "year",
        "authorship",
        "mapping",
        "reviewer_name",
        "automatic_exclusion",
    ],
)
def test_reimport_preserves_same_snapshot_but_changed_evidence_is_stale(
    tmp_path, capsys, change
):
    from agent.reviewer_matching.adjudication import main
    from agent.reviewer_matching.reporting import read_rows

    database = tmp_path / "SYNTHETIC.sqlite3"
    raw = synthetic_work()
    save_import(database, reviewer(), batch([raw]))
    assert main(decision_args(database)) == 0
    capsys.readouterr()
    save_import(database, reviewer(), batch([raw]))
    with sqlite3.connect(database) as connection:
        rows = read_rows(connection)
        assert rows[0]["status"] == "confirmed" and not rows[0]["stale"]
        assert (
            connection.execute("SELECT count(*) FROM observations").fetchone()[0] == 2
        )
    if change == "title":
        raw["title"] = "SYNTHETIC changed"
    elif change == "abstract":
        raw["abstract_inverted_index"] = {"Changed": [0]}
    elif change == "year":
        raw["publication_year"] = 2020
    elif change == "authorship":
        raw["authorships"][0]["institutions"] = [
            {"display_name": "SYNTHETIC changed affiliation"}
        ]
    elif change == "automatic_exclusion":
        raw["authorships"] = []
    if change in ("title", "abstract", "year", "authorship", "automatic_exclusion"):
        save_import(database, reviewer(), batch([raw]))
    else:
        with sqlite3.connect(database) as connection:
            if change == "mapping":
                connection.execute(
                    "UPDATE reviewer_publications SET requested_author_id='A456'"
                )
            else:
                connection.execute("UPDATE reviewers SET name='SYNTHETIC changed name'")
    with sqlite3.connect(database) as connection:
        row = read_rows(connection)[0]
        assert row["status"] == (
            "excluded" if change == "automatic_exclusion" else "needs_review"
        )
        assert row["stale"]
        assert row["human_reason"] == "SYNTHETIC ownership evidence reviewed"
        assert (
            connection.execute("SELECT count(*) FROM manual_decisions").fetchone()[0]
            == 1
        )


def test_ambiguous_alias_is_rejected_before_manual_schema_write(tmp_path, capsys):
    from agent.reviewer_matching.adjudication import main

    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(
        database,
        reviewer(),
        batch([synthetic_work(), synthetic_work(id="W456", doi=None)]),
    )
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE publication_aliases SET publication_id=(SELECT id FROM publications WHERE work_id='W456') WHERE work_id='W123'"
        )
    before = database.read_bytes()
    assert main(decision_args(database)) == 1
    capsys.readouterr()
    assert database.read_bytes() == before


def test_invalid_latest_event_cannot_promote_effective_status(tmp_path, capsys):
    from agent.reviewer_matching.adjudication import main
    from agent.reviewer_matching.reporting import read_rows

    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([synthetic_work()]))
    assert main(decision_args(database)) == 0
    capsys.readouterr()
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO manual_decisions (reviewer_no_sk, publication_id, input_work_id, canonical_work_id, status, reason, examiner, evidence_urls_json, decided_at, fingerprint, snapshot_json) SELECT reviewer_no_sk, publication_id, input_work_id, canonical_work_id, status, reason, examiner, '[]', decided_at, fingerprint, snapshot_json FROM manual_decisions"
        )
        row = read_rows(connection)[0]
        assert row["status"] == "needs_review"
        assert row["stale"]


def test_replacing_existing_event_is_forbidden(tmp_path, capsys):
    from agent.reviewer_matching.adjudication import main

    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([synthetic_work()]))
    assert main(decision_args(database)) == 0
    capsys.readouterr()
    with sqlite3.connect(database) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT OR REPLACE INTO manual_decisions SELECT * FROM manual_decisions"
            )


def test_adjudication_missing_database_does_not_create_it(tmp_path, capsys):
    from agent.reviewer_matching.adjudication import main

    database = tmp_path / "missing-SYNTHETIC.sqlite3"
    assert main(decision_args(database)) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"
    assert not database.exists()


def test_adjudication_insert_failure_rolls_back_without_losing_events(tmp_path, capsys):
    from agent.reviewer_matching.adjudication import main

    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([synthetic_work()]))
    assert main(decision_args(database)) == 0
    capsys.readouterr()
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TRIGGER synthetic_failure BEFORE INSERT ON manual_decisions BEGIN SELECT RAISE(ABORT, 'SYNTHETIC-SECRET'); END"
        )
    before = database.read_bytes()
    assert main(decision_args(database, status="excluded")) == 1
    output = capsys.readouterr()
    assert "SECRET" not in output.out + output.err
    assert database.read_bytes() == before
    with sqlite3.connect(database) as connection:
        assert (
            connection.execute("SELECT count(*) FROM manual_decisions").fetchone()[0]
            == 1
        )


def test_human_decision_is_append_only_scoped_auditable_overlay(tmp_path, capsys):
    assert importlib.util.find_spec("agent.reviewer_matching.adjudication") is not None
    from agent.reviewer_matching.adjudication import main
    from agent.reviewer_matching.reporting import read_rows

    database = tmp_path / "SYNTHETIC.sqlite3"
    raw = synthetic_work(
        authorships=[{"author": {"id": "A123"}}, {"author": {"id": "A456"}}]
    )
    save_import(database, reviewer(), batch([raw]))
    save_import(database, reviewer(25, "A456"), batch([raw], "A456"))
    assert main(decision_args(database)) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["status"] == "complete" and first["event_id"] == 1
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        event = dict(connection.execute("SELECT * FROM manual_decisions").fetchone())
        assert event["input_work_id"] == "https://openalex.org/W123"
        assert event["canonical_work_id"] == "W123"
        assert event["reason"] == "SYNTHETIC ownership evidence reviewed"
        assert event["examiner"] == "SYNTHETIC examiner"
        assert json.loads(event["evidence_urls_json"]) == [
            "https://example.org/evidence"
        ]
        assert (
            datetime.fromisoformat(event["decided_at"]).utcoffset().total_seconds() == 0
        )
        assert len(event["fingerprint"]) == 64
        assert json.loads(event["snapshot_json"])["title"] == raw["title"]
        assert [row["status"] for row in read_rows(connection)] == [
            "confirmed",
            "needs_review",
        ]
        assert {
            r[0] for r in connection.execute("SELECT status FROM reviewer_publications")
        } == {"needs_review"}
        assert {
            r[0] for r in connection.execute("SELECT identity_status FROM reviewers")
        } == {"needs_review"}
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE manual_decisions SET reason='tampered'")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("DELETE FROM manual_decisions")
    assert (
        main(
            decision_args(
                database, status="excluded", reason="SYNTHETIC wrong ownership"
            )
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            decision_args(database, status="needs_review", reason="SYNTHETIC reopened")
        )
        == 0
    )
    capsys.readouterr()
    with sqlite3.connect(database) as connection:
        assert (
            connection.execute("SELECT count(*) FROM manual_decisions").fetchone()[0]
            == 3
        )
        rows = read_rows(connection)
        assert rows[0]["status"] == "needs_review"
        assert rows[0]["human_reason"] == "SYNTHETIC reopened"
