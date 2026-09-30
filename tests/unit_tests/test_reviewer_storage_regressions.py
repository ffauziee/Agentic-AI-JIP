import json
import sqlite3

import pytest

from agent.reviewer_matching.storage import save_import
from tests.unit_tests.test_reviewer_storage import batch, reviewer
from tests.unit_tests.test_reviewer_validation import synthetic_work


def database_rows(path):
    with sqlite3.connect(path) as connection:
        return {
            table: connection.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
            for table in (
                "reviewers",
                "imports",
                "observations",
                "publication_aliases",
                "reviewer_publications",
                "publications",
            )
        }


def test_alias_and_doi_resolving_to_different_publications_roll_back_batch(tmp_path):
    path = tmp_path / "synthetic-evidence.sqlite3"
    first = synthetic_work(id="W1", doi="10.1234/first")
    second = synthetic_work(id="W2", doi="10.1234/second")
    alias = synthetic_work(id="W3", doi="https://doi.org/10.1234/FIRST")
    save_import(path, reviewer(), batch([first, second, alias]))
    before = database_rows(path)
    aliases = dict(before["publication_aliases"])
    assert aliases["W1"] == aliases["W3"] != aliases["W2"]

    updated_reviewer = reviewer().model_copy(update={"name": "Synthetic changed name"})
    conflict = synthetic_work(id="W3", doi="https://doi.org/10.1234/SECOND")
    with pytest.raises(ValueError, match="Conflicting publication identity"):
        save_import(
            path,
            updated_reviewer,
            batch(
                [
                    synthetic_work(id="W1", doi="10.1234/first", title="Synthetic changed title"),
                    synthetic_work(id="W4", doi="10.1234/new"),
                    conflict,
                ]
            ),
        )
    assert database_rows(path) == before


def test_representative_with_null_doi_accepts_new_doi_without_losing_history(tmp_path):
    path = tmp_path / "synthetic-evidence.sqlite3"
    original = synthetic_work(id="W1", doi=None)
    save_import(path, reviewer(), batch([original]))
    before = database_rows(path)
    assigned = synthetic_work(
        id="W1", doi="https://doi.org/10.1234/ASSIGNED", title="Synthetic updated title"
    )
    stats = save_import(path, reviewer(), batch([assigned]))
    assert stats["linked"] == 1
    after = database_rows(path)
    assert len(after["publications"]) == 1
    assert after["publications"][0][:4] == (
        before["publications"][0][0],
        "W1",
        "10.1234/assigned",
        "Synthetic updated title",
    )
    for table in ("imports", "observations"):
        assert len(after[table]) == 2
        assert after[table][:1] == before[table]
    for table in ("publication_aliases", "reviewer_publications"):
        assert after[table] == before[table]
    assert json.loads(after["observations"][-1][-1]) == assigned


@pytest.mark.parametrize("incoming_id", ["W1", "W3"])
def test_changed_canonical_doi_rejects_even_if_incoming_doi_is_unstored(
    tmp_path, incoming_id
):
    path = tmp_path / "synthetic-evidence.sqlite3"
    save_import(
        path,
        reviewer(),
        batch(
            [
                synthetic_work(id="W1", doi="10.1234/first"),
                synthetic_work(id="W3", doi="10.1234/first"),
            ]
        ),
    )
    before = database_rows(path)
    assert {row[2] for row in before["publications"]} == {"10.1234/first"}

    with pytest.raises(ValueError, match="Conflicting publication identity"):
        save_import(
            path,
            reviewer(25),
            batch(
                [
                    synthetic_work(id="W4", doi="10.1234/new"),
                    synthetic_work(id=incoming_id, doi="10.1234/unstored"),
                ]
            ),
        )
    assert database_rows(path) == before
