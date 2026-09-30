import re
import sqlite3

import pytest

from agent.reviewer_matching.adjudication import MANUAL_DDL
from agent.reviewer_matching.adjudication import main as decide
from agent.reviewer_matching.reporting import main as report
from agent.reviewer_matching.reporting import validate_schema
from agent.reviewer_matching.storage import DDL, save_import
from tests.unit_tests.test_reviewer_adjudication import decision_args
from tests.unit_tests.test_reviewer_storage import batch, reviewer
from tests.unit_tests.test_reviewer_validation import synthetic_work


@pytest.mark.parametrize(
    "table",
    [
        "publication_aliases",
        "imports",
        "reviewer_publications",
        "observations",
        "manual_decisions",
    ],
)
def test_column_identical_missing_foreign_keys_rejected_without_writes(
    tmp_path, capsys, table
):
    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([synthetic_work()]))
    with sqlite3.connect(database) as connection:
        connection.execute(MANUAL_DDL)
        original = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()[0]
        columns = connection.execute(f"PRAGMA table_info({table})").fetchall()
        altered = re.sub(r" REFERENCES \w+\(\w+\)", "", original)
        assert altered != original
        records = connection.execute(f"SELECT * FROM {table}").fetchall()
        connection.execute(f"DROP TABLE {table}")
        connection.execute(altered)
        if records:
            placeholders = ",".join("?" for _ in columns)
            connection.executemany(
                f"INSERT INTO {table} VALUES ({placeholders})", records
            )
        assert connection.execute(f"PRAGMA table_info({table})").fetchall() == columns
    before = database.read_bytes()
    output = tmp_path / "report.html"
    assert report(["--database", str(database), "--output", str(output)]) == 1
    assert decide(decision_args(database)) == 1
    assert all(
        '"status": "failed"' in line for line in capsys.readouterr().out.splitlines()
    )
    assert database.read_bytes() == before
    assert not output.exists() and not output.with_suffix(".csv").exists()


@pytest.mark.parametrize(
    "constraint",
    [
        "CHECK(status IN ('confirmed','excluded','needs_review'))",
        "CHECK(length(trim(reason))>0)",
        "CHECK(length(trim(examiner))>0)",
    ],
)
def test_column_identical_missing_manual_check_rejected_without_writes(
    tmp_path, capsys, constraint
):
    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([synthetic_work()]))
    with sqlite3.connect(database) as connection:
        connection.execute(MANUAL_DDL.replace(constraint, ""))
        with sqlite3.connect(":memory:") as reference:
            reference.execute(MANUAL_DDL)
            assert (
                connection.execute("PRAGMA table_info(manual_decisions)").fetchall()
                == reference.execute("PRAGMA table_info(manual_decisions)").fetchall()
            )
    before = database.read_bytes()
    output = tmp_path / "report.html"
    assert report(["--database", str(database), "--output", str(output)]) == 1
    assert decide(decision_args(database)) == 1
    capsys.readouterr()
    assert database.read_bytes() == before
    assert not output.exists() and not output.with_suffix(".csv").exists()


@pytest.mark.parametrize(
    "replacement",
    [
        "",
        "CREATE INDEX publication_doi ON publications(doi) WHERE doi IS NOT NULL",
        "CREATE UNIQUE INDEX publication_doi ON publications(doi) WHERE doi IS NULL",
        "CREATE UNIQUE INDEX publication_doi ON publications(title) WHERE doi IS NOT NULL",
    ],
)
def test_missing_or_weakened_unique_index_rejected_without_writes(
    tmp_path, capsys, replacement
):
    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([synthetic_work()]))
    with sqlite3.connect(database) as connection:
        connection.execute("DROP INDEX publication_doi")
        if replacement:
            connection.execute(replacement)
    before = database.read_bytes()
    output = tmp_path / "report.html"
    assert report(["--database", str(database), "--output", str(output)]) == 1
    assert decide(decision_args(database)) == 1
    capsys.readouterr()
    assert database.read_bytes() == before
    assert not output.exists() and not output.with_suffix(".csv").exists()


@pytest.mark.parametrize(
    "constraint",
    [
        "work_id TEXT UNIQUE NOT NULL",
        "PRIMARY KEY (reviewer_no_sk, publication_id)",
        "id INTEGER PRIMARY KEY",
        "no_sk INTEGER PRIMARY KEY",
        "work_id TEXT PRIMARY KEY",
    ],
)
def test_missing_primary_or_inline_unique_constraint_rejected(
    tmp_path, capsys, constraint
):
    database = tmp_path / "SYNTHETIC.sqlite3"
    altered = DDL.replace(
        constraint,
        constraint.replace(" UNIQUE", "").replace(" PRIMARY KEY", "")
        if "TEXT" in constraint or "INTEGER" in constraint
        else "UNIQUE (reviewer_no_sk, publication_id)",
    )
    with sqlite3.connect(database) as connection:
        connection.executescript(altered)
    before = database.read_bytes()
    output = tmp_path / "report.html"
    assert report(["--database", str(database), "--output", str(output)]) == 1
    assert decide(decision_args(database)) == 1
    capsys.readouterr()
    assert database.read_bytes() == before
    assert not output.exists()


def test_known_schema_validates_without_migration(tmp_path):
    database = tmp_path / "SYNTHETIC.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.executescript(DDL + MANUAL_DDL)
    before = database.read_bytes()
    with sqlite3.connect(
        database.resolve().as_uri() + "?mode=ro", uri=True
    ) as connection:
        validate_schema(connection)
    assert database.read_bytes() == before
