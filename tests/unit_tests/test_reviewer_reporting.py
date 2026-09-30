import csv
import importlib.util
import json
import sqlite3
from html.parser import HTMLParser

import pytest

from agent.reviewer_matching.storage import save_import
from tests.unit_tests.test_reviewer_storage import batch, reviewer
from tests.unit_tests.test_reviewer_validation import synthetic_work


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.links.extend(value for key, value in attrs if key == "href")


def test_report_renders_safe_readable_evidence(tmp_path, capsys):
    from agent.reviewer_matching.reporting import main

    database = tmp_path / "SYNTHETIC.sqlite3"
    raw = synthetic_work(
        title=' \t=HYPERLINK("evil") <script>alert(1)</script>',
        authorships=[
            {
                "author": {"id": "A123", "display_name": "<img src=x onerror=evil>"},
                "institutions": [{"display_name": "Current synthetic university"}],
                "raw_affiliation_strings": ["Synthetic lab"],
            }
        ],
    )
    save_import(database, reviewer(), batch([raw]))
    output = tmp_path / "report.html"
    assert main(["--database", str(database), "--output", str(output)]) == 0
    capsys.readouterr()
    html = output.read_text(encoding="utf-8")
    parsed = Links()
    parsed.feed(html)
    assert "script" not in parsed.tags and "img" not in parsed.tags
    assert "details" in parsed.tags
    assert "https://openalex.org/W123" in parsed.links
    assert "Current synthetic university" in html and "Synthetic lab" in html
    assert "authorships_json" not in html
    assert "&lt;script&gt;" in html
    with output.with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["title"].startswith("'")
    assert "Current synthetic university" in rows[0]["author_affiliations"]


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "schema",
        "schema_type",
        "manual_schema",
        "unknown",
        "database_output",
        "registry_output",
        "existing",
        "csv_exists",
        "wrong_suffix",
    ],
)
def test_report_invalid_invocation_has_no_side_effects(tmp_path, capsys, case):
    from agent.reviewer_matching.reporting import main

    database = tmp_path / "SYNTHETIC.sqlite3"
    if case != "missing":
        save_import(database, reviewer(), batch([synthetic_work()]))
    if case == "schema":
        with sqlite3.connect(database) as connection:
            connection.execute("DROP TABLE observations")
    if case == "schema_type":
        with sqlite3.connect(database) as connection:
            connection.execute("DROP TABLE observations")
            connection.execute(
                "CREATE TABLE observations (id TEXT PRIMARY KEY, import_id TEXT, publication_id TEXT, work_id TEXT, doi_original TEXT, status TEXT, warnings_json TEXT, normalized_json TEXT, raw_json TEXT)"
            )
    if case == "manual_schema":
        with sqlite3.connect(database) as connection:
            connection.execute("CREATE TABLE manual_decisions (id INTEGER)")
    output = tmp_path / "report.html"
    if case == "database_output":
        output = database
    if case == "registry_output":
        output = tmp_path / "reviewer-identity-registry.md"
    if case == "wrong_suffix":
        output = tmp_path / "report.txt"
    if case in ("existing", "registry_output"):
        output.write_text("SYNTHETIC keep", encoding="utf-8")
    if case == "csv_exists":
        output.with_suffix(".csv").write_text("SYNTHETIC keep", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    args = ["--database", str(database), "--output", str(output)]
    if case == "unknown":
        args += ["--reviewer", "999"]
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before


def test_report_includes_latest_human_audit_and_staleness(tmp_path, capsys):
    from agent.reviewer_matching.adjudication import main as decide
    from agent.reviewer_matching.reporting import main
    from tests.unit_tests.test_reviewer_adjudication import decision_args

    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([synthetic_work()]))
    reason = "SYNTHETIC <script>bad()</script> reason"
    evidence = 'https://example.org/evidence?x="&y=2'
    assert decide(decision_args(database, reason=reason, evidence=evidence)) == 0
    capsys.readouterr()
    save_import(
        database, reviewer(), batch([synthetic_work(title="SYNTHETIC changed")])
    )
    output = tmp_path / "report.html"
    assert main(["--database", str(database), "--output", str(output)]) == 0
    capsys.readouterr()
    html = output.read_text(encoding="utf-8")
    parsed = Links()
    parsed.feed(html)
    assert evidence in parsed.links
    assert "script" not in parsed.tags
    assert "SYNTHETIC examiner" in html and "&lt;script&gt;" in html
    with output.with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["human_reason"] == reason
    assert row["stale"] == "True" and row["status"] == "needs_review"
    assert row["examiner"] == "SYNTHETIC examiner"
    assert row["decided_at"].endswith("+00:00")
    assert evidence in row["evidence_urls"]


@pytest.mark.parametrize("prefix", ["\u2003", "\x7f", "\x00\t", " \r\n", "\u00a0"])
def test_csv_blocks_formulas_after_whitespace_controls(tmp_path, capsys, prefix):
    from agent.reviewer_matching.reporting import main

    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([synthetic_work(title=prefix + "=1+1")]))
    output = tmp_path / "report.html"
    assert main(["--database", str(database), "--output", str(output)]) == 0
    capsys.readouterr()
    with output.with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
        assert next(csv.DictReader(stream))["title"] == "'" + prefix + "=1+1"


def test_report_tolerates_malformed_nested_author_metadata(tmp_path, capsys):
    from agent.reviewer_matching.reporting import main

    database = tmp_path / "SYNTHETIC.sqlite3"
    raw = synthetic_work(
        authorships=[
            {
                "author": {"id": "A123"},
                "institutions": 42,
                "raw_affiliation_strings": 42,
            },
            None,
        ]
    )
    save_import(database, reviewer(), batch([raw]))
    output = tmp_path / "report.html"
    assert main(["--database", str(database), "--output", str(output)]) == 0
    capsys.readouterr()
    assert "Malformed" in output.read_text(encoding="utf-8")


def test_report_summary_shows_full_selection_and_evidence_gaps(tmp_path, capsys):
    from agent.reviewer_matching.reporting import main

    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(
        database, reviewer(), batch([synthetic_work(abstract_inverted_index=None)])
    )
    save_import(
        database,
        reviewer(25, "A456"),
        batch(
            [
                synthetic_work(
                    id="W456", doi=None, authorships=[{"author": {"id": "A456"}}]
                )
            ],
            "A456",
        ),
    )
    output = tmp_path / "report.html"
    assert (
        main(
            [
                "--database",
                str(database),
                "--output",
                str(output),
                "--reviewer",
                "24",
                "--reviewer",
                "24",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert (
        result["total_rows"] == 2
        and result["selected_rows"] == result["skipped_rows"] == 1
    )
    assert result["selected_reviewers"] == 1
    assert result["per_reviewer"]["24"]["total"] == 1
    assert result["per_reviewer"]["24"]["missing_abstract"] == 1
    html = output.read_text(encoding="utf-8")
    assert "Selected links: 1 / 2" in html
    assert "Skipped links: 1" in html
    assert "Historical note; tercampur" in html
    assert "requested_author_id" in html


def test_report_write_failure_rolls_back_siblings_and_cleans_temps(
    tmp_path, capsys, monkeypatch
):
    import os

    from agent.reviewer_matching.reporting import main

    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([synthetic_work()]))
    output = tmp_path / "report.html"
    output.write_text("SYNTHETIC previous HTML", encoding="utf-8")
    output.with_suffix(".csv").write_text("SYNTHETIC previous CSV", encoding="utf-8")
    replace = os.replace

    def fail_csv(source, target):
        if str(target).endswith(".csv"):
            raise OSError("SYNTHETIC-SECRET failure")
        replace(source, target)

    monkeypatch.setattr("agent.reviewer_matching.reporting.os.replace", fail_csv)
    assert (
        main(["--database", str(database), "--output", str(output), "--overwrite"]) == 1
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "failed"
    assert "SECRET" not in captured.out + captured.err
    assert output.read_text(encoding="utf-8") == "SYNTHETIC previous HTML"
    assert (
        output.with_suffix(".csv").read_text(encoding="utf-8")
        == "SYNTHETIC previous CSV"
    )
    assert not list(tmp_path.glob(".publication-review-*"))


@pytest.mark.parametrize(
    "payload",
    [
        "[null]",
        "[42]",
        '"https://example.org/evidence"',
        '{"url":"<script>bad()</script>"}',
        '["https://example.org/evidence", null, 42, "javascript:alert(1)"]',
    ],
)
def test_report_malformed_latest_url_evidence_is_stale_and_safe(
    tmp_path, capsys, payload
):
    from agent.reviewer_matching.adjudication import main as decide
    from agent.reviewer_matching.reporting import main, read_rows
    from tests.unit_tests.test_reviewer_adjudication import decision_args

    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([synthetic_work()]))
    assert decide(decision_args(database)) == 0
    capsys.readouterr()
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO manual_decisions (reviewer_no_sk, publication_id, input_work_id, canonical_work_id, status, reason, examiner, evidence_urls_json, decided_at, fingerprint, snapshot_json) SELECT reviewer_no_sk, publication_id, input_work_id, canonical_work_id, status, reason, examiner, ?, decided_at, fingerprint, snapshot_json FROM manual_decisions",
            (payload,),
        )
        row = read_rows(connection)[0]
        assert row["stale"] and row["status"] == "needs_review"
    before = database.read_bytes()
    output = tmp_path / "report.html"
    assert main(["--database", str(database), "--output", str(output)]) == 0
    capsys.readouterr()
    assert database.read_bytes() == before
    html = output.read_text(encoding="utf-8")
    parsed = Links()
    parsed.feed(html)
    assert "script" not in parsed.tags
    assert not any(url.startswith("javascript:") for url in parsed.links)
    assert "Malformed evidence URLs" in html
    with output.with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
        exported = next(csv.DictReader(stream))
    assert exported["stale"] == "True" and exported["status"] == "needs_review"
    assert exported["evidence_urls_raw"] == payload
    assert "Malformed evidence URLs" in exported["evidence_warning"]


def test_report_cli_exports_every_selected_link_read_only(tmp_path, capsys):
    assert importlib.util.find_spec("agent.reviewer_matching.reporting") is not None
    from agent.reviewer_matching.reporting import main

    database = tmp_path / "SYNTHETIC.sqlite3"
    works = [synthetic_work(id=f"W{i}", doi=None) for i in range(156)]
    save_import(database, reviewer(), batch(works))
    before = database.read_bytes()
    output = tmp_path / "review.html"
    assert (
        main(["--database", str(database), "--reviewer", "24", "--output", str(output)])
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["total_rows"] == result["selected_rows"] == 156
    assert result["skipped_rows"] == 0
    assert result["per_reviewer"]["24"]["needs_review"] == 156
    html = output.read_text(encoding="utf-8")
    assert html.count('class="publication"') == 156
    assert "Historical university" in html
    assert "Synthetic abstract" in html
    assert "ownership only" in html
    with output.with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 156
    assert rows[0]["status"] == "needs_review"
    assert rows[0]["canonical_work_id"] == "W0"
    assert database.read_bytes() == before
    with sqlite3.connect(database) as connection:
        assert (
            connection.execute(
                "SELECT name FROM sqlite_master WHERE name='manual_decisions'"
            ).fetchall()
            == []
        )
