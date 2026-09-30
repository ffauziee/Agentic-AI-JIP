import importlib.util
import json
import sqlite3
import subprocess
import sys

import pytest

from tests.unit_tests.test_reviewer_registry import registry_text
from tests.unit_tests.test_reviewer_validation import synthetic_work


def test_unreadable_existing_database_produces_sanitized_failure(tmp_path, capsys):
    from agent.reviewer_matching.ingest import main

    registry = tmp_path / "synthetic.md"
    registry.write_text(registry_text(), encoding="utf-8")
    database = tmp_path / "broken.sqlite3"
    database.write_text("SYNTHETIC-SECRET", encoding="utf-8")
    assert (
        main(
            [
                "--registry",
                str(registry),
                "--database",
                str(database),
                "--reviewer",
                "12",
            ]
        )
        == 1
    )
    output = capsys.readouterr()
    assert json.loads(output.out)["status"] == "failed"
    assert "SECRET" not in output.out + output.err


def test_cli_imports_selected_reviewers_and_reports_only_counts(tmp_path, capsys):
    assert importlib.util.find_spec("agent.reviewer_matching.ingest") is not None
    from agent.reviewer_matching.ingest import main
    from agent.reviewer_matching.openalex import OpenAlexClient

    registry = tmp_path / "synthetic.md"
    registry.write_text(registry_text(), encoding="utf-8")
    database = tmp_path / "evidence.sqlite3"
    calls = []

    def transport(url, timeout):
        calls.append(url)
        return {
            "meta": {"count": 2, "next_cursor": None},
            "results": [
                synthetic_work(
                    authorships=[
                        {"author": {"id": "https://openalex.org/A5000000024"}},
                        {"author": {"id": "https://openalex.org/A5000000025"}},
                    ]
                ),
                None,
            ],
        }

    code = main(
        [
            "--registry",
            str(registry),
            "--database",
            str(database),
            "--reviewer",
            "12",
            "--reviewer",
            "24",
            "--reviewer",
            "25",
        ],
        client=OpenAlexClient(transport=transport),
    )
    assert code == 0
    output = capsys.readouterr()
    counts = json.loads(output.out)
    assert counts["status"] == "complete"
    assert counts["registry_count"] == 25 and counts["registry_openalex_count"] == 24
    assert counts["selected"] == 3 and counts["skipped_reviewers"] == 1
    assert counts["imported_reviewers"] == 2
    assert counts["fetched"] == 4 and counts["excluded"] == 2 and counts["skipped"] == 2
    assert counts["publications"] == 1 and counts["reviewer_publications"] == 2
    assert len(calls) == 2
    assert "Synthetic" not in output.out and "affiliation" not in output.out
    assert output.err == ""
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT count(*) FROM reviewers").fetchone()[0] == 2


def test_cli_failure_has_no_success_or_database_write(tmp_path, capsys):
    from urllib.error import URLError

    from agent.reviewer_matching.ingest import main
    from agent.reviewer_matching.openalex import OpenAlexClient

    registry = tmp_path / "synthetic.md"
    registry.write_text(registry_text(), encoding="utf-8")
    database = tmp_path / "evidence.sqlite3"
    calls = []

    def transport(url, timeout):
        calls.append(1)
        if len(calls) == 2:
            raise URLError("https://api.openalex.org/works?api_key=SYNTHETIC-SECRET")
        return {
            "meta": {"count": 1, "next_cursor": None},
            "results": [synthetic_work()],
        }

    code = main(
        [
            "--registry",
            str(registry),
            "--database",
            str(database),
            "--reviewer",
            "24",
            "--reviewer",
            "25",
        ],
        client=OpenAlexClient(transport=transport, retries=0),
    )
    assert code == 1
    output = capsys.readouterr()
    assert json.loads(output.out)["status"] == "failed"
    assert "SECRET" not in output.out + output.err
    assert "api_key" not in output.out + output.err
    assert not database.exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--reviewer", "99"],
        ["--reviewer", "24", "--max-pages", "0"],
        ["--reviewer", "24", "--max-pages", "-1"],
    ],
)
def test_cli_invalid_selection_fails_before_network(tmp_path, capsys, extra):
    from agent.reviewer_matching.ingest import main
    from agent.reviewer_matching.openalex import OpenAlexClient

    registry = tmp_path / "synthetic.md"
    registry.write_text(registry_text(), encoding="utf-8")

    def forbidden(*_):
        pytest.fail("No request permitted")

    assert (
        main(
            [
                "--registry",
                str(registry),
                "--database",
                str(tmp_path / "x.sqlite3"),
                *extra,
            ],
            client=OpenAlexClient(transport=forbidden),
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


def test_cli_partial_is_distinct_and_duplicate_selection_fetches_once(tmp_path, capsys):
    from agent.reviewer_matching.ingest import main
    from agent.reviewer_matching.openalex import OpenAlexClient

    registry = tmp_path / "synthetic.md"
    registry.write_text(registry_text(), encoding="utf-8")
    calls = []

    def transport(url, timeout):
        calls.append(1)
        return {
            "meta": {"count": 8, "next_cursor": "next"},
            "results": [synthetic_work()],
        }

    args = [
        "--registry",
        str(registry),
        "--database",
        str(tmp_path / "x.sqlite3"),
        "--reviewer",
        "24",
        "--reviewer",
        "24",
        "--max-pages",
        "1",
    ]
    assert main(args, client=OpenAlexClient(transport=transport)) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "partial_max_pages"
    assert len(calls) == 1


def test_cli_missing_openalex_is_skip_not_network_or_database(tmp_path, capsys):
    from agent.reviewer_matching.ingest import main
    from agent.reviewer_matching.openalex import OpenAlexClient

    registry = tmp_path / "synthetic.md"
    registry.write_text(registry_text(), encoding="utf-8")
    database = tmp_path / "x.sqlite3"

    def forbidden(*_):
        pytest.fail("No request permitted")

    assert (
        main(
            [
                "--registry",
                str(registry),
                "--database",
                str(database),
                "--reviewer",
                "12",
            ],
            client=OpenAlexClient(transport=forbidden),
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["skipped_reviewers"] == 1
    assert result["imported_reviewers"] == result["fetched"] == 0
    assert not database.exists()


def test_standalone_module_emits_sanitized_failure_without_network(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "agent.reviewer_matching.ingest",
            "--registry",
            str(tmp_path / "missing.md"),
            "--reviewer",
            "24",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert json.loads(result.stdout) == {"status": "failed", "error": "import_failed"}
    assert result.stderr == ""
