"""Export local publication ownership evidence without network access."""

import argparse
import csv
import io
import json
import os
import re
import sqlite3
import sys
import tempfile
import unicodedata
from contextlib import closing
from html import escape
from pathlib import Path
from typing import Any

from agent.reviewer_matching.storage import DDL

DEFAULT_DATABASE = Path("document/reviewer-matching/data/publications.sqlite3")
DEFAULT_OUTPUT = Path("document/reviewer-matching/reports/publication-review.html")


def canonical_sql(sql: str) -> tuple[str, ...]:
    """Compare known DDL tokens without changing quoted constraint literals."""
    return tuple(
        token if token.startswith("'") else token.casefold()
        for token in re.findall(r"'(?:''|[^'])*'|[A-Za-z_]\w*|\d+|[^\s]", sql)
    )


def validate_schema(connection: sqlite3.Connection) -> None:
    """Reject incompatible storage without creating or migrating anything."""
    with closing(sqlite3.connect(":memory:")) as reference:
        from agent.reviewer_matching.adjudication import MANUAL_DDL

        reference.executescript(DDL)
        if connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='manual_decisions'"
        ).fetchone():
            reference.executescript(MANUAL_DDL)
        for name, expected_sql in reference.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table'"
        ):
            actual_sql = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)
            ).fetchone()
            if actual_sql is None or canonical_sql(actual_sql[0]) != canonical_sql(
                expected_sql
            ):
                raise ValueError("Incompatible publication database schema")
            expected = {
                tuple(r)[1:] for r in reference.execute(f"PRAGMA table_info({name})")
            }
            actual = {
                tuple(r)[1:] for r in connection.execute(f"PRAGMA table_info({name})")
            }
            expected_foreign_keys = {
                tuple(r)[1:]
                for r in reference.execute(f"PRAGMA foreign_key_list({name})")
            }
            actual_foreign_keys = {
                tuple(r)[1:]
                for r in connection.execute(f"PRAGMA foreign_key_list({name})")
            }
            if actual != expected or actual_foreign_keys != expected_foreign_keys:
                raise ValueError("Incompatible publication database schema")
            actual_indexes = {
                r[1]: tuple(r)[2:]
                for r in connection.execute(f"PRAGMA index_list({name})")
            }
            for index in reference.execute(f"PRAGMA index_list({name})"):
                index_name = index[1]
                if actual_indexes.get(index_name) != tuple(index)[2:]:
                    raise ValueError("Incompatible publication database schema")
                expected_index = [
                    tuple(r)
                    for r in reference.execute(f"PRAGMA index_xinfo({index_name})")
                ]
                actual_index = [
                    tuple(r)
                    for r in connection.execute(f"PRAGMA index_xinfo({index_name})")
                ]
                expected_index_sql = reference.execute(
                    "SELECT sql FROM sqlite_master WHERE type='index' AND name=?",
                    (index_name,),
                ).fetchone()[0]
                actual_index_sql = connection.execute(
                    "SELECT sql FROM sqlite_master WHERE type='index' AND name=?",
                    (index_name,),
                ).fetchone()[0]
                if actual_index != expected_index or canonical_sql(
                    actual_index_sql or ""
                ) != canonical_sql(expected_index_sql or ""):
                    raise ValueError("Incompatible publication database schema")


def write_reports(contents: dict[Path, str], database: Path, overwrite: bool) -> None:
    """Stage complete sibling reports, then replace targets with cleanup."""
    for target in contents:
        if (
            target.suffix.lower() not in (".html", ".csv")
            or target.resolve() == database.resolve()
        ):
            raise ValueError("Unsafe report destination")
        if target.is_symlink() or (
            target.exists() and (not target.is_file() or not overwrite)
        ):
            raise ValueError("Report destination already exists")
        if target.exists() and os.path.samefile(target, database):
            raise ValueError("Unsafe report destination")
    staged: dict[Path, Path] = {}
    previous: dict[Path, bytes | None] = {}
    installed: list[Path] = []
    try:
        for target, text in contents.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            previous[target] = target.read_bytes() if target.exists() else None
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=target.parent,
                prefix=".publication-review-",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                staged[target] = temporary
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
        for target, temporary in staged.items():
            if target.exists() and not overwrite:
                raise ValueError("Report destination already exists")
            os.replace(temporary, target)
            installed.append(target)
    except (OSError, ValueError):
        for target in installed:
            old = previous[target]
            if old is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(old)
        raise
    finally:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)


def read_rows(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    """Read all canonical reviewer links, without migrating the database."""
    validate_schema(connection)
    connection.row_factory = sqlite3.Row
    rows = []
    for record in connection.execute(
        "SELECT r.no_sk AS reviewer_number, r.name AS reviewer_name, "
        "r.affiliation AS source_affiliation, r.registry_json, "
        "p.id AS publication_id, p.work_id AS canonical_work_id, p.doi, p.title, "
        "p.abstract, p.abstract_status, p.publication_year AS year, p.authorships_json, "
        "rp.requested_author_id, rp.status, rp.warnings_json "
        "FROM reviewer_publications rp JOIN reviewers r ON r.no_sk=rp.reviewer_no_sk "
        "JOIN publications p ON p.id=rp.publication_id ORDER BY r.no_sk, p.work_id"
    ):
        row = dict(record)
        row["aliases"] = [
            item[0]
            for item in connection.execute(
                "SELECT work_id FROM publication_aliases WHERE publication_id=? ORDER BY work_id",
                (row["publication_id"],),
            )
        ]
        row["url"] = "https://openalex.org/" + row["canonical_work_id"]
        from agent.reviewer_matching.adjudication import apply_manual_status

        apply_manual_status(connection, row)
        rows.append(row)
    return rows


def author_evidence(value: str) -> str:
    """Render current author and affiliation metadata as readable evidence."""
    lines = []
    for item in json.loads(value):
        if not isinstance(item, dict):
            lines.append("Malformed authorship evidence")
            continue
        author = item.get("author") or {}
        if not isinstance(author, dict):
            author = {}
        institutions = item.get("institutions") or []
        if not isinstance(institutions, list):
            institutions = [{"display_name": "Malformed institution evidence"}]
        labels = [
            str(i.get("display_name") or i.get("id") or "Unknown institution")
            for i in institutions
            if isinstance(i, dict)
        ]
        raw = item.get("raw_affiliation_strings") or []
        if not isinstance(raw, list):
            raw = ["Malformed raw affiliation evidence"]
        lines.append(
            f"{author.get('display_name') or 'Unnamed author'} ({author.get('id') or 'ID unavailable'}): "
            + "; ".join(labels + [str(r) for r in raw])
        )
    return "\n".join(lines) or "No author/affiliation evidence"


def csv_text(value: Any) -> str:
    """Neutralize spreadsheet formulas after leading whitespace/control text."""
    text = "" if value is None else str(value)
    index = 0
    while index < len(text) and (
        text[index].isspace() or unicodedata.category(text[index]).startswith("C")
    ):
        index += 1
    stripped = text[index:]
    return "'" + text if stripped.startswith(("=", "+", "-", "@")) else text


def render_cell(key: str, value: Any) -> str:
    """Escape external evidence, with full text in native collapsible rows."""
    text = "" if value is None else str(value)
    if key in ("url", "evidence_urls"):
        from agent.reviewer_matching.adjudication import safe_url

        links = value if isinstance(value, list) else [text]
        rendered = []
        for url in links:
            try:
                safe_url(url)
            except ValueError:
                rendered.append(escape(str(url)))
            else:
                rendered.append(
                    '<a href="' + escape(url, quote=True) + '">' + escape(url) + "</a>"
                )
        return "<br>".join(rendered)
    if key in ("abstract", "author_affiliations"):
        return (
            "<details><summary>"
            + (
                "Full abstract"
                if key == "abstract"
                else "Authors and current affiliations"
            )
            + "</summary><pre>"
            + escape(text)
            + "</pre></details>"
        )
    return escape(text)


def _render_csv(rows: list[dict[str, Any]], columns: list[str]) -> str:
    """Render unchanged CSV columns with spreadsheet-safe evidence values."""
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows({key: csv_text(row.get(key)) for key in columns} for row in rows)
    return csv_buffer.getvalue()


def _render_html(
    selected: list[dict[str, Any]],
    total_rows: int,
    summary: dict[str, Any],
    columns: list[str],
) -> str:
    """Render complete escaped publication evidence without filesystem access."""
    html = '<!doctype html><html lang="en"><meta charset="utf-8"><title>Publication review</title><h1>Publication review</h1><p>Manual confirmation means publication ownership only; not reviewer identity, suitability or COI clearance.</p>'
    html += "<style>body{font:15px system-ui,sans-serif;margin:2rem;color:#17212b;background:#f8fafc}table{border-collapse:collapse;background:white}th,td{padding:.7rem;border:1px solid #cbd5e1;text-align:left;vertical-align:top;min-width:8rem;max-width:28rem;overflow-wrap:anywhere}th{position:sticky;top:0;background:#e2e8f0}pre{white-space:pre-wrap;font:inherit;min-width:22rem}details{max-width:30rem}summary{cursor:pointer}a{color:#164e9b}.report-table{overflow:auto}</style>"
    html += f"<p>Selected links: {len(selected)} / {total_rows}. Skipped links: {total_rows - len(selected)}. No row limit.</p>"
    html += (
        "<h2>Per-reviewer summaries</h2><pre>"
        + escape(json.dumps(summary, indent=2))
        + '</pre><div class="report-table"><table><thead><tr>'
    )
    html += (
        "".join("<th>" + escape(key) + "</th>" for key in columns)
        + "</tr></thead><tbody>"
    )
    for row in selected:
        html += (
            '<tr class="publication">'
            + "".join(
                "<td>" + render_cell(key, row.get(key)) + "</td>" for key in columns
            )
            + "</tr>"
        )
    html += "</tbody></table></div></html>"
    return html


def export_report(
    database: Path, reviewers: list[int], output: Path, *, overwrite: bool = False
) -> dict[str, Any]:
    """Write HTML and CSV evidence for every selected canonical link."""
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as connection:
        rows = read_rows(connection)
        known = {r[0] for r in connection.execute("SELECT no_sk FROM reviewers")}
    requested = set(reviewers) if reviewers else known
    if requested - known:
        raise ValueError("Unknown reviewer number")
    selected = [row for row in rows if row["reviewer_number"] in requested]
    summary = {
        str(number): {
            "needs_review": 0,
            "excluded": 0,
            "confirmed": 0,
            "total": 0,
            "missing_abstract": 0,
            "stale": 0,
        }
        for number in sorted(requested)
    }
    for row in selected:
        counts = summary[str(row["reviewer_number"])]
        if row["status"] in ("needs_review", "excluded", "confirmed"):
            counts[row["status"]] += 1
        counts["total"] += 1
        counts["missing_abstract"] += not row["abstract"]
        counts["stale"] += bool(row["stale"])
    columns = [
        "reviewer_number",
        "reviewer_name",
        "source_affiliation",
        "reviewer_notes",
        "requested_author_id",
        "canonical_work_id",
        "aliases",
        "doi",
        "url",
        "title",
        "year",
        "abstract_status",
        "abstract",
        "authorships_json",
        "status",
        "warnings_json",
    ]
    for row in selected:
        row["author_affiliations"] = author_evidence(row["authorships_json"])
        row["reviewer_notes"] = json.loads(row["registry_json"]).get("notes", "")
    columns[columns.index("authorships_json")] = "author_affiliations"
    columns.extend(
        [
            "automatic_status",
            "human_reason",
            "examiner",
            "decided_at",
            "evidence_urls",
            "evidence_urls_raw",
            "evidence_warning",
            "stale",
        ]
    )
    csv_content = _render_csv(selected, columns)
    html = _render_html(selected, len(rows), summary, columns)
    if output.suffix.lower() != ".html":
        raise ValueError("HTML report destination required")
    write_reports(
        {output: html, output.with_suffix(".csv"): csv_content},
        database,
        overwrite,
    )
    return {
        "status": "complete",
        "total_rows": len(rows),
        "selected_rows": len(selected),
        "skipped_rows": len(rows) - len(selected),
        "selected_reviewers": len(requested),
        "per_reviewer": summary,
    }


def main(argv: list[str] | None = None) -> int:
    """Export a complete local report and emit count-only invocation metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--reviewer", type=int, action="append", default=[])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = export_report(
            args.database, args.reviewer, args.output, overwrite=args.overwrite
        )
    except (OSError, sqlite3.Error, ValueError):
        sys.stdout.write(
            json.dumps({"status": "failed", "error": "report_failed"}) + "\n"
        )
        return 1
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
