"""Persist auditable public evidence using parameterized SQLite transactions."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from agent.reviewer_matching.schemas import FetchBatch, Reviewer
from agent.reviewer_matching.validation import validate_work

DDL = """
CREATE TABLE IF NOT EXISTS reviewers (
    no_sk INTEGER PRIMARY KEY, name TEXT NOT NULL, affiliation TEXT NOT NULL,
    notes TEXT NOT NULL, identity_status TEXT NOT NULL, registry_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS publications (
    id INTEGER PRIMARY KEY, work_id TEXT UNIQUE NOT NULL, doi TEXT,
    title TEXT, abstract TEXT, abstract_status TEXT NOT NULL,
    publication_year INTEGER, authorships_json TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS publication_doi ON publications(doi) WHERE doi IS NOT NULL;
CREATE TABLE IF NOT EXISTS publication_aliases (
    work_id TEXT PRIMARY KEY,
    publication_id INTEGER NOT NULL REFERENCES publications(id)
);
CREATE TABLE IF NOT EXISTS imports (
    id INTEGER PRIMARY KEY, reviewer_no_sk INTEGER NOT NULL REFERENCES reviewers(no_sk),
    author_id TEXT NOT NULL, fetched_at TEXT NOT NULL, source_url TEXT NOT NULL,
    expected_count INTEGER NOT NULL, fetched_count INTEGER NOT NULL,
    pages INTEGER NOT NULL, complete INTEGER NOT NULL, truncated INTEGER NOT NULL,
    stats_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviewer_publications (
    reviewer_no_sk INTEGER NOT NULL REFERENCES reviewers(no_sk),
    publication_id INTEGER NOT NULL REFERENCES publications(id),
    requested_author_id TEXT NOT NULL, status TEXT NOT NULL, warnings_json TEXT NOT NULL,
    PRIMARY KEY (reviewer_no_sk, publication_id)
);
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY, import_id INTEGER NOT NULL REFERENCES imports(id),
    publication_id INTEGER REFERENCES publications(id), work_id TEXT, doi_original TEXT,
    status TEXT NOT NULL, warnings_json TEXT NOT NULL, normalized_json TEXT NOT NULL,
    raw_json TEXT NOT NULL
);
"""


def _existing_publication(
    connection: sqlite3.Connection, work: str, doi: str | None
) -> int | None:
    """Resolve canonical identity while rejecting conflicting aliases and DOIs."""
    alias_target = connection.execute(
        "SELECT a.publication_id, p.doi FROM publication_aliases AS a JOIN publications AS p ON p.id=a.publication_id WHERE a.work_id=?",
        (work,),
    ).fetchone()
    doi_target = None
    if doi is not None:
        doi_target = connection.execute(
            "SELECT id FROM publications WHERE doi=?", (doi,)
        ).fetchone()
    if (
        alias_target is not None
        and doi_target is not None
        and alias_target[0] != doi_target[0]
    ):
        raise ValueError("Conflicting publication identity")
    if (
        alias_target is not None
        and alias_target[1] is not None
        and doi is not None
        and alias_target[1] != doi
    ):
        raise ValueError("Conflicting publication identity")
    existing = alias_target if alias_target is not None else doi_target
    return existing[0] if existing is not None else None


def save_import(path: Path, reviewer: Reviewer, batch: FetchBatch) -> dict[str, Any]:
    """Store one fetched batch atomically with raw and normalized evidence."""
    if (
        batch.source_url != "https://api.openalex.org/works"
        or reviewer.openalex_id != batch.author_id
        or batch.fetched_count != len(batch.works)
        or batch.expected_count < batch.fetched_count
        or batch.complete == batch.truncated
        or (batch.complete and batch.expected_count != batch.fetched_count)
        or batch.fetched_at.utcoffset() is None
    ):
        raise ValueError("Inconsistent import batch")
    records = [
        validate_work(raw, batch.author_id, registry_notes=reviewer.notes)
        for raw in batch.works
    ]
    stats: dict[str, Any] = {
        "fetched": len(records),
        "needs_review": sum(r.status == "needs_review" for r in records),
        "excluded": sum(r.status == "excluded" for r in records),
        "skipped": sum(r.work_id is None for r in records),
        "missing_abstract": sum(r.abstract is None for r in records),
        "linked": 0,
        "duplicates": 0,
        "complete": batch.complete,
        "truncated": batch.truncated,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript(DDL)
        with connection:
            connection.execute(
                "INSERT INTO reviewers VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(no_sk) DO UPDATE SET name=excluded.name, affiliation=excluded.affiliation, notes=excluded.notes, identity_status=excluded.identity_status, registry_json=excluded.registry_json",
                (
                    reviewer.no_sk,
                    reviewer.name,
                    reviewer.affiliation,
                    reviewer.notes,
                    reviewer.identity_status,
                    reviewer.model_dump_json(),
                ),
            )
            cursor = connection.execute(
                "INSERT INTO imports (reviewer_no_sk, author_id, fetched_at, source_url, expected_count, fetched_count, pages, complete, truncated, stats_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    reviewer.no_sk,
                    batch.author_id,
                    batch.fetched_at.isoformat(),
                    batch.source_url,
                    batch.expected_count,
                    batch.fetched_count,
                    batch.pages,
                    batch.complete,
                    batch.truncated,
                    "{}",
                ),
            )
            import_id = cursor.lastrowid
            linked: set[int] = set()
            for record in records:
                publication_id = None
                if record.work_id is not None:
                    existing = _existing_publication(
                        connection, record.work_id, record.doi
                    )
                    authorships_json = json.dumps(record.authorships)
                    if existing is None:
                        cursor = connection.execute(
                            "INSERT INTO publications (work_id, doi, title, abstract, abstract_status, publication_year, authorships_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (
                                record.work_id,
                                record.doi,
                                record.title,
                                record.abstract,
                                record.abstract_status,
                                record.publication_year,
                                authorships_json,
                            ),
                        )
                        publication_id = cursor.lastrowid
                    else:
                        publication_id = existing
                    connection.execute(
                        "INSERT INTO publication_aliases VALUES (?, ?) ON CONFLICT(work_id) DO NOTHING",
                        (record.work_id, publication_id),
                    )
                    connection.execute(
                        "UPDATE publications SET title=?, abstract=?, abstract_status=?, publication_year=?, authorships_json=?, doi=COALESCE(doi, ?) WHERE id=? AND work_id=?",
                        (
                            record.title,
                            record.abstract,
                            record.abstract_status,
                            record.publication_year,
                            authorships_json,
                            record.doi,
                            publication_id,
                            record.work_id,
                        ),
                    )
                    previous = connection.execute(
                        "SELECT status, warnings_json FROM reviewer_publications WHERE reviewer_no_sk=? AND publication_id=?",
                        (reviewer.no_sk, publication_id),
                    ).fetchone()
                    link_status = record.status
                    link_warnings = record.warnings
                    if previous is not None:
                        if previous[0] == "excluded":
                            link_status = type(record.status).EXCLUDED
                        link_warnings = sorted(
                            set(link_warnings) | set(json.loads(previous[1]))
                        )
                    connection.execute(
                        "INSERT INTO reviewer_publications VALUES (?, ?, ?, ?, ?) ON CONFLICT(reviewer_no_sk, publication_id) DO UPDATE SET requested_author_id=excluded.requested_author_id, status=excluded.status, warnings_json=excluded.warnings_json",
                        (
                            reviewer.no_sk,
                            publication_id,
                            batch.author_id,
                            link_status,
                            json.dumps(link_warnings),
                        ),
                    )
                    if publication_id in linked:
                        stats["duplicates"] += 1
                    elif publication_id is not None:
                        linked.add(publication_id)
                        stats["linked"] += 1
                normalized = record.model_dump(mode="json", exclude={"raw"})
                connection.execute(
                    "INSERT INTO observations (import_id, publication_id, work_id, doi_original, status, warnings_json, normalized_json, raw_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        import_id,
                        publication_id,
                        record.work_id,
                        record.doi_original,
                        record.status,
                        json.dumps(record.warnings),
                        json.dumps(normalized),
                        json.dumps(record.raw, ensure_ascii=False),
                    ),
                )
            connection.execute(
                "UPDATE imports SET stats_json=? WHERE id=?",
                (json.dumps(stats), import_id),
            )
    return stats
