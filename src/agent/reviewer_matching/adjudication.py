"""Append explicit human publication-ownership decisions, never identity claims."""

import argparse
import hashlib
import ipaddress
import json
import re
import sqlite3
import sys
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from agent.reviewer_matching.schemas import author_id
from agent.reviewer_matching.schemas import work_id as work_id

MANUAL_DDL = """
CREATE TABLE IF NOT EXISTS manual_decisions (
    id INTEGER PRIMARY KEY,
    reviewer_no_sk INTEGER NOT NULL REFERENCES reviewers(no_sk),
    publication_id INTEGER NOT NULL REFERENCES publications(id),
    input_work_id TEXT NOT NULL, canonical_work_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('confirmed','excluded','needs_review')),
    reason TEXT NOT NULL CHECK(length(trim(reason))>0),
    examiner TEXT NOT NULL CHECK(length(trim(examiner))>0),
    evidence_urls_json TEXT NOT NULL, decided_at TEXT NOT NULL,
    fingerprint TEXT NOT NULL, snapshot_json TEXT NOT NULL
);
"""


def safe_url(value: str) -> str:
    """Validate HTTP evidence URLs structurally, without visiting them."""
    if not isinstance(value, str):
        raise ValueError("Invalid evidence URL")
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value) or "\\" in value:
        raise ValueError("Invalid evidence URL")
    parsed = urlsplit(value)
    host = parsed.hostname
    if (
        parsed.scheme not in ("http", "https")
        or not host
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("Invalid evidence URL")
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError("Invalid evidence URL")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        ascii_host = host.encode("idna").decode("ascii")
        if len(ascii_host) > 253 or not all(
            re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label)
            for label in ascii_host.split(".")
        ):
            raise ValueError("Invalid evidence URL")
    return value


def technically_confirmable(row: dict[str, Any]) -> bool:
    """Require usable title and a consistent available target authorship."""
    try:
        work_id(row["canonical_work_id"])
        requested = author_id(row["requested_author_id"])
        mapped = author_id(json.loads(row["registry_json"])["openalex_id"])
        present = []
        for item in json.loads(row["authorships_json"]):
            if isinstance(item, dict) and isinstance(item.get("author"), dict):
                value = item["author"].get("id")
                if isinstance(value, str):
                    try:
                        present.append(author_id(value))
                    except ValueError:
                        pass
        return bool(
            row["title"]
            and row["title"].strip()
            and requested == mapped
            and requested in present
            and row["automatic_status"] != "excluded"
        )
    except (KeyError, TypeError, ValueError):
        return False


def metadata_snapshot(row: dict[str, Any]) -> tuple[str, str]:
    """Fingerprint reviewed bibliographic metadata and reviewer-link identity."""
    registry = json.loads(row["registry_json"])
    snapshot = {
        key: row[key]
        for key in (
            "reviewer_number",
            "reviewer_name",
            "source_affiliation",
            "canonical_work_id",
            "doi",
            "title",
            "abstract",
            "year",
            "requested_author_id",
        )
    }
    snapshot["reviewer_mapping"] = {
        key: registry.get(key)
        for key in (
            "openalex_id",
            "openalex_source",
            "orcid",
            "scopus",
            "sinta",
            "notes",
            "registry_status",
            "identity_status",
        )
    }
    snapshot["authorships"] = json.loads(row["authorships_json"])
    text = json.dumps(
        snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()


def apply_manual_status(connection: sqlite3.Connection, row: dict[str, Any]) -> None:
    """Apply the latest human event without modifying automatic evidence."""
    row.update(
        automatic_status=row["status"],
        human_reason="",
        examiner="",
        decided_at="",
        evidence_urls=[],
        evidence_urls_raw="",
        evidence_warning="",
        stale=False,
    )
    if not connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='manual_decisions'"
    ).fetchone():
        return
    event = connection.execute(
        "SELECT * FROM manual_decisions WHERE reviewer_no_sk=? AND publication_id=? ORDER BY id DESC LIMIT 1",
        (row["reviewer_number"], row["publication_id"]),
    ).fetchone()
    if event is not None:
        snapshot, fingerprint = metadata_snapshot(row)
        urls: list[str] = []
        try:
            raw_urls = json.loads(event["evidence_urls_json"])
            if not isinstance(raw_urls, list) or not raw_urls:
                raise ValueError("Malformed evidence URLs")
            urls = [safe_url(url) for url in raw_urls]
            urls_valid = True
        except (TypeError, ValueError):
            urls_valid = False
            row["evidence_warning"] = (
                "Malformed evidence URLs; manual decision requires review"
            )
        row["evidence_urls_raw"] = event["evidence_urls_json"]
        try:
            timestamp = datetime.fromisoformat(event["decided_at"])
            valid = bool(
                fingerprint == event["fingerprint"]
                and snapshot == event["snapshot_json"]
                and event["canonical_work_id"] == row["canonical_work_id"]
                and event["reason"].strip()
                and event["examiner"].strip()
                and event["status"] in ("confirmed", "excluded", "needs_review")
                and timestamp.utcoffset() == UTC.utcoffset(timestamp)
                and urls_valid
            )
        except (TypeError, ValueError):
            valid = False
            urls = []
        row.update(
            human_reason=event["reason"],
            examiner=event["examiner"],
            decided_at=event["decided_at"],
            evidence_urls=urls,
            stale=not valid,
        )
        if row["automatic_status"] == "excluded":
            row["status"] = "excluded"
        elif not valid or (
            event["status"] == "confirmed" and not technically_confirmable(row)
        ):
            row["status"] = "needs_review"
            row["stale"] = True
        else:
            row["status"] = event["status"]


def adjudicate(
    database: Path,
    reviewer: int,
    work: str,
    status: str,
    examiner: str,
    reason: str,
    evidence: list[str],
) -> dict[str, Any]:
    """Append one ownership event in a transaction on an existing linked work."""
    from agent.reviewer_matching.reporting import read_rows, validate_schema

    token = work_id(work)
    if (
        type(reviewer) is not int
        or reviewer < 1
        or status not in ("confirmed", "excluded", "needs_review")
        or not examiner.strip()
        or not reason.strip()
        or not evidence
    ):
        raise ValueError("Invalid human decision")
    evidence = [safe_url(url) for url in evidence]
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=rw", uri=True)
    ) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("BEGIN IMMEDIATE")
        try:
            validate_schema(connection)
            candidates = {
                record[0]
                for record in connection.execute(
                    "SELECT id FROM publications WHERE work_id=? UNION SELECT publication_id FROM publication_aliases WHERE work_id=?",
                    (token, token),
                )
            }
            if len(candidates) != 1:
                raise ValueError("Unknown or ambiguous work identifier")
            rows = [
                row
                for row in read_rows(connection)
                if row["reviewer_number"] == reviewer
                and row["publication_id"] in candidates
            ]
            if len(rows) != 1:
                raise ValueError("Unknown or ambiguous reviewer-publication link")
            row = rows[0]
            if status == "confirmed" and not technically_confirmable(row):
                raise ValueError("Publication technical evidence cannot be confirmed")
            snapshot, fingerprint = metadata_snapshot(row)
            connection.execute(MANUAL_DDL)
            connection.execute(
                "CREATE TRIGGER IF NOT EXISTS manual_decisions_no_replace BEFORE INSERT ON manual_decisions WHEN EXISTS (SELECT 1 FROM manual_decisions WHERE id=NEW.id) BEGIN SELECT RAISE(ABORT, 'Manual decisions are append-only'); END"
            )
            for operation in ("UPDATE", "DELETE"):
                connection.execute(
                    f"CREATE TRIGGER IF NOT EXISTS manual_decisions_no_{operation.lower()} BEFORE {operation} ON manual_decisions BEGIN SELECT RAISE(ABORT, 'Manual decisions are append-only'); END"
                )
            parameters = (
                reviewer,
                row["publication_id"],
                work,
                row["canonical_work_id"],
                status,
                reason,
                examiner,
                json.dumps(evidence),
                datetime.now(UTC).isoformat(),
                fingerprint,
                snapshot,
            )
            cursor = connection.execute(
                "INSERT INTO manual_decisions (reviewer_no_sk, publication_id, input_work_id, canonical_work_id, status, reason, examiner, evidence_urls_json, decided_at, fingerprint, snapshot_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                parameters,
            )
            event_id = cursor.lastrowid
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        stored = connection.execute(
            "SELECT reviewer_no_sk, publication_id, input_work_id, canonical_work_id, status, reason, examiner, evidence_urls_json, decided_at, fingerprint, snapshot_json FROM manual_decisions WHERE id=?",
            (event_id,),
        ).fetchone()
        if stored is None or tuple(stored) != parameters:
            raise ValueError("Decision verification failed")
    return {
        "status": "complete",
        "event_id": event_id,
        "reviewer": reviewer,
        "canonical_work_id": row["canonical_work_id"],
        "decision_status": status,
    }


def main(argv: list[str] | None = None) -> int:
    """Record an explicit human decision without making external requests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("document/reviewer-matching/data/publications.sqlite3"),
    )
    parser.add_argument("--reviewer", type=int, required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument(
        "--status", choices=("confirmed", "excluded", "needs_review"), required=True
    )
    parser.add_argument("--examiner", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--evidence", action="append", required=True)
    args = parser.parse_args(argv)
    try:
        result = adjudicate(
            args.database,
            args.reviewer,
            args.work,
            args.status,
            args.examiner,
            args.reason,
            args.evidence,
        )
    except (OSError, sqlite3.Error, ValueError):
        sys.stdout.write(
            json.dumps({"status": "failed", "error": "adjudication_failed"}) + "\n"
        )
        return 1
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
