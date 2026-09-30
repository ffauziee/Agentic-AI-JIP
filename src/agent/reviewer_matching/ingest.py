"""Run a standalone public-publication import with count-only JSON output."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

from agent.reviewer_matching.openalex import FetchError, OpenAlexClient
from agent.reviewer_matching.registry import load_registry
from agent.reviewer_matching.schemas import FetchBatch, Reviewer
from agent.reviewer_matching.storage import save_import

DEFAULT_REGISTRY = Path("document/reviewer-matching/reviewer-identity-registry.md")
DEFAULT_DATABASE = Path("document/reviewer-matching/data/publications.sqlite3")


def main(argv: list[str] | None = None, *, client: OpenAlexClient | None = None) -> int:
    """Load the whole registry, fetch selected SK numbers and emit counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--reviewer", type=int, action="append", required=True)
    parser.add_argument("--max-pages", type=int)
    args = parser.parse_args(argv)
    try:
        if args.max_pages is not None and args.max_pages < 1:
            raise ValueError("Invalid page limit")
        reviewers = load_registry(args.registry)
        requested = set(args.reviewer)
        if requested - {r.no_sk for r in reviewers}:
            raise ValueError("Unknown reviewer number")
        selected = [r for r in reviewers if r.no_sk in requested]
        api = client or OpenAlexClient()
        fetched: list[tuple[Reviewer, FetchBatch]] = []
        for reviewer in selected:
            if reviewer.openalex_id is not None:
                fetched.append(
                    (
                        reviewer,
                        api.fetch(reviewer.openalex_id, max_pages=args.max_pages),
                    )
                )
    except (FetchError, ValueError, OSError):
        sys.stdout.write(
            json.dumps({"status": "failed", "error": "import_failed"}) + "\n"
        )
        return 1
    counts: dict[str, Any] = {
        "status": "complete",
        "registry_count": len(reviewers),
        "registry_openalex_count": sum(r.openalex_id is not None for r in reviewers),
        "selected": len(selected),
        "skipped_reviewers": len(selected) - len(fetched),
        "imported_reviewers": 0,
        "fetched": 0,
        "needs_review": 0,
        "excluded": 0,
        "skipped": 0,
        "missing_abstract": 0,
        "linked": 0,
        "duplicates": 0,
        "publications": 0,
        "reviewer_publications": 0,
    }
    for reviewer, batch in fetched:
        try:
            stats = save_import(args.database, reviewer, batch)
        except (ValueError, OSError, sqlite3.Error):
            counts["status"] = "failed"
            counts["error"] = "storage_failed"
            sys.stdout.write(json.dumps(counts, sort_keys=True) + "\n")
            return 1
        counts["imported_reviewers"] += 1
        for key in (
            "fetched",
            "needs_review",
            "excluded",
            "skipped",
            "missing_abstract",
            "linked",
            "duplicates",
        ):
            counts[key] += stats[key]
        if batch.truncated:
            counts["status"] = "partial_max_pages"
    try:
        if args.database.exists():
            with closing(sqlite3.connect(args.database)) as connection:
                counts["publications"] = connection.execute(
                    "SELECT count(*) FROM publications"
                ).fetchone()[0]
                counts["reviewer_publications"] = connection.execute(
                    "SELECT count(*) FROM reviewer_publications"
                ).fetchone()[0]
    except (OSError, sqlite3.Error):
        counts["status"] = "failed"
        counts["error"] = "storage_failed"
        sys.stdout.write(json.dumps(counts, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(json.dumps(counts, sort_keys=True) + "\n")
    return 2 if counts["status"] == "partial_max_pages" else 0


if __name__ == "__main__":
    raise SystemExit(main())
