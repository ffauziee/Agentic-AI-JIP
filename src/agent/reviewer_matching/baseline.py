"""Rank local reviewer evidence with deterministic sparse TF-IDF cosine."""

import argparse
import json
import math
import os
import re
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any

from agent.reviewer_matching.reporting import read_rows
from agent.reviewer_matching.stopwords import STOP_WORDS, STOP_WORDS_VERSION


def tokenize(text: str) -> list[str]:
    """Casefold Unicode tokens and remove curated English/Indonesian stop words."""
    return [
        token
        for token in re.findall(r"[^\W_]+", text.casefold())
        if token not in STOP_WORDS
    ]


def vectors(
    documents: dict[str, str],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Fit smoothed IDF only on canonical publication documents."""
    counts = {key: Counter(tokenize(text)) for key, text in documents.items()}
    frequencies: Counter[str] = Counter()
    for terms in counts.values():
        frequencies.update(terms.keys())
    idf = {
        term: math.log((1 + len(documents)) / (1 + frequency)) + 1
        for term, frequency in frequencies.items()
    }
    return idf, {key: vector(terms, idf) for key, terms in counts.items()}


def vector(terms: Counter[str], idf: dict[str, float]) -> dict[str, float]:
    """L2-normalize raw count times corpus IDF, ignoring unseen query terms."""
    weighted = {term: count * idf[term] for term, count in terms.items() if term in idf}
    norm = math.sqrt(math.fsum(value * value for value in weighted.values()))
    return {term: value / norm for term, value in weighted.items()} if norm else {}


def validate_submission(payload: object) -> dict[str, Any]:
    """Validate a plain JSON query or an unambiguous submission envelope."""
    if not isinstance(payload, dict):
        raise ValueError("submission must be a JSON object")
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError(
            "submission must contain finite JSON-compatible values"
        ) from error
    pending: list[Any] = [payload]
    while pending:
        value = pending.pop()
        if type(value) is dict:
            if any(type(key) is not str for key in value):
                raise ValueError("submission JSON object keys must be strings")
            pending.extend(value.values())
        elif type(value) is list:
            pending.extend(value)
        elif value is not None and type(value) not in (str, int, float, bool):
            raise ValueError("submission must contain only JSON values")
    if "submission" in payload:
        if set(payload) != {"submission"}:
            raise ValueError("submission envelope must contain only submission")
        payload = payload["submission"]
    if not isinstance(payload, dict):
        raise ValueError("submission must be a JSON object")
    title = payload.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a nonblank string")
    abstract = payload.get("abstract", "")
    if not isinstance(abstract, str):
        raise ValueError("abstract must be a string when present")
    keywords = payload.get("keywords", [])
    if not isinstance(keywords, list) or any(
        not isinstance(term, str) or not term.strip() for term in keywords
    ):
        raise ValueError("keywords must be a list of nonblank strings")
    identifier = payload.get("submission_id")
    if "submission_id" in payload and (
        not isinstance(identifier, str) or not identifier.strip()
    ):
        raise ValueError("submission_id must be a nonblank string when present")
    return {
        "submission_id": identifier,
        "title": title,
        "abstract": abstract,
        "keywords": keywords,
    }


def _format_evidence(
    row: dict[str, Any],
    scores: dict[str, float],
    query: dict[str, float],
    fitted: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Format lexical evidence with unchanged ownership provenance and term order."""
    return {
        key: row.get(key)
        for key in (
            "canonical_work_id",
            "title",
            "year",
            "doi",
            "url",
            "abstract_status",
        )
    } | {
        "similarity": scores[row["canonical_work_id"]],
        "overlap_status": "matched"
        if scores[row["canonical_work_id"]] > 0
        else "no_overlap",
        "matched_terms": sorted(set(query) & set(fitted[row["canonical_work_id"]])),
        "ownership": {
            "status": row["status"],
            "examiner": row["examiner"],
            "reason": row["human_reason"],
            "decided_at": row["decided_at"],
            "evidence_urls": row["evidence_urls"],
        },
    }


def read_ranking_snapshot(database: Path) -> dict[str, Any]:
    """Freeze rows and reviewer identities in one read-only SQLite transaction."""
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as connection:
        connection.execute("BEGIN")
        rows = read_rows(connection)
        known = dict(connection.execute("SELECT no_sk, name FROM reviewers"))
    return {
        "rows": rows,
        "reviewers": [{"reviewer_number": number, "reviewer_name": name}
                      for number, name in known.items()],
    }


def _validate_parameters(top_k: int, evidence_k: int, reviewers: list[int] | None) -> None:
    """Preserve baseline validation before opening any database."""
    for name, value in (("top_k", top_k), ("evidence_k", evidence_k)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if reviewers is not None and (
        not isinstance(reviewers, list)
        or any(type(number) is not int for number in reviewers)
    ):
        raise ValueError("reviewers must be a list of integer No. SK identifiers")


def generate_report(
    database: Path,
    submission: object,
    *,
    top_k: int = 3,
    evidence_k: int = 3,
    reviewers: list[int] | None = None,
) -> dict[str, Any]:
    """Rank reviewers using confirmed canonical publication ownership evidence."""
    validate_submission(submission)
    _validate_parameters(top_k, evidence_k, reviewers)
    return generate_report_from_snapshot(
        read_ranking_snapshot(database), submission, top_k=top_k,
        evidence_k=evidence_k, reviewers=reviewers,
    )


def generate_report_from_snapshot(
    snapshot: dict[str, Any],
    submission: object,
    *,
    top_k: int = 3,
    evidence_k: int = 3,
    reviewers: list[int] | None = None,
) -> dict[str, Any]:
    """Apply the unchanged ranking algorithm to a trusted frozen input snapshot."""
    submission = validate_submission(submission)
    _validate_parameters(top_k, evidence_k, reviewers)
    rows = snapshot["rows"]
    known = {r["reviewer_number"]: r["reviewer_name"] for r in snapshot["reviewers"]}
    selected = set(known) if reviewers is None else set(reviewers)
    if selected - set(known):
        raise ValueError("Unknown reviewer selection")
    selected_rows = [row for row in rows if row["reviewer_number"] in selected]
    eligible = [
        row
        for row in selected_rows
        if row["status"] == "confirmed" and not row["stale"]
    ]
    documents = {
        row["canonical_work_id"]: row["title"] + " " + (row["abstract"] or "")
        for row in eligible
    }
    idf, fitted = vectors(documents)
    query = vector(
        Counter(
            tokenize(
                " ".join(
                    [
                        submission["title"],
                        submission.get("abstract") or "",
                        *submission.get("keywords", []),
                    ]
                )
            )
        ),
        idf,
    )
    scores = {
        key: min(
            1.0,
            max(
                0.0,
                math.fsum(
                    query.get(term, 0.0) * weight for term, weight in terms.items()
                ),
            ),
        )
        for key, terms in fitted.items()
    }
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in eligible:
        grouped.setdefault(row["reviewer_number"], []).append(row)
    candidates = []
    unranked = []
    for number in sorted(selected):
        works = grouped.get(number, [])
        if not works:
            unranked.append(
                {
                    "reviewer_number": number,
                    "reviewer_name": known[number],
                    "score": None,
                    "status": "insufficient_evidence",
                    "coi_status": "not_checked",
                }
            )
            continue
        works.sort(
            key=lambda row: (
                -scores[row["canonical_work_id"]],
                row["canonical_work_id"],
            )
        )
        contributing = works[:evidence_k]
        evidence = [
            _format_evidence(row, scores, query, fitted) for row in contributing
        ]
        candidates.append(
            {
                "reviewer_number": number,
                "reviewer_name": known[number],
                "status": "matched"
                if any(scores[row["canonical_work_id"]] > 0 for row in contributing)
                else "no_lexical_match",
                "score": math.fsum(
                    scores[row["canonical_work_id"]] for row in contributing
                )
                / len(contributing),
                "coi_status": "not_checked",
                "eligible_publications": len(works),
                "contributing_publications": len(contributing),
                "positive_contributors": sum(
                    scores[row["canonical_work_id"]] > 0 for row in contributing
                ),
                "evidence": evidence,
            }
        )
    candidates.sort(
        key=lambda candidate: (-candidate["score"], candidate["reviewer_number"])
    )
    for rank, candidate in enumerate(candidates, start=1):
        candidate["rank"] = rank
    return {
        "candidates": candidates[:top_k],
        "schema_version": "1.0",
        "method": {
            "name": "tfidf_cosine",
            "idf": "ln((1+N)/(1+df))+1",
            "tf": "raw_count",
            "normalization": "L2",
            "aggregation": "mean_top_available_evidence_including_zeros",
            "tokenizer": "Unicode_casefold_letter_digit_stopword_filter_no_stemming_no_translation",
            "stop_words": STOP_WORDS_VERSION,
        },
        "parameters": {"top_k": top_k, "evidence_k": evidence_k},
        "selected_reviewers": sorted(selected),
        "submission": submission,
        "status": "insufficient_evidence"
        if not candidates
        else ("matched" if candidates[0]["score"] > 0 else "no_lexical_match"),
        "coi_status": "not_checked",
        "warnings": [
            "Recorded ownership confirmation does not establish reviewer relevance; dataset evaluation is unvalidated; COI not checked.",
            "Scores are lexical similarities, not probabilities; ranking is non-binding and requires editor validation.",
            "No translation, stemming or semantic matching; cross-language overlap is limited to shared tokens.",
        ],
        "unranked_reviewers": unranked,
        "corpus_scope": "selected_reviewers_unique_canonical_confirmed_publications",
        "counts": {
            "database_reviewers": len(known),
            "selected_reviewers": len(selected),
            "database_links": len(rows),
            "selected_links": len(selected_rows),
            "skipped_links": len(rows) - len(selected_rows),
            "pending_links": sum(
                row["status"] == "needs_review" for row in selected_rows
            ),
            "excluded_links": sum(row["status"] == "excluded" for row in selected_rows),
            "stale_links": sum(bool(row["stale"]) for row in selected_rows),
            "ranked_reviewers": len(candidates),
            "unranked_reviewers": len(unranked),
            "returned_candidates": len(candidates[:top_k]),
            "unique_documents": len(documents),
            "eligible_links": len(eligible),
            "title_only_documents": sum(
                not row["abstract"]
                for row in {row["canonical_work_id"]: row for row in eligible}.values()
            ),
        },
    }


def validate_output(output: Path, sources: tuple[Path, ...], overwrite: bool) -> Path:
    """Reject unsafe output paths and protect both input and database files."""
    if output.suffix.lower() != ".json":
        raise ValueError("Output must end in .json")
    absolute = output.absolute()
    if any(path.is_symlink() for path in (absolute, *absolute.parents)):
        raise ValueError("Output symlinks are forbidden")
    target = absolute.resolve()
    for source in sources:
        if target == source.resolve() or (
            target.exists() and source.exists() and target.samefile(source)
        ):
            raise ValueError("Output cannot replace input or database")
    if target.exists():
        if not target.is_file() or target.stat().st_nlink > 1:
            raise ValueError("Output must be a regular non-hardlinked file")
        if not overwrite:
            raise ValueError("Existing output requires --overwrite")
    return target


def write_output(
    output: Path, report: dict[str, Any], sources: tuple[Path, ...], *, overwrite: bool
) -> Path:
    """Stage UTF-8 JSON beside the target and publish it atomically."""
    target = validate_output(output, sources, overwrite)
    content = json.dumps(report, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=".baseline-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        validate_output(target, sources, overwrite)
        if overwrite:
            os.replace(temporary, target)
        else:
            # Atomic no-clobber publication also protects a concurrently created target.
            os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def main(argv: list[str] | None = None) -> int:
    """Run the offline baseline without initializing graph settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("document/reviewer-matching/data/publications.sqlite3"),
    )
    parser.add_argument("--reviewer", type=int, action="append")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--evidence-k", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        report = generate_report(
            args.database,
            payload,
            reviewers=args.reviewer,
            top_k=args.top_k,
            evidence_k=args.evidence_k,
        )
        report["input_filename"] = args.input.name
        if args.output is not None:
            target = write_output(
                args.output,
                report,
                (args.input, args.database),
                overwrite=args.overwrite,
            )
            result = {
                "status": "complete",
                "report_status": report["status"],
                "output": str(target),
                "counts": report["counts"],
            }
        else:
            result = report
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))  # noqa: T201
    except (OSError, ValueError, sqlite3.Error):
        print(  # noqa: T201
            json.dumps(
                {
                    "status": "failed",
                    "error": "Invalid input, options or database; no report written.",
                }
            )
        )  # noqa: T201
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
