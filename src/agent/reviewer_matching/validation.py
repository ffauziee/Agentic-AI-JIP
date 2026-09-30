"""Normalize publication evidence without confirming reviewer identity."""

import re
from typing import Any

from agent.reviewer_matching.schemas import (
    EvidenceStatus,
    PublicationEvidence,
    author_id,
    work_id,
)


def reconstruct_abstract(index: Any) -> tuple[str | None, bool]:
    """Reconstruct only dense, unique nonnegative integer token positions."""
    if index is None or index == {}:
        return None, False
    if not isinstance(index, dict):
        return None, True
    positions: dict[int, str] = {}
    for word, values in index.items():
        if (
            not isinstance(word, str)
            or not word.strip()
            or not isinstance(values, list)
            or not values
        ):
            return None, True
        for position in values:
            if type(position) is not int or position < 0 or position in positions:
                return None, True
            positions[position] = word
    if not positions or min(positions) != 0 or max(positions) != len(positions) - 1:
        return None, True
    return " ".join(positions[position] for position in range(len(positions))), False


def normalize_doi(value: str | None) -> str | None:
    """Normalize known DOI forms without decoding or repairing identifiers."""
    if value is None:
        return None
    token = value.removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    if not re.fullmatch(r"10\.[0-9]{4,9}/[^\s?#]+", token):
        return None
    return token.lower()


def validate_work(
    raw: Any, requested_author: str, *, registry_notes: str = ""
) -> PublicationEvidence:
    """Validate imperfect work fields while retaining original JSON evidence."""
    entity = author_id(requested_author)
    data = raw if isinstance(raw, dict) else {}
    warnings: list[str] = []
    work_source = data.get("id")
    publication_work_id = None
    try:
        if not isinstance(work_source, str):
            raise ValueError("Invalid OpenAlex work identifier")
        publication_work_id = work_id(work_source)
    except ValueError:
        warnings.append("invalid_work_id")
    title_source = data.get("title")
    title = (
        title_source if isinstance(title_source, str) and title_source.strip() else None
    )
    if title is None:
        warnings.append("missing_title")
    authorship_source = data.get("authorships")
    authorships = authorship_source if isinstance(authorship_source, list) else []
    ids: list[str] = []
    for item in authorships:
        author = item.get("author") if isinstance(item, dict) else None
        value = author.get("id") if isinstance(author, dict) else None
        try:
            if not isinstance(value, str):
                raise ValueError("Invalid author")
            identifier = author_id(value)
            if identifier not in ids:
                ids.append(identifier)
        except ValueError:
            warnings.append("malformed_authorship")
    if entity not in ids:
        warnings.append("requested_author_absent")
    abstract, malformed = reconstruct_abstract(data.get("abstract_inverted_index"))
    if abstract is None:
        warnings.append("missing_abstract")
    if malformed:
        warnings.append("malformed_abstract_index")
    doi_source = data.get("doi")
    doi_original = doi_source if isinstance(doi_source, str) else None
    doi = normalize_doi(doi_original)
    if doi_source is not None and doi is None:
        warnings.append("invalid_doi")
    year_source = data.get("publication_year")
    year = (
        year_source if type(year_source) is int and 1 <= year_source <= 9999 else None
    )
    if year is None:
        warnings.append("missing_or_invalid_year")
    if re.search(r"tercampur|contaminat|mixed.cluster", registry_notes.casefold()):
        warnings.append("registry_cluster_contamination")
    excluded = publication_work_id is None or title is None or entity not in ids
    return PublicationEvidence(
        work_id=publication_work_id,
        doi=doi,
        doi_original=doi_original,
        title=title,
        abstract=abstract,
        abstract_status="available" if abstract is not None else "title_only",
        publication_year=year,
        requested_author_id=entity,
        author_ids=ids,
        authorships=authorships,
        status=EvidenceStatus.EXCLUDED if excluded else EvidenceStatus.NEEDS_REVIEW,
        warnings=list(dict.fromkeys(warnings)),
        raw=raw,
    )
