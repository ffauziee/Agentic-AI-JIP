"""Define read-only reviewer evidence schemas, never editorial decisions."""

import re
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EvidenceStatus(StrEnum):
    """Represent unconfirmed evidence or excluded records."""

    NEEDS_REVIEW = "needs_review"
    EXCLUDED = "excluded"


class Reviewer(BaseModel):
    """Preserve roster identity evidence without authoritative promotion."""

    model_config = ConfigDict(extra="forbid")
    no_sk: int
    name: str
    affiliation: str
    sinta: str
    scopus: str
    orcid: str
    openalex_source: str
    openalex_id: str | None
    registry_status: str
    notes: str
    checked_on: str
    identity_status: EvidenceStatus = EvidenceStatus.NEEDS_REVIEW

    @field_validator("openalex_id")
    @classmethod
    def validate_author(cls, value: str | None) -> str | None:
        """Reject malformed entity IDs without repairing source tokens."""
        return author_id(value) if value is not None else None


class PublicationEvidence(BaseModel):
    """Represent normalized metadata alongside its unmodified source record."""

    work_id: str | None
    doi: str | None = None
    doi_original: str | None = None
    title: str | None = None
    abstract: str | None = None
    abstract_status: str = "title_only"
    publication_year: int | None = None
    requested_author_id: str
    author_ids: list[str] = Field(default_factory=list)
    authorships: list[Any] = Field(default_factory=list)
    status: EvidenceStatus = EvidenceStatus.NEEDS_REVIEW
    warnings: list[str] = Field(default_factory=list)
    raw: Any


class FetchBatch(BaseModel):
    """Keep API data and completeness separate from identity verification."""

    author_id: str
    works: list[Any]
    expected_count: int
    fetched_count: int
    pages: int
    complete: bool
    truncated: bool
    fetched_at: datetime
    source_url: str = "https://api.openalex.org/works"


def author_id(value: str) -> str:
    """Validate literal OpenAlex IDs before extracting the entity token."""
    if not re.fullmatch(r"(?:https://openalex\.org/)?A[0-9]+", value):
        raise ValueError("Invalid OpenAlex author identifier")
    return value.removeprefix("https://openalex.org/")


def work_id(value: str) -> str:
    """Reject malformed literal work identifiers before any write."""
    if not re.fullmatch(r"(?:https://openalex\.org/)?W[0-9]+", value):
        raise ValueError("Invalid OpenAlex work identifier")
    return value.removeprefix("https://openalex.org/")
