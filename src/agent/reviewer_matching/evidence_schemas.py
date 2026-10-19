"""Define strict contracts for bounded, non-binding expertise evidence retrieval."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

EvidenceStatus = Literal["supported", "partial_support", "insufficient_evidence", "needs_review"]


class EvidenceModel(BaseModel):
    """Reject coercion and unknown fields at the model/data boundary."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class EvidenceLimits(EvidenceModel):
    """Configure trusted execution limits, never manuscript-controlled limits."""

    max_tool_calls_per_candidate: int = Field(default=4, gt=0)
    max_tool_calls_per_run: int = Field(default=12, gt=0)
    max_model_calls_per_candidate: int = Field(default=6, gt=0)
    max_model_calls_per_run: int = Field(default=18, gt=0)
    max_run_seconds: float = Field(default=300.0, gt=0)
    model_timeout_seconds: float = Field(default=60.0, gt=0)
    search_limit: int = Field(default=5, gt=0)
    query_max_chars: int = Field(default=300, gt=0)
    read_max_chars: int = Field(default=6000, gt=0)
    max_invalid_retries: int = Field(default=1, ge=0)


class EvidenceCitation(EvidenceModel):
    """Locate a quotation inside a publication span actually returned by a read."""

    canonical_work_id: str = Field(pattern=r"^W[0-9]+$")
    field: Literal["title", "abstract"]
    quote: str = Field(min_length=1, max_length=6000)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    observation_id: str = Field(pattern=r"^obs-[1-9][0-9]*$")
    source_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def valid_span(self) -> Self:
        """Reject empty quotations and inverted source ranges."""
        if not self.quote.strip() or self.end <= self.start:
            raise ValueError("Citation requires a nonempty quotation and forward range")
        return self


class ExpertiseFinding(EvidenceModel):
    """Describe evidence for one requirement, subject to editor interpretation."""

    requirement: str = Field(min_length=1, max_length=1000)
    status: EvidenceStatus
    explanation: str = Field(min_length=1, max_length=2000)
    citations: list[EvidenceCitation] = Field(default_factory=list, max_length=20)
    limitations: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def require_support(self) -> Self:
        """Require citations for claims of full or partial support."""
        if not self.requirement.strip() or not self.explanation.strip():
            raise ValueError("Finding text must not be blank")
        if self.status in ("supported", "partial_support") and not self.citations:
            raise ValueError("Support requires observed citations")
        return self


class EvidenceAssessment(EvidenceModel):
    """Separate the strength of evidence from the unchanged baseline score."""

    status: EvidenceStatus
    summary: str = Field(min_length=1, max_length=2000)
    findings: list[ExpertiseFinding] = Field(min_length=1, max_length=20)
    limitations: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def consistent_status(self) -> Self:
        """Prevent a fully supported summary over unsupported findings."""
        if not self.summary.strip():
            raise ValueError("Assessment summary must not be blank")
        if self.status == "supported" and any(f.status != "supported" for f in self.findings):
            raise ValueError("Full support requires every finding to be supported")
        if self.status == "partial_support" and not any(
            f.status in ("supported", "partial_support") for f in self.findings
        ):
            raise ValueError("Partial support requires at least one supported finding")
        return self


class EvidenceAction(EvidenceModel):
    """Allow exactly one read, search or finish action per model response."""

    action: Literal["search_publications", "read_publication", "finish_evidence"]
    reason: str = Field(min_length=1, max_length=500)
    query: str | None = Field(default=None, max_length=300)
    canonical_work_id: str | None = Field(default=None, pattern=r"^W[0-9]+$")
    assessment: EvidenceAssessment | None = None

    @model_validator(mode="after")
    def action_arguments(self) -> Self:
        """Reject arguments belonging to another action or missing required data."""
        if not self.reason.strip():
            raise ValueError("Action reason must not be blank")
        present = {name for name in ("query", "canonical_work_id", "assessment")
                   if getattr(self, name) is not None}
        required = {
            "search_publications": {"query"},
            "read_publication": {"canonical_work_id"},
            "finish_evidence": {"assessment"},
        }[self.action]
        if present != required or (self.query is not None and not self.query.strip()):
            raise ValueError("Arguments do not match the allowed action")
        return self


class PublicationSource(EvidenceModel):
    """Freeze source text and recorded ownership from a read-only snapshot."""

    reviewer_number: int = Field(gt=0)
    canonical_work_id: str = Field(pattern=r"^W[0-9]+$")
    title: str = Field(min_length=1)
    abstract: str
    abstract_status: str
    year: int | None
    doi: str | None
    url: str
    ownership: dict[str, Any]
    source_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def eligible_source(self) -> Self:
        """Accept only recorded effective confirmed and non-stale ownership."""
        if not self.title.strip() or self.ownership.get("status") != "confirmed":
            raise ValueError("Source is not eligible")
        if self.ownership.get("stale") is not False:
            raise ValueError("Stale or ambiguous ownership cannot support evidence")
        return self


class EvidenceSnapshot(EvidenceModel):
    """Bind the permitted sources to one submission, baseline and execution."""

    schema_version: Literal["1.0"] = "1.0"
    run_id: str = Field(min_length=1)
    submission_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    baseline_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    corpus_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_numbers: list[int]
    publications: list[PublicationSource]

    @model_validator(mode="after")
    def unique_sources(self) -> Self:
        """Reject duplicated sources or candidates outside the frozen selection."""
        numbers = self.candidate_numbers
        if any(type(n) is not int or n <= 0 for n in numbers) or len(numbers) != len(set(numbers)):
            raise ValueError("Candidate numbers must be unique positive integers")
        identities = [(p.reviewer_number, p.canonical_work_id) for p in self.publications]
        if len(identities) != len(set(identities)) or any(n not in numbers for n, _ in identities):
            raise ValueError("Sources must uniquely belong to permitted candidates")
        return self
