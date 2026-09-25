"""Pydantic schemas for the editorial decision-support agent."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class ScopeArea(StrEnum):
    """The four scientific scope areas of JIP."""

    AI_DATA_ANALYTICS = "AI & Data Analytics"
    IMAGE_PROCESSING = "Image Processing & Visual Computing"
    NETWORK_ENGINEERING = "Computer Network & System Engineering"
    APPLIED_COMPUTING = "Applied Computing & Information Systems"


class TemplateCompliance(StrEnum):
    """Compliance level of a manuscript against the JIP template."""

    COMPLIANT = "compliant"
    PARTIAL = "partial"
    NON_COMPLIANT = "non_compliant"


class RecommendationType(StrEnum):
    """Non-binding recommendation produced for the editor."""

    PROCEED = "proceed"
    REQUEST_CORRECTION = "request_correction"
    CONSIDER_DESK_REJECTION = "consider_desk_rejection"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"


class EditorialDecision(StrEnum):
    """Allowed decisions supplied by the human editor at the HITL node."""

    APPROVED = "approved"
    REQUEST_REVISION = "request_revision"
    REJECTED = "rejected"
    OVERRIDE = "override"


class CheckStatus(StrEnum):
    """Outcome of one deterministic desk-check rule."""

    PASS = "pass"
    FAIL = "fail"
    NOT_CHECKED = "not_checked"
    NEEDS_REVIEW = "needs_review"


class RuleFinding(BaseModel):
    """Auditable result of one desk-check rule."""

    rule_id: str
    label: str
    status: CheckStatus
    observed: str | int | float | None = None
    expected: str
    message: str
    source_url: str | None = None


class Author(BaseModel):
    """A manuscript author."""

    name: str
    affiliation: str = ""
    email: str = ""


class Submission(BaseModel):
    """A manuscript submission as consumed by the desk-check module."""

    submission_id: str
    title: str
    abstract: str
    keywords: list[str] = Field(default_factory=list)
    authors: list[Author] = Field(default_factory=list)
    body_text: str = ""
    sections: list[str] = Field(default_factory=list)
    references_count: int = Field(default=0, ge=0)
    similarity_percent: float | None = Field(default=None, ge=0.0, le=100.0)


class RuleCheckResults(BaseModel):
    """Deterministic (rule-based) desk-check findings."""

    template_compliance: TemplateCompliance
    metadata_complete: bool
    similarity_flag: bool
    missing_metadata: list[str] = Field(default_factory=list)
    missing_sections: list[str] = Field(default_factory=list)
    findings: list[RuleFinding] = Field(default_factory=list)


class DeskCheckAssessment(BaseModel):
    """LLM-produced assessment of scope fit, decoupled from rules.

    ``matched_areas`` is free text because models return arbitrary area labels;
    it is normalized to canonical :class:`ScopeArea` values before being stored
    in the report.
    """

    scope_match: bool
    matched_areas: list[str] = Field(default_factory=list)
    reasoning: str


class DeskCheckReport(BaseModel):
    """Merged, human-facing desk-check report."""

    submission_id: str
    scope_match: bool
    matched_areas: list[ScopeArea] = Field(default_factory=list)
    template_compliance: TemplateCompliance
    metadata_complete: bool
    similarity_flag: bool
    reasoning: str
    missing_metadata: list[str] = Field(default_factory=list)
    missing_sections: list[str] = Field(default_factory=list)
    findings: list[RuleFinding] = Field(default_factory=list)
    recommendation_type: RecommendationType = RecommendationType.MANUAL_REVIEW_REQUIRED
    recommendation: str
    status: str = "pending"
