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
    references_count: int = 0
    similarity_percent: float = 0.0


class RuleCheckResults(BaseModel):
    """Deterministic (rule-based) desk-check findings."""

    template_compliance: TemplateCompliance
    metadata_complete: bool
    similarity_flag: bool
    missing_metadata: list[str] = Field(default_factory=list)
    missing_sections: list[str] = Field(default_factory=list)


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
    recommendation: str
    status: str = "pending"
