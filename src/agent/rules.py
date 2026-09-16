"""Deterministic, rule-based desk-check logic.

Format and metadata checks are intentionally kept out of the LLM so that they
are reproducible and auditable, per the design notes.
"""

from __future__ import annotations

from .schemas import RuleCheckResults, ScopeArea, Submission, TemplateCompliance

REQUIRED_SECTIONS: tuple[str, ...] = (
    "pendahuluan",
    "metode",
    "hasil",
    "kesimpulan",
    "daftar pustaka",
)

SIMILARITY_THRESHOLD: float = 20.0
MIN_KEYWORDS: int = 3
MIN_ABSTRACT_WORDS: int = 100
MIN_REFERENCES: int = 5

_SCOPE_KEYWORDS: dict[ScopeArea, tuple[str, ...]] = {
    ScopeArea.AI_DATA_ANALYTICS: (
        "ai",
        "artificial intelligence",
        "machine learning",
        "deep learning",
        "data",
        "analytics",
        "kecerdasan buatan",
        "pembelajaran mesin",
        "data mining",
        "neural",
    ),
    ScopeArea.IMAGE_PROCESSING: (
        "image",
        "citra",
        "vision",
        "visual",
        "cnn",
        "convolutional",
        "pengolahan citra",
        "grafika",
    ),
    ScopeArea.NETWORK_ENGINEERING: (
        "network",
        "jaringan",
        "security",
        "keamanan",
        "cyber",
        "siber",
        "distributed",
        "terdistribusi",
    ),
    ScopeArea.APPLIED_COMPUTING: (
        "information system",
        "sistem informasi",
        "software",
        "perangkat lunak",
        "application",
        "aplikasi",
        "applied",
        "komputasi terapan",
        "management",
        "manajemen",
    ),
}


def normalize_scope_areas(raw_areas: list[str]) -> list[ScopeArea]:
    """Map free-text area labels from the LLM to canonical JIP scope areas."""
    matched: list[ScopeArea] = []
    for raw in raw_areas:
        text = raw.lower()
        for area, keywords in _SCOPE_KEYWORDS.items():
            if area not in matched and any(kw in text for kw in keywords):
                matched.append(area)
    return matched


def _section_present(required: str, sections: list[str]) -> bool:
    """Return whether a required section appears among the manuscript sections."""
    normalized = [s.strip().lower() for s in sections]
    for section in normalized:
        if required in section or section in required:
            return True
    return False


def _check_template(submission: Submission) -> tuple[TemplateCompliance, list[str]]:
    missing = [s for s in REQUIRED_SECTIONS if not _section_present(s, submission.sections)]
    if not missing:
        return TemplateCompliance.COMPLIANT, []
    if len(missing) == len(REQUIRED_SECTIONS):
        return TemplateCompliance.NON_COMPLIANT, missing
    return TemplateCompliance.PARTIAL, missing


def _check_metadata(submission: Submission) -> tuple[bool, list[str]]:
    missing: list[str] = []
    if not submission.title.strip():
        missing.append("title")
    if not submission.abstract.strip():
        missing.append("abstract")
    if len(submission.abstract.split()) < MIN_ABSTRACT_WORDS:
        missing.append("abstract_too_short")
    if len(submission.keywords) < MIN_KEYWORDS:
        missing.append("keywords")
    if not submission.authors:
        missing.append("authors")
    if submission.references_count < MIN_REFERENCES:
        missing.append("references")
    return not missing, missing


def run_deterministic_checks(submission: Submission) -> RuleCheckResults:
    """Run all deterministic desk-check rules against a submission."""
    template_compliance, missing_sections = _check_template(submission)
    metadata_complete, missing_metadata = _check_metadata(submission)
    return RuleCheckResults(
        template_compliance=template_compliance,
        metadata_complete=metadata_complete,
        similarity_flag=submission.similarity_percent > SIMILARITY_THRESHOLD,
        missing_metadata=missing_metadata,
        missing_sections=missing_sections,
    )
