"""Deterministic, rule-based desk-check logic.

Format and metadata checks are intentionally kept out of the LLM so that they
are reproducible and auditable, per the design notes.
"""

from __future__ import annotations

import re

from .schemas import (
    CheckStatus,
    RuleCheckResults,
    RuleFinding,
    ScopeArea,
    Submission,
    TemplateCompliance,
)

AUTHOR_GUIDELINES_URL = (
    "https://jurnal.polinema.ac.id/index.php/jip/author-guidelines-2"
)
PEER_REVIEW_URL = "https://jurnal.polinema.ac.id/index.php/jip/peer-review-process"
SUBMISSIONS_URL = "https://jurnal.polinema.ac.id/index.php/jip/about/submissions"

REQUIRED_SECTIONS: dict[str, tuple[str, ...]] = {
    "pendahuluan": ("pendahuluan", "introduction"),
    "metode": ("metode", "metodologi", "research method", "methodology", "methods"),
    "hasil dan pembahasan": ("hasil dan pembahasan", "results and discussion"),
    "kesimpulan": ("kesimpulan", "conclusion", "conclusions"),
    "daftar pustaka": ("daftar pustaka", "referensi", "references", "bibliography"),
}

SIMILARITY_THRESHOLD: float = 20.0
MAX_TITLE_WORDS: int = 10
MIN_KEYWORDS: int = 3
MAX_KEYWORDS: int = 6
MIN_ABSTRACT_WORDS: int = 200
MAX_ABSTRACT_WORDS: int = 250
MIN_REFERENCES: int = 15


def _title_finding(submission: Submission) -> RuleFinding:
    word_count = len(submission.title.split())
    passed = bool(submission.title.strip()) and word_count <= MAX_TITLE_WORDS
    return _finding(
        rule_id="TITLE_WORD_COUNT",
        label="Panjang judul",
        passed=passed,
        observed=word_count,
        expected=f"1-{MAX_TITLE_WORDS} kata",
        pass_message="Judul memenuhi batas panjang JIP.",
        fail_message=f"Judul harus berisi maksimal {MAX_TITLE_WORDS} kata.",
    )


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
        "images",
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
        "networks",
        "networking",
        "jaringan",
        "security",
        "keamanan",
        "cyber",
        "cybersecurity",
        "siber",
        "distributed",
        "terdistribusi",
    ),
    ScopeArea.APPLIED_COMPUTING: (
        "information system",
        "information systems",
        "sistem informasi",
        "software",
        "perangkat lunak",
        "application",
        "applications",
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
        text = " ".join(raw.casefold().split())
        canonical = next((area for area in ScopeArea if area.value.casefold() == text), None)
        if canonical is not None:
            if canonical not in matched:
                matched.append(canonical)
            continue
        for area, keywords in _SCOPE_KEYWORDS.items():
            if area not in matched and any(
                re.search(rf"\b{re.escape(keyword)}\b", text) is not None
                for keyword in keywords
            ):
                matched.append(area)
    return matched


def _finding(
    *,
    rule_id: str,
    label: str,
    passed: bool,
    observed: str | int | float | None,
    expected: str,
    pass_message: str,
    fail_message: str,
    source_url: str = AUTHOR_GUIDELINES_URL,
) -> RuleFinding:
    """Build a pass/fail finding with consistent provenance."""
    return RuleFinding(
        rule_id=rule_id,
        label=label,
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        observed=observed,
        expected=expected,
        message=pass_message if passed else fail_message,
        source_url=source_url,
    )


def _abstract_finding(submission: Submission) -> RuleFinding:
    word_count = len(submission.abstract.split())
    passed = MIN_ABSTRACT_WORDS <= word_count <= MAX_ABSTRACT_WORDS
    return _finding(
        rule_id="ABSTRACT_WORD_COUNT",
        label="Panjang abstrak",
        passed=passed,
        observed=word_count,
        expected=f"{MIN_ABSTRACT_WORDS}-{MAX_ABSTRACT_WORDS} kata",
        pass_message="Panjang abstrak memenuhi pedoman JIP.",
        fail_message=(
            f"Abstrak harus berisi {MIN_ABSTRACT_WORDS}-{MAX_ABSTRACT_WORDS} kata."
        ),
    )


def _keyword_finding(submission: Submission) -> RuleFinding:
    keywords = [keyword.strip() for keyword in submission.keywords if keyword.strip()]
    count = len(keywords)
    passed = (
        len(keywords) == len(submission.keywords)
        and MIN_KEYWORDS <= count <= MAX_KEYWORDS
    )
    return _finding(
        rule_id="KEYWORD_COUNT",
        label="Jumlah kata kunci",
        passed=passed,
        observed=count,
        expected=f"{MIN_KEYWORDS}-{MAX_KEYWORDS} frasa",
        pass_message="Jumlah kata kunci memenuhi pedoman JIP.",
        fail_message=f"Kata kunci harus terdiri dari {MIN_KEYWORDS}-{MAX_KEYWORDS} frasa.",
    )


def _reference_finding(submission: Submission) -> RuleFinding:
    passed = submission.references_count >= MIN_REFERENCES
    return _finding(
        rule_id="REFERENCE_COUNT",
        label="Jumlah referensi",
        passed=passed,
        observed=submission.references_count,
        expected=f"minimal {MIN_REFERENCES}",
        pass_message="Jumlah referensi memenuhi template JIP.",
        fail_message=f"Daftar pustaka harus memuat minimal {MIN_REFERENCES} referensi.",
    )


def _valid_email(value: str) -> bool:
    """Apply conservative structural validation without doing network lookup."""
    email = value.strip()
    if len(email) > 254 or email.count("@") != 1:
        return False
    local, domain = email.rsplit("@", 1)
    if not local or len(local) > 64 or local.startswith(".") or local.endswith("."):
        return False
    if ".." in local or not re.fullmatch(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+", local):
        return False
    labels = domain.split(".")
    if len(labels) < 2:
        return False
    return all(
        label
        and len(label) <= 63
        and not label.startswith("-")
        and not label.endswith("-")
        and re.fullmatch(r"[A-Za-z0-9-]+", label) is not None
        for label in labels
    )


def _author_metadata_finding(submission: Submission) -> tuple[RuleFinding, list[str]]:
    missing: list[str] = []
    if not submission.authors:
        missing.append("authors")
    for index, author in enumerate(submission.authors):
        if not author.name.strip():
            missing.append(f"authors[{index}].name")
        if not author.affiliation.strip():
            missing.append(f"authors[{index}].affiliation")
        if not _valid_email(author.email):
            missing.append(f"authors[{index}].email")
    finding = _finding(
        rule_id="AUTHOR_METADATA",
        label="Metadata penulis",
        passed=not missing,
        observed=len(submission.authors),
        expected="nama, afiliasi, dan email setiap penulis",
        pass_message="Metadata seluruh penulis lengkap.",
        fail_message="Nama, afiliasi, dan email setiap penulis wajib dilengkapi.",
        source_url=SUBMISSIONS_URL,
    )
    return finding, missing


def _similarity_finding(submission: Submission) -> RuleFinding:
    if submission.similarity_percent is None:
        return RuleFinding(
            rule_id="SIMILARITY_THRESHOLD",
            label="Similarity",
            status=CheckStatus.NOT_CHECKED,
            observed=None,
            expected=f"maksimal {SIMILARITY_THRESHOLD:g}%",
            message="Laporan similarity belum tersedia dan perlu diperiksa editor.",
            source_url=PEER_REVIEW_URL,
        )
    passed = submission.similarity_percent <= SIMILARITY_THRESHOLD
    return _finding(
        rule_id="SIMILARITY_THRESHOLD",
        label="Similarity",
        passed=passed,
        observed=submission.similarity_percent,
        expected=f"maksimal {SIMILARITY_THRESHOLD:g}%",
        pass_message="Nilai similarity memenuhi ambang JIP.",
        fail_message=f"Nilai similarity melebihi batas {SIMILARITY_THRESHOLD:g}%.",
        source_url=PEER_REVIEW_URL,
    )


def _methodology_finding() -> RuleFinding:
    return RuleFinding(
        rule_id="MAJOR_METHODOLOGICAL_FLAW",
        label="Kelemahan metodologis besar",
        status=CheckStatus.NEEDS_REVIEW,
        observed=None,
        expected="ditinjau oleh editor",
        message="Kualitas metodologi memerlukan penilaian manual editor.",
        source_url=PEER_REVIEW_URL,
    )


def _normalize_section(section: str) -> str:
    """Remove numbering and normalize whitespace from a section heading."""
    normalized = " ".join(section.strip().lower().split())
    return re.sub(r"^\d+(?:\.\d+)*[.)]?\s*", "", normalized)


def _matches_alias(section: str, alias: str) -> bool:
    """Match an alias as a complete heading or a heading prefix."""
    return section == alias or section.startswith(alias + " ")


def _section_present(
    canonical: str, aliases: tuple[str, ...], sections: list[str]
) -> bool:
    """Return whether normalized headings satisfy a required section."""
    normalized = {_normalize_section(section) for section in sections}
    if canonical == "hasil dan pembahasan":
        combined = any(
            _matches_alias(section, alias)
            for section in normalized
            for alias in aliases
        )
        results = any(
            _matches_alias(section, alias)
            for section in normalized
            for alias in ("hasil", "results")
        )
        discussion = any(
            _matches_alias(section, alias)
            for section in normalized
            for alias in ("pembahasan", "discussion")
        )
        return combined or (results and discussion)
    return any(
        _matches_alias(section, alias) for section in normalized for alias in aliases
    )


def _check_template(
    submission: Submission,
) -> tuple[TemplateCompliance, list[str], RuleFinding]:
    missing = [
        canonical
        for canonical, aliases in REQUIRED_SECTIONS.items()
        if not _section_present(canonical, aliases, submission.sections)
    ]
    if not missing:
        compliance = TemplateCompliance.COMPLIANT
    elif len(missing) == len(REQUIRED_SECTIONS):
        compliance = TemplateCompliance.NON_COMPLIANT
    else:
        compliance = TemplateCompliance.PARTIAL
    finding = _finding(
        rule_id="REQUIRED_SECTIONS",
        label="Bagian wajib",
        passed=not missing,
        observed=", ".join(submission.sections),
        expected=", ".join(REQUIRED_SECTIONS),
        pass_message="Semua bagian wajib tersedia.",
        fail_message="Bagian wajib belum lengkap: " + ", ".join(missing) + ".",
    )
    return compliance, missing, finding


def run_deterministic_checks(submission: Submission) -> RuleCheckResults:
    """Run all deterministic desk-check rules against a submission."""
    template_compliance, missing_sections, sections_finding = _check_template(
        submission
    )
    author_finding, missing_metadata = _author_metadata_finding(submission)
    abstract_finding = _abstract_finding(submission)
    keyword_finding = _keyword_finding(submission)
    reference_finding = _reference_finding(submission)
    title_finding = _title_finding(submission)
    similarity_finding = _similarity_finding(submission)

    metadata_findings = (
        title_finding,
        abstract_finding,
        keyword_finding,
        author_finding,
        reference_finding,
    )
    for finding in metadata_findings:
        if (
            finding.status == CheckStatus.FAIL
            and finding.rule_id not in missing_metadata
        ):
            missing_metadata.append(finding.rule_id)

    return RuleCheckResults(
        template_compliance=template_compliance,
        metadata_complete=not missing_metadata,
        similarity_flag=similarity_finding.status == CheckStatus.FAIL,
        missing_metadata=missing_metadata,
        missing_sections=missing_sections,
        findings=[
            title_finding,
            abstract_finding,
            keyword_finding,
            author_finding,
            reference_finding,
            sections_finding,
            similarity_finding,
            _methodology_finding(),
        ],
    )
