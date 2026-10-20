"""Unit tests for the deterministic desk-check rules."""

from __future__ import annotations

import pytest

from agent.desk_check.rules import normalize_scope_areas, run_deterministic_checks
from agent.desk_check.schemas import (
    Author,
    RuleCheckResults,
    RuleFinding,
    ScopeArea,
    Submission,
    TemplateCompliance,
)


def _submission(**overrides: object) -> Submission:
    defaults: dict[str, object] = {
        "submission_id": "t1",
        "title": "Judul Penelitian",
        "abstract": " ".join(["kata"] * 220),
        "keywords": ["satu", "dua", "tiga"],
        "authors": [
            Author(name="Budi", affiliation="Polinema", email="budi@polinema.ac.id")
        ],
        "sections": [
            "Pendahuluan",
            "Metode",
            "Hasil dan Pembahasan",
            "Kesimpulan",
            "Daftar Pustaka",
        ],
        "references_count": 15,
        "similarity_percent": 10.0,
    }
    defaults.update(overrides)
    return Submission(**defaults)  # type: ignore[arg-type]


def _finding(result: RuleCheckResults, rule_id: str) -> RuleFinding:
    return next(finding for finding in result.findings if finding.rule_id == rule_id)


def test_compliant_submission_passes() -> None:
    result = run_deterministic_checks(_submission())
    assert result.template_compliance == TemplateCompliance.COMPLIANT
    assert result.metadata_complete is True
    assert result.similarity_flag is False


def test_title_word_limit_is_ten() -> None:
    passing = run_deterministic_checks(
        _submission(
            title="satu dua tiga empat lima enam tujuh delapan sembilan sepuluh"
        )
    )
    failing = run_deterministic_checks(
        _submission(
            title="satu dua tiga empat lima enam tujuh delapan sembilan sepuluh sebelas"
        )
    )

    assert _finding(passing, "TITLE_WORD_COUNT").status == "pass"
    assert _finding(failing, "TITLE_WORD_COUNT").status == "fail"


def test_abstract_must_contain_200_to_250_words() -> None:
    below = run_deterministic_checks(_submission(abstract=" ".join(["kata"] * 199)))
    lower = run_deterministic_checks(_submission(abstract=" ".join(["kata"] * 200)))
    upper = run_deterministic_checks(_submission(abstract=" ".join(["kata"] * 250)))
    above = run_deterministic_checks(_submission(abstract=" ".join(["kata"] * 251)))

    assert _finding(below, "ABSTRACT_WORD_COUNT").status == "fail"
    assert _finding(lower, "ABSTRACT_WORD_COUNT").status == "pass"
    assert _finding(upper, "ABSTRACT_WORD_COUNT").status == "pass"
    assert _finding(above, "ABSTRACT_WORD_COUNT").status == "fail"


def test_keyword_count_must_be_between_three_and_six() -> None:
    below = run_deterministic_checks(_submission(keywords=["satu", "dua"]))
    lower = run_deterministic_checks(_submission(keywords=["satu", "dua", "tiga"]))
    upper = run_deterministic_checks(
        _submission(keywords=["satu", "dua", "tiga", "empat", "lima", "enam"])
    )
    above = run_deterministic_checks(
        _submission(keywords=["satu", "dua", "tiga", "empat", "lima", "enam", "tujuh"])
    )

    assert _finding(below, "KEYWORD_COUNT").status == "fail"
    assert _finding(lower, "KEYWORD_COUNT").status == "pass"
    assert _finding(upper, "KEYWORD_COUNT").status == "pass"
    assert _finding(above, "KEYWORD_COUNT").status == "fail"


def test_reference_count_must_be_at_least_fifteen() -> None:
    below = run_deterministic_checks(_submission(references_count=14))
    boundary = run_deterministic_checks(_submission(references_count=15))

    assert _finding(below, "REFERENCE_COUNT").status == "fail"
    assert _finding(boundary, "REFERENCE_COUNT").status == "pass"


def test_author_metadata_requires_name_affiliation_and_email() -> None:
    complete = run_deterministic_checks(
        _submission(
            authors=[
                Author(name="Budi", affiliation="Polinema", email="budi@polinema.ac.id")
            ]
        )
    )
    incomplete = run_deterministic_checks(
        _submission(authors=[Author(name="Budi", affiliation="", email="")])
    )

    assert _finding(complete, "AUTHOR_METADATA").status == "pass"
    assert _finding(incomplete, "AUTHOR_METADATA").status == "fail"
    assert "authors[0].affiliation" in incomplete.missing_metadata
    assert "authors[0].email" in incomplete.missing_metadata


def test_similarity_boundaries_and_missing_report() -> None:
    boundary = run_deterministic_checks(_submission(similarity_percent=20.0))
    above = run_deterministic_checks(_submission(similarity_percent=20.01))
    missing = run_deterministic_checks(_submission(similarity_percent=None))

    assert _finding(boundary, "SIMILARITY_THRESHOLD").status == "pass"
    assert _finding(above, "SIMILARITY_THRESHOLD").status == "fail"
    assert _finding(missing, "SIMILARITY_THRESHOLD").status == "not_checked"
    assert missing.similarity_flag is False


def test_methodological_quality_requires_editor_review() -> None:
    result = run_deterministic_checks(_submission())

    assert _finding(result, "MAJOR_METHODOLOGICAL_FLAW").status == "needs_review"


def test_required_sections_accept_indonesian_and_english_variants() -> None:
    result = run_deterministic_checks(
        _submission(
            sections=[
                "Introduction",
                "Research Method",
                "Results and Discussion",
                "Conclusion",
                "References",
            ]
        )
    )

    assert result.template_compliance == TemplateCompliance.COMPLIANT
    assert _finding(result, "REQUIRED_SECTIONS").status == "pass"


def test_required_sections_accept_numbered_and_expanded_headings() -> None:
    result = run_deterministic_checks(
        _submission(
            sections=[
                "1. Pendahuluan",
                "2. Metode Penelitian",
                "3. Hasil dan Pembahasan",
                "4. Kesimpulan dan Saran",
                "5. Daftar Pustaka",
            ]
        )
    )

    assert result.template_compliance == TemplateCompliance.COMPLIANT


def test_results_and_discussion_may_be_combined_or_separate() -> None:
    combined = run_deterministic_checks(
        _submission(
            sections=[
                "Pendahuluan",
                "Metode",
                "Hasil dan Pembahasan",
                "Kesimpulan",
                "Daftar Pustaka",
            ]
        )
    )
    separate = run_deterministic_checks(
        _submission(
            sections=[
                "Pendahuluan",
                "Metode",
                "Hasil",
                "Pembahasan",
                "Kesimpulan",
                "Daftar Pustaka",
            ]
        )
    )
    only_results = run_deterministic_checks(
        _submission(
            sections=["Pendahuluan", "Metode", "Hasil", "Kesimpulan", "Daftar Pustaka"]
        )
    )
    only_discussion = run_deterministic_checks(
        _submission(
            sections=[
                "Pendahuluan",
                "Metode",
                "Pembahasan",
                "Kesimpulan",
                "Daftar Pustaka",
            ]
        )
    )

    assert combined.template_compliance == TemplateCompliance.COMPLIANT
    assert separate.template_compliance == TemplateCompliance.COMPLIANT
    assert "hasil dan pembahasan" in only_results.missing_sections
    assert "hasil dan pembahasan" in only_discussion.missing_sections


def test_blank_keywords_and_malformed_email_fail() -> None:
    result = run_deterministic_checks(
        _submission(
            keywords=["valid", " ", ""],
            authors=[Author(name="Budi", affiliation="Polinema", email="@")],
        )
    )

    assert _finding(result, "KEYWORD_COUNT").status == "fail"
    assert _finding(result, "AUTHOR_METADATA").status == "fail"
    assert "authors[0].email" in result.missing_metadata


def test_structurally_invalid_email_addresses_fail() -> None:
    malformed = [
        "a@b..com",
        "a@b.com.",
        "a..b@c.com",
        "a@-b.com",
        "a@b-.com",
    ]

    for email in malformed:
        result = run_deterministic_checks(
            _submission(
                authors=[Author(name="Budi", affiliation="Polinema", email=email)]
            )
        )
        assert _finding(result, "AUTHOR_METADATA").status == "fail", email
        assert "authors[0].email" in result.missing_metadata


def test_internal_domain_hyphen_is_valid() -> None:
    result = run_deterministic_checks(
        _submission(
            authors=[
                Author(
                    name="Budi",
                    affiliation="Polinema",
                    email="budi@my-domain.example",
                )
            ]
        )
    )

    assert _finding(result, "AUTHOR_METADATA").status == "pass"


def test_missing_section_is_partial() -> None:
    result = run_deterministic_checks(
        _submission(sections=["Pendahuluan", "Metode", "Hasil"])
    )
    assert result.template_compliance == TemplateCompliance.PARTIAL
    assert "kesimpulan" in result.missing_sections


def test_no_sections_is_non_compliant() -> None:
    result = run_deterministic_checks(_submission(sections=[]))
    assert result.template_compliance == TemplateCompliance.NON_COMPLIANT


def test_similarity_above_threshold_flags() -> None:
    result = run_deterministic_checks(_submission(similarity_percent=25.0))
    assert result.similarity_flag is True


def test_incomplete_metadata_detected() -> None:
    result = run_deterministic_checks(
        _submission(keywords=["satu"], references_count=2)
    )
    assert result.metadata_complete is False
    assert "KEYWORD_COUNT" in result.missing_metadata
    assert "REFERENCE_COUNT" in result.missing_metadata


def test_normalize_scope_areas_maps_free_text() -> None:
    areas = normalize_scope_areas(
        ["Deep Learning", "CNN", "Computer Network", "label tak dikenal"]
    )
    assert areas == [
        ScopeArea.AI_DATA_ANALYTICS,
        ScopeArea.IMAGE_PROCESSING,
        ScopeArea.NETWORK_ENGINEERING,
    ]


def test_normalize_scope_areas_empty() -> None:
    assert normalize_scope_areas([]) == []


@pytest.mark.parametrize("label", ["Blockchain", "Training", "Revision", "Databases"])
def test_normalize_scope_areas_does_not_match_keyword_fragments(label: str) -> None:
    assert normalize_scope_areas([label]) == []


@pytest.mark.parametrize("area", list(ScopeArea))
def test_normalize_scope_areas_preserves_canonical_labels(area: ScopeArea) -> None:
    assert normalize_scope_areas([f"  {area.value.upper()}  "]) == [area]


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("AI-assisted image processing", [ScopeArea.AI_DATA_ANALYTICS, ScopeArea.IMAGE_PROCESSING]),
        ("MACHINE   LEARNING", [ScopeArea.AI_DATA_ANALYTICS]),
        ("Computer Networks", [ScopeArea.NETWORK_ENGINEERING]),
        ("Computer Networking", [ScopeArea.NETWORK_ENGINEERING]),
        ("Cybersecurity", [ScopeArea.NETWORK_ENGINEERING]),
        ("Design of Information Systems", [ScopeArea.APPLIED_COMPUTING]),
        ("Software Applications", [ScopeArea.APPLIED_COMPUTING]),
        ("Medical Images", [ScopeArea.IMAGE_PROCESSING]),
        ("Supply Chain Management", [ScopeArea.APPLIED_COMPUTING]),
    ],
)
def test_normalize_scope_areas_matches_words_and_phrases(
    label: str, expected: list[ScopeArea]
) -> None:
    assert normalize_scope_areas([label]) == expected


def test_normalize_scope_areas_preserves_first_match_order_without_duplicates() -> None:
    assert normalize_scope_areas(
        ["Computer Networks", "AI", "CNN", "Artificial Intelligence", "Image Processing"]
    ) == [
        ScopeArea.NETWORK_ENGINEERING,
        ScopeArea.AI_DATA_ANALYTICS,
        ScopeArea.IMAGE_PROCESSING,
    ]
