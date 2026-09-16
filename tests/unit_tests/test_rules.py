"""Unit tests for the deterministic desk-check rules."""

from __future__ import annotations

from agent.rules import normalize_scope_areas, run_deterministic_checks
from agent.schemas import Author, ScopeArea, Submission, TemplateCompliance


def _submission(**overrides: object) -> Submission:
    defaults: dict[str, object] = {
        "submission_id": "t1",
        "title": "Judul Penelitian",
        "abstract": " ".join(["kata"] * 120),
        "keywords": ["satu", "dua", "tiga"],
        "authors": [Author(name="Budi", affiliation="Polinema")],
        "sections": ["Pendahuluan", "Metode", "Hasil", "Kesimpulan", "Daftar Pustaka"],
        "references_count": 10,
        "similarity_percent": 10.0,
    }
    defaults.update(overrides)
    return Submission(**defaults)  # type: ignore[arg-type]


def test_compliant_submission_passes() -> None:
    result = run_deterministic_checks(_submission())
    assert result.template_compliance == TemplateCompliance.COMPLIANT
    assert result.metadata_complete is True
    assert result.similarity_flag is False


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
    assert "keywords" in result.missing_metadata
    assert "references" in result.missing_metadata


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
