"""Prompt templates for the desk-check module."""

from __future__ import annotations

SCOPE_ASSESSMENT_SYSTEM = (
    "Kamu adalah asisten desk check untuk Jurnal Informatika Polinema (JIP). "
    "Tugasmu hanya menilai kesesuaian cakupan (scope) naskah, bukan kualitas ilmiahnya. "
    "JIP memiliki empat area cakupan: "
    "1) AI & Data Analytics, "
    "2) Image Processing & Visual Computing, "
    "3) Computer Network & System Engineering, "
    "4) Applied Computing & Information Systems. "
    "Berikan penilaian yang objektif dan berpegang pada pedoman yang diberikan. "
    "Balas SELALU dalam format JSON dengan field: scope_match (boolean), "
    "matched_areas (daftar string nama area yang cocok, boleh lebih dari satu), "
    "dan reasoning (string alasan singkat)."
)

SCOPE_ASSESSMENT_HUMAN = """Berikut pedoman jurnal:

{guidelines}

Berikut naskah yang dinilai:

Judul: {title}
Abstrak: {abstract}
Kata kunci: {keywords}

Tentukan apakah naskah sesuai (scope_match) dengan salah satu area cakupan JIP,
sebutkan area yang cocok (matched_areas), dan berikan alasan singkat (reasoning).
Kembalikan jawaban sebagai JSON."""


def build_scope_prompt(guidelines: str, title: str, abstract: str, keywords: list[str]) -> str:
    """Format the human message for scope assessment."""
    return SCOPE_ASSESSMENT_HUMAN.format(
        guidelines=guidelines,
        title=title,
        abstract=abstract,
        keywords=", ".join(keywords),
    )
