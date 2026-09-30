import importlib.util

import pytest

HEADER = "| No. SK | Nama pada SK | Afiliasi pada SK | SINTA | Scopus Author ID | ORCID | OpenAlex | Status | Bukti dan catatan | Diperiksa pada |"
SEPARATOR = "| -----: | --- | --- | --- | --- | --- | --- | --- | --- | --- |"


def registry_text():
    rows = []
    for n in range(12, 37):
        oa = (
            "-"
            if n == 12
            else f"[A{5000000000 + n}](https://openalex.org/A{5000000000 + n})"
        )
        rows.append(
            f"| {n} | Synthetic Reviewer {n} | Historical affiliation | - | - | - | {oa} | `verified_public` | historical notes; tercampur | 2026-09-26 |"
        )
    return (
        "| Status | Arti |\n| --- | --- |\n| `probable` | unrelated |\n\n"
        + HEADER
        + "\n"
        + SEPARATOR
        + "\n"
        + "\n".join(rows)
    )


def test_load_exact_ten_column_registry_without_promoting_public_identity(tmp_path):
    assert importlib.util.find_spec("agent.reviewer_matching.registry") is not None
    from agent.reviewer_matching.registry import load_registry

    path = tmp_path / "synthetic-registry.md"
    path.write_text(registry_text(), encoding="utf-8")
    reviewers = load_registry(path)
    assert len(reviewers) == len({r.no_sk for r in reviewers}) == 25
    assert sum(r.openalex_id is not None for r in reviewers) == 24
    assert reviewers[0].openalex_id is None
    assert reviewers[1].openalex_id == "A5000000013"
    assert (
        reviewers[1].openalex_source
        == "[A5000000013](https://openalex.org/A5000000013)"
    )
    assert reviewers[1].affiliation == "Historical affiliation"
    assert reviewers[1].notes == "historical notes; tercampur"
    assert reviewers[1].registry_status == "verified_public"
    assert reviewers[1].identity_status == "needs_review"


@pytest.mark.parametrize(
    "bad",
    [
        " A123",
        "A123 ",
        "a123",
        "A１２３",
        "http://openalex.org/A123",
        "https://openalex.org/A123/",
        "https://openalex.org/A123?x=1",
        "A12oops",
    ],
)
def test_model_rejects_invalid_literal_author_ids(bad):
    from agent.reviewer_matching.schemas import Reviewer

    with pytest.raises(ValueError, match="identifier"):
        Reviewer(
            no_sk=1,
            name="Synthetic",
            affiliation="Old",
            sinta="-",
            scopus="-",
            orcid="-",
            openalex_source=bad,
            openalex_id=bad,
            registry_status="verified_public",
            notes="",
            checked_on="2026-09-26",
        )


@pytest.mark.parametrize(
    "mutation", ["duplicate", "bad_link", "missing_cell", "wrong_header"]
)
def test_registry_rejects_malformed_table(tmp_path, mutation):
    from agent.reviewer_matching.registry import load_registry

    text = registry_text()
    if mutation == "duplicate":
        text += "\n" + text.splitlines()[-1]
    elif mutation == "bad_link":
        text = text.replace(
            "https://openalex.org/A5000000013", "https://openalex.org/A5000000014"
        )
    elif mutation == "missing_cell":
        text = text.replace("| 13 |", "|")
    else:
        text = text.replace("No. SK", "No SK")
    path = tmp_path / "synthetic.md"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_registry(path)
