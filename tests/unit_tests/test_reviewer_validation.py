import importlib.util

import pytest


def synthetic_work(**overrides):
    raw = {
        "id": "https://openalex.org/W123",
        "doi": "https://doi.org/10.1234/SYNTHETIC",
        "title": "Synthetic Publication",
        "publication_year": 2024,
        "authorships": [
            {
                "author": {
                    "id": "https://openalex.org/A123",
                    "display_name": "Synthetic Author",
                },
                "institutions": [
                    {
                        "id": "https://openalex.org/I1",
                        "display_name": "Synthetic Institute",
                    }
                ],
            }
        ],
        "abstract_inverted_index": {"Synthetic": [0], "abstract": [1]},
    }
    raw.update(overrides)
    return raw


def test_validate_publication_keeps_raw_evidence_and_unconfirmed_link():
    assert importlib.util.find_spec("agent.reviewer_matching.validation") is not None
    from agent.reviewer_matching.validation import validate_work

    raw = synthetic_work()
    result = validate_work(raw, "A123", registry_notes="Karya 2009 tampak tercampur")
    assert result.work_id == "W123"
    assert result.title == "Synthetic Publication"
    assert result.abstract == "Synthetic abstract"
    assert result.abstract_status == "available"
    assert result.doi == "10.1234/synthetic"
    assert result.doi_original == "https://doi.org/10.1234/SYNTHETIC"
    assert result.publication_year == 2024
    assert result.status == "needs_review"
    assert result.requested_author_id == "A123"
    assert result.author_ids == ["A123"]
    assert result.authorships == raw["authorships"]
    assert result.raw == raw
    assert "registry_cluster_contamination" in result.warnings


@pytest.mark.parametrize(
    "index",
    [
        None,
        {},
        [],
        {"word": "0"},
        {"word": [-1]},
        {"word": [True]},
        {"word": [0.1]},
        {"word": [0, 0]},
        {"first": [0], "second": [0]},
        {"word": [1]},
        {"word": [0, 2]},
        {"word": [1000000000]},
        {"word": []},
        {"": [0]},
    ],
)
def test_missing_or_malformed_abstract_remains_null_title_only(index):
    from agent.reviewer_matching.validation import validate_work

    result = validate_work(synthetic_work(abstract_inverted_index=index), "A123")
    assert result.abstract is None
    assert result.abstract_status == "title_only"
    assert "missing_abstract" in result.warnings
    if index not in (None, {}):
        assert "malformed_abstract_index" in result.warnings
    assert result.status == "needs_review"


@pytest.mark.parametrize(
    "overrides,warning",
    [
        ({"title": None}, "missing_title"),
        ({"title": " "}, "missing_title"),
        ({"title": 3}, "missing_title"),
        ({"authorships": None}, "requested_author_absent"),
        (
            {"authorships": [{"author": {"id": "https://openalex.org/A999"}}]},
            "requested_author_absent",
        ),
        ({"id": "W12oops"}, "invalid_work_id"),
        ({"id": None}, "invalid_work_id"),
    ],
)
def test_invalid_title_author_or_work_id_is_excluded(overrides, warning):
    from agent.reviewer_matching.validation import validate_work

    result = validate_work(synthetic_work(**overrides), "A123")
    assert result.status == "excluded"
    assert warning in result.warnings


@pytest.mark.parametrize(
    "raw",
    [
        None,
        [],
        "synthetic broken record",
        4,
        {},
        {
            "id": "https://openalex.org/W123",
            "authorships": [None, {}, {"author": []}, {"author": {"id": "Awrong"}}],
            "publication_year": "not a year",
            "doi": 5,
        },
    ],
)
def test_malformed_records_do_not_abort_validation(raw):
    from agent.reviewer_matching.validation import validate_work

    result = validate_work(raw, "A123")
    assert result.status == "excluded"
    assert result.raw == raw
    assert result.abstract is None


@pytest.mark.parametrize(
    "source,normalized",
    [
        ("10.1234/ABC", "10.1234/abc"),
        ("https://doi.org/10.1234/ABC", "10.1234/abc"),
        ("http://doi.org/10.1234/ABC", "10.1234/abc"),
        ("10.1234/ABC?secret=x", None),
        ("not-doi", None),
        ("https://evil.example/10.1234/ABC", None),
        (None, None),
    ],
)
def test_doi_normalization_preserves_source_and_avoids_repair(source, normalized):
    from agent.reviewer_matching.validation import validate_work

    result = validate_work(synthetic_work(doi=source), "A123")
    assert result.doi == normalized
    assert result.doi_original == source


@pytest.mark.parametrize(
    "source,expected",
    [
        ("W00123", "W00123"),
        ("https://openalex.org/W123", "W123"),
        (" W123", None),
        ("W123\n", None),
        ("https://openalex.org/W123?x=1", None),
        ("http://openalex.org/W123", None),
        ("w123", None),
        ("W12oops", None),
    ],
)
def test_shared_work_identifier_preserves_literal_contract(source, expected):
    from agent.reviewer_matching import schemas

    assert callable(getattr(schemas, "work_id", None))
    if expected is None:
        with pytest.raises(ValueError, match="^Invalid OpenAlex work identifier$"):
            schemas.work_id(source)
    else:
        assert schemas.work_id(source) == expected


@pytest.mark.parametrize("source", [None, 123, True, [], {}, b"W123"])
def test_nonstring_work_identifier_stays_excluded_without_abort(source):
    from agent.reviewer_matching.validation import validate_work

    result = validate_work(synthetic_work(id=source), "A123")
    assert result.work_id is None
    assert result.status == "excluded"
    assert result.warnings == ["invalid_work_id"]
    assert result.raw["id"] == source
