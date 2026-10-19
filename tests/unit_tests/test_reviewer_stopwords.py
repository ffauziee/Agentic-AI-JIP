"""Cover bilingual function-word filtering without live data or model calls."""

import hashlib

import pytest

from agent.reviewer_matching.baseline import generate_report, tokenize, vectors
from agent.reviewer_matching.stopwords import (
    PROTECTED_WORDS,
    STOP_WORDS,
    load_stop_words,
)
from tests.unit_tests.test_reviewer_baseline import add_works, submission


def test_protected_words_are_not_filtered():
    assert not (PROTECTED_WORDS & STOP_WORDS)


@pytest.mark.parametrize("payload", ['null', '{}', '[null]', '[1]', '[""]'])
def test_invalid_local_lists_are_rejected(tmp_path, payload):
    path = tmp_path / "invalid.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid stop-word list"):
        load_stop_words(path)


def test_loader_casefolds_and_protects_tokens(tmp_path):
    path = tmp_path / "synthetic.json"
    path.write_text('["AND", "tidak", "AI", "WITH"]', encoding="utf-8")
    assert load_stop_words(path) == frozenset({"and", "with"})


@pytest.mark.parametrize("text", [
    "AND the FOR this WITH of to a an in on at by from",
    "dan yang dengan untuk di ke dari pada ini itu oleh sebagai",
])
def test_function_words_do_not_produce_tokens(text):
    assert tokenize(text) == []


def test_technical_tokens_numbers_and_negation_are_retained():
    assert tokenize("CNN neural NETWORK AI TI IT 5G 2026 café not no tanpa tidak") == [
        "cnn", "neural", "network", "ai", "ti", "it", "5g", "2026", "café",
        "not", "no", "tanpa", "tidak",
    ]


def test_filter_matches_whole_tokens_not_substrings():
    assert tokenize("and android band dan data") == ["android", "band", "data"]


def test_function_words_never_enter_document_idf():
    idf, fitted = vectors({"W1": "the image and vision", "W2": "dan jaringan dengan routing"})
    assert set(idf) == {"image", "vision", "jaringan", "routing"}
    assert set(fitted["W1"]) == {"image", "vision"}


def test_function_word_padding_does_not_change_cosine_or_matched_terms(tmp_path):
    database = tmp_path / "SYNTHETIC-stopwords.sqlite3"
    add_works(database, 24, [("W1", "the vision and image with ini")])
    add_works(database, 25, [("W2", "routing network untuk jaringan")])
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    plain = generate_report(database, submission("vision image"))
    padded = generate_report(database, submission("the vision and image with ini dan yang"))
    assert plain["candidates"] == padded["candidates"]
    assert plain["candidates"][0]["score"] == pytest.approx(1.0)
    assert plain["candidates"][0]["evidence"][0]["matched_terms"] == ["image", "vision"]
    assert plain["candidates"][1]["status"] == "no_lexical_match"
    assert plain["method"]["stop_words"] == "stopwords_iso_en_id_protected_v1"
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before


def test_stop_word_only_query_has_no_lexical_match(tmp_path):
    database = tmp_path / "SYNTHETIC-only-stopwords.sqlite3"
    add_works(database, 24, [("W1", "the vision and image")])
    report = generate_report(database, submission("and the dan yang"))
    assert report["status"] == "no_lexical_match"
    assert report["candidates"][0]["score"] == 0.0
    assert report["candidates"][0]["evidence"][0]["matched_terms"] == []


def test_stop_word_only_document_retains_ownership_but_has_zero_vector(tmp_path):
    database = tmp_path / "SYNTHETIC-empty-vector.sqlite3"
    add_works(database, 24, [("W1", "and the dan yang")])
    report = generate_report(database, submission("vision"))
    assert report["counts"]["unique_documents"] == 1
    assert report["counts"]["eligible_links"] == 1
    assert report["status"] == "no_lexical_match"
    assert report["candidates"][0]["score"] == 0.0
