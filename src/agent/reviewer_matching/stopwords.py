"""Load pinned bilingual stop words for lexical matching, never embeddings."""

import json
from pathlib import Path

STOP_WORDS_VERSION = "stopwords_iso_en_id_protected_v1"
_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "stopwords"

# Preserve negation and ambiguous technical abbreviations explicitly.
PROTECTED_WORDS = frozenset(
    "ai ti it cnn nlp iot ml dl cv not no nor never without cannot "
    "tidak bukan belum jangan tanpa tak".split()
)


def load_stop_words(path: Path) -> frozenset[str]:
    """Reject malformed lists rather than silently changing ranking."""
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not all(
        isinstance(value, str) and value.strip() for value in values
    ):
        raise ValueError(f"Invalid stop-word list: {path.name}")
    return frozenset(value.strip().casefold() for value in values) - PROTECTED_WORDS


ENGLISH_STOP_WORDS = load_stop_words(_DATA_DIR / "stopwords-en.json")
INDONESIAN_STOP_WORDS = load_stop_words(_DATA_DIR / "stopwords-id.json")
STOP_WORDS = ENGLISH_STOP_WORDS | INDONESIAN_STOP_WORDS
