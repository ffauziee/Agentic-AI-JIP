"""Knowledge base loading and retrieval for the desk-check module.

Phase 1 uses a simple filesystem retriever that loads the (small, synthetic)
guideline documents in full. A semantic ``EmbeddingRetriever`` will replace it
later without changing the ``Retriever`` interface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ..config import settings


class Retriever(Protocol):
    """Minimal retrieval interface used by the agent nodes."""

    def retrieve(self, query: str) -> str:
        """Return guideline text relevant to ``query``."""
        ...


class SimpleRetriever:
    """Loads all guideline markdown files and returns them verbatim."""

    def __init__(self, directory: str | Path) -> None:
        """Load all guideline markdown files from ``directory``."""
        self._directory = Path(directory)
        self._text = self._load()

    def _load(self) -> str:
        chunks: list[str] = []
        for path in sorted(self._directory.glob("*.md")):
            chunks.append(f"## {path.stem}\n\n{path.read_text(encoding='utf-8')}")
        return "\n\n".join(chunks)

    def retrieve(self, query: str) -> str:
        """Return the full guideline corpus (small enough to fit context)."""
        return self._text


def get_retriever() -> Retriever:
    """Return the default retriever for the configured guidelines directory."""
    return SimpleRetriever(settings.guidelines_dir)
