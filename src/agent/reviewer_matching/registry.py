"""Load the explicit ten-column SK registry, preserving source evidence."""

import re
from pathlib import Path

from agent.reviewer_matching.schemas import Reviewer, author_id

HEADER = [
    "No. SK",
    "Nama pada SK",
    "Afiliasi pada SK",
    "SINTA",
    "Scopus Author ID",
    "ORCID",
    "OpenAlex",
    "Status",
    "Bukti dan catatan",
    "Diperiksa pada",
]


def load_registry(path: Path) -> list[Reviewer]:
    """Read all rows from the exact registry table and reject duplicates."""
    reviewers: list[Reviewer] = []
    active = False
    seen: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            if active and reviewers:
                break
            continue
        cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]]
        if cells == HEADER:
            if active:
                raise ValueError("Duplicate registry table")
            active = True
            continue
        if not active or all(re.fullmatch(r":?-+:?", cell) for cell in cells):
            continue
        if len(cells) != 10 or not cells[0].isdigit():
            raise ValueError("Malformed registry row")
        no_sk = int(cells[0])
        if no_sk in seen:
            raise ValueError("Duplicate reviewer number")
        seen.add(no_sk)
        source = cells[6]
        identifier = None
        if source != "-":
            link = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", source)
            if link:
                identifier = author_id(link[2])
                if author_id(link[1]) != identifier:
                    raise ValueError("Mismatched OpenAlex link")
            else:
                identifier = author_id(source)
        reviewers.append(
            Reviewer(
                no_sk=no_sk,
                name=cells[1],
                affiliation=cells[2],
                sinta=cells[3],
                scopus=cells[4],
                orcid=cells[5],
                openalex_source=source,
                openalex_id=identifier,
                registry_status=cells[7].strip("`"),
                notes=cells[8],
                checked_on=cells[9],
            )
        )
    if not active or not reviewers:
        raise ValueError("Registry table missing or empty")
    return reviewers
