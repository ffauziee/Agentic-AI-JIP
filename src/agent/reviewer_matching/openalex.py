"""Fetch public OpenAlex works independently of graph or model providers."""

import json
import math
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from agent.reviewer_matching.schemas import FetchBatch, author_id

Transport = Callable[[str, float], dict[str, Any]]


class FetchError(RuntimeError):
    """Report fetch failure without exposing URLs, queries, or credentials."""


def http_json(url: str, timeout: float) -> dict[str, Any]:
    """Read JSON through a bounded HTTP request and close the response."""
    request = Request(url, headers={"User-Agent": "JIP-Publication-Evidence/1.0"})
    with urlopen(request, timeout=timeout) as response:
        data: Any = json.load(response)
    if not isinstance(data, dict):
        raise ValueError("Invalid OpenAlex response")
    return data


class OpenAlexClient:
    """Collect cursor pages without publishing request queries or secrets."""

    def __init__(
        self,
        *,
        transport: Transport = http_json,
        per_page: int = 100,
        timeout: float = 30,
        retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Set bounded request options and injectable transport and backoff."""
        if (
            not 1 <= per_page <= 200
            or not math.isfinite(timeout)
            or timeout <= 0
            or not 0 <= retries <= 5
        ):
            raise ValueError("Invalid OpenAlex request options")
        self.transport = transport
        self.per_page = per_page
        self.timeout = timeout
        self.retries = retries
        self.sleep = sleep

    def _request(self, params: dict[str, str]) -> dict[str, Any]:
        key = os.environ.get("OPENALEX_API_KEY")
        if key:
            params["api_key"] = key
        url = "https://api.openalex.org/works?" + urlencode(params)
        for attempt in range(self.retries + 1):
            try:
                return self.transport(url, self.timeout)
            except HTTPError as exc:
                transient = exc.code == 429 or 500 <= exc.code < 600
                exc.close()
                if not transient or attempt == self.retries:
                    raise FetchError("OpenAlex HTTP request failed") from None
            except (URLError, OSError):
                if attempt == self.retries:
                    raise FetchError("OpenAlex network request failed") from None
            except (ValueError, TypeError):
                raise FetchError("Invalid OpenAlex JSON response") from None
            self.sleep(float(2**attempt))
        raise FetchError("OpenAlex request failed")

    def fetch(self, value: str, *, max_pages: int | None = None) -> FetchBatch:
        """Collect works with UTC provenance or fail without a partial batch."""
        entity = author_id(value)
        if max_pages is not None and (type(max_pages) is not int or max_pages < 1):
            raise ValueError("max_pages must be a positive integer")
        cursor: str | None = "*"
        seen: set[str] = set()
        works: list[Any] = []
        pages = 0
        count: int | None = None
        while cursor:
            if cursor in seen:
                raise FetchError("Repeated OpenAlex cursor")
            seen.add(cursor)
            data = self._request(
                {
                    "filter": f"authorships.author.id:{entity}",
                    "per_page": str(self.per_page),
                    "cursor": cursor,
                }
            )
            meta = data.get("meta")
            results = data.get("results")
            if not isinstance(meta, dict) or not isinstance(results, list):
                raise FetchError("Malformed OpenAlex page")
            if "next_cursor" not in meta:
                raise FetchError("Missing OpenAlex cursor metadata")
            total = meta.get("count")
            next_cursor = meta.get("next_cursor")
            if (
                type(total) is not int
                or total < 0
                or (next_cursor is not None and not isinstance(next_cursor, str))
            ):
                raise FetchError("Malformed OpenAlex pagination")
            if count is not None and count != total:
                raise FetchError("OpenAlex count changed during pagination")
            if not results and next_cursor:
                raise FetchError("Empty nonterminal OpenAlex page")
            count = total
            if len(works) + len(results) > count:
                raise FetchError("Incomplete OpenAlex response")
            works.extend(results)
            cursor = next_cursor or None
            pages += 1
            if max_pages is not None and pages >= max_pages and cursor:
                break
        truncated = bool(cursor)
        if (
            count is None
            or len(works) > count
            or (not truncated and len(works) != count)
        ):
            raise FetchError("Incomplete OpenAlex response")
        return FetchBatch(
            author_id=entity,
            works=works,
            expected_count=count,
            fetched_count=len(works),
            pages=pages,
            complete=not truncated,
            truncated=truncated,
            fetched_at=datetime.now(UTC),
        )
