import importlib.util
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import pytest


def test_cursor_pagination_returns_complete_batch_with_utc_provenance(monkeypatch):
    assert importlib.util.find_spec("agent.reviewer_matching.openalex") is not None
    from agent.reviewer_matching.openalex import OpenAlexClient

    monkeypatch.setenv("OPENALEX_API_KEY", "SYNTHETIC-SECRET")
    requests = []

    def transport(url, timeout):
        requests.append((parse_qs(urlsplit(url).query), timeout))
        cursor = requests[-1][0]["cursor"][0]
        return {
            "meta": {"count": 2, "next_cursor": "second" if cursor == "*" else None},
            "results": [
                {
                    "id": "https://openalex.org/W1"
                    if cursor == "*"
                    else "https://openalex.org/W2"
                }
            ],
        }

    batch = OpenAlexClient(transport=transport, per_page=1, timeout=3).fetch(
        "https://openalex.org/A123"
    )
    assert batch.author_id == "A123"
    assert batch.expected_count == batch.fetched_count == 2
    assert batch.pages == 2
    assert batch.complete and not batch.truncated
    assert len(batch.works) == 2
    assert batch.fetched_at.utcoffset().total_seconds() == 0
    assert requests[0][0]["filter"] == ["authorships.author.id:A123"]
    assert requests[0][0]["api_key"] == ["SYNTHETIC-SECRET"]
    assert requests[1][0]["cursor"] == ["second"]
    assert requests[0][1] == 3
    assert "SYNTHETIC-SECRET" not in batch.model_dump_json()
    assert "api_key" not in batch.model_dump_json()


@pytest.mark.parametrize(
    "error",
    [
        HTTPError(
            "https://api.openalex.org/works?api_key=SYNTHETIC-SECRET",
            429,
            "secret",
            {},
            None,
        ),
        HTTPError("secret", 503, "secret", {}, None),
        URLError("SYNTHETIC-SECRET"),
    ],
)
def test_retries_transient_errors_without_secret_output(error):
    from agent.reviewer_matching.openalex import FetchError, OpenAlexClient

    calls = []

    def transport(url, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise error
        return {"meta": {"count": 0, "next_cursor": None}, "results": []}

    sleeps = []
    assert (
        OpenAlexClient(transport=transport, retries=2, sleep=sleeps.append)
        .fetch("A123")
        .complete
    )
    assert len(calls) == 3 and len(sleeps) == 2
    calls.clear()
    with pytest.raises(FetchError) as caught:
        OpenAlexClient(transport=transport, retries=1, sleep=lambda _: None).fetch(
            "A123"
        )
    assert len(calls) == 2
    assert "SECRET" not in str(caught.value)
    assert "api_key" not in str(caught.value)
    assert caught.value.__cause__ is None


@pytest.mark.parametrize(
    "data",
    [
        {"meta": {"count": 2, "next_cursor": None}, "results": [{}]},
        {"meta": {"count": "1", "next_cursor": None}, "results": [{}]},
        {"meta": {"count": 0, "next_cursor": 3}, "results": []},
        {"meta": {"count": 0, "next_cursor": None}, "results": {}},
        {"meta": None, "results": []},
        {"meta": {"count": 0}, "results": []},
    ],
)
def test_malformed_or_incomplete_response_fails_closed(data):
    from agent.reviewer_matching.openalex import FetchError, OpenAlexClient

    with pytest.raises(FetchError):
        OpenAlexClient(transport=lambda *_: data).fetch("A123")


def test_repeated_cursor_is_error_but_page_limit_is_explicit_partial():
    from agent.reviewer_matching.openalex import FetchError, OpenAlexClient

    data = {"meta": {"count": 3, "next_cursor": "repeat"}, "results": [{}]}
    client = OpenAlexClient(transport=lambda *_: data)
    batch = client.fetch("A123", max_pages=1)
    assert batch.truncated and not batch.complete
    assert batch.expected_count == 3 and batch.fetched_count == 1
    with pytest.raises(FetchError):
        client.fetch("A123")


@pytest.mark.parametrize(
    "bad", ["a123", " A123", "https://openalex.org/A123/", "A123?api_key=secret"]
)
def test_invalid_id_is_rejected_before_transport(bad):
    from agent.reviewer_matching.openalex import OpenAlexClient

    def forbidden(*_):
        pytest.fail("Transport must not run")

    with pytest.raises(ValueError):
        OpenAlexClient(transport=forbidden).fetch(bad)


@pytest.mark.parametrize("kwargs", [{"max_pages": 0}, {"max_pages": -1}])
def test_invalid_page_limit_rejected_before_network(kwargs):
    from agent.reviewer_matching.openalex import OpenAlexClient

    def forbidden(*_):
        pytest.fail("Transport must not run")

    with pytest.raises(ValueError):
        OpenAlexClient(transport=forbidden).fetch("A123", **kwargs)


def test_empty_nonterminal_page_fails_instead_of_unbounded_cursor_loop():
    from agent.reviewer_matching.openalex import FetchError, OpenAlexClient

    calls = []

    def transport(*_):
        calls.append(1)
        return {"meta": {"count": 1, "next_cursor": str(len(calls))}, "results": []}

    with pytest.raises(FetchError):
        OpenAlexClient(transport=transport).fetch("A123", max_pages=2)
    assert len(calls) == 1


def test_permanent_http_error_does_not_retry():
    from agent.reviewer_matching.openalex import FetchError, OpenAlexClient

    calls = []

    def transport(*_):
        calls.append(1)
        raise HTTPError("SYNTHETIC-SECRET", 401, "SYNTHETIC-SECRET", {}, None)

    with pytest.raises(FetchError, match="HTTP"):
        OpenAlexClient(
            transport=transport, sleep=lambda _: pytest.fail("No backoff")
        ).fetch("A123")
    assert len(calls) == 1


def test_later_page_failure_returns_no_partial_batch():
    from agent.reviewer_matching.openalex import FetchError, OpenAlexClient

    calls = []

    def transport(*_):
        calls.append(1)
        if len(calls) == 2:
            raise URLError("SYNTHETIC-SECRET")
        return {"meta": {"count": 2, "next_cursor": "next"}, "results": [{}]}

    with pytest.raises(FetchError, match="network"):
        OpenAlexClient(transport=transport, retries=0).fetch("A123")
    assert len(calls) == 2


@pytest.mark.parametrize(
    "options",
    [
        {"timeout": 0},
        {"timeout": float("inf")},
        {"per_page": 201},
        {"per_page": 0},
        {"retries": -1},
        {"retries": 6},
    ],
)
def test_request_options_are_bounded(options):
    from agent.reviewer_matching.openalex import OpenAlexClient

    with pytest.raises(ValueError):
        OpenAlexClient(**options)


def test_http_transport_closes_response_without_external_network(monkeypatch):
    import io

    from agent.reviewer_matching import openalex

    response = io.BytesIO(b'{"meta": {"count": 0}, "results": []}')
    seen = []

    def opener(request, timeout):
        seen.append((request.full_url, timeout))
        return response

    monkeypatch.setattr(openalex, "urlopen", opener)
    assert openalex.http_json("https://api.openalex.org/works", 2)["results"] == []
    assert response.closed
    assert seen == [("https://api.openalex.org/works", 2)]
