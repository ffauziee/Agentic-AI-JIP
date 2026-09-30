import pytest

from agent.reviewer_matching.openalex import FetchError, OpenAlexClient


@pytest.mark.parametrize("count", [0, 1])
def test_accumulated_works_reject_before_following_fresh_cursor(count):
    requests = []

    def transport(url, timeout):
        requests.append((url, timeout))
        return {
            "meta": {"count": count, "next_cursor": f"synthetic-{len(requests)}"},
            "results": [{"id": "https://openalex.org/W1"}],
        }

    with pytest.raises(FetchError, match="Incomplete OpenAlex response"):
        OpenAlexClient(transport=transport).fetch("A123", max_pages=count + 2)
    assert len(requests) == count + 1
