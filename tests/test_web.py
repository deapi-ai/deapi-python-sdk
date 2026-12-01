from __future__ import annotations

import json
from datetime import UTC, date, datetime

import httpx
import pytest
import respx

from deapi_sdk import (
    AsyncDeapiClient,
    DeapiClient,
    InsufficientBalanceError,
    NotFoundError,
    RateLimitError,
    ServerError,
    ValidationError,
    WebPage,
    WebResults,
    WebSearchUnavailableError,
)
from tests.conftest import TEST_BASE_URL

SEARCH_URL = f"{TEST_BASE_URL}/api/v2/web/search"
SEARCH_PRICE_URL = f"{TEST_BASE_URL}/api/v2/web/search/price"
CONTENTS_URL = f"{TEST_BASE_URL}/api/v2/web/contents"
CONTENTS_PRICE_URL = f"{TEST_BASE_URL}/api/v2/web/contents/price"

# Bare responses (no "data" wrapper), as the web endpoints return them.
SEARCH_RESPONSE = {
    "request_id": "dc260284-883c-44be-b61b-ef82a3486a50",
    "cost": 0.012,
    "results": [
        {
            "url": "https://example.com/flux-2",
            "title": "FLUX.2",
            "published_at": "2025-11-25T15:11:07+00:00",
            "image": "https://example.com/og.png",
            "text": "FLUX.2 ...",
            "excerpts": ["FLUX.2 is designed for ..."],
            "summary": "FLUX.2 introduces ...",
        },
        {"url": "https://example.org/other", "title": "Other", "author": "Someone"},
    ],
}

CONTENTS_RESPONSE = {
    "request_id": "ddb2e452-de33-4eb3-9763-8d339794bc4a",
    "cost": 0.0024,
    "results": [
        {"url": "https://example.com", "status": "ok", "title": "Example", "text": "Hello", "summary": "A page"},
        {"url": "https://example.com/missing", "status": "not_found"},
        {"url": "https://nonexistent.invalid/", "status": "unknown", "reason": "fetch_failed"},
    ],
}


class TestSearch:
    @respx.mock
    def test_response_without_request_id_or_cost_parses(self, client: DeapiClient) -> None:
        respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json={"results": [{"url": "https://example.com"}]}))
        results = client.web.search(query="q")
        assert results.request_id is None and results.cost is None
        assert results.results[0].url == "https://example.com"

    @respx.mock
    def test_search_minimal(self, client: DeapiClient) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_RESPONSE))

        results = client.web.search(query="FLUX.2 release")

        assert json.loads(route.calls.last.request.content) == {"query": "FLUX.2 release"}
        assert isinstance(results, WebResults)
        assert results.request_id == "dc260284-883c-44be-b61b-ef82a3486a50"
        assert results.cost == 0.012
        first, second = results.results
        assert isinstance(first, WebPage)
        assert first.excerpts == ["FLUX.2 is designed for ..."]
        assert first.summary == "FLUX.2 introduces ..."
        assert first.status is None and first.ok
        assert second.text is None and second.author == "Someone"

    @respx.mock
    def test_search_all_options(self, client: DeapiClient) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_RESPONSE))

        client.web.search(
            query="solid-state batteries",
            goal="peer-reviewed sources",
            mode="balanced",
            limit=3,
            only_domains=("arxiv.org",),
            skip_domains=["example.com"],
            published_after=date(2026, 1, 1),
            published_before=datetime(2026, 6, 30, 12, 0, tzinfo=UTC),
            country="PL",
            text=2000,
            excerpts=True,
            summary="What is new?",
            freshness_hours=24,
        )

        assert json.loads(route.calls.last.request.content) == {
            "query": "solid-state batteries",
            "goal": "peer-reviewed sources",
            "mode": "balanced",
            "limit": 3,
            "only_domains": ["arxiv.org"],
            "skip_domains": ["example.com"],
            "published_after": "2026-01-01",
            "published_before": "2026-06-30T12:00:00+00:00",
            "country": "PL",
            "include": {
                "text": {"max_length": 2000},
                "excerpts": True,
                "summary": {"query": "What is new?"},
                "freshness_hours": 24,
            },
        }

    @respx.mock
    def test_search_passes_api_objects_through(self, client: DeapiClient) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_RESPONSE))
        client.web.search(query="q", mode="quick", text={"max_length": 5}, excerpts={"query": "x"}, summary=False)
        assert json.loads(route.calls.last.request.content)["include"] == {
            "text": {"max_length": 5}, "excerpts": {"query": "x"}, "summary": False,
        }

    @respx.mock
    def test_search_price(self, client: DeapiClient) -> None:
        route = respx.post(SEARCH_PRICE_URL).mock(return_value=httpx.Response(200, json={"price": 0.0048}))
        price = client.web.search_price(query="q", mode="quick", limit=10)
        assert price.price == 0.0048
        assert json.loads(route.calls.last.request.content) == {"query": "q", "mode": "quick", "limit": 10}


class TestContents:
    @respx.mock
    def test_contents(self, client: DeapiClient) -> None:
        route = respx.post(CONTENTS_URL).mock(return_value=httpx.Response(200, json=CONTENTS_RESPONSE))

        results = client.web.contents(
            urls=["https://example.com", "https://example.com/missing"],
            text=2000,
            summary="What does this company offer?",
            freshness_hours=0,
        )

        assert json.loads(route.calls.last.request.content) == {
            "urls": ["https://example.com", "https://example.com/missing"],
            "text": {"max_length": 2000},
            "summary": {"query": "What does this company offer?"},
            "freshness_hours": 0,
        }
        assert results.cost == 0.0024
        ok, missing, unknown = results.results
        assert ok.ok and ok.text == "Hello"
        assert unknown.status == "unknown" and unknown.reason == "fetch_failed" and not unknown.ok
        assert missing.status == "not_found" and not missing.ok and missing.text is None

    def test_contents_needs_a_content_type(self, client: DeapiClient) -> None:
        with pytest.raises(ValueError, match="at least one of"):
            client.web.contents(urls=["https://example.com"])
        with pytest.raises(ValueError, match="at least one of"):
            client.web.contents(urls=["https://example.com"], text=False, freshness_hours=1)
        with pytest.raises(TypeError, match="list of URLs"):
            client.web.contents(urls="https://example.com", text=True)

    @respx.mock
    def test_contents_price(self, client: DeapiClient) -> None:
        route = respx.post(CONTENTS_PRICE_URL).mock(return_value=httpx.Response(200, json={"price": 0.0012}))
        price = client.web.contents_price(urls=["https://example.com"], text=True)
        assert price.price == 0.0012
        assert json.loads(route.calls.last.request.content) == {"urls": ["https://example.com"], "text": True}


class TestErrors:
    @respx.mock
    @pytest.mark.parametrize("url", [SEARCH_URL, SEARCH_PRICE_URL, CONTENTS_URL, CONTENTS_PRICE_URL])
    def test_404_is_unavailable(self, client: DeapiClient, url: str) -> None:
        respx.post(url).mock(return_value=httpx.Response(404, json={"message": "Not Found"}))
        with pytest.raises(WebSearchUnavailableError) as info:
            if "search" in url:
                (client.web.search_price if url.endswith("price") else client.web.search)(query="q")
            else:
                (client.web.contents_price if url.endswith("price") else client.web.contents)(
                    urls=["https://example.com"], text=True,
                )
        assert isinstance(info.value, NotFoundError)
        assert info.value.status_code == 404
        assert info.value.message == "Not Found"

    @respx.mock
    def test_content_rejected_and_balance(self, client: DeapiClient) -> None:
        respx.post(SEARCH_URL).mock(side_effect=[
            httpx.Response(422, json={"message": "Rejected by the content policy.", "code": "content_rejected"}),
            httpx.Response(422, json={"message": "Not enough balance.", "code": "insufficient_balance"}),
        ])
        with pytest.raises(ValidationError) as info:
            client.web.search(query="q")
        assert info.value.code == "content_rejected"
        with pytest.raises(InsufficientBalanceError):
            client.web.search(query="q")

    @respx.mock
    def test_429_is_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A refused call is not charged, so a 429 is retried like on any other POST.
        sleeps: list[float] = []
        monkeypatch.setattr("deapi_sdk._client.time.sleep", sleeps.append)
        route = respx.post(SEARCH_URL).mock(side_effect=[
            httpx.Response(429, json={"message": "Too many web calls in progress.", "code": "concurrency_limited"},
                           headers={"Retry-After": "2"}),
            httpx.Response(200, json=SEARCH_RESPONSE),
        ])
        with DeapiClient(api_key="k", base_url=TEST_BASE_URL) as client:
            assert client.web.search(query="q").cost == 0.012
        assert route.call_count == 2
        assert sleeps == [2.0]

    @respx.mock
    def test_429_error_after_retries(self) -> None:
        respx.post(SEARCH_URL).mock(return_value=httpx.Response(
            429, json={"message": "Too many web calls in progress.", "code": "concurrency_limited"},
            headers={"Retry-After": "1"},
        ))
        client = DeapiClient(api_key="k", base_url=TEST_BASE_URL, max_retries=0)
        with client, pytest.raises(RateLimitError) as info:
            client.web.search(query="q")
        assert info.value.code == "concurrency_limited"
        assert info.value.retry_after == 1.0

    @respx.mock
    def test_5xx_and_timeout_are_not_resent(self) -> None:
        with DeapiClient(api_key="k", base_url=TEST_BASE_URL, max_retries=3) as client:
            route = respx.post(CONTENTS_URL).mock(return_value=httpx.Response(
                503, json={"message": "The service is at capacity.", "code": "capacity"},
            ))
            with pytest.raises(ServerError) as server_info:
                client.web.contents(urls=["https://example.com"], text=True)
            assert server_info.value.code == "capacity"
            assert route.call_count == 1

            route = respx.post(SEARCH_URL).mock(side_effect=httpx.ReadTimeout("slow"))
            with pytest.raises(Exception, match="slow"):
                client.web.search(query="q")
            assert route.call_count == 1

    @respx.mock
    def test_price_quotes_keep_the_retry_policy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("deapi_sdk._client.time.sleep", lambda _s: None)
        route = respx.post(SEARCH_PRICE_URL).mock(side_effect=[
            httpx.Response(429, json={"message": "slow down"}),
            httpx.Response(200, json={"price": 0.0048}),
        ])
        with DeapiClient(api_key="k", base_url=TEST_BASE_URL) as client:
            assert client.web.search_price(query="q").price == 0.0048
        assert route.call_count == 2


class TestAsyncWeb:
    @respx.mock
    async def test_async_search_and_contents(self, async_client: AsyncDeapiClient) -> None:
        respx.post(SEARCH_URL).mock(return_value=httpx.Response(200, json=SEARCH_RESPONSE))
        respx.post(CONTENTS_URL).mock(return_value=httpx.Response(200, json=CONTENTS_RESPONSE))
        respx.post(SEARCH_PRICE_URL).mock(return_value=httpx.Response(200, json={"price": 0.0084}))
        respx.post(CONTENTS_PRICE_URL).mock(return_value=httpx.Response(200, json={"price": 0.0036}))

        assert len((await async_client.web.search(query="q")).results) == 2
        assert (await async_client.web.contents(urls=["https://example.com"], excerpts=True)).cost == 0.0024
        assert (await async_client.web.search_price(query="q")).price == 0.0084
        assert (await async_client.web.contents_price(urls=["https://example.com"], text=True)).price == 0.0036

    @respx.mock
    async def test_async_unavailable(self, async_client: AsyncDeapiClient) -> None:
        route = respx.post(SEARCH_URL).mock(return_value=httpx.Response(404))
        with pytest.raises(WebSearchUnavailableError):
            await async_client.web.search(query="q")
        assert route.call_count == 1
