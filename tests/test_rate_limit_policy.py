"""429 policy: how long a refused request waits, and how often a paid POST is sent again."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest
import respx

from deapi_sdk import AsyncDeapiClient, DeapiClient, RateLimitError

BASE = "https://test.deapi.ai"
V2 = f"{BASE}/api/v2"
JOB = f"{V2}/images/generations"
OK = httpx.Response(200, json={"data": {"request_id": "r"}})


def _429(retry_after: str | None = "2") -> httpx.Response:
    headers = {"Retry-After": retry_after, "X-RateLimit-Type": "minute"} if retry_after is not None else {}
    return httpx.Response(429, json={"message": "Too Many Attempts."}, headers=headers)


def _client(**kw: object) -> DeapiClient:
    return DeapiClient(api_key="k", base_url=BASE, fill_model_defaults=False, **kw)  # type: ignore[arg-type]


@pytest.fixture
def slept(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waits: list[float] = []

    async def fake_async_sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("deapi_sdk._client.time.sleep", waits.append)
    monkeypatch.setattr("deapi_sdk._client.asyncio.sleep", fake_async_sleep)
    return waits


class TestDefaults:
    @respx.mock
    def test_post_429_retried_up_to_max_retries(self, slept: list[float]) -> None:
        route = respx.post(JOB).mock(side_effect=[_429(), _429(), _429(), _429()])
        with _client() as c, pytest.raises(RateLimitError) as info:
            c.request("POST", "images/generations", json={})
        assert route.call_count == 4  # max_retries=3
        assert slept == [2.0, 2.0, 2.0]
        assert info.value.retry_after == 2.0 and info.value.limit_type == "minute"

    @respx.mock
    def test_post_429_then_success(self, slept: list[float]) -> None:
        route = respx.post(JOB).mock(side_effect=[_429(), OK])
        with _client() as c:
            assert c.request("POST", "images/generations", json={}) == {"data": {"request_id": "r"}}
        assert route.call_count == 2

    @respx.mock
    def test_missing_retry_after_waits_one_second(self, slept: list[float]) -> None:
        respx.post(JOB).mock(side_effect=[_429(None), OK])
        with _client() as c:
            c.request("POST", "images/generations", json={})
        assert slept == [1.0]


class TestRetryAfterOverTheCap:
    @pytest.mark.parametrize("method", ["GET", "POST"])
    @respx.mock
    def test_raised_at_once_with_the_servers_value(self, method: str, slept: list[float]) -> None:
        route = respx.route(method=method, url=JOB).mock(side_effect=[_429("30"), OK])
        with _client(max_retry_after=10.0) as c, pytest.raises(RateLimitError) as info:
            c.request(method, "images/generations")
        assert route.call_count == 1
        assert slept == []
        assert info.value.retry_after == 30.0

    @respx.mock
    def test_far_future_http_date(self, slept: list[float]) -> None:
        when = format_datetime(datetime.now(UTC) + timedelta(hours=6), usegmt=True)
        route = respx.post(JOB).mock(side_effect=[_429(when), OK])
        with _client() as c, pytest.raises(RateLimitError) as info:
            c.request("POST", "images/generations", json={})
        assert route.call_count == 1 and slept == []
        assert info.value.retry_after > 5 * 3600


class TestPostRateLimitRetries:
    @respx.mock
    def test_one_retry_then_the_error(self, slept: list[float]) -> None:
        route = respx.post(JOB).mock(side_effect=[_429("5"), _429("7"), OK])
        with (
            _client(max_retry_after=10.0, post_rate_limit_retries=1) as c,
            pytest.raises(RateLimitError) as info,
        ):
            c.request("POST", "images/generations", json={})
        assert route.call_count == 2
        assert slept == [5.0]
        assert info.value.retry_after == 7.0  # the latest 429's value

    @respx.mock
    def test_zero_raises_the_first_429(self, slept: list[float]) -> None:
        route = respx.post(JOB).mock(side_effect=[_429(), OK])
        with _client(post_rate_limit_retries=0) as c, pytest.raises(RateLimitError):
            c.request("POST", "images/generations", json={})
        assert route.call_count == 1 and slept == []

    @pytest.mark.parametrize("method", ["PATCH", "DELETE"])
    @respx.mock
    def test_applies_to_every_non_idempotent_method(self, method: str, slept: list[float]) -> None:
        route = respx.route(method=method, url=f"{V2}/keys/1").mock(side_effect=[_429(), OK])
        with _client(post_rate_limit_retries=0) as c, pytest.raises(RateLimitError):
            c.request(method, "keys/1")
        assert route.call_count == 1

    @respx.mock
    def test_get_is_not_limited(self, slept: list[float]) -> None:
        route = respx.get(f"{V2}/jobs/r").mock(side_effect=[_429(), _429(), OK])
        with _client(post_rate_limit_retries=0) as c:
            c.request("GET", "jobs/r")
        assert route.call_count == 3

    @respx.mock
    def test_only_429s_count(self, slept: list[float]) -> None:
        # a connection that was never established is retried as before, outside the 429 budget
        route = respx.post(JOB).mock(side_effect=[httpx.ConnectError("refused"), _429(), OK])
        with _client(post_rate_limit_retries=1) as c:
            c.request("POST", "images/generations", json={})
        assert route.call_count == 3

    @respx.mock
    def test_capped_by_max_retries(self, slept: list[float]) -> None:
        route = respx.post(JOB).mock(side_effect=[_429(), _429(), _429()])
        with _client(max_retries=1, post_rate_limit_retries=5) as c, pytest.raises(RateLimitError):
            c.request("POST", "images/generations", json={})
        assert route.call_count == 2

    @respx.mock
    def test_typed_methods_follow_it(self, slept: list[float]) -> None:
        route = respx.post(JOB).mock(side_effect=[_429(), _429(), OK])
        with _client(post_rate_limit_retries=1) as c, pytest.raises(RateLimitError):
            c.images.generate(prompt="cat", model="M", width=512, height=512, steps=4, seed=1)
        assert route.call_count == 2

    @respx.mock
    async def test_async(self, slept: list[float]) -> None:
        route = respx.post(JOB).mock(side_effect=[_429("3"), _429("3"), OK])
        async with AsyncDeapiClient(
            api_key="k", base_url=BASE, max_retry_after=10.0, post_rate_limit_retries=1
        ) as c:
            with pytest.raises(RateLimitError) as info:
                await c.request("POST", "images/generations", json={})
        assert route.call_count == 2 and slept == [3.0]
        assert info.value.retry_after == 3.0

    def test_negative_values_are_refused(self) -> None:
        with pytest.raises(ValueError, match="post_rate_limit_retries"):
            _client(post_rate_limit_retries=-1)
        with pytest.raises(ValueError, match="max_retry_after"):
            _client(max_retry_after=-1.0)
        with pytest.raises(ValueError, match="max_retries"):
            _client(max_retries=-1)
