"""``client.request()``: raw requests to any endpoint with the typed methods' auth, errors and retries."""

from __future__ import annotations

import asyncio
import json
import os
from unittest import mock

import httpx
import pytest
import respx

from deapi_sdk import (
    AsyncDeapiClient,
    AuthenticationError,
    DeapiClient,
    RateLimitError,
    ServerError,
    ValidationError,
)

BASE = "https://test.deapi.ai"
V2 = f"{BASE}/api/v2"
KEY = "test-key-123"


def _client(**kw: object) -> DeapiClient:
    return DeapiClient(api_key=KEY, base_url=BASE, fill_model_defaults=False, **kw)  # type: ignore[arg-type]


def _async_client(**kw: object) -> AsyncDeapiClient:
    return AsyncDeapiClient(api_key=KEY, base_url=BASE, fill_model_defaults=False, **kw)  # type: ignore[arg-type]


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record retry sleeps instead of sleeping."""
    slept: list[float] = []

    async def fake_async_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr("deapi_sdk._client.time.sleep", slept.append)
    monkeypatch.setattr("deapi_sdk._client.asyncio.sleep", fake_async_sleep)
    return slept


class TestSync:
    @respx.mock
    def test_json_post_returns_parsed_body(self) -> None:
        route = respx.post(f"{V2}/images/generations").mock(
            return_value=httpx.Response(200, json={"data": {"request_id": "r1"}})
        )
        with _client() as c:
            out = c.request("POST", "images/generations", json={"prompt": "cat", "model": "M"})
        assert out == {"data": {"request_id": "r1"}}  # nothing unwrapped
        req = route.calls.last.request
        assert req.headers["Authorization"] == f"Bearer {KEY}"
        assert req.headers["Accept"] == "application/json"
        assert json.loads(req.content) == {"prompt": "cat", "model": "M"}

    @respx.mock
    def test_leading_slash_and_lowercase_method(self) -> None:
        route = respx.get(f"{V2}/jobs/abc").mock(return_value=httpx.Response(200, json={"data": {}}))
        with _client() as c:
            c.request("get", "/jobs/abc")
        assert route.call_count == 1
        assert route.calls.last.request.method == "GET"

    @respx.mock
    def test_params(self) -> None:
        route = respx.get(f"{V2}/models").mock(return_value=httpx.Response(200, json={"data": []}))
        with _client() as c:
            c.request("GET", "models", params={"limit": 50, "page": 2})
        params = route.calls.last.request.url.params
        assert params["limit"] == "50" and params["page"] == "2"

    @respx.mock
    def test_multipart_with_repeated_field(self) -> None:
        route = respx.post(f"{V2}/images/edits").mock(
            return_value=httpx.Response(200, json={"data": {"request_id": "r"}})
        )
        files = [
            ("images[]", ("a.png", b"AAA", "image/png")),
            ("images[]", ("b.png", b"BBB", "image/png")),
        ]
        with _client() as c:
            c.request("POST", "images/edits", data={"prompt": "x", "model": "M"}, files=files)
        req = route.calls.last.request
        assert req.headers["Content-Type"].startswith("multipart/form-data")
        body = req.content
        assert body.count(b'name="images[]"') == 2
        assert b'filename="a.png"' in body and b'filename="b.png"' in body
        assert b'name="prompt"' in body

    @respx.mock
    def test_empty_body_returns_empty_dict(self) -> None:
        respx.delete(f"{V2}/keys/7").mock(return_value=httpx.Response(204))
        with _client() as c:
            assert c.request("DELETE", "keys/7") == {}

    @respx.mock
    def test_timeout_override(self) -> None:
        route = respx.get(f"{V2}/models").mock(return_value=httpx.Response(200, json={}))
        with _client(timeout=30.0) as c:
            c.request("GET", "models")
            assert route.calls.last.request.extensions["timeout"]["read"] == 30.0
            c.request("GET", "models", timeout=5.0)
            assert route.calls.last.request.extensions["timeout"]["read"] == 5.0

    @pytest.mark.parametrize(
        "path",
        [
            "",
            "/",
            "https://evil.example.com/api/v2/models",
            "//evil.example.com/models",
            "../v1/models",
            "jobs/../../x",
            "./models",
            "models?limit=5",
            "models#x",
            "a\\b",
        ],
    )
    def test_path_must_stay_under_the_prefix(self, path: str) -> None:
        with _client() as c, pytest.raises(ValueError):
            c.request("GET", path)

    def test_path_must_be_str(self) -> None:
        with _client() as c, pytest.raises(TypeError):
            c.request("GET", b"models")  # type: ignore[arg-type]

    @respx.mock
    def test_errors_are_typed(self) -> None:
        respx.post(f"{V2}/images/generations").mock(
            return_value=httpx.Response(422, json={"message": "bad", "errors": {"width": ["too big"]}})
        )
        respx.get(f"{V2}/account/balance").mock(return_value=httpx.Response(401, json={"message": "no"}))
        with _client() as c:
            with pytest.raises(ValidationError) as info:
                c.request("POST", "images/generations", json={})
            assert info.value.errors == {"width": ["too big"]}
            with pytest.raises(AuthenticationError):
                c.request("GET", "account/balance")

    @respx.mock
    def test_get_retried_on_5xx(self, no_sleep: list[float]) -> None:
        route = respx.get(f"{V2}/models").mock(
            side_effect=[httpx.Response(503, json={}), httpx.Response(200, json={"data": []})]
        )
        with _client() as c:
            assert c.request("GET", "models") == {"data": []}
        assert route.call_count == 2

    @respx.mock
    def test_post_never_resent_after_5xx(self, no_sleep: list[float]) -> None:
        route = respx.post(f"{V2}/images/generations").mock(return_value=httpx.Response(500, json={}))
        with _client() as c, pytest.raises(ServerError):
            c.request("POST", "images/generations", json={})
        assert route.call_count == 1

    @respx.mock
    def test_post_retried_on_429(self, no_sleep: list[float]) -> None:
        route = respx.post(f"{V2}/images/generations").mock(
            side_effect=[
                httpx.Response(429, json={"message": "slow"}, headers={"Retry-After": "2"}),
                httpx.Response(200, json={"data": {"request_id": "r"}}),
            ]
        )
        with _client() as c:
            c.request("POST", "images/generations", json={})
        assert route.call_count == 2
        assert no_sleep == [2.0]

    @respx.mock
    def test_rate_limit_error_exposes_retry_after(self, no_sleep: list[float]) -> None:
        respx.get(f"{V2}/models").mock(
            return_value=httpx.Response(429, json={"message": "slow"}, headers={"Retry-After": "3"})
        )
        with _client(max_retries=0) as c, pytest.raises(RateLimitError) as info:
            c.request("GET", "models")
        assert info.value.retry_after == 3.0


class TestAsync:
    @respx.mock
    async def test_json_post(self) -> None:
        route = respx.post(f"{V2}/prompts/enhancements").mock(
            return_value=httpx.Response(200, json={"prompt": "better"})
        )
        async with _async_client() as c:
            out = await c.request("POST", "prompts/enhancements", json={"prompt": "x"})
        assert out == {"prompt": "better"}
        assert route.calls.last.request.headers["Authorization"] == f"Bearer {KEY}"

    @respx.mock
    async def test_multipart_mapping(self) -> None:
        route = respx.post(f"{V2}/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"data": {"request_id": "r"}})
        )
        async with _async_client() as c:
            await c.request(
                "POST",
                "audio/transcriptions",
                data={"model": "M", "include_ts": "1"},
                files={"source_file": ("a.mp3", b"ID3", "audio/mpeg")},
            )
        body = route.calls.last.request.content
        assert b'name="source_file"; filename="a.mp3"' in body and b'name="include_ts"' in body

    async def test_bad_path(self) -> None:
        async with _async_client() as c:
            with pytest.raises(ValueError):
                await c.request("GET", "https://example.com/x")

    @respx.mock
    async def test_post_not_resent_after_network_timeout(self, no_sleep: list[float]) -> None:
        from deapi_sdk import NetworkError

        route = respx.post(f"{V2}/images/generations").mock(side_effect=httpx.ReadTimeout("slow"))
        async with _async_client() as c:
            with pytest.raises(NetworkError):
                await c.request("POST", "images/generations", json={})
        assert route.call_count == 1

    @respx.mock
    async def test_per_user_clients_share_one_pool(self) -> None:
        """One httpx pool, a client per user: each request carries its own user's key."""
        route = respx.get(f"{V2}/account/balance").mock(return_value=httpx.Response(200, json={"data": {}}))
        shared = httpx.AsyncClient()

        async def call(token: str) -> None:
            async with AsyncDeapiClient(
                api_key=token, base_url=BASE, http_client=shared, owns_http_client=False
            ) as c:
                await c.request("GET", "account/balance")

        await asyncio.gather(*(call(f"user-{i}") for i in range(5)))
        sent = sorted(call.request.headers["Authorization"] for call in route.calls)
        assert sent == [f"Bearer user-{i}" for i in range(5)]
        assert not shared.is_closed  # never closed by the per-user clients
        await shared.aclose()


class TestExplicitKey:
    def test_explicit_empty_key_never_falls_back_to_env(self) -> None:
        with mock.patch.dict(os.environ, {"DEAPI_API_KEY": "server-key"}):
            for empty in ("", "   "):
                with pytest.raises(ValueError, match="api_key is empty"):
                    AsyncDeapiClient(api_key=empty, base_url=BASE)
                with pytest.raises(ValueError, match="api_key is empty"):
                    DeapiClient(api_key=empty, base_url=BASE)

    def test_omitted_key_reads_env(self) -> None:
        with mock.patch.dict(os.environ, {"DEAPI_API_KEY": "env-key"}):
            assert DeapiClient(base_url=BASE)._config.api_key == "env-key"
