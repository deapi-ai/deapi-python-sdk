"""client.request(): encoded path escapes are refused, and only the usual HTTP methods are sent."""

from __future__ import annotations

import httpx
import pytest
import respx

from deapi_sdk import AsyncDeapiClient, DeapiClient
from tests.conftest import TEST_API_KEY, TEST_BASE_URL

V2 = f"{TEST_BASE_URL}/api/v2"


def _client() -> DeapiClient:
    return DeapiClient(api_key=TEST_API_KEY, base_url=TEST_BASE_URL, max_retries=0)


class TestRawRequestPaths:
    @pytest.mark.parametrize(
        "path",
        ["%2e%2e/account", "%2E%2E/account", "..%2faccount", "a/%2e%2e/%2e%2e/x", "%252e%252e/x",
         "a%5c..%5cx", "..;/account", "a/..;x/b", "%2e/x", "%2Fadmin", "a%00b", "a%0d%0aX: y", "a%3A%2F%2Fhost"],
    )
    def test_encoded_escapes_are_refused(self, path: str) -> None:
        with _client() as client, pytest.raises(ValueError):
            client.request("GET", path)

    @respx.mock
    @pytest.mark.parametrize("path", ["jobs/abc", "jobs/abc%20def", "models", "a.b/c..d"])
    def test_ordinary_paths_still_work(self, path: str) -> None:
        respx.get(url__startswith=f"{V2}/").mock(return_value=httpx.Response(200, json={"ok": True}))
        with _client() as client:
            assert client.request("get", path) == {"ok": True}


class TestRawRequestMethods:
    @respx.mock
    @pytest.mark.parametrize("method", ["GET", "post", "Put", "PATCH", "delete", "HEAD", "options"])
    def test_allowed(self, method: str) -> None:
        route = respx.route(url=f"{V2}/x").mock(return_value=httpx.Response(200, json={}))
        with _client() as client:
            client.request(method, "x")
        assert route.calls.last.request.method == method.upper()

    @pytest.mark.parametrize("method", ["TRACE", "CONNECT", "PROPFIND", "GET /x HTTP/1.1", "", "G\r\nX"])
    def test_refused(self, method: str) -> None:
        with _client() as client, pytest.raises(ValueError, match="method"):
            client.request(method, "x")

    async def test_async_refused(self) -> None:
        async with AsyncDeapiClient(api_key=TEST_API_KEY, base_url=TEST_BASE_URL) as client:
            with pytest.raises(ValueError, match="method"):
                await client.request("TRACE", "x")
