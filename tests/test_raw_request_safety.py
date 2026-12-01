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


class TestRawRequestDecodedQuery:
    @pytest.mark.parametrize("path", ["jobs/x%3Fa=1", "jobs/x%23frag", "jobs/x%253Fa", "a?b", "a#b"])
    def test_query_or_fragment_refused_also_encoded(self, path: str) -> None:
        with _client() as client, pytest.raises(ValueError, match="query or fragment"):
            client.request("GET", path)


class TestRawRequestFiles:
    @pytest.mark.parametrize(
        "files",
        [
            {"image": ("a.png", b"x", "image/png\r\nX-Extra: 1")},
            [("image", ("a.png", b"x", "image/png\n"))],
            {"image": ("a.png", b"x", "image/png", {"X-Note": "a\r\nb"})},
            {"image": ("a.png", b"x", "image/png", {"X-Bad:Name": "v"})},
            {"image": ("a.png", b"x", "image/\x00png")},
        ],
    )
    def test_control_characters_in_part_headers_refused(self, files: object) -> None:
        with _client() as client, pytest.raises(ValueError):
            client.request("POST", "images/edits", data={"prompt": "p"}, files=files)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "files",
        [{"image": ("a.png", b"x", 5)}, {"image": ("a.png", b"x", "image/png", ["X: y"])}, ["image"]],
    )
    def test_wrong_types_refused(self, files: object) -> None:
        with _client() as client, pytest.raises(TypeError):
            client.request("POST", "images/edits", files=files)  # type: ignore[arg-type]

    @respx.mock
    def test_valid_parts_are_sent(self) -> None:
        route = respx.post(f"{V2}/images/edits").mock(return_value=httpx.Response(200, json={"ok": True}))
        files = [
            ("images[]", ("a.png", b"1", "image/png")),
            ("images[]", ("b.png", b"2", None, {"X-Note": "ok"})),
            ("images[]", b"3"),
        ]
        with _client() as client:
            client.request("POST", "images/edits", data={"prompt": "p"}, files=files)
        body = route.calls.last.request.content.decode("latin-1")
        assert body.count('name="images[]"') == 3 and "X-Note: ok" in body

    async def test_async_refused(self) -> None:
        async with AsyncDeapiClient(api_key=TEST_API_KEY, base_url=TEST_BASE_URL) as client:
            with pytest.raises(ValueError):
                await client.request("POST", "x", files={"f": ("a", b"x", "text/plain\r\nA: b")})
