"""Ids are validated and percent-encoded as one path segment, so they never reach another endpoint."""

from __future__ import annotations

import httpx
import pytest
import respx

from deapi_sdk import AsyncDeapiClient, DeapiClient
from deapi_sdk._paths import path_segment
from tests.conftest import TEST_API_KEY, TEST_BASE_URL

V2 = f"{TEST_BASE_URL}/api/v2"
KEY_BODY = {"data": {"id": 5, "name": "k"}}


def _client() -> DeapiClient:
    return DeapiClient(api_key=TEST_API_KEY, base_url=TEST_BASE_URL, max_retries=0)


UUID = "c08a339c-73e5-4d67-a4d5-231302fbff9a"
REFUSED = ["", " ", ".", "..", "../keys/5", "../account", "x?a=1", "a#b", "%2e%2e", "a b", "..;x", "a/b",
           "a\\b", "a\nb", "a\x00b", "5.0", "\u00e9t\u00e9", "5 ", True]


class TestPathSegment:
    @pytest.mark.parametrize(("value", "expected"), [(UUID, UUID), (42, "42"), ("abc_DEF-9", "abc_DEF-9")])
    def test_ids_pass_unchanged(self, value: object, expected: str) -> None:
        assert path_segment(value) == expected

    @pytest.mark.parametrize("value", REFUSED)
    def test_anything_else_is_refused(self, value: object) -> None:
        with pytest.raises(ValueError):
            path_segment(value)


class TestIdsInPaths:
    @respx.mock
    def test_ids_go_into_the_path(self) -> None:
        pending = httpx.Response(200, json={"data": {"status": "pending"}})
        jobs = respx.get(f"{V2}/jobs/{UUID}").mock(return_value=pending)
        keys = respx.route(url=f"{V2}/keys/5").mock(return_value=httpx.Response(200, json=KEY_BODY))
        with _client() as client:
            client.jobs.status(UUID)
            client.keys.get(5)
            client.keys.delete("5")
            client.keys.update(5, name="n")
        assert jobs.call_count == 1
        assert [c.request.method for c in keys.calls] == ["GET", "DELETE", "PATCH"]

    @respx.mock
    @pytest.mark.parametrize("bad", ["../keys/5", "x?a=1", "..", "", "a/b"])
    def test_job_ids_that_are_not_ids_are_refused(self, bad: str) -> None:
        route = respx.route().mock(return_value=httpx.Response(200, json={}))
        with _client() as client:
            with pytest.raises(ValueError):
                client.jobs.status(bad)
            with pytest.raises(ValueError):
                client.jobs.get(bad)
        assert route.call_count == 0  # nothing was sent

    @respx.mock
    @pytest.mark.parametrize("bad", ["../account", "5?x=1", "..", "", "5/usage"])
    def test_key_ids_that_are_not_ids_are_refused(self, bad: str) -> None:
        route = respx.route().mock(return_value=httpx.Response(200, json=KEY_BODY))
        with _client() as client:
            for call in (lambda: client.keys.get(bad), lambda: client.keys.delete(bad),
                         lambda: client.keys.update(bad, name="n"), lambda: client.keys.usage(bad)):
                with pytest.raises(ValueError):
                    call()
        assert route.call_count == 0

    @respx.mock
    async def test_async(self) -> None:
        route = respx.route().mock(return_value=httpx.Response(200, json={"data": {"status": "done", "id": 5}}))
        async with AsyncDeapiClient(api_key=TEST_API_KEY, base_url=TEST_BASE_URL) as client:
            await client.jobs.status(UUID)
            await client.keys.get(5)
            for bad in ("../keys/5", ".."):
                with pytest.raises(ValueError):
                    await client.jobs.status(bad)
                with pytest.raises(ValueError):
                    await client.keys.delete(bad)
        assert [c.request.url.raw_path for c in route.calls] == [f"/api/v2/jobs/{UUID}".encode(), b"/api/v2/keys/5"]
