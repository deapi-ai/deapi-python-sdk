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


class TestPathSegment:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [("abc-123", "abc-123"), (42, "42"), ("../keys/5", "..%2Fkeys%2F5"), ("x?a=1", "x%3Fa%3D1"),
         ("a#b", "a%23b"), ("%2e%2e", "%252e%252e"), ("a b", "a%20b"), ("..;x", "..%3Bx")],
    )
    def test_encoded_as_one_segment(self, value: object, expected: str) -> None:
        assert path_segment(value) == expected

    @pytest.mark.parametrize("value", ["", "  ", ".", ".."])
    def test_refused(self, value: str) -> None:
        with pytest.raises(ValueError):
            path_segment(value)


class TestIdsInPaths:
    @respx.mock
    def test_job_status_stays_on_the_jobs_endpoint(self) -> None:
        route = respx.get(url__startswith=f"{V2}/jobs/").mock(
            return_value=httpx.Response(200, json={"data": {"status": "pending"}}))
        with _client() as client:
            client.jobs.status("../keys/5")
            client.jobs.status("x?a=1")
        paths = [call.request.url.raw_path for call in route.calls]
        assert paths == [b"/api/v2/jobs/..%2Fkeys%2F5", b"/api/v2/jobs/x%3Fa%3D1"]
        assert all(not call.request.url.query for call in route.calls)

    @pytest.mark.parametrize("bad", ["", ".", ".."])
    def test_job_handle_refuses_dot_ids(self, bad: str) -> None:
        with _client() as client, pytest.raises(ValueError):
            client.jobs.get(bad)

    @respx.mock
    def test_key_ids_stay_on_the_keys_endpoint(self) -> None:
        route = respx.route(url__startswith=f"{V2}/keys/").mock(return_value=httpx.Response(200, json=KEY_BODY))
        with _client() as client:
            client.keys.get("../account")
            client.keys.delete("../account")
            client.keys.update("5?x=1", name="n")
        paths = [(call.request.method, call.request.url.raw_path) for call in route.calls]
        assert paths == [
            ("GET", b"/api/v2/keys/..%2Faccount"),
            ("DELETE", b"/api/v2/keys/..%2Faccount"),
            ("PATCH", b"/api/v2/keys/5%3Fx%3D1"),
        ]

    @pytest.mark.parametrize("bad", ["", ".", ".."])
    def test_key_methods_refuse_dot_ids(self, bad: str) -> None:
        with _client() as client, pytest.raises(ValueError):
            client.keys.delete(bad)

    @respx.mock
    async def test_async(self) -> None:
        route = respx.get(url__startswith=f"{V2}/").mock(
            return_value=httpx.Response(200, json={"data": {"status": "done", "id": 5}}))
        async with AsyncDeapiClient(api_key=TEST_API_KEY, base_url=TEST_BASE_URL) as client:
            await client.jobs.status("../keys/5")
            await client.keys.get("../account")
            with pytest.raises(ValueError):
                await client.keys.delete("..")
        assert [c.request.url.raw_path for c in route.calls] == [
            b"/api/v2/jobs/..%2Fkeys%2F5", b"/api/v2/keys/..%2Faccount"]
