"""Error text built from a response body stays bounded."""

from __future__ import annotations

import httpx
import pytest
import respx

from deapi_sdk import DeapiClient, DeapiError, ServerError, ValidationError
from deapi_sdk._exceptions import MAX_MESSAGE_LENGTH, format_error_detail
from tests.conftest import TEST_API_KEY, TEST_BASE_URL

V2 = f"{TEST_BASE_URL}/api/v2"


def _client() -> DeapiClient:
    return DeapiClient(api_key=TEST_API_KEY, base_url=TEST_BASE_URL, max_retries=0)


class TestErrorTextIsBounded:
    @respx.mock
    def test_non_json_body_is_clipped(self) -> None:
        page = "<html>" + "x" * 50_000 + "</html>"
        respx.get(f"{V2}/account/balance").mock(return_value=httpx.Response(502, text=page))
        with _client() as client, pytest.raises(ServerError) as info:
            client.balance()
        assert len(info.value.message) == MAX_MESSAGE_LENGTH
        assert info.value.message.startswith("<html>xxx") and info.value.message.endswith("…")

    @respx.mock
    def test_huge_json_message_is_clipped(self) -> None:
        respx.get(f"{V2}/account/balance").mock(return_value=httpx.Response(422, json={"message": "m" * 9000}))
        with _client() as client, pytest.raises(ValidationError) as info:
            client.balance()
        assert len(info.value.message) == MAX_MESSAGE_LENGTH

    @respx.mock
    def test_short_messages_are_unchanged(self) -> None:
        respx.get(f"{V2}/account/balance").mock(return_value=httpx.Response(500, text="Bad gateway"))
        with _client() as client, pytest.raises(ServerError) as info:
            client.balance()
        assert info.value.message == "Bad gateway"

    def test_detail_is_clipped(self) -> None:
        errors = {f"field_{i}": ["is invalid " * 20] for i in range(100)}
        detail = ValidationError("Invalid.", errors=errors).detail
        assert len(detail) == MAX_MESSAGE_LENGTH and detail.startswith("Invalid. [field_0:")
        assert len(format_error_detail("Invalid.", errors)) == MAX_MESSAGE_LENGTH
        assert DeapiError("short").detail == "short"
