"""Public request and error helpers, for requests built by hand (e.g. with ``client.request()``)."""

from __future__ import annotations

import httpx
import pytest
import respx

import deapi_sdk
from deapi_sdk import (
    DeapiClient,
    DeapiError,
    InsufficientBalanceError,
    NetworkError,
    NotFoundError,
    SyncTranscriptionUnavailableError,
    ValidationError,
    WebSearchUnavailableError,
    form_bool,
    is_sync_transcription_unavailable,
    is_web_search_unavailable,
    webhook_fields,
)
from tests.conftest import TEST_API_KEY, TEST_BASE_URL

HOOK = "https://hooks.example.com/deapi"
SECRET = "s" * 40


@pytest.mark.parametrize(
    "name",
    ["form_bool", "webhook_fields", "is_sync_transcription_unavailable", "is_web_search_unavailable",
     "format_error_detail"],
)
def test_exported(name: str) -> None:
    assert name in deapi_sdk.__all__
    assert callable(getattr(deapi_sdk, name))


class TestFormBool:
    def test_values(self) -> None:
        assert form_bool(True) == "1"
        assert form_bool(False) == "0"


class TestWebhookFields:
    def test_none(self) -> None:
        assert webhook_fields(None, None) == {}
        assert webhook_fields("", "") == {}

    def test_url_only_and_both(self) -> None:
        assert webhook_fields(HOOK, None) == {"webhook_url": HOOK}
        assert webhook_fields(HOOK, SECRET) == {"webhook_url": HOOK, "webhook_secret": SECRET}

    def test_secret_needs_url(self) -> None:
        with pytest.raises(ValueError, match="requires webhook_url"):
            webhook_fields(None, SECRET)

    @pytest.mark.parametrize("url", ["http://hooks.example.com/deapi", "ftp://hooks.example.com", "hooks.example.com"])
    def test_url_must_be_https(self, url: str) -> None:
        with pytest.raises(ValueError, match="https"):
            webhook_fields(url, None)

    def test_https_scheme_is_case_insensitive(self) -> None:
        assert webhook_fields("HTTPS://hooks.example.com/x", None) == {"webhook_url": "HTTPS://hooks.example.com/x"}


class TestSyncTranscriptionUnavailable:
    @pytest.mark.parametrize(
        "error",
        [
            NotFoundError("Not found.", status_code=404),
            ValidationError("Invalid.", errors={"model": ["The selected model is invalid."]}),
        ],
    )
    def test_no_access(self, error: DeapiError) -> None:
        assert is_sync_transcription_unavailable(error)

    @pytest.mark.parametrize(
        "error",
        [
            ValidationError("Too long.", errors={"source_file": ["The audio is too long."]}),
            InsufficientBalanceError("Low.", errors={"balance": ["Not enough balance."], "model": ["x"]}),
            DeapiError("Boom", status_code=500),
            NetworkError("down"),
            ValueError("not an API error"),
        ],
    )
    def test_other_errors(self, error: BaseException) -> None:
        assert not is_sync_transcription_unavailable(error)

    @respx.mock
    def test_matches_what_transcribe_sync_raises(self) -> None:
        respx.post(f"{TEST_BASE_URL}/api/v2/audio/transcriptions/sync").mock(return_value=httpx.Response(
            422, json={"message": "no", "errors": {"model": ["The selected model is invalid."]}},
        ))
        with DeapiClient(api_key=TEST_API_KEY, base_url=TEST_BASE_URL) as client:
            with pytest.raises(SyncTranscriptionUnavailableError) as info:
                client.transcription.transcribe_sync(source_file=b"a")
            assert is_sync_transcription_unavailable(info.value)

    @respx.mock
    def test_raw_request(self) -> None:
        respx.post(f"{TEST_BASE_URL}/api/v2/audio/transcriptions/sync").mock(return_value=httpx.Response(404))
        with DeapiClient(api_key=TEST_API_KEY, base_url=TEST_BASE_URL) as client, pytest.raises(NotFoundError) as info:
            client.request("POST", "audio/transcriptions/sync", data={"model": "FluidSpeechPro"})
        assert is_sync_transcription_unavailable(info.value)


class TestWebSearchUnavailable:
    def test_404(self) -> None:
        assert is_web_search_unavailable(NotFoundError("Not found.", status_code=404))
        assert is_web_search_unavailable(WebSearchUnavailableError("Not found.", status_code=404))

    @pytest.mark.parametrize(
        "error",
        [ValidationError("Invalid.", errors={"query": ["required"]}), DeapiError("Boom", status_code=500),
         ValueError("x")],
    )
    def test_other_errors(self, error: BaseException) -> None:
        assert not is_web_search_unavailable(error)
