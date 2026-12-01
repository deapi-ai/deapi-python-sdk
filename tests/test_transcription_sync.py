from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from deapi_sdk import (
    AsyncDeapiClient,
    DeapiClient,
    InsufficientBalanceError,
    NotFoundError,
    RateLimitError,
    SyncTranscriptionResult,
    SyncTranscriptionUnavailableError,
    TranscriptSegment,
    ValidationError,
)
from tests.conftest import TEST_BASE_URL

SYNC_URL = f"{TEST_BASE_URL}/api/v2/audio/transcriptions/sync"
SYNC_PRICE_URL = f"{TEST_BASE_URL}/api/v2/audio/transcriptions/sync/price"

PLAIN_RESPONSE = {"data": {
    "request_id": "2fb1dd5e-ea5a-4175-aae9-24e16faaac3f",
    "transcription": "Good morning. This is a short test.",
    "duration": 9.528,
    "language": "en",
    "price": 0.003812,
}}

WORD_RESPONSE = {"data": {
    **PLAIN_RESPONSE["data"],
    "ts_level": "word",
    "segments": [
        {"start": 0, "end": 9.02, "text": "Good morning. This is a short test.",
         "words": [{"word": "Good", "start": 0, "end": 0.46}, {"word": "morning.", "start": 0.46, "end": 1.1}]},
    ],
}}


def _multipart_fields(request: httpx.Request) -> dict[str, str]:
    """Text fields of a multipart body (enough for asserting what the SDK sent)."""
    content_type = request.headers["content-type"]
    assert content_type.startswith("multipart/form-data")
    boundary = content_type.split("boundary=")[1].encode()
    fields: dict[str, str] = {}
    for part in request.content.split(b"--" + boundary):
        head, _, body = part.partition(b"\r\n\r\n")
        if b'name="' not in head:
            continue
        name = head.split(b'name="')[1].split(b'"')[0].decode()
        if b"filename=" in head:
            fields[name] = "<file>"
        else:
            fields[name] = body.rstrip(b"\r\n").decode()
    return fields


class TestTranscribeSync:
    @respx.mock
    def test_plain_transcript(self, client: DeapiClient) -> None:
        route = respx.post(SYNC_URL).mock(return_value=httpx.Response(200, json=PLAIN_RESPONSE))

        result = client.transcription.transcribe_sync(source_file=b"fake-audio")

        assert isinstance(result, SyncTranscriptionResult)
        assert result.request_id == "2fb1dd5e-ea5a-4175-aae9-24e16faaac3f"
        assert result.transcription == "Good morning. This is a short test."
        assert result.duration == 9.528
        assert result.language == "en"
        assert result.price == 0.003812
        assert result.ts_level is None
        assert result.segments is None

        request = route.calls.last.request
        assert request.headers["accept"] == "application/json"
        assert _multipart_fields(request) == {"model": "FluidSpeechPro", "source_file": "<file>"}

    @respx.mock
    def test_word_timestamps(self, client: DeapiClient) -> None:
        route = respx.post(SYNC_URL).mock(return_value=httpx.Response(200, json=WORD_RESPONSE))

        result = client.transcription.transcribe_sync(source_file=b"fake-audio", ts_level="word")

        # ts_level implies include_ts
        assert _multipart_fields(route.calls.last.request) == {
            "model": "FluidSpeechPro", "include_ts": "1", "ts_level": "word", "source_file": "<file>",
        }
        assert result.ts_level == "word"
        assert result.segments is not None
        seg = result.segments[0]
        assert isinstance(seg, TranscriptSegment)
        assert (seg.start, seg.end) == (0, 9.02)
        assert seg.words is not None
        assert [w.word for w in seg.words] == ["Good", "morning."]
        assert seg.words[1].end == 1.1

    @respx.mock
    def test_segment_timestamps_have_no_words(self, client: DeapiClient) -> None:
        data = {**PLAIN_RESPONSE["data"], "ts_level": "segment",
                "segments": [{"start": 0, "end": 9.02, "text": "Good morning."}]}
        route = respx.post(SYNC_URL).mock(return_value=httpx.Response(200, json={"data": data}))

        result = client.transcription.transcribe_sync(source_file=b"a", include_ts=True, model="OtherModel")

        assert _multipart_fields(route.calls.last.request) == {
            "model": "OtherModel", "include_ts": "1", "source_file": "<file>",
        }
        assert result.segments is not None
        assert result.segments[0].words is None

    @respx.mock
    def test_path_upload_keeps_name_and_type(self, client: DeapiClient, tmp_path: Path) -> None:
        route = respx.post(SYNC_URL).mock(return_value=httpx.Response(200, json=PLAIN_RESPONSE))
        audio = tmp_path / "note.wav"
        audio.write_bytes(b"RIFF")

        client.transcription.transcribe_sync(source_file=audio)

        content = route.calls.last.request.content
        assert b'filename="note.wav"' in content
        assert b"Content-Type: audio/" in content

    def test_plain_str_is_rejected(self, client: DeapiClient) -> None:
        with pytest.raises(TypeError, match="plain str"):
            client.transcription.transcribe_sync(source_file="note.wav")

    @respx.mock
    def test_extra_fields_and_null_transcription(self, client: DeapiClient) -> None:
        data = {"request_id": "r1", "transcription": None, "new_field": 1}
        respx.post(SYNC_URL).mock(return_value=httpx.Response(200, json={"data": data}))

        result = client.transcription.transcribe_sync(source_file=b"a")

        assert result.transcription == ""
        assert result.model_extra == {"new_field": 1}

    @respx.mock
    @pytest.mark.parametrize("data", [{"request_id": "r1"}, {"request_id": "r1", "transcription": ""}])
    def test_silent_clip_is_empty_string(self, client: DeapiClient, data: dict) -> None:
        # A clip without speech: an empty transcript, not an error.
        respx.post(SYNC_URL).mock(return_value=httpx.Response(200, json={"data": data}))
        assert client.transcription.transcribe_sync(source_file=b"a").transcription == ""

    @respx.mock
    def test_ts_level_turns_timestamps_on_over_explicit_false(self, client: DeapiClient) -> None:
        route = respx.post(SYNC_URL).mock(return_value=httpx.Response(200, json=WORD_RESPONSE))
        client.transcription.transcribe_sync(source_file=b"a", include_ts=False, ts_level="word")
        fields = _multipart_fields(route.calls.last.request)
        assert fields["include_ts"] == "1" and fields["ts_level"] == "word"


class TestTranscribeSyncErrors:
    @respx.mock
    def test_404_is_unavailable_and_not_found(self, client: DeapiClient) -> None:
        respx.post(SYNC_URL).mock(return_value=httpx.Response(404, json={"message": "Not Found"}))

        with pytest.raises(SyncTranscriptionUnavailableError) as info:
            client.transcription.transcribe_sync(source_file=b"a")

        assert isinstance(info.value, NotFoundError)
        assert info.value.status_code == 404
        assert info.value.message == "Not Found"
        assert isinstance(info.value.__cause__, NotFoundError)

    @respx.mock
    def test_422_on_model_is_unavailable_and_validation(self, client: DeapiClient) -> None:
        body = {"message": "This model is not available on your plan.",
                "errors": {"model": ["This model is not available on your plan."]}}
        respx.post(SYNC_URL).mock(return_value=httpx.Response(422, json=body))

        with pytest.raises(SyncTranscriptionUnavailableError) as info:
            client.transcription.transcribe_sync(source_file=b"a")

        assert isinstance(info.value, ValidationError)
        assert info.value.status_code == 422
        # The API's text is kept, so e.g. a mistyped model name stays visible.
        assert info.value.message == "This model is not available on your plan."
        assert info.value.errors == {"model": ["This model is not available on your plan."]}
        assert info.value.body == body

    @respx.mock
    def test_too_long_clip_is_validation_error_pointing_to_create(self, client: DeapiClient) -> None:
        message = "The audio is 66.0 s long; synchronous transcription takes up to 60 s."
        body = {"message": message, "errors": {"source_file": [message]}}
        respx.post(SYNC_URL).mock(return_value=httpx.Response(422, json=body))

        with pytest.raises(ValidationError) as info:
            client.transcription.transcribe_sync(source_file=b"a")

        assert type(info.value) is ValidationError
        assert info.value.message.startswith(message)
        assert "short audio clips" in info.value.message
        assert "client.transcription.create()" in info.value.message
        # The API's own data is untouched.
        assert info.value.errors["source_file"] == [message]
        assert info.value.body == body
        assert info.value.status_code == 422
        assert isinstance(info.value.__cause__, ValidationError)

    @respx.mock
    def test_other_422_is_unchanged(self, client: DeapiClient) -> None:
        body = {"message": "The ts level field is invalid.", "errors": {"ts_level": ["invalid"]}}
        respx.post(SYNC_URL).mock(return_value=httpx.Response(422, json=body))

        with pytest.raises(ValidationError) as info:
            client.transcription.transcribe_sync(source_file=b"a", ts_level="char")

        assert info.value.message == "The ts level field is invalid."
        assert info.value.__cause__ is None

    @respx.mock
    def test_no_client_side_size_limit(self, client: DeapiClient) -> None:
        # Limits are the API's to enforce (they can change); the SDK sends any file.
        route = respx.post(SYNC_URL).mock(return_value=httpx.Response(200, json=PLAIN_RESPONSE))
        client.transcription.transcribe_sync(source_file=b"\0" * (17 * 1024 * 1024))
        assert route.call_count == 1

    @respx.mock
    def test_balance_stays_insufficient_balance(self, client: DeapiClient) -> None:
        respx.post(SYNC_URL).mock(return_value=httpx.Response(
            422, json={"message": "Not enough balance.", "errors": {"balance": ["Not enough balance."]}},
        ))

        with pytest.raises(InsufficientBalanceError) as info:
            client.transcription.transcribe_sync(source_file=b"a")

        assert not isinstance(info.value, SyncTranscriptionUnavailableError)

    @respx.mock
    def test_rate_limit_passes_through(self) -> None:
        with DeapiClient(api_key="k", base_url=TEST_BASE_URL, max_retries=0) as client:
            respx.post(SYNC_URL).mock(return_value=httpx.Response(429, json={"message": "Too Many Attempts."}))
            with pytest.raises(RateLimitError):
                client.transcription.transcribe_sync(source_file=b"a")

    @respx.mock
    def test_server_error_is_not_retried(self, client: DeapiClient) -> None:
        # A billed POST: never resent after a 5xx.
        route = respx.post(SYNC_URL).mock(return_value=httpx.Response(500, json={"message": "x"}))
        with pytest.raises(Exception, match="x"):
            client.transcription.transcribe_sync(source_file=b"a")
        assert route.call_count == 1


class TestTranscribeSyncPrice:
    @respx.mock
    def test_price_from_duration_is_multipart(self, client: DeapiClient) -> None:
        route = respx.post(SYNC_PRICE_URL).mock(return_value=httpx.Response(200, json={"data": {"price": 0.024}}))

        price = client.transcription.transcribe_sync_price(duration_seconds=60)

        assert price.price == 0.024
        assert _multipart_fields(route.calls.last.request) == {"model": "FluidSpeechPro", "duration_seconds": "60"}

    @respx.mock
    def test_price_from_file(self, client: DeapiClient) -> None:
        route = respx.post(SYNC_PRICE_URL).mock(return_value=httpx.Response(200, json={"data": {"price": 0.004}}))

        price = client.transcription.transcribe_sync_price(source_file=b"a")

        assert price.price == 0.004
        assert _multipart_fields(route.calls.last.request) == {"model": "FluidSpeechPro", "source_file": "<file>"}

    def test_price_needs_exactly_one_source(self, client: DeapiClient) -> None:
        with pytest.raises(ValueError, match="not both"):
            client.transcription.transcribe_sync_price(source_file=b"a", duration_seconds=5)
        with pytest.raises(ValueError, match="is required"):
            client.transcription.transcribe_sync_price()

    @respx.mock
    def test_price_has_no_client_side_duration_limit(self, client: DeapiClient) -> None:
        route = respx.post(SYNC_PRICE_URL).mock(return_value=httpx.Response(200, json={"data": {"price": 0.1}}))
        client.transcription.transcribe_sync_price(duration_seconds=600)
        assert _multipart_fields(route.calls.last.request)["duration_seconds"] == "600"

    @respx.mock
    def test_price_404_is_unavailable(self, client: DeapiClient) -> None:
        respx.post(SYNC_PRICE_URL).mock(return_value=httpx.Response(404))
        with pytest.raises(SyncTranscriptionUnavailableError):
            client.transcription.transcribe_sync_price(duration_seconds=5)

    @respx.mock
    def test_price_too_long_duration_points_to_create_price(self, client: DeapiClient) -> None:
        message = "The duration seconds field must not be greater than 60."
        body = {"message": message, "errors": {"duration_seconds": [message]}}
        respx.post(SYNC_PRICE_URL).mock(return_value=httpx.Response(422, json=body))

        with pytest.raises(ValidationError) as info:
            client.transcription.transcribe_sync_price(duration_seconds=600)

        assert type(info.value) is ValidationError
        assert info.value.message.startswith(message)
        assert "short audio clips" in info.value.message
        assert "client.transcription.create_price()" in info.value.message
        assert info.value.errors == {"duration_seconds": [message]}
        assert info.value.body == body
        assert isinstance(info.value.__cause__, ValidationError)

    @respx.mock
    def test_price_too_long_file_points_to_create_price(self, client: DeapiClient) -> None:
        message = "The audio is 66.0 s long; synchronous transcription takes up to 60 s."
        respx.post(SYNC_PRICE_URL).mock(return_value=httpx.Response(
            422, json={"message": message, "errors": {"source_file": [message]}},
        ))
        with pytest.raises(ValidationError) as info:
            client.transcription.transcribe_sync_price(source_file=b"a")
        assert "client.transcription.create_price()" in info.value.message

    @respx.mock
    async def test_async_price_too_long_duration(self, async_client: AsyncDeapiClient) -> None:
        message = "The duration seconds field must not be greater than 60."
        respx.post(SYNC_PRICE_URL).mock(return_value=httpx.Response(
            422, json={"message": message, "errors": {"duration_seconds": [message]}},
        ))
        with pytest.raises(ValidationError) as info:
            await async_client.transcription.transcribe_sync_price(duration_seconds=600)
        assert "client.transcription.create_price()" in info.value.message


class TestAsyncTranscribeSync:
    @respx.mock
    async def test_async_transcribe_sync(self, async_client: AsyncDeapiClient) -> None:
        route = respx.post(SYNC_URL).mock(return_value=httpx.Response(200, json=WORD_RESPONSE))

        result = await async_client.transcription.transcribe_sync(source_file=b"a", ts_level="word")

        assert result.language == "en"
        assert result.segments is not None and result.segments[0].words is not None
        assert _multipart_fields(route.calls.last.request)["ts_level"] == "word"

    @respx.mock
    async def test_async_price(self, async_client: AsyncDeapiClient) -> None:
        respx.post(SYNC_PRICE_URL).mock(return_value=httpx.Response(200, json={"data": {"price": 0.024}}))
        price = await async_client.transcription.transcribe_sync_price(duration_seconds=60)
        assert price.price == 0.024

    @respx.mock
    async def test_async_unavailable(self, async_client: AsyncDeapiClient) -> None:
        respx.post(SYNC_URL).mock(return_value=httpx.Response(
            422, json={"message": "no", "errors": {"model": ["This model is not available on your plan."]}},
        ))
        with pytest.raises(SyncTranscriptionUnavailableError) as info:
            await async_client.transcription.transcribe_sync(source_file=b"a")
        assert isinstance(info.value, ValidationError)

    @respx.mock
    async def test_async_too_long_points_to_create(self, async_client: AsyncDeapiClient) -> None:
        message = "The audio is 66.0 s long; synchronous transcription takes up to 60 s."
        respx.post(SYNC_URL).mock(return_value=httpx.Response(
            422, json={"message": message, "errors": {"source_file": [message]}},
        ))
        with pytest.raises(ValidationError, match=r"create\(\)"):
            await async_client.transcription.transcribe_sync(source_file=b"a")
