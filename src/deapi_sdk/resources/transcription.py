from __future__ import annotations

from typing import Any

from deapi_sdk._client import AsyncHTTPClient, SyncHTTPClient
from deapi_sdk._download import adownload_text, download_text
from deapi_sdk._exceptions import NotFoundError, ValidationError, sync_transcription_unavailable
from deapi_sdk._files import FileInput, normalize_file
from deapi_sdk._payload import drop_none, form_bool, webhook_fields
from deapi_sdk._polling import AsyncJob, Job
from deapi_sdk.transcript import Transcript, parse_transcript
from deapi_sdk.types.common import JobResult, PriceResult
from deapi_sdk.types.transcription import SyncTranscriptionResult

# The model used by ``transcribe_sync()`` unless another is passed.
SYNC_TRANSCRIPTION_MODEL = "FluidSpeechPro"
# Appended to a 422 on the audio (``source_file``, or ``duration_seconds`` on a quote); the API
# message itself states the current limit. The wording differs between endpoints, so the field
# is matched, never the text.
_SYNC_LIMIT_HINT = (
    "Fast transcription is for short audio clips; "
    "for longer audio use the regular transcription, client.transcription.create()."
)
_SYNC_PRICE_LIMIT_HINT = (
    "Fast transcription is for short audio clips; "
    "for longer audio quote the regular transcription, client.transcription.create_price()."
)
_LIMITED_FIELDS = ("source_file", "duration_seconds")


def _transcription_fields(
    *,
    model: str,
    include_ts: bool | None,
    ts_level: str | None,
    diarize: bool | None,
    lang: str | None,
    include_metadata: bool | None,
) -> dict[str, Any]:
    """Fields shared by the job and price payloads (None values dropped).

    ``ts_level`` and ``diarize`` only mean something with timestamps on: the API
    turns timestamps on for ``diarize`` itself, and without them silently drops
    ``ts_level`` back to segments and returns no timestamps. So asking for either
    sends ``include_ts=True``, also over an explicit ``include_ts=False``.
    """
    if ts_level or diarize:
        include_ts = True
    return drop_none({
        "model": model,
        "include_ts": include_ts,
        "ts_level": ts_level,
        "diarize": diarize,
        "lang": lang,
        "include_metadata": include_metadata,
    })


def _form(fields: dict[str, Any]) -> dict[str, Any]:
    """Encode bools for a multipart body."""
    return {k: form_bool(v) if isinstance(v, bool) else v for k, v in fields.items()}


def _check_source(source_url: str | None, source_file: FileInput | None) -> None:
    if source_url is not None and source_file is not None:
        raise ValueError("Provide either 'source_url' or 'source_file', not both.")
    if source_url is None and source_file is None:
        raise ValueError("Either 'source_url' or 'source_file' is required.")


def _build_create(
    *,
    source_url: str | None,
    source_file: FileInput | None,
    model: str,
    include_ts: bool | None,
    ts_level: str | None,
    diarize: bool | None,
    lang: str | None,
    include_metadata: bool | None,
    return_result_in_response: bool | None,
    webhook_url: str | None,
    webhook_secret: str | None,
) -> dict[str, Any]:
    """Build the keyword arguments for ``post()`` (JSON for URLs, multipart for files)."""
    _check_source(source_url, source_file)
    fields = _transcription_fields(
        model=model, include_ts=include_ts, ts_level=ts_level, diarize=diarize,
        lang=lang, include_metadata=include_metadata,
    )
    fields.update(drop_none({"return_result_in_response": return_result_in_response}))
    fields.update(webhook_fields(webhook_url, webhook_secret))
    if source_file is not None:
        return {"data": _form(fields), "files": [("source_file", normalize_file(source_file, "source_file"))]}
    return {"json": {"source_url": source_url, **fields}}


def _build_price(
    *,
    source_url: str | None,
    source_file: FileInput | None,
    model: str,
    include_ts: bool | None,
    ts_level: str | None,
    diarize: bool | None,
    lang: str | None,
    include_metadata: bool | None,
    platform: str | None,
    duration_seconds: float | None,
) -> dict[str, Any]:
    fields = _transcription_fields(
        model=model, include_ts=include_ts, ts_level=ts_level, diarize=diarize,
        lang=lang, include_metadata=include_metadata,
    )
    fields.update(drop_none({"platform": platform, "duration_seconds": duration_seconds}))
    if source_url is not None and source_file is not None:
        raise ValueError("Provide either 'source_url' or 'source_file', not both.")
    if source_file is not None:
        return {"data": _form(fields), "files": [("source_file", normalize_file(source_file, "source_file"))]}
    if source_url is not None:
        fields["source_url"] = source_url
    return {"json": fields}


def _build_sync(
    *,
    source_file: FileInput,
    model: str,
    include_ts: bool | None,
    ts_level: str | None,
) -> dict[str, Any]:
    """Multipart ``post()`` arguments for the synchronous endpoint (always a file upload)."""
    if source_file is None:
        raise ValueError("'source_file' is required.")
    if ts_level:  # a level means nothing without timestamps; asking for one turns them on
        include_ts = True
    fields = drop_none({"model": model, "include_ts": include_ts, "ts_level": ts_level})
    return {"data": _form(fields), "files": [("source_file", normalize_file(source_file, "source_file"))]}


def _build_sync_price(
    *,
    model: str,
    source_file: FileInput | None,
    duration_seconds: float | None,
) -> dict[str, Any]:
    """Multipart ``post()`` arguments for the synchronous price endpoint.

    The endpoint takes ``multipart/form-data``, ``application/x-www-form-urlencoded`` or JSON (a
    file needs multipart). The SDK sends multipart either way, so a duration-only quote sends its
    text fields as ``(None, value)`` parts in ``files=`` (httpx would otherwise form-encode them).
    """
    if source_file is not None and duration_seconds is not None:
        raise ValueError("Provide either 'source_file' or 'duration_seconds', not both.")
    if source_file is None and duration_seconds is None:
        raise ValueError("Either 'source_file' or 'duration_seconds' is required.")
    parts: list[tuple[str, Any]] = [("model", (None, model))]
    if source_file is not None:
        parts.append(("source_file", normalize_file(source_file, "source_file")))
    else:
        parts.append(("duration_seconds", (None, str(duration_seconds))))
    return {"files": parts}


def _raise_sync_error(exc: NotFoundError | ValidationError, hint: str = _SYNC_LIMIT_HINT) -> None:
    """Re-raise a synchronous-transcription error in its more useful form; otherwise return.

    A 404 or a 422 on ``model`` becomes ``SyncTranscriptionUnavailableError``. A 422 on the audio
    (``source_file``: too long, too large or unreadable; ``duration_seconds`` on a quote: too long)
    stays a ``ValidationError``: the API message (which states the current limit) is kept and
    followed by ``hint``, a pointer to the regular transcription for longer audio; ``errors`` and
    ``body`` are unchanged.
    """
    unavailable = sync_transcription_unavailable(exc)
    if unavailable is not None:
        raise unavailable from exc
    if (
        type(exc) is ValidationError
        and any(field in exc.errors for field in _LIMITED_FIELDS)
        and hint not in exc.message
    ):
        raise ValidationError(
            f"{exc.message} {hint}",
            status_code=exc.status_code, body=exc.body, code=exc.code, errors=exc.errors,
        ) from exc


def _pick_result_source(result: JobResult, alt_format: str | None) -> tuple[str | None, str | None]:
    """Return ``(inline_text, url_to_download)`` for ``get_transcript``."""
    if alt_format is not None:
        alts = result.results_alt_formats or {}
        if alt_format not in alts:
            available = ", ".join(sorted(alts)) or "none"
            raise ValueError(f"No '{alt_format}' rendition on this job (available: {available}).")
        return None, alts[alt_format]
    if result.result:
        return result.result, None
    if result.result_url:
        return None, result.result_url
    raise ValueError(
        "The job result has neither an inline 'result' nor a 'result_url'. "
        "Submit with return_result_in_response=True or wait until the job is done."
    )


def _format_hint(output_format: str | None, alt_format: str | None) -> str | None:
    # A txt rendition is plain text whatever the model's primary format is.
    if alt_format is not None and alt_format.lower() in ("txt", "text"):
        return "text"
    return output_format


class Transcription:
    """Sync transcription resource: one endpoint for audio and video, URL or file.

    The result of a finished job is either a JSON document or plain text,
    depending on the model; ``get_transcript()`` returns both as a ``Transcript``.
    """

    def __init__(self, client: SyncHTTPClient) -> None:
        self._client = client

    def create(
        self,
        *,
        model: str,
        include_ts: bool | None = None,
        ts_level: str | None = None,
        diarize: bool | None = None,
        lang: str | None = None,
        include_metadata: bool | None = None,
        source_url: str | None = None,
        source_file: FileInput | None = None,
        return_result_in_response: bool | None = None,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
    ) -> Job:
        """Submit a transcription job via the unified endpoint.

        Provide either ``source_url`` (video/audio URL) or ``source_file``
        (audio/video file upload), not both.

        Args:
            model: Model slug, e.g. ``WhisperLargeV3Ct2``.
            include_ts: Return timestamps. Sent as True whenever ``ts_level`` or ``diarize`` is set.
            ts_level: ``segment``, ``word`` or ``char``; only levels the model lists
                under ``info.limits.timestamp_levels`` are accepted.
            diarize: Label speakers (models with ``supports_diarization``); implies timestamps.
            lang: ISO language code; unset or ``auto`` = detect.
            include_metadata: Return source info as ``metadata`` on the job status. Only URL sources have
                any (a file upload returns null and is never charged for the flag).
            webhook_secret: Key to sign webhooks with; requires ``webhook_url``.
        """
        kwargs = _build_create(
            source_url=source_url, source_file=source_file, model=model, include_ts=include_ts,
            ts_level=ts_level, diarize=diarize, lang=lang, include_metadata=include_metadata,
            return_result_in_response=return_result_in_response,
            webhook_url=webhook_url, webhook_secret=webhook_secret,
        )
        resp = self._client.post(self._client._resolve_endpoint("transcribe"), **kwargs)
        request_id = resp["data"]["request_id"]
        status_url = self._client._resolve_endpoint("request_status")
        return Job(request_id, self._client, status_url)

    def create_price(
        self,
        *,
        model: str,
        include_ts: bool | None = None,
        ts_level: str | None = None,
        diarize: bool | None = None,
        lang: str | None = None,
        include_metadata: bool | None = None,
        platform: str | None = None,
        source_url: str | None = None,
        source_file: FileInput | None = None,
        duration_seconds: float | None = None,
    ) -> PriceResult:
        """Calculate the price of a transcription.

        Pass the same ``ts_level`` / ``diarize`` / ``lang`` / ``include_metadata`` you will pass
        to ``create()``: a quote that omits them comes in under the real charge.
        ``platform`` (e.g. ``tiktok`` or ``instagram``) matters only when quoting from
        ``duration_seconds``. TikTok and Instagram URLs cannot be quoted: quote them by duration.
        """
        kwargs = _build_price(
            source_url=source_url, source_file=source_file, model=model, include_ts=include_ts,
            ts_level=ts_level, diarize=diarize, lang=lang, include_metadata=include_metadata,
            platform=platform, duration_seconds=duration_seconds,
        )
        resp = self._client.post(self._client._resolve_endpoint("transcribe_price"), **kwargs)
        return PriceResult.model_validate(resp.get("data", resp))

    def transcribe_sync(
        self,
        *,
        source_file: FileInput,
        model: str = SYNC_TRANSCRIPTION_MODEL,
        include_ts: bool | None = None,
        ts_level: str | None = None,
    ) -> SyncTranscriptionResult:
        """Fast transcription for short audio clips (voice notes, commands).

        The transcript comes back in the same call (no job, no polling). For longer audio use the
        regular transcription, ``create()``. The API sets the length and size limits; a file over
        them is rejected with a ``ValidationError`` on ``source_file`` that states the limit. The
        language is detected and returned.

        A 404 or a 422 on ``model`` means synchronous transcription is not available for the
        request; it is raised as ``SyncTranscriptionUnavailableError``.

        Args:
            source_file: A short audio clip (``Path``, ``bytes`` or a binary file object): mp3, wav,
                ogg, flac, aac, m4a/mp4 or webm.
            model: Synchronous transcription model.
            include_ts: Return timed ``segments``. Sent as True whenever ``ts_level`` is set.
            ts_level: ``segment`` (the default with timestamps) or ``word`` (segments with ``words``).

        Raises:
            SyncTranscriptionUnavailableError: Synchronous transcription is not available for this
                request (a 404, or a 422 on ``model``).
            ValidationError: Bad file (too long, too large, unsupported type) or other bad input;
                a ``source_file`` error also points to ``create()``.
            InsufficientBalanceError: Not enough credit.
        """
        kwargs = _build_sync(source_file=source_file, model=model, include_ts=include_ts, ts_level=ts_level)
        try:
            resp = self._client.post(self._client._resolve_endpoint("transcribe_sync"), **kwargs)
        except (NotFoundError, ValidationError) as exc:
            _raise_sync_error(exc)
            raise
        return SyncTranscriptionResult.model_validate(resp.get("data", resp))

    def transcribe_sync_price(
        self,
        *,
        model: str = SYNC_TRANSCRIPTION_MODEL,
        source_file: FileInput | None = None,
        duration_seconds: float | None = None,
    ) -> PriceResult:
        """Price of fast transcription for short audio clips (``transcribe_sync()``).

        Quotes from the file or from ``duration_seconds`` (not both); billed per second of audio.
        The endpoint takes multipart, urlencoded or JSON bodies; the SDK sends multipart (a file
        needs it). For longer audio quote the regular transcription with ``create_price()``. Raises
        ``SyncTranscriptionUnavailableError`` like ``transcribe_sync()``. Audio over the API's
        limits (a ``source_file`` or a ``duration_seconds`` that is too long) is a
        ``ValidationError`` with the API's message, followed by a pointer to ``create_price()``.
        """
        kwargs = _build_sync_price(model=model, source_file=source_file, duration_seconds=duration_seconds)
        try:
            resp = self._client.post(self._client._resolve_endpoint("transcribe_sync_price"), **kwargs)
        except (NotFoundError, ValidationError) as exc:
            _raise_sync_error(exc, _SYNC_PRICE_LIMIT_HINT)
            raise
        return PriceResult.model_validate(resp.get("data", resp))

    def get_transcript(
        self,
        result: JobResult,
        *,
        output_format: str | None = None,
        alt_format: str | None = None,
    ) -> Transcript:
        """Turn a finished job's result into a ``Transcript``.

        Uses the inline ``result`` when present, otherwise downloads ``result_url``.
        The download is a plain GET that carries **no** Authorization header (result
        URLs are storage URLs; the API key must not leak to them).
        A server must not pass a URL it got from an untrusted source: the download uses a plain HTTP
        client that follows redirects and honours proxy environment variables.

        Args:
            result: ``job.wait()`` / ``job.status()`` result.
            output_format: The model card's ``info.limits.output_format`` (``"json"``);
                ``"text"`` forces plain text. Auto-detected when omitted.
            alt_format: Pick a rendition from ``results_alt_formats`` (e.g. ``"txt"``)
                instead of the primary result.
        """
        inline, url = _pick_result_source(result, alt_format)
        if inline is None:
            inline = download_text(url, self._client._config.timeout)  # type: ignore[arg-type]
        return parse_transcript(inline, output_format=_format_hint(output_format, alt_format))


class AsyncTranscription:
    """Async transcription resource."""

    def __init__(self, client: AsyncHTTPClient) -> None:
        self._client = client

    async def create(
        self,
        *,
        model: str,
        include_ts: bool | None = None,
        ts_level: str | None = None,
        diarize: bool | None = None,
        lang: str | None = None,
        include_metadata: bool | None = None,
        source_url: str | None = None,
        source_file: FileInput | None = None,
        return_result_in_response: bool | None = None,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
    ) -> AsyncJob:
        """Submit a transcription job. See ``Transcription.create`` for the parameters."""
        kwargs = _build_create(
            source_url=source_url, source_file=source_file, model=model, include_ts=include_ts,
            ts_level=ts_level, diarize=diarize, lang=lang, include_metadata=include_metadata,
            return_result_in_response=return_result_in_response,
            webhook_url=webhook_url, webhook_secret=webhook_secret,
        )
        resp = await self._client.post(self._client._resolve_endpoint("transcribe"), **kwargs)
        request_id = resp["data"]["request_id"]
        status_url = self._client._resolve_endpoint("request_status")
        return AsyncJob(request_id, self._client, status_url)

    async def create_price(
        self,
        *,
        model: str,
        include_ts: bool | None = None,
        ts_level: str | None = None,
        diarize: bool | None = None,
        lang: str | None = None,
        include_metadata: bool | None = None,
        platform: str | None = None,
        source_url: str | None = None,
        source_file: FileInput | None = None,
        duration_seconds: float | None = None,
    ) -> PriceResult:
        """Calculate the price of a transcription. See ``Transcription.create_price``."""
        kwargs = _build_price(
            source_url=source_url, source_file=source_file, model=model, include_ts=include_ts,
            ts_level=ts_level, diarize=diarize, lang=lang, include_metadata=include_metadata,
            platform=platform, duration_seconds=duration_seconds,
        )
        resp = await self._client.post(self._client._resolve_endpoint("transcribe_price"), **kwargs)
        return PriceResult.model_validate(resp.get("data", resp))

    async def transcribe_sync(
        self,
        *,
        source_file: FileInput,
        model: str = SYNC_TRANSCRIPTION_MODEL,
        include_ts: bool | None = None,
        ts_level: str | None = None,
    ) -> SyncTranscriptionResult:
        """Fast transcription for short audio clips. See ``Transcription.transcribe_sync``."""
        kwargs = _build_sync(source_file=source_file, model=model, include_ts=include_ts, ts_level=ts_level)
        try:
            resp = await self._client.post(self._client._resolve_endpoint("transcribe_sync"), **kwargs)
        except (NotFoundError, ValidationError) as exc:
            _raise_sync_error(exc)
            raise
        return SyncTranscriptionResult.model_validate(resp.get("data", resp))

    async def transcribe_sync_price(
        self,
        *,
        model: str = SYNC_TRANSCRIPTION_MODEL,
        source_file: FileInput | None = None,
        duration_seconds: float | None = None,
    ) -> PriceResult:
        """Price of fast transcription. See ``Transcription.transcribe_sync_price``."""
        kwargs = _build_sync_price(model=model, source_file=source_file, duration_seconds=duration_seconds)
        try:
            resp = await self._client.post(self._client._resolve_endpoint("transcribe_sync_price"), **kwargs)
        except (NotFoundError, ValidationError) as exc:
            _raise_sync_error(exc, _SYNC_PRICE_LIMIT_HINT)
            raise
        return PriceResult.model_validate(resp.get("data", resp))

    async def get_transcript(
        self,
        result: JobResult,
        *,
        output_format: str | None = None,
        alt_format: str | None = None,
    ) -> Transcript:
        """Turn a finished job's result into a ``Transcript``.

        See ``Transcription.get_transcript``; the download sends no Authorization header.
        A server must not pass a URL it got from an untrusted source: the download uses a plain HTTP
        client that follows redirects and honours proxy environment variables.
        """
        inline, url = _pick_result_source(result, alt_format)
        if inline is None:
            inline = await adownload_text(url, self._client._config.timeout)  # type: ignore[arg-type]
        return parse_transcript(inline, output_format=_format_hint(output_format, alt_format))
