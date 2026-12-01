from __future__ import annotations

from typing import Any

# Longest error text the SDK builds from a response body (message, detail). A client-side bound so an
# unexpected body (an HTML error page, a huge field list) cannot flood logs or a caller's output.
MAX_MESSAGE_LENGTH = 2000


def clip_message(text: str, limit: int = MAX_MESSAGE_LENGTH) -> str:
    """``text`` cut to ``limit`` characters, ending in an ellipsis when it was longer."""
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


class DeapiError(Exception):
    """Base exception for all SDK errors.

    ``code`` is the machine-readable error code the API sends next to ``message``
    (e.g. ``invalid_key``, ``ip_not_allowed``), or ``None`` when absent.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: dict | None = None,  # type: ignore[type-arg]
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.body = body
        if code is None and isinstance(body, dict) and isinstance(body.get("code"), str):
            code = body["code"]
        self.code = code

    @property
    def detail(self) -> str:
        """``message`` followed by every field error the API listed, for showing to a person or an LLM.

        The API's own 422 message repeats only the first field error ("... (and 1 more error)"), and
        some answers carry a generic message, so the cause is in ``errors``. ``detail`` reads
        ``message [field: error; field: error]``; it is just ``message`` when the body lists no field
        errors, or only the one ``message`` already states. ``message`` itself is unchanged.
        """
        errors = getattr(self, "errors", None)
        if not isinstance(errors, dict) or not errors:
            errors = _normalize_errors(self.body.get("errors")) if isinstance(self.body, dict) else {}
        return format_error_detail(self.message, errors)


def format_error_detail(message: str, errors: dict[str, list[str]] | None) -> str:
    """``message`` followed by each field error in ``errors`` (``{field: [messages]}``).

    The text of :attr:`DeapiError.detail`; usable on an error body from elsewhere (normalise it
    first: each value a list of strings). A list without field names (key ``"_"``) is listed as is.
    The result is cut to ``MAX_MESSAGE_LENGTH`` characters (ending in an ellipsis).
    """
    details = [
        msg if field == "_" else f"{field}: {msg}"
        for field, msgs in (errors or {}).items()
        for msg in msgs
    ]
    if not details or (len(details) == 1 and details[0].endswith(message)):
        return clip_message(message)
    return clip_message(f"{message} [{'; '.join(details)}]")


class AuthenticationError(DeapiError):
    """401 — Missing, invalid, expired or revoked API key (see ``code``)."""


class PaymentRequiredError(DeapiError):
    """402 — Payment required (the API key's spend limit)."""


class KeyLimitExceededError(PaymentRequiredError):
    """402 ``key_limit_exceeded`` — the API key's spend limit is used up.

    This is the per-key spend limit, not the account balance (see ``InsufficientBalanceError``).
    ``resets_at`` is the raw value from the API (ISO datetime string or ``None``).
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 402,
        body: dict | None = None,  # type: ignore[type-arg]
        code: str | None = None,
        limit: float | None = None,
        used: float | None = None,
        remaining: float | None = None,
        resets_at: str | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, body=body, code=code)
        self.limit = limit
        self.used = used
        self.remaining = remaining
        self.resets_at = resets_at


class PermissionDeniedError(DeapiError):
    """403 — The request is forbidden. Inspect ``code`` for the reason."""


class AccountSuspendedError(PermissionDeniedError):
    """403 without a code — Account suspended."""


class IpNotAllowedError(PermissionDeniedError):
    """403 ``ip_not_allowed`` — caller IP is outside the API key's IP allowlist."""


class InsufficientPermissionsError(PermissionDeniedError):
    """403 ``insufficient_permissions`` — the key's role cannot call this (admin-only) endpoint."""


class NotFoundError(DeapiError):
    """404 — Resource not found."""


class WebSearchUnavailableError(NotFoundError):
    """404 from a web search or web contents endpoint: web search is not available for this account.

    Web search and contents are in limited availability; accounts without access get a 404.
    """


class ModelRetiredError(DeapiError):
    """410 ``model_retired`` — the requested model has been retired.

    Raised for a 410 whose ``code`` is ``model_retired`` (or whose body has ``retired_at``); any
    other 410 stays a plain ``DeapiError``.

    ``message`` is the API's notice (it names the replacement when there is one);
    ``retired_at`` (ISO date) and ``replacement`` (model slug) are taken from the response
    when present. Nothing was charged and no job was created.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 410,
        body: dict | None = None,  # type: ignore[type-arg]
        code: str | None = None,
        retired_at: str | None = None,
        replacement: str | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, body=body, code=code)
        self.retired_at = retired_at
        self.replacement = replacement


class PayloadTooLargeError(DeapiError):
    """413 — Uploaded payload exceeds the size limit."""


def _normalize_errors(errors: Any) -> dict[str, list[str]]:
    if isinstance(errors, dict):
        return {
            str(k): [str(m) for m in v] if isinstance(v, (list, tuple)) else [str(v)]
            for k, v in errors.items()
        }
    if isinstance(errors, (list, tuple)) and errors:
        return {"_": [str(m) for m in errors]}
    return {}


class ValidationError(DeapiError):
    """422 — Request validation failed."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 422,
        body: dict | None = None,  # type: ignore[type-arg]
        errors: Any = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, body=body, code=code)
        self.errors: dict[str, list[str]] = _normalize_errors(errors)


class InsufficientBalanceError(ValidationError):
    """422 ``insufficient_balance`` — not enough credits on the account."""


class ActiveKeyLimitReachedError(ValidationError):
    """422 ``active_key_limit_reached`` — would exceed the maximum number of active API keys."""


class SyncTranscriptionUnavailableError(DeapiError):
    """Synchronous transcription is not available for this request.

    Raised by ``transcription.transcribe_sync()`` and ``transcribe_sync_price()`` for a 404, or for a
    422 that rejects ``model``. Every instance is also a ``NotFoundError`` (404) or a
    ``ValidationError`` (422, with ``errors["model"]``), so handlers for those keep working.
    Use the regular transcription, ``transcription.create()``, instead.
    """


class _SyncTranscriptionNotFoundError(SyncTranscriptionUnavailableError, NotFoundError):
    """404 from a synchronous transcription endpoint."""


class _SyncTranscriptionModelError(SyncTranscriptionUnavailableError, ValidationError):
    """422 on ``model`` from a synchronous transcription endpoint."""


def sync_transcription_unavailable(exc: DeapiError) -> SyncTranscriptionUnavailableError | None:
    """Return the ``SyncTranscriptionUnavailableError`` for ``exc``, or None if it is another error.

    A 404 (``NotFoundError``) or a 422 whose ``errors`` name ``model`` means synchronous
    transcription is not available for the request. Other 422s (the file, the balance) are left as they are.
    """
    kwargs: dict[str, Any] = {"status_code": exc.status_code, "body": exc.body, "code": exc.code}
    if isinstance(exc, NotFoundError):
        return _SyncTranscriptionNotFoundError(exc.message, **kwargs)
    if (
        type(exc) is ValidationError  # not InsufficientBalanceError etc.
        and "model" in exc.errors
    ):
        return _SyncTranscriptionModelError(exc.message, **kwargs, errors=exc.errors)
    return None


def is_sync_transcription_unavailable(error: BaseException) -> bool:
    """True when ``error`` (from a synchronous transcription endpoint) means it is not available.

    A 404 or a 422 on ``model`` means synchronous transcription is not available for the request.
    The SDK's own ``transcribe_sync()`` and ``transcribe_sync_price()`` already
    raise ``SyncTranscriptionUnavailableError`` for these; this is for requests sent another way
    (``client.request()``). Other 422s (the file, the balance) are False.
    """
    if isinstance(error, SyncTranscriptionUnavailableError):
        return True
    return isinstance(error, DeapiError) and sync_transcription_unavailable(error) is not None


def is_web_search_unavailable(error: BaseException) -> bool:
    """True when ``error`` (from a web search or web contents endpoint) means the account has no access.

    Web search is in limited availability: an account without access gets a 404 on every web
    endpoint. ``client.web`` already raises ``WebSearchUnavailableError`` for it; this is for requests
    sent another way. Only meaningful for errors of the web endpoints (any 404 is True).
    """
    return isinstance(error, NotFoundError)


class RateLimitError(DeapiError):
    """429 — Rate limited."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 429,
        body: dict | None = None,  # type: ignore[type-arg]
        retry_after: float = 0.0,
        limit_type: str = "",
        code: str | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, body=body, code=code)
        self.retry_after = retry_after
        self.limit_type = limit_type


class ServerError(DeapiError):
    """5xx — Server-side error."""


class JobTimeoutError(DeapiError):
    """Polling timeout — job didn't complete within max_wait."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: dict | None = None,  # type: ignore[type-arg]
        code: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, body=body, code=code)
        self.request_id = request_id


class NetworkError(DeapiError):
    """Network connectivity error."""


class RealtimeError(DeapiError):
    """Fatal real-time (WebSocket) failure: the connection or channel subscription was refused.

    Raised for errors that reconnecting cannot fix, e.g. the server rejecting the
    channel authorization (a ``client_id`` that does not belong to the API key)
    or closing the connection with a "do not reconnect" code. ``close_code`` is
    the WebSocket close code when the failure came from one, else ``None``.
    """

    def __init__(
        self,
        message: str,
        *,
        close_code: int | None = None,
        status_code: int | None = None,
        body: dict | None = None,  # type: ignore[type-arg]
        code: str | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, body=body, code=code)
        self.close_code = close_code
