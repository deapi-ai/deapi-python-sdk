from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import IO, Any, TypeAlias
from urllib.parse import unquote

import httpx

from deapi_sdk._cards import ModelCardCache, _CardCache
from deapi_sdk._config import ClientConfig
from deapi_sdk._constants import ENDPOINTS
from deapi_sdk._exceptions import (
    AccountSuspendedError,
    ActiveKeyLimitReachedError,
    AuthenticationError,
    DeapiError,
    InsufficientBalanceError,
    InsufficientPermissionsError,
    IpNotAllowedError,
    KeyLimitExceededError,
    ModelRetiredError,
    NetworkError,
    NotFoundError,
    PayloadTooLargeError,
    PaymentRequiredError,
    PermissionDeniedError,
    RateLimitError,
    ServerError,
    ValidationError,
    clip_message,
)

# Multipart file parts accepted by the low-level ``request()`` / ``post()``, mirroring what httpx
# accepts (a mapping or a sequence of (field, part) pairs; content as bytes or a binary file object,
# optionally with a filename, content type and headers). Resource methods build these from
# ``FileInput`` via ``normalize_file``; a plain ``str`` is deliberately not allowed as content.
FileContent: TypeAlias = IO[bytes] | bytes
FilePart: TypeAlias = (
    FileContent
    | tuple[str | None, FileContent]
    | tuple[str | None, FileContent, str | None]
    | tuple[str | None, FileContent, str | None, Mapping[str, str]]
)
RequestFiles: TypeAlias = Mapping[str, FilePart] | Sequence[tuple[str, FilePart]]


# HTTP methods ``client.request()`` sends.
ALLOWED_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})


def check_method(method: str) -> str:
    """``method`` upper-cased; a ``ValueError`` unless it is one of :data:`ALLOWED_METHODS`."""
    if not isinstance(method, str) or method.strip().upper() not in ALLOWED_METHODS:
        raise ValueError(f"method must be one of {', '.join(sorted(ALLOWED_METHODS))}, not {method!r}")
    return method.strip().upper()


def _has_control(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def check_request_files(files: Any) -> None:
    """Check the multipart parts given to ``client.request(files=...)`` before they are sent.

    A part's content type and extra headers become header lines of the part, so they must be
    strings without line breaks or other control characters (header names also without ``:``);
    otherwise ``ValueError`` (``TypeError`` for a value of the wrong type). Filenames and field
    names need no check: httpx escapes them.
    """
    if files is None:
        return
    items = files.items() if isinstance(files, Mapping) else files
    for item in items:
        if not (isinstance(item, tuple) and len(item) == 2):
            raise TypeError("files must be a mapping, or a sequence of (field, part) pairs")
        field, part = item
        if not isinstance(part, tuple):
            continue
        if len(part) >= 3 and part[2] is not None:
            if not isinstance(part[2], str):
                raise TypeError(f"files[{field!r}]: the content type must be a str or None")
            if _has_control(part[2]):
                raise ValueError(f"files[{field!r}]: the content type must not contain control characters")
        if len(part) >= 4 and part[3] is not None:
            if not isinstance(part[3], Mapping):
                raise TypeError(f"files[{field!r}]: the part headers must be a mapping")
            for name, value in part[3].items():
                if not (isinstance(name, str) and isinstance(value, str)):
                    raise TypeError(f"files[{field!r}]: part header names and values must be str")
                if _has_control(name) or ":" in name or _has_control(value):
                    raise ValueError(f"files[{field!r}]: part header {name!r} has a control character or ':'")


def _fully_decoded(path: str) -> str:
    """``path`` percent-decoded until it no longer changes (bounded), for the safety checks only."""
    for _ in range(8):
        decoded = unquote(path)
        if decoded == path:
            return path
        path = decoded
    return path


class BaseClient:
    """Shared logic for sync and async HTTP clients."""

    def __init__(
        self,
        config: ClientConfig,
        *,
        model_cache: ModelCardCache | None = None,
        model_cache_key: str | None = None,
    ) -> None:
        self._config = config
        # Model catalogue for card defaults: a private one, or a cache shared by many clients
        # where this client's catalogue is found under an HMAC of its key (see ModelCardCache).
        self._model_cache = model_cache if model_cache is not None else ModelCardCache(max_entries=1, max_unconfirmed=1)
        self._model_cache_key = self._model_cache._key_for(config.api_key, config.base_url, model_cache_key)

    @property
    def _card_cache(self) -> _CardCache:
        """This client's catalogue in its model cache."""
        return self._model_cache._entry(self._model_cache_key)

    def _resolve_endpoint(self, operation: str) -> str:
        """Resolve an operation name to a full URL."""
        path = ENDPOINTS.get(operation)
        if path is None:
            raise DeapiError(f"Unknown API operation '{operation}'")
        return f"{self._config.base_url}{self._config.api_prefix}/{path}"

    def _resolve_path(self, path: str) -> str:
        """Full URL of an API path relative to the version prefix, e.g. ``images/generations``.

        Only a relative path is accepted, so a request can never be pointed at another host (the
        API key travels with it) or outside the API prefix: an absolute or scheme-relative URL, a
        ``.`` / ``..`` segment (also as ``..;x``), a backslash, a control character, a query or a
        fragment is a ``ValueError``. The checks run on the path as given and on its fully
        percent-decoded form, so ``%2e%2e`` or ``%2f`` cannot stand in for them. Pass query
        parameters as ``params``.
        """
        if not isinstance(path, str):
            raise TypeError(f"path must be a str, not {type(path).__name__}")
        cleaned = path.strip().lstrip("/")
        if not cleaned:
            raise ValueError("path is empty")
        decoded = _fully_decoded(cleaned)
        for form in (cleaned, decoded):
            if "?" in form or "#" in form:
                raise ValueError(f"path must not contain a query or fragment (use params=): {path!r}")
            if "://" in form or form.startswith("/") or "\\" in form:
                raise ValueError(f"path must be relative to the API prefix, not a URL: {path!r}")
            if _has_control(form):
                raise ValueError(f"path must not contain control characters: {path!r}")
            if any(segment.split(";", 1)[0] in (".", "..") for segment in form.split("/")):
                raise ValueError(f"path must not contain '.' or '..' segments: {path!r}")
        if path.strip().startswith("//"):
            raise ValueError(f"path must be relative to the API prefix, not a URL: {path!r}")
        return f"{self._config.base_url}{self._config.api_prefix}/{cleaned}"

    def _resolve_oai(self, path: str) -> str:
        """Full URL of a path on the OpenAI-compatible API (``oai_base_url``), e.g. ``chat/completions``."""
        return f"{self._config.oai_base_url.rstrip('/')}/{path.lstrip('/')}"

    def _default_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._config.api_key}",
            "Accept": "application/json",
            "User-Agent": self._config._user_agent,
        }

    @staticmethod
    def _parse_retry_after(value: str | None) -> float:
        """Parse a Retry-After header (seconds or HTTP-date) into seconds; garbage -> 0.0."""
        if not value:
            return 0.0
        value = value.strip()
        try:
            seconds = float(value)
        except ValueError:
            try:
                when = parsedate_to_datetime(value)
            except (TypeError, ValueError, IndexError):
                return 0.0
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)
            return max((when - datetime.now(UTC)).total_seconds(), 0.0)
        if math.isnan(seconds) or math.isinf(seconds):
            return 0.0
        return max(seconds, 0.0)

    @staticmethod
    def _to_float(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            return None
        try:
            return float(value)
        except ValueError:
            return None

    def _raise_for_status(self, response: httpx.Response) -> None:
        """Map HTTP error responses to typed exceptions."""
        if response.is_success:
            return

        status = response.status_code
        try:
            parsed = response.json()
        except Exception:
            parsed = None
        body: dict[str, Any] = parsed if isinstance(parsed, dict) else {}

        # The OpenAI-compatible API wraps errors as {"error": {"message", "type", "code", "param"}}.
        envelope = body.get("error")
        oai_error: dict[str, Any] | None = envelope if isinstance(envelope, dict) else None
        source = oai_error if oai_error is not None else body

        message: Any = source.get("message")
        if (not isinstance(message, str) or not message) and oai_error is None:
            message = body.get("error")
        if not isinstance(message, str) or not message:
            message = response.text or f"HTTP {status}"
        message = clip_message(message)  # a non-JSON body (an HTML error page) can be large

        raw_code = source.get("code")
        code = raw_code if isinstance(raw_code, str) and raw_code else None
        kwargs: dict[str, Any] = {"status_code": status, "body": body, "code": code}

        if oai_error is not None:
            # "Out of credit" (429 insufficient_quota, or an insufficient_balance code): not a rate
            # limit, so never retried.
            if oai_error.get("type") == "insufficient_quota" or code in ("insufficient_quota", "insufficient_balance"):
                kwargs["code"] = code or "insufficient_quota"
                raise InsufficientBalanceError(message, **kwargs)
            if status == 400:
                param = oai_error.get("param")
                errors = {param: [message]} if isinstance(param, str) and param else None
                raise ValidationError(message, **kwargs, errors=errors)

        if status == 401:
            raise AuthenticationError(message, **kwargs)

        if status == 402:
            if code == "key_limit_exceeded":
                resets_at = body.get("resets_at")
                raise KeyLimitExceededError(
                    message,
                    **kwargs,
                    limit=self._to_float(body.get("limit")),
                    used=self._to_float(body.get("used")),
                    remaining=self._to_float(body.get("remaining")),
                    resets_at=resets_at if isinstance(resets_at, str) else None,
                )
            raise PaymentRequiredError(message, **kwargs)

        if status == 403:
            if code == "ip_not_allowed":
                raise IpNotAllowedError(message, **kwargs)
            if code == "insufficient_permissions":
                raise InsufficientPermissionsError(message, **kwargs)
            if code is None:
                # Only a code-less 403 means the account is suspended.
                raise AccountSuspendedError(message, **kwargs)
            raise PermissionDeniedError(message, **kwargs)

        if status == 404:
            raise NotFoundError(message, **kwargs)

        if status == 410 and (code == "model_retired" or "retired_at" in body or "retired_at" in source):
            # The native API puts these at the top level, the OpenAI-compatible API inside "error".
            retired_at = body.get("retired_at") or source.get("retired_at")
            replacement = body.get("replacement") or source.get("replacement")
            raise ModelRetiredError(
                message,
                **kwargs,
                retired_at=retired_at if isinstance(retired_at, str) else None,
                replacement=replacement if isinstance(replacement, str) else None,
            )

        if status == 413:
            raise PayloadTooLargeError(message, **kwargs)

        if status == 422:
            errors = body.get("errors")
            if code == "insufficient_balance" or (isinstance(errors, dict) and "balance" in errors):
                raise InsufficientBalanceError(message, **kwargs, errors=errors)
            if code == "active_key_limit_reached":
                raise ActiveKeyLimitReachedError(message, **kwargs, errors=errors)
            raise ValidationError(message, **kwargs, errors=errors)

        if status == 429:
            raise RateLimitError(
                message,
                **kwargs,
                retry_after=self._parse_retry_after(response.headers.get("Retry-After")),
                limit_type=response.headers.get("X-RateLimit-Type", ""),
            )

        if status >= 500:
            raise ServerError(message, **kwargs)

        raise DeapiError(message, **kwargs)

    @staticmethod
    def _parse_success(response: httpx.Response) -> Any:
        """Parse a 2xx body: JSON, or ``{}`` when empty (e.g. 204)."""
        if not response.content:
            return {}
        try:
            return response.json()
        except ValueError as exc:
            raise DeapiError(
                f"Invalid JSON in response (HTTP {response.status_code})",
                status_code=response.status_code,
            ) from exc

    @staticmethod
    def _wrap_transport_error(exc: httpx.TransportError) -> NetworkError:
        err = NetworkError(str(exc))
        # Connection never established -> request provably never reached the server.
        err._never_sent = isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))  # type: ignore[attr-defined]
        return err

    def _should_retry(
        self, exc: Exception, attempt: int, method: str = "GET", rate_limited: int = 0
    ) -> float | None:
        """Determine if a request should be retried and return wait time in seconds.

        GET/HEAD/OPTIONS are retried on 429, 5xx and network errors. Other methods
        (POST/PATCH/DELETE) are retried only if the request provably did not reach
        processing: 429, or a connection that was never established. Retrying anything
        else could resubmit (and double-charge) a job the server already accepted.

        A 429 is retried after its Retry-After (at least 1 s) only when that is at most
        ``max_retry_after``; a longer one is raised at once. ``rate_limited`` is how many
        429s of this request were already retried: a POST/PATCH/DELETE gets at most
        ``post_rate_limit_retries`` of them (when set).

        Returns None if no retry should happen.
        """
        if attempt >= self._config.max_retries:
            return None

        safe = method.upper() in ("GET", "HEAD", "OPTIONS")

        if isinstance(exc, RateLimitError):
            # A 429 was refused before processing, so resending cannot double-charge; the cost is
            # the wait. Waiting less than the server asks would only earn another 429, so a
            # Retry-After over the cap is raised now (its value stays on exc.retry_after).
            limit = self._config.post_rate_limit_retries
            if not safe and limit is not None and rate_limited >= limit:
                return None
            if exc.retry_after > self._config.max_retry_after:
                return None
            return min(max(exc.retry_after, 1.0), self._config.max_retry_after)

        if isinstance(exc, ServerError):
            return min(2.0 ** attempt, 8.0) if safe else None

        if isinstance(exc, NetworkError) and (safe or getattr(exc, "_never_sent", False)):
            return min(2.0 ** attempt, 8.0)

        return None


class SyncHTTPClient(BaseClient):
    """Synchronous HTTP client with retry logic.

    An ``httpx.Client`` may be injected so many per-user clients share one
    connection pool. Auth is sent per request (not baked into the transport),
    so a shared client serves every user with the right token. A caller-injected
    client is not closed by :meth:`close` unless ``owns_http_client=True``.
    """

    def __init__(
        self,
        config: ClientConfig,
        http_client: httpx.Client | None = None,
        *,
        owns_http_client: bool | None = None,
        model_cache: ModelCardCache | None = None,
        model_cache_key: str | None = None,
    ) -> None:
        super().__init__(config, model_cache=model_cache, model_cache_key=model_cache_key)
        self._headers = self._default_headers()
        if http_client is not None:
            self._http = http_client
            self._owns_http = bool(owns_http_client)
        else:
            self._http = httpx.Client(timeout=config.timeout)
            self._owns_http = True if owns_http_client is None else owns_http_client

    @property
    def owns_http_client(self) -> bool:
        return self._owns_http

    def close(self) -> None:
        # Only close a transport we created; never close one the caller injected.
        if self._owns_http:
            self._http.close()

    def request(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: RequestFiles | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        response = self._send(method, url, json=json, data=data, files=files, params=params, timeout=timeout)
        return self._parse_success(response)

    def request_response(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
        retry: bool = True,
    ) -> httpx.Response:
        """Like ``request()``, but return the read ``httpx.Response`` (to look at headers).

        ``retry=False`` sends the request exactly once, whatever the error.
        """
        return self._send(method, url, json=json, params=params, timeout=timeout, retry=retry)

    def open_stream(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        timeout: float | None = None,
        retry: bool = True,
    ) -> httpx.Response:
        """Send a request and return the response with its body still unread; the caller closes it.

        Error statuses are raised (with the same retry policy as ``request()``, or none with
        ``retry=False``) before returning.
        """
        return self._send(method, url, json=json, timeout=timeout, stream=True, retry=retry)

    def _send(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: RequestFiles | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
        stream: bool = False,
        retry: bool = True,
    ) -> httpx.Response:
        last_exc: Exception | None = None
        request_timeout: Any = httpx.USE_CLIENT_DEFAULT if timeout is None else timeout
        attempts = self._config.max_retries + 1 if retry else 1
        rate_limited = 0  # 429s of this request already retried

        for attempt in range(attempts):
            try:
                if stream:
                    request = self._http.build_request(
                        method, url, json=json, params=params, headers=self._headers, timeout=request_timeout,
                    )
                    response = self._http.send(request, stream=True)
                    if not response.is_success:
                        try:
                            response.read()
                        finally:
                            response.close()
                else:
                    response = self._http.request(
                        method,
                        url,
                        json=json,
                        data=data,
                        files=files,
                        params=params,
                        headers=self._headers,
                        timeout=request_timeout,
                    )
                self._raise_for_status(response)
                return response
            except (RateLimitError, ServerError, NetworkError) as exc:
                last_exc = exc
                wait = self._should_retry(exc, attempt, method, rate_limited) if retry else None
                if wait is not None:
                    rate_limited += isinstance(exc, RateLimitError)
                    time.sleep(wait)
                    continue
                raise
            except httpx.TransportError as exc:
                last_exc = self._wrap_transport_error(exc)
                wait = self._should_retry(last_exc, attempt, method) if retry else None
                if wait is not None:
                    time.sleep(wait)
                    continue
                raise last_exc from exc

        raise last_exc  # type: ignore[misc]

    def get(self, url: str, *, params: dict[str, Any] | None = None) -> Any:
        return self.request("GET", url, params=params)

    def post(
        self,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: RequestFiles | None = None,
    ) -> Any:
        return self.request("POST", url, json=json, data=data, files=files)

    def patch(self, url: str, *, json: dict[str, Any] | None = None) -> Any:
        return self.request("PATCH", url, json=json)

    def delete(self, url: str) -> Any:
        return self.request("DELETE", url)


class AsyncHTTPClient(BaseClient):
    """Asynchronous HTTP client with retry logic.

    An ``httpx.AsyncClient`` may be injected so many per-user clients share one
    connection pool. Auth is sent per request (not baked into the transport),
    so a shared client serves every user with the right token. A caller-injected
    client is not closed by :meth:`close` unless ``owns_http_client=True``.
    """

    def __init__(
        self,
        config: ClientConfig,
        http_client: httpx.AsyncClient | None = None,
        *,
        owns_http_client: bool | None = None,
        model_cache: ModelCardCache | None = None,
        model_cache_key: str | None = None,
    ) -> None:
        super().__init__(config, model_cache=model_cache, model_cache_key=model_cache_key)
        self._headers = self._default_headers()
        if http_client is not None:
            self._http = http_client
            self._owns_http = bool(owns_http_client)
        else:
            self._http = httpx.AsyncClient(timeout=config.timeout)
            self._owns_http = True if owns_http_client is None else owns_http_client

    @property
    def owns_http_client(self) -> bool:
        return self._owns_http

    async def close(self) -> None:
        # Only close a transport we created; never close one the caller injected.
        if self._owns_http:
            await self._http.aclose()

    async def request(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: RequestFiles | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        response = await self._send(
            method, url, json=json, data=data, files=files, params=params, timeout=timeout
        )
        return self._parse_success(response)

    async def request_response(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
        retry: bool = True,
    ) -> httpx.Response:
        """Like ``request()``, but return the read ``httpx.Response`` (to look at headers).

        ``retry=False`` sends the request exactly once, whatever the error.
        """
        return await self._send(method, url, json=json, params=params, timeout=timeout, retry=retry)

    async def open_stream(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        timeout: float | None = None,
        retry: bool = True,
    ) -> httpx.Response:
        """Send a request and return the response with its body still unread; the caller closes it.

        Error statuses are raised (with the same retry policy as ``request()``, or none with
        ``retry=False``) before returning.
        """
        return await self._send(method, url, json=json, timeout=timeout, stream=True, retry=retry)

    async def _send(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: RequestFiles | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
        stream: bool = False,
        retry: bool = True,
    ) -> httpx.Response:
        last_exc: Exception | None = None
        request_timeout: Any = httpx.USE_CLIENT_DEFAULT if timeout is None else timeout
        attempts = self._config.max_retries + 1 if retry else 1
        rate_limited = 0  # 429s of this request already retried

        for attempt in range(attempts):
            try:
                if stream:
                    request = self._http.build_request(
                        method, url, json=json, params=params, headers=self._headers, timeout=request_timeout,
                    )
                    response = await self._http.send(request, stream=True)
                    if not response.is_success:
                        try:
                            await response.aread()
                        finally:
                            await response.aclose()
                else:
                    response = await self._http.request(
                        method,
                        url,
                        json=json,
                        data=data,
                        files=files,
                        params=params,
                        headers=self._headers,
                        timeout=request_timeout,
                    )
                self._raise_for_status(response)
                return response
            except (RateLimitError, ServerError, NetworkError) as exc:
                last_exc = exc
                wait = self._should_retry(exc, attempt, method, rate_limited) if retry else None
                if wait is not None:
                    rate_limited += isinstance(exc, RateLimitError)
                    await asyncio.sleep(wait)
                    continue
                raise
            except httpx.TransportError as exc:
                last_exc = self._wrap_transport_error(exc)
                wait = self._should_retry(last_exc, attempt, method) if retry else None
                if wait is not None:
                    await asyncio.sleep(wait)
                    continue
                raise last_exc from exc

        raise last_exc  # type: ignore[misc]

    async def get(self, url: str, *, params: dict[str, Any] | None = None) -> Any:
        return await self.request("GET", url, params=params)

    async def post(
        self,
        url: str,
        *,
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: RequestFiles | None = None,
    ) -> Any:
        return await self.request("POST", url, json=json, data=data, files=files)

    async def patch(self, url: str, *, json: dict[str, Any] | None = None) -> Any:
        return await self.request("PATCH", url, json=json)

    async def delete(self, url: str) -> Any:
        return await self.request("DELETE", url)
