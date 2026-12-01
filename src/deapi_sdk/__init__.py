"""deAPI Python SDK — Official client for the deAPI distributed AI inference platform."""

from __future__ import annotations

import weakref
from typing import Any

import httpx

from deapi_sdk._cards import ModelCardCache
from deapi_sdk._client import AsyncHTTPClient, RequestFiles, SyncHTTPClient, check_method, check_request_files
from deapi_sdk._config import ClientConfig
from deapi_sdk._exceptions import (
    AccountSuspendedError,
    ActiveKeyLimitReachedError,
    AuthenticationError,
    DeapiError,
    InsufficientBalanceError,
    InsufficientPermissionsError,
    IpNotAllowedError,
    JobTimeoutError,
    KeyLimitExceededError,
    ModelRetiredError,
    NetworkError,
    NotFoundError,
    PayloadTooLargeError,
    PaymentRequiredError,
    PermissionDeniedError,
    RateLimitError,
    RealtimeError,
    ServerError,
    SyncTranscriptionUnavailableError,
    ValidationError,
    WebSearchUnavailableError,
    format_error_detail,
    is_sync_transcription_unavailable,
    is_web_search_unavailable,
)
from deapi_sdk._payload import form_bool, webhook_fields
from deapi_sdk._polling import AsyncJob, AsyncJobs, Job, Jobs
from deapi_sdk._realtime import AsyncRealtime, Realtime
from deapi_sdk._realtime._discovery import parse_websocket_config
from deapi_sdk._streaming import AsyncChatCompletionStream, ChatCompletionStream
from deapi_sdk._types import InferenceType, JobStatus
from deapi_sdk._version import __version__
from deapi_sdk.transcript import (
    Transcript,
    TranscriptSegment,
    TranscriptWord,
    parse_transcript,
    transcript_output_format,
)
from deapi_sdk.types.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionUsage,
    ChatModel,
    ChatModelPricing,
    ReasoningEffort,
)
from deapi_sdk.types.common import (
    Balance,
    JobResult,
    JobStatusEvent,
    JobSubmission,
    ModelInfo,
    ModelsResponse,
    PriceResult,
)
from deapi_sdk.types.transcription import SyncTranscriptionResult
from deapi_sdk.types.video import VideoDescription, VideoEvent, parse_video_description
from deapi_sdk.types.web import WebPage, WebResults
from deapi_sdk.types.websocket import WebSocketConfig, WebSocketConnection
from deapi_sdk.webhook import (
    InvalidSignatureError,
    JobPrice,
    WebhookEvent,
    WebhookEventData,
    construct_event,
    verify_signature,
)


def _attach_resources_sync(client: DeapiClient) -> None:
    from deapi_sdk.resources import (
        OCR,
        AccountResource,
        Audio,
        Chat,
        Embeddings,
        Images,
        KeysResource,
        Models,
        Prompts,
        Transcription,
        Video,
        Web,
    )
    client.images = Images(client._http_client)
    client.models = Models(client._http_client)
    client.audio = Audio(client._http_client)
    client.chat = Chat(client._http_client)
    client.transcription = Transcription(client._http_client)
    client.video = Video(client._http_client)
    client.web = Web(client._http_client)
    client.embeddings = Embeddings(client._http_client)
    client.prompts = Prompts(client._http_client)
    client.ocr = OCR(client._http_client)
    client.jobs = Jobs(client._http_client)
    client.account = AccountResource(client._http_client)
    client.keys = KeysResource(client._http_client)


def _attach_resources_async(client: AsyncDeapiClient) -> None:
    from deapi_sdk.resources import (
        AsyncAccountResource,
        AsyncAudio,
        AsyncChat,
        AsyncEmbeddings,
        AsyncImages,
        AsyncKeysResource,
        AsyncModels,
        AsyncOCR,
        AsyncPrompts,
        AsyncTranscription,
        AsyncVideo,
        AsyncWeb,
    )
    client.images = AsyncImages(client._http_client)
    client.models = AsyncModels(client._http_client)
    client.audio = AsyncAudio(client._http_client)
    client.chat = AsyncChat(client._http_client)
    client.transcription = AsyncTranscription(client._http_client)
    client.video = AsyncVideo(client._http_client)
    client.web = AsyncWeb(client._http_client)
    client.embeddings = AsyncEmbeddings(client._http_client)
    client.prompts = AsyncPrompts(client._http_client)
    client.ocr = AsyncOCR(client._http_client)
    client.jobs = AsyncJobs(client._http_client)
    client.account = AsyncAccountResource(client._http_client)
    client.keys = AsyncKeysResource(client._http_client)


class DeapiClient:
    """Synchronous deAPI client.

    ``fill_model_defaults`` (default on; env ``DEAPI_FILL_MODEL_DEFAULTS=0`` disables): generation
    parameters you leave unset (width, height, steps, frames, fps, lang, ...) are taken from the
    model card's ``info.defaults`` (one catalogue request per client, cached), and ``seed`` defaults
    to -1 (random) where the API requires it. Pass ``False`` to send exactly what you set.

    ``model_cache``: a :class:`ModelCardCache` shared by many clients, so each account's model
    catalogue is fetched once for all of them (by default every client keeps its own). Clients
    on one cache share a catalogue when they have the same API key and ``base_url``, or the same
    ``model_cache_key`` (e.g. an account id) when one is given. Derive ``model_cache_key`` only from
    an authenticated identity: clients with the same one share the catalogue and its fetch-failure
    state.

    Rate limits: a 429 is retried after its ``Retry-After`` when that is at most ``max_retry_after``
    seconds (default 60; a longer one raises ``RateLimitError`` at once, with ``retry_after``), up to
    ``max_retries`` times. ``post_rate_limit_retries`` caps those retries for POST / PATCH / DELETE
    (default: ``max_retries``). A 429 was refused before processing, so a retry never charges twice.

    ``client.chat`` (LLM chat) talks to deAPI's OpenAI-compatible API at ``oai_base_url``
    (env ``DEAPI_OAI_BASE_URL``, default ``https://oai.deapi.ai/v1``) with the same API key.

    Usage::

        client = DeapiClient(api_key="sk-...")
        job = client.images.generate(prompt="a cat in space", model="Flux1schnell", width=1024, height=1024, seed=42)
        result = job.wait()
        print(result.result_url)

    Or as a context manager::

        with DeapiClient(api_key="sk-...") as client:
            ...
    """

    images: Any
    models: Any
    audio: Any
    chat: Any
    transcription: Any
    video: Any
    web: Any
    embeddings: Any
    prompts: Any
    ocr: Any
    jobs: Any
    account: Any
    keys: Any

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        api_version: str | None = None,
        fill_model_defaults: bool | None = None,
        max_retry_after: float | None = None,
        post_rate_limit_retries: int | None = None,
        oai_base_url: str | None = None,
        http_client: httpx.Client | None = None,
        owns_http_client: bool | None = None,
        model_cache: ModelCardCache | None = None,
        model_cache_key: str | None = None,
    ) -> None:
        self._config = ClientConfig.from_env(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            api_version=api_version,
            fill_model_defaults=fill_model_defaults,
            max_retry_after=max_retry_after,
            post_rate_limit_retries=post_rate_limit_retries,
            oai_base_url=oai_base_url,
        )
        self._http_client = SyncHTTPClient(
            self._config,
            http_client,
            owns_http_client=owns_http_client,
            model_cache=model_cache,
            model_cache_key=model_cache_key,
        )
        self._realtime_sessions: weakref.WeakSet[Realtime] = weakref.WeakSet()
        self._attach_resources()

    def _attach_resources(self) -> None:
        _attach_resources_sync(self)

    def request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: RequestFiles | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        """Send a raw request to any deAPI endpoint and return the parsed JSON body.

        For endpoints the SDK has no typed method for yet. ``path`` is relative to the API version
        prefix (``"images/generations"`` is sent to ``{base_url}/api/v2/images/generations``); a
        full URL, a ``..`` segment (also percent-encoded), a backslash, a query or a fragment is a
        ``ValueError`` (pass ``params``). ``method`` is GET, POST, PUT, PATCH, DELETE, HEAD or OPTIONS.
        ``json`` is a JSON body; ``data`` (form fields) with ``files`` a multipart body, where
        ``files`` is a mapping or a sequence of ``(field, part)`` pairs as httpx takes them (a
        repeated field such as ``images[]`` needs the sequence). ``timeout`` overrides the
        client's for this request.

        Auth, errors and retries are those of the typed methods: an error status raises the
        matching :class:`DeapiError` subclass, ``GET`` is retried on 429, 5xx and network
        errors, every other method only on 429 or a connection that was never established.
        An empty 2xx body returns ``{}``; nothing is unwrapped (``data`` stays in the result).
        """
        check_request_files(files)
        return self._http_client.request(
            check_method(method),
            self._http_client._resolve_path(path),
            json=json,
            data=data,
            files=files,
            params=params,
            timeout=timeout,
        )

    def balance(self) -> Balance:
        """Get current account balance."""
        url = self._http_client._resolve_endpoint("balance")
        resp = self._http_client.get(url)
        return Balance.model_validate(resp.get("data", resp))

    def websocket_config(self) -> WebSocketConfig:
        """Realtime WebSocket parameters of this account (``GET /websocket``).

        Contains the Client ID, channel, event name, authorization endpoint and the
        connection details (host, port, TLS, public app key). No secrets.
        :meth:`realtime` uses it automatically when parameters are not supplied.
        """
        resp = self._http_client.get(self._http_client._resolve_endpoint("websocket"))
        return parse_websocket_config(resp)

    def realtime(
        self,
        client_id: str | int | None = None,
        *,
        ws_url: str | None = None,
        app_key: str | None = None,
        connect_timeout: float = 30.0,
    ) -> Realtime:
        """Real-time job status updates over WebSocket (needs ``pip install "deapi-sdk[ws]"``).

        Every parameter is optional. Each one is taken from the argument, else from its
        environment variable (``DEAPI_CLIENT_ID``, ``DEAPI_WS_URL``, ``DEAPI_WS_APP_KEY``),
        else from ``GET /websocket``, which the SDK calls once at connect time when
        something is still missing (see :meth:`websocket_config`). With all three
        set, no extra request is made. ``client_id`` is the Client ID shown in your
        deAPI dashboard; servers acting for many users should pass it explicitly.

        The connection opens on ``with`` / ``connect()``. It is closed together
        with this client.
        """
        session = Realtime(
            self._http_client, client_id=client_id, ws_url=ws_url, app_key=app_key, connect_timeout=connect_timeout
        )
        self._realtime_sessions.add(session)
        return session

    def close(self) -> None:
        """Close open realtime sessions and the underlying HTTP client."""
        for session in list(self._realtime_sessions):
            session.close()
        self._http_client.close()

    def __enter__(self) -> DeapiClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class AsyncDeapiClient:
    """Asynchronous deAPI client.

    Takes the same ``fill_model_defaults``, ``model_cache`` and ``model_cache_key`` options as
    :class:`DeapiClient`.

    Usage::

        async with AsyncDeapiClient(api_key="sk-...") as client:
            job = await client.images.generate(prompt="a cat in space", model="Flux1schnell", seed=42)
            result = await job.wait()
            print(result.result_url)
    """

    images: Any
    models: Any
    audio: Any
    chat: Any
    transcription: Any
    video: Any
    web: Any
    embeddings: Any
    prompts: Any
    ocr: Any
    jobs: Any
    account: Any
    keys: Any

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        api_version: str | None = None,
        fill_model_defaults: bool | None = None,
        max_retry_after: float | None = None,
        post_rate_limit_retries: int | None = None,
        oai_base_url: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        owns_http_client: bool | None = None,
        model_cache: ModelCardCache | None = None,
        model_cache_key: str | None = None,
    ) -> None:
        self._config = ClientConfig.from_env(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            api_version=api_version,
            fill_model_defaults=fill_model_defaults,
            max_retry_after=max_retry_after,
            post_rate_limit_retries=post_rate_limit_retries,
            oai_base_url=oai_base_url,
        )
        self._http_client = AsyncHTTPClient(
            self._config,
            http_client,
            owns_http_client=owns_http_client,
            model_cache=model_cache,
            model_cache_key=model_cache_key,
        )
        self._realtime_sessions: weakref.WeakSet[AsyncRealtime] = weakref.WeakSet()
        self._attach_resources()

    def _attach_resources(self) -> None:
        _attach_resources_async(self)

    async def request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: RequestFiles | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        """Send a raw request to any deAPI endpoint and return the parsed JSON body.

        Async twin of :meth:`DeapiClient.request`: same ``path`` rules, body options, errors and
        retries as the typed methods.
        """
        check_request_files(files)
        return await self._http_client.request(
            check_method(method),
            self._http_client._resolve_path(path),
            json=json,
            data=data,
            files=files,
            params=params,
            timeout=timeout,
        )

    async def balance(self) -> Balance:
        """Get current account balance."""
        url = self._http_client._resolve_endpoint("balance")
        resp = await self._http_client.get(url)
        return Balance.model_validate(resp.get("data", resp))

    async def websocket_config(self) -> WebSocketConfig:
        """Realtime WebSocket parameters of this account (``GET /websocket``).

        Contains the Client ID, channel, event name, authorization endpoint and the
        connection details (host, port, TLS, public app key). No secrets.
        :meth:`realtime` uses it automatically when parameters are not supplied.
        """
        resp = await self._http_client.get(self._http_client._resolve_endpoint("websocket"))
        return parse_websocket_config(resp)

    def realtime(
        self,
        client_id: str | int | None = None,
        *,
        ws_url: str | None = None,
        app_key: str | None = None,
        connect_timeout: float = 30.0,
    ) -> AsyncRealtime:
        """Real-time job status updates over WebSocket (needs ``pip install "deapi-sdk[ws]"``).

        Every parameter is optional. Each one is taken from the argument, else from its
        environment variable (``DEAPI_CLIENT_ID``, ``DEAPI_WS_URL``, ``DEAPI_WS_APP_KEY``),
        else from ``GET /websocket``, which the SDK calls once at connect time when
        something is still missing (see :meth:`websocket_config`). With all three
        set, no extra request is made. ``client_id`` is the Client ID shown in your
        deAPI dashboard; servers acting for many users should pass it explicitly.

        The connection opens on ``async with`` /
        ``await connect()``. It is closed together
        with this client.
        """
        session = AsyncRealtime(
            self._http_client, client_id=client_id, ws_url=ws_url, app_key=app_key, connect_timeout=connect_timeout
        )
        self._realtime_sessions.add(session)
        return session

    async def close(self) -> None:
        """Close open realtime sessions and the underlying HTTP client."""
        for session in list(self._realtime_sessions):
            await session.close()
        await self._http_client.close()

    async def __aenter__(self) -> AsyncDeapiClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()


__all__ = [
    # Clients
    "DeapiClient",
    "AsyncDeapiClient",
    # Model catalogue cache (shared between clients)
    "ModelCardCache",
    # Jobs
    "Job",
    "AsyncJob",
    "AsyncJobs",
    "Jobs",
    # Realtime (WebSocket)
    "AsyncRealtime",
    "Realtime",
    "JobStatusEvent",
    # Chat (LLMs)
    "AsyncChatCompletionStream",
    "ChatCompletion",
    "ChatCompletionChunk",
    "ChatCompletionMessage",
    "ChatCompletionStream",
    "ChatCompletionUsage",
    "ChatModel",
    "ChatModelPricing",
    "ReasoningEffort",
    # Types
    "Balance",
    "InferenceType",
    "JobResult",
    "JobStatus",
    "JobSubmission",
    "ModelInfo",
    "ModelsResponse",
    "PriceResult",
    "RequestFiles",
    "WebSocketConfig",
    "WebSocketConnection",
    # Results
    "SyncTranscriptionResult",
    "Transcript",
    "TranscriptSegment",
    "TranscriptWord",
    "VideoDescription",
    "VideoEvent",
    "WebPage",
    "WebResults",
    "parse_transcript",
    "parse_video_description",
    "transcript_output_format",
    # Exceptions
    "AccountSuspendedError",
    "ActiveKeyLimitReachedError",
    "AuthenticationError",
    "NetworkError",
    "DeapiError",
    "InsufficientBalanceError",
    "InsufficientPermissionsError",
    "IpNotAllowedError",
    "JobTimeoutError",
    "KeyLimitExceededError",
    "ModelRetiredError",
    "PayloadTooLargeError",
    "PaymentRequiredError",
    "PermissionDeniedError",
    "NotFoundError",
    "RateLimitError",
    "RealtimeError",
    "ServerError",
    "SyncTranscriptionUnavailableError",
    "ValidationError",
    "WebSearchUnavailableError",
    "format_error_detail",
    "is_sync_transcription_unavailable",
    "is_web_search_unavailable",
    # Request helpers (for requests built by hand, e.g. with client.request())
    "form_bool",
    "webhook_fields",
    # Webhook
    "InvalidSignatureError",
    "WebhookEvent",
    "WebhookEventData",
    "JobPrice",
    "construct_event",
    "verify_signature",
    # Version
    "__version__",
]
