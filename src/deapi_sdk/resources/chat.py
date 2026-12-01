"""Chat (LLMs) through deAPI's OpenAI-compatible API (``oai_base_url``, default ``https://oai.deapi.ai/v1``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypeAlias, overload

import httpx
from pydantic import BaseModel

from deapi_sdk._client import AsyncHTTPClient, BaseClient, SyncHTTPClient
from deapi_sdk._streaming import AsyncChatCompletionStream, ChatCompletionStream
from deapi_sdk.types.chat import ChatCompletion, ChatModel, ReasoningEffort

# A message: an OpenAI-style dict ({"role": "user", "content": "..."}) or a message model returned
# by the SDK (e.g. ``completion.choices[0].message``), which is sent back with all its fields.
ChatMessageInput: TypeAlias = Mapping[str, Any] | BaseModel

COST_HEADER = "X-DeAPI-Cost"


def _message(message: ChatMessageInput) -> dict[str, Any]:
    if isinstance(message, BaseModel):
        return message.model_dump(exclude_none=True)
    if isinstance(message, Mapping):
        return dict(message)
    raise TypeError(f"messages: expected a dict or a message model, got {type(message).__name__}")


def _build_body(
    model: str,
    messages: Sequence[ChatMessageInput],
    stream: bool,
    reasoning_effort: str | None,
    params: dict[str, Any],
) -> dict[str, Any]:
    if not messages:
        raise ValueError("'messages' must not be empty.")
    body: dict[str, Any] = {"model": model, "messages": [_message(m) for m in messages]}
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    body.update({k: v for k, v in params.items() if v is not None})
    if stream:
        body["stream"] = True
        # Ask for the final usage chunk (with ``cost``) unless the caller set stream_options.
        body.setdefault("stream_options", {"include_usage": True})
    return body


def _header_float(response: httpx.Response, name: str) -> float | None:
    value = response.headers.get(name)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _completion(response: httpx.Response) -> ChatCompletion:
    completion = ChatCompletion.model_validate(BaseClient._parse_success(response))
    completion._header_cost = _header_float(response, COST_HEADER)
    return completion


def _chat_models(resp: Any) -> list[ChatModel]:
    """Chat models are the ``/models`` entries that have ``pricing`` (media models have none)."""
    entries = resp.get("data", []) if isinstance(resp, dict) else resp
    if not isinstance(entries, list):
        return []
    return [
        ChatModel.model_validate(entry)
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("pricing"), dict)
    ]


class ChatCompletions:
    """``client.chat.completions``: OpenAI Chat Completions on deAPI."""

    def __init__(self, client: SyncHTTPClient) -> None:
        self._client = client

    @overload
    def create(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessageInput],
        stream: Literal[False] = False,
        reasoning_effort: ReasoningEffort | str | None = None,
        timeout: float | None = None,
        **params: Any,
    ) -> ChatCompletion: ...

    @overload
    def create(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessageInput],
        stream: Literal[True],
        reasoning_effort: ReasoningEffort | str | None = None,
        timeout: float | None = None,
        **params: Any,
    ) -> ChatCompletionStream: ...

    @overload
    def create(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessageInput],
        stream: bool,
        reasoning_effort: ReasoningEffort | str | None = None,
        timeout: float | None = None,
        **params: Any,
    ) -> ChatCompletion | ChatCompletionStream: ...

    def create(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessageInput],
        stream: bool = False,
        reasoning_effort: ReasoningEffort | str | None = None,
        timeout: float | None = None,
        **params: Any,
    ) -> ChatCompletion | ChatCompletionStream:
        """Create a chat completion (``POST /chat/completions`` on the OpenAI-compatible API).

        Args:
            model: Chat model id, e.g. ``"seed-2.0-mini"`` (see ``client.chat.models()``).
            messages: OpenAI-style message dicts. A message returned by the SDK (e.g.
                ``completion.choices[0].message``) can be appended as is; its ``reasoning_details``
                go back with it.
            stream: Return a ``ChatCompletionStream`` of chunks instead of a ``ChatCompletion``.
                Unless you pass ``stream_options``, the SDK sends ``{"include_usage": True}``, so
                the last chunk (empty ``choices``) carries ``usage`` with ``cost``; pass
                ``stream_options={"include_usage": False}`` to leave it out.
            reasoning_effort: ``"none"`` (reasoning off) | ``"minimal"`` | ``"low"`` | ``"medium"`` |
                ``"high"`` | ``"xhigh"`` | ``"max"``. Not every model takes every value; an
                unsupported one is a ``ValidationError`` (400) listing the supported values.
            timeout: Per-request timeout in seconds (default: the client's). For a stream it is
                the longest wait between two chunks.
            **params: Any other Chat Completions parameter, sent as is: ``max_tokens``,
                ``temperature``, ``top_p``, ``stop``, ``tools``, ``tool_choice``,
                ``parallel_tool_calls``, ``response_format``, ``stream_options``, ...
                ``None`` values are left out. ``max_tokens`` counts reasoning tokens too.

        A chat request is sent once and never retried automatically, not even after a 429: the API
        bills every request it accepts, so retrying is left to you.
        """
        body = _build_body(model, messages, stream, reasoning_effort, params)
        url = self._client._resolve_oai("chat/completions")
        if stream:
            return ChatCompletionStream(self._client.open_stream("POST", url, json=body, timeout=timeout, retry=False))
        return _completion(self._client.request_response("POST", url, json=body, timeout=timeout, retry=False))


class AsyncChatCompletions:
    """``client.chat.completions`` on ``AsyncDeapiClient``."""

    def __init__(self, client: AsyncHTTPClient) -> None:
        self._client = client

    @overload
    async def create(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessageInput],
        stream: Literal[False] = False,
        reasoning_effort: ReasoningEffort | str | None = None,
        timeout: float | None = None,
        **params: Any,
    ) -> ChatCompletion: ...

    @overload
    async def create(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessageInput],
        stream: Literal[True],
        reasoning_effort: ReasoningEffort | str | None = None,
        timeout: float | None = None,
        **params: Any,
    ) -> AsyncChatCompletionStream: ...

    @overload
    async def create(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessageInput],
        stream: bool,
        reasoning_effort: ReasoningEffort | str | None = None,
        timeout: float | None = None,
        **params: Any,
    ) -> ChatCompletion | AsyncChatCompletionStream: ...

    async def create(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessageInput],
        stream: bool = False,
        reasoning_effort: ReasoningEffort | str | None = None,
        timeout: float | None = None,
        **params: Any,
    ) -> ChatCompletion | AsyncChatCompletionStream:
        """Create a chat completion. See ``ChatCompletions.create``; streams are async iterators."""
        body = _build_body(model, messages, stream, reasoning_effort, params)
        url = self._client._resolve_oai("chat/completions")
        if stream:
            response = await self._client.open_stream("POST", url, json=body, timeout=timeout, retry=False)
            return AsyncChatCompletionStream(response)
        return _completion(await self._client.request_response("POST", url, json=body, timeout=timeout, retry=False))


class Chat:
    """``client.chat``: LLM chat through deAPI's OpenAI-compatible API (same API key)."""

    def __init__(self, client: SyncHTTPClient) -> None:
        self._client = client
        self.completions = ChatCompletions(client)

    def models(self) -> list[ChatModel]:
        """Chat models with their limits and prices (``GET /models``, entries that have ``pricing``)."""
        return _chat_models(self._client.get(self._client._resolve_oai("models")))


class AsyncChat:
    """``client.chat`` on ``AsyncDeapiClient``."""

    def __init__(self, client: AsyncHTTPClient) -> None:
        self._client = client
        self.completions = AsyncChatCompletions(client)

    async def models(self) -> list[ChatModel]:
        """Chat models with their limits and prices. See ``Chat.models``."""
        return _chat_models(await self._client.get(self._client._resolve_oai("models")))
