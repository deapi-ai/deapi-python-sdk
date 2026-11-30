"""Server-sent events (SSE) for streamed chat completions."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from types import TracebackType
from typing import Any

import httpx

from deapi_sdk._exceptions import DeapiError, NetworkError
from deapi_sdk.types.chat import ChatCompletionChunk, ChatCompletionUsage

_DONE = "[DONE]"


class _SSEDecoder:
    """Turn SSE lines into the ``data`` payload of each event (multi-line data joined with ``\\n``)."""

    def __init__(self) -> None:
        self._data: list[str] = []

    def feed(self, line: str) -> str | None:
        """Feed one line (without its newline); return an event's data when the event ends."""
        line = line.rstrip("\r")
        if not line:
            return self.flush()
        if line.startswith(":"):  # comment / keep-alive
            return None
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "data":
            self._data.append(value)
        return None

    def flush(self) -> str | None:
        if not self._data:
            return None
        data = "\n".join(self._data)
        self._data = []
        return data


def _parse_event(data: str) -> ChatCompletionChunk:
    try:
        payload: Any = json.loads(data)
    except ValueError as exc:
        raise DeapiError(f"Invalid JSON in stream event: {data[:200]!r}") from exc
    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
        error = payload["error"]
        message = error.get("message") if isinstance(error.get("message"), str) else "Error in stream"
        code = error.get("code") if isinstance(error.get("code"), str) else error.get("type")
        raise DeapiError(message, body=payload, code=code if isinstance(code, str) else None)
    return ChatCompletionChunk.model_validate(payload)


class ChatCompletionStream:
    """Iterator of ``ChatCompletionChunk`` from ``chat.completions.create(stream=True)``.

    Use it in a ``with`` block (or call ``close()``) so the connection is released when you stop
    early; it is closed automatically once fully consumed. ``usage`` holds the final usage chunk
    (sent by default; see ``chat.completions.create``), and ``cost`` its USD charge.
    """

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.usage: ChatCompletionUsage | None = None
        self._iterator = self._iter_chunks()

    @property
    def cost(self) -> float | None:
        return self.usage.cost if self.usage is not None else None

    def _iter_chunks(self) -> Iterator[ChatCompletionChunk]:
        decoder = _SSEDecoder()
        try:
            for line in self.response.iter_lines():
                data = decoder.feed(line)
                if data is None:
                    continue
                if data == _DONE:
                    return
                chunk = _parse_event(data)
                if chunk.usage is not None:
                    self.usage = chunk.usage
                yield chunk
            data = decoder.flush()
            if data is not None and data != _DONE:
                chunk = _parse_event(data)
                if chunk.usage is not None:
                    self.usage = chunk.usage
                yield chunk
        except httpx.TransportError as exc:
            raise NetworkError(str(exc)) from exc
        finally:
            self.response.close()

    def __iter__(self) -> Iterator[ChatCompletionChunk]:
        return self._iterator

    def __next__(self) -> ChatCompletionChunk:
        return next(self._iterator)

    def close(self) -> None:
        self.response.close()

    def __enter__(self) -> ChatCompletionStream:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class AsyncChatCompletionStream:
    """Async iterator of ``ChatCompletionChunk``. See ``ChatCompletionStream``."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.usage: ChatCompletionUsage | None = None
        self._iterator = self._iter_chunks()

    @property
    def cost(self) -> float | None:
        return self.usage.cost if self.usage is not None else None

    async def _iter_chunks(self) -> AsyncIterator[ChatCompletionChunk]:
        decoder = _SSEDecoder()
        try:
            async for line in self.response.aiter_lines():
                data = decoder.feed(line)
                if data is None:
                    continue
                if data == _DONE:
                    return
                chunk = _parse_event(data)
                if chunk.usage is not None:
                    self.usage = chunk.usage
                yield chunk
            data = decoder.flush()
            if data is not None and data != _DONE:
                chunk = _parse_event(data)
                if chunk.usage is not None:
                    self.usage = chunk.usage
                yield chunk
        except httpx.TransportError as exc:
            raise NetworkError(str(exc)) from exc
        finally:
            await self.response.aclose()

    def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        return self._iterator

    async def __anext__(self) -> ChatCompletionChunk:
        return await self._iterator.__anext__()

    async def close(self) -> None:
        await self.response.aclose()

    async def __aenter__(self) -> AsyncChatCompletionStream:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()
