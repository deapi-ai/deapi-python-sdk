"""Chat (LLM) types: OpenAI Chat Completions shapes plus deAPI's extras.

Every model allows extra fields, so new response fields are kept (``model_extra``) instead of
being dropped. deAPI extras: ``usage.cost`` (USD charged), ``reasoning_content`` and
``reasoning_details`` on messages and stream deltas, and the ``X-DeAPI-Cost`` response header
(``ChatCompletion.header_cost``).
"""

from __future__ import annotations

from typing import Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

_ONE_MILLION = 1_000_000

# Values the API accepts for ``reasoning_effort``; "none" turns reasoning off on most models.
# Not every model takes every value (the API answers 400 with the supported list).
ReasoningEffort: TypeAlias = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="allow")


# --- Responses -------------------------------------------------------------------------------


class ChatCompletionToolCallFunction(_Model):
    name: str | None = None
    arguments: str | None = None  # JSON text, as the model wrote it


class ChatCompletionToolCall(_Model):
    id: str | None = None
    type: str | None = "function"
    function: ChatCompletionToolCallFunction | None = None


class ChatCompletionMessage(_Model):
    """The assistant's message. Append it to ``messages`` as is to continue the conversation.

    ``reasoning_content`` is the model's reasoning text (when reasoning is on).
    ``reasoning_details`` (some models) should be sent back in the next turn, which happens
    when you append this message object to ``messages``.
    """

    role: str = "assistant"
    content: str | None = None
    refusal: str | None = None
    tool_calls: list[ChatCompletionToolCall] | None = None
    reasoning_content: str | None = None
    reasoning_details: list[dict[str, Any]] | None = None


class ChatCompletionChoice(_Model):
    index: int = 0
    message: ChatCompletionMessage
    finish_reason: str | None = None
    logprobs: Any = None


class ChatCompletionUsage(_Model):
    """Token counts and ``cost``: the exact amount charged, in USD."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost: float | None = None
    prompt_tokens_details: dict[str, Any] | None = None  # e.g. cached_tokens
    completion_tokens_details: dict[str, Any] | None = None  # e.g. reasoning_tokens


class ChatCompletion(_Model):
    """A chat completion (``stream=False``)."""

    id: str | None = None
    object: str | None = "chat.completion"
    created: int | None = None
    model: str | None = None
    choices: list[ChatCompletionChoice] = []
    usage: ChatCompletionUsage | None = None
    system_fingerprint: str | None = None

    _header_cost: float | None = PrivateAttr(default=None)

    @property
    def header_cost(self) -> float | None:
        """The ``X-DeAPI-Cost`` response header (USD), or None when absent."""
        return self._header_cost

    @property
    def cost(self) -> float | None:
        """USD charged: ``usage.cost``, else the ``X-DeAPI-Cost`` header."""
        if self.usage is not None and self.usage.cost is not None:
            return self.usage.cost
        return self._header_cost

    @property
    def text(self) -> str | None:
        """``choices[0].message.content``, or None when there is no choice."""
        return self.choices[0].message.content if self.choices else None


class ChoiceDeltaToolCall(_Model):
    index: int = 0
    id: str | None = None
    type: str | None = None
    function: ChatCompletionToolCallFunction | None = None


class ChoiceDelta(_Model):
    role: str | None = None
    content: str | None = None
    refusal: str | None = None
    tool_calls: list[ChoiceDeltaToolCall] | None = None
    reasoning_content: str | None = None
    reasoning_details: list[dict[str, Any]] | None = None


class ChatCompletionChunkChoice(_Model):
    index: int = 0
    delta: ChoiceDelta = Field(default_factory=ChoiceDelta)
    finish_reason: str | None = None
    logprobs: Any = None


class ChatCompletionChunk(_Model):
    """One streamed chunk (``stream=True``).

    With ``stream_options={"include_usage": True}`` (the SDK default) the last chunk has empty ``choices`` and
    carries ``usage`` (including ``cost``).
    """

    id: str | None = None
    object: str | None = "chat.completion.chunk"
    created: int | None = None
    model: str | None = None
    choices: list[ChatCompletionChunkChoice] = []
    usage: ChatCompletionUsage | None = None
    system_fingerprint: str | None = None


# --- Models (GET /models on the OpenAI-compatible API) ---------------------------------------


class ChatModelPricing(_Model):
    """Prices in USD **per token**, as the API lists them. ``*_per_1m`` give USD per 1M tokens."""

    prompt: float | None = None
    completion: float | None = None
    input_cache_read: float | None = None
    input_cache_write: float | None = None

    @staticmethod
    def _per_1m(value: float | None) -> float | None:
        return None if value is None else round(value * _ONE_MILLION, 9)

    @property
    def prompt_per_1m(self) -> float | None:
        """USD per 1M input tokens."""
        return self._per_1m(self.prompt)

    @property
    def completion_per_1m(self) -> float | None:
        """USD per 1M output tokens."""
        return self._per_1m(self.completion)

    @property
    def input_cache_read_per_1m(self) -> float | None:
        """USD per 1M cached input tokens read."""
        return self._per_1m(self.input_cache_read)

    @property
    def input_cache_write_per_1m(self) -> float | None:
        """USD per 1M input tokens written to the cache (only some models list it)."""
        return self._per_1m(self.input_cache_write)


class ChatModelArchitecture(_Model):
    input_modalities: list[str] = []
    output_modalities: list[str] = []


class ChatModelTopProvider(_Model):
    context_length: int | None = None
    max_completion_tokens: int | None = None


class ChatModel(_Model):
    """A chat model from ``client.chat.models()``."""

    id: str
    object: str | None = "model"
    created: int | None = None
    owned_by: str | None = None
    context_length: int | None = None
    architecture: ChatModelArchitecture | None = None
    top_provider: ChatModelTopProvider | None = None
    supported_parameters: list[str] = []
    deprecation_date: str | None = None  # YYYY-MM-DD, set when a retirement is scheduled
    pricing: ChatModelPricing

    @property
    def max_completion_tokens(self) -> int | None:
        """Largest ``max_tokens`` the model accepts (``top_provider.max_completion_tokens``)."""
        return self.top_provider.max_completion_tokens if self.top_provider else None

    @property
    def input_modalities(self) -> list[str]:
        """E.g. ``["text", "image"]``."""
        return self.architecture.input_modalities if self.architecture else []

    def supports(self, parameter: str) -> bool:
        """Whether ``parameter`` (e.g. ``"tools"``, ``"structured_outputs"``) is in ``supported_parameters``."""
        return parameter in self.supported_parameters
