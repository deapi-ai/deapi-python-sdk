from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from deapi_sdk import (
    AsyncChatCompletionStream,
    AsyncDeapiClient,
    AuthenticationError,
    ChatCompletion,
    ChatCompletionStream,
    DeapiClient,
    DeapiError,
    InsufficientBalanceError,
    PaymentRequiredError,
    RateLimitError,
    ServerError,
    ValidationError,
)
from tests.conftest import TEST_API_KEY, TEST_BASE_URL

OAI = "https://oai.test.deapi.ai/v1"
CHAT_URL = f"{OAI}/chat/completions"
MODELS_URL = f"{OAI}/models"

COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1792800000,
    "model": "seed-2.0-mini",
    "choices": [{
        "index": 0,
        "finish_reason": "stop",
        "message": {
            "role": "assistant",
            "content": "Hello!",
            "reasoning_content": "The user greets me.",
            "reasoning_details": [{"type": "reasoning.text", "text": "The user greets me."}],
        },
    }],
    "usage": {
        "prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15, "cost": 0.0000123,
        "completion_tokens_details": {"reasoning_tokens": 5},
    },
    "provider_extra": {"kept": True},
}

# Made-up prices (USD per token), in the shape GET /models returns them.
MODELS = {"object": "list", "data": [
    {
        "id": "seed-2.0-mini", "object": "model", "created": 1792800000, "owned_by": "deapi",
        "context_length": 262144,
        "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
        "top_provider": {"context_length": 262144, "max_completion_tokens": 131072},
        "supported_parameters": ["max_tokens", "tools", "response_format", "structured_outputs", "reasoning_effort"],
        "pricing": {"prompt": "0.0000001", "completion": "0.0000004", "input_cache_read": "0.00000002"},
    },
    {
        "id": "glm-5.3", "object": "model", "created": 1792800000, "owned_by": "deapi",
        "context_length": 1000000,
        "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        "top_provider": {"context_length": 1000000, "max_completion_tokens": 131072},
        "supported_parameters": ["max_tokens", "tools", "reasoning_effort"],
        "pricing": {"prompt": "0.000001", "completion": "0.000003", "input_cache_read": "0.0000002",
                    "input_cache_write": "0.00000125"},
    },
    {"id": "Flux1schnell", "object": "model", "created": 1792540800, "owned_by": "deapi"},
]}


def _sse(*events: Any, done: bool = True) -> bytes:
    parts = [f"data: {json.dumps(e)}\n\n" if not isinstance(e, str) else e for e in events]
    if done:
        parts.append("data: [DONE]\n\n")
    return "".join(parts).encode()


def _chunk(content: str | None = None, *, reasoning: str | None = None, finish: str | None = None,
           usage: dict[str, Any] | None = None, choices: bool = True) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    chunk: dict[str, Any] = {
        "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "seed-2.0-mini",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if choices else [],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


STREAM_BODY = _sse(
    _chunk(reasoning="Thinking"),
    ": keep-alive\n\n",
    _chunk("Hel"),
    _chunk("lo!", finish="stop"),
    _chunk(choices=False, usage={"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15, "cost": 0.0000123}),
)


@pytest.fixture
def chat_client() -> Any:
    with DeapiClient(api_key=TEST_API_KEY, base_url=TEST_BASE_URL, oai_base_url=OAI) as c:
        yield c


@pytest.fixture
async def async_chat_client() -> Any:
    async with AsyncDeapiClient(api_key=TEST_API_KEY, base_url=TEST_BASE_URL, oai_base_url=OAI) as c:
        yield c


class TestConfig:
    def test_default_oai_base_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DEAPI_OAI_BASE_URL", raising=False)
        with DeapiClient(api_key="k") as client:
            assert client._config.oai_base_url == "https://oai.deapi.ai/v1"
            assert client._http_client._resolve_oai("chat/completions") == "https://oai.deapi.ai/v1/chat/completions"

    def test_oai_base_url_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEAPI_OAI_BASE_URL", "https://oai.example.test/v1/")
        with DeapiClient(api_key="k") as client:
            assert client._http_client._resolve_oai("models") == "https://oai.example.test/v1/models"


class TestCompletions:
    @respx.mock
    def test_create(self, chat_client: DeapiClient) -> None:
        route = respx.post(CHAT_URL).mock(return_value=httpx.Response(
            200, json=COMPLETION, headers={"X-DeAPI-Cost": "0.0000123"},
        ))

        completion = chat_client.chat.completions.create(
            model="seed-2.0-mini",
            messages=[{"role": "user", "content": "Hi"}],
            reasoning_effort="none",
            max_tokens=32,
            temperature=None,  # None values are left out
        )

        request = route.calls.last.request
        assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
        assert json.loads(request.content) == {
            "model": "seed-2.0-mini",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 32,
            "reasoning_effort": "none",
        }
        assert isinstance(completion, ChatCompletion)
        assert completion.text == "Hello!"
        message = completion.choices[0].message
        assert message.reasoning_content == "The user greets me."
        assert message.reasoning_details == [{"type": "reasoning.text", "text": "The user greets me."}]
        assert completion.choices[0].finish_reason == "stop"
        assert completion.usage is not None
        assert completion.usage.total_tokens == 15
        assert completion.usage.completion_tokens_details == {"reasoning_tokens": 5}
        assert completion.usage.cost == 0.0000123
        assert completion.header_cost == 0.0000123
        assert completion.cost == 0.0000123
        assert completion.model_extra == {"provider_extra": {"kept": True}}

    @respx.mock
    def test_cost_falls_back_to_header(self, chat_client: DeapiClient) -> None:
        body = {**COMPLETION, "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=body, headers={"X-DeAPI-Cost": "0.5"}))
        completion = chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
        assert completion.cost == 0.5

    @respx.mock
    def test_assistant_message_can_be_sent_back(self, chat_client: DeapiClient) -> None:
        route = respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=COMPLETION))
        messages: list[Any] = [{"role": "user", "content": "Hi"}]
        first = chat_client.chat.completions.create(model="seed-2.0-mini", messages=messages)
        messages += [first.choices[0].message, {"role": "user", "content": "And?"}]

        chat_client.chat.completions.create(model="seed-2.0-mini", messages=messages)

        sent = json.loads(route.calls.last.request.content)["messages"]
        assert sent[1] == {
            "role": "assistant",
            "content": "Hello!",
            "reasoning_content": "The user greets me.",
            "reasoning_details": [{"type": "reasoning.text", "text": "The user greets me."}],
        }

    @respx.mock
    def test_timeout_is_per_request(self, chat_client: DeapiClient) -> None:
        route = respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=COMPLETION))
        chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}], timeout=120)
        assert route.calls.last.request.extensions["timeout"]["read"] == 120

    def test_input_checks(self, chat_client: DeapiClient) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            chat_client.chat.completions.create(model="m", messages=[])
        with pytest.raises(TypeError, match="expected a dict"):
            chat_client.chat.completions.create(model="m", messages=["hi"])


class TestStreaming:
    @respx.mock
    def test_stream(self, chat_client: DeapiClient) -> None:
        route = respx.post(CHAT_URL).mock(return_value=httpx.Response(
            200, content=STREAM_BODY, headers={"Content-Type": "text/event-stream"},
        ))

        stream = chat_client.chat.completions.create(
            model="seed-2.0-mini",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
            stream_options={"include_usage": True},
        )
        assert isinstance(stream, ChatCompletionStream)
        chunks = list(stream)

        body = json.loads(route.calls.last.request.content)
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        assert len(chunks) == 4
        assert chunks[0].choices[0].delta.reasoning_content == "Thinking"
        assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "Hello!"
        assert chunks[2].choices[0].finish_reason == "stop"
        assert chunks[3].choices == []
        assert stream.usage is not None and stream.usage.total_tokens == 15
        assert stream.cost == 0.0000123
        assert stream.response.is_closed

    @respx.mock
    def test_include_usage_is_the_default(self, chat_client: DeapiClient) -> None:
        route = respx.post(CHAT_URL).mock(return_value=httpx.Response(200, content=STREAM_BODY))
        messages = [{"role": "user", "content": "x"}]

        list(chat_client.chat.completions.create(model="m", messages=messages, stream=True))
        assert json.loads(route.calls.last.request.content)["stream_options"] == {"include_usage": True}

        list(chat_client.chat.completions.create(
            model="m", messages=messages, stream=True, stream_options={"include_usage": False},
        ))
        assert json.loads(route.calls.last.request.content)["stream_options"] == {"include_usage": False}

        chat_client.chat.completions.create(model="m", messages=messages, stream=True, stream_options=None).close()
        assert json.loads(route.calls.last.request.content)["stream_options"] == {"include_usage": True}

    @respx.mock
    def test_no_stream_options_without_stream(self, chat_client: DeapiClient) -> None:
        route = respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=COMPLETION))
        chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
        assert "stream_options" not in json.loads(route.calls.last.request.content)

    @respx.mock
    def test_stream_without_done_and_multiline_data(self, chat_client: DeapiClient) -> None:
        payload = json.dumps(_chunk("a"), indent=1)  # spans several lines
        body = ("data: " + payload.replace("\n", "\ndata: ") + "\n\n" + "data: " + json.dumps(_chunk("b"))).encode()
        respx.post(CHAT_URL).mock(return_value=httpx.Response(200, content=body))

        with chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}],
                                                 stream=True) as stream:
            texts = [c.choices[0].delta.content for c in stream]

        assert texts == ["a", "b"]
        assert stream.usage is None and stream.cost is None

    @respx.mock
    def test_error_event_mid_stream(self, chat_client: DeapiClient) -> None:
        body = _sse(_chunk("a"), {"error": {"message": "Upstream failed", "type": "api_error", "code": None}})
        respx.post(CHAT_URL).mock(return_value=httpx.Response(200, content=body))

        stream = chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}],
                                                     stream=True)
        assert next(stream).choices[0].delta.content == "a"
        with pytest.raises(DeapiError, match="Upstream failed"):
            next(stream)
        assert stream.response.is_closed

    @respx.mock
    def test_stream_http_error_raises_on_create(self, chat_client: DeapiClient) -> None:
        respx.post(CHAT_URL).mock(return_value=_error(401, "authentication_error", "Invalid API key", "invalid_key"))
        with pytest.raises(AuthenticationError, match="Invalid API key"):
            chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}], stream=True)

    @respx.mock
    def test_close_early(self, chat_client: DeapiClient) -> None:
        respx.post(CHAT_URL).mock(return_value=httpx.Response(200, content=STREAM_BODY))
        with chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}],
                                                 stream=True) as stream:
            next(stream)
        assert stream.response.is_closed


def _error(status: int, type_: str, message: str, code: str | None = None, param: str | None = None) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": message, "type": type_, "param": param, "code": code}})


class TestErrors:
    @respx.mock
    def test_401(self, chat_client: DeapiClient) -> None:
        respx.post(CHAT_URL).mock(return_value=_error(401, "authentication_error", "Invalid API key", "invalid_key"))
        with pytest.raises(AuthenticationError) as info:
            chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
        assert info.value.message == "Invalid API key"
        assert info.value.code == "invalid_key"
        assert info.value.status_code == 401

    @respx.mock
    def test_400_is_validation_error(self, chat_client: DeapiClient) -> None:
        respx.post(CHAT_URL).mock(return_value=_error(
            400, "invalid_request_error", "reasoning_effort 'none' is not supported", param="reasoning_effort",
        ))
        with pytest.raises(ValidationError) as info:
            chat_client.chat.completions.create(model="glm-5.3", messages=[{"role": "user", "content": "x"}],
                                                reasoning_effort="none")
        assert info.value.status_code == 400
        assert info.value.errors == {"reasoning_effort": ["reasoning_effort 'none' is not supported"]}

    @respx.mock
    def test_insufficient_quota_is_balance_error_and_not_retried(self, chat_client: DeapiClient) -> None:
        route = respx.post(CHAT_URL).mock(return_value=_error(429, "insufficient_quota", "Not enough balance."))
        with pytest.raises(InsufficientBalanceError) as info:
            chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
        assert info.value.status_code == 429
        assert info.value.code == "insufficient_quota"
        assert route.call_count == 1

    @respx.mock
    def test_402_insufficient_balance_code(self, chat_client: DeapiClient) -> None:
        respx.post(CHAT_URL).mock(return_value=_error(402, "invalid_request_error", "Top up", "insufficient_balance"))
        with pytest.raises(InsufficientBalanceError) as info:
            chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
        assert info.value.status_code == 402

    @respx.mock
    def test_rate_limit_is_not_retried(self) -> None:
        # Chat requests are billed per accepted request, so the SDK never resends one.
        route = respx.post(CHAT_URL).mock(return_value=httpx.Response(
            429, json={"error": {"message": "Slow down", "type": "rate_limit_exceeded", "param": None, "code": None}},
            headers={"Retry-After": "1"},
        ))
        with DeapiClient(api_key="k", oai_base_url=OAI, max_retries=3) as client:
            with pytest.raises(RateLimitError) as info:
                client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
            assert info.value.retry_after == 1.0
            assert route.call_count == 1

            with pytest.raises(RateLimitError):
                client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}], stream=True)
            assert route.call_count == 2

    @respx.mock
    def test_connect_error_is_not_retried(self) -> None:
        route = respx.post(CHAT_URL).mock(side_effect=httpx.ConnectError("refused"))
        with DeapiClient(api_key="k", oai_base_url=OAI, max_retries=3) as client, pytest.raises(DeapiError):
            client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
        assert route.call_count == 1

    @respx.mock
    def test_models_get_is_still_retried(self) -> None:
        route = respx.get(MODELS_URL).mock(side_effect=[
            httpx.Response(503, json={"error": {"message": "busy", "type": "overloaded_error"}}),
            httpx.Response(200, json=MODELS),
        ])
        with DeapiClient(api_key="k", oai_base_url=OAI) as client, \
                pytest.MonkeyPatch.context() as mp:
            mp.setattr("deapi_sdk._client.time.sleep", lambda _s: None)
            assert len(client.chat.models()) == 2
        assert route.call_count == 2

    @respx.mock
    def test_402(self, chat_client: DeapiClient) -> None:
        respx.post(CHAT_URL).mock(return_value=_error(402, "invalid_request_error", "Payment required"))
        with pytest.raises(PaymentRequiredError):
            chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])

    @respx.mock
    def test_5xx_is_not_resent(self, chat_client: DeapiClient) -> None:
        route = respx.post(CHAT_URL).mock(return_value=_error(500, "api_error", "boom"))
        with pytest.raises(ServerError, match="boom"):
            chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
        assert route.call_count == 1

    @respx.mock
    def test_timeout_is_not_resent(self, chat_client: DeapiClient) -> None:
        route = respx.post(CHAT_URL).mock(side_effect=httpx.ReadTimeout("slow"))
        with pytest.raises(DeapiError):
            chat_client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}], stream=True)
        assert route.call_count == 1

    @respx.mock
    def test_native_api_errors_unchanged(self, chat_client: DeapiClient) -> None:
        # A v2-style body with a plain string "error" still uses it as the message.
        respx.get(f"{TEST_BASE_URL}/api/v2/account/balance").mock(
            return_value=httpx.Response(500, json={"error": "Something broke"}),
        )
        with DeapiClient(api_key="k", base_url=TEST_BASE_URL, max_retries=0) as client, \
                pytest.raises(ServerError, match="Something broke"):
            client.balance()


class TestModels:
    @respx.mock
    def test_models_lists_chat_models_only(self, chat_client: DeapiClient) -> None:
        respx.get(MODELS_URL).mock(return_value=httpx.Response(200, json=MODELS))

        models = chat_client.chat.models()

        assert [m.id for m in models] == ["seed-2.0-mini", "glm-5.3"]
        mini, glm = models
        assert mini.context_length == 262144
        assert mini.max_completion_tokens == 131072
        assert mini.input_modalities == ["text", "image"]
        assert mini.supports("structured_outputs") and not glm.supports("structured_outputs")
        assert mini.pricing.prompt == 0.0000001
        assert mini.pricing.prompt_per_1m == 0.1
        assert mini.pricing.completion_per_1m == 0.4
        assert mini.pricing.input_cache_read_per_1m == 0.02
        assert mini.pricing.input_cache_write_per_1m is None
        assert glm.pricing.input_cache_write_per_1m == 1.25


class TestAsync:
    @respx.mock
    async def test_async_create(self, async_chat_client: AsyncDeapiClient) -> None:
        respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json=COMPLETION, headers={"X-DeAPI-Cost": "0.1"}))
        completion = await async_chat_client.chat.completions.create(
            model="seed-2.0-mini", messages=[{"role": "user", "content": "Hi"}], max_tokens=8,
        )
        assert completion.text == "Hello!"
        assert completion.header_cost == 0.1

    @respx.mock
    async def test_async_stream(self, async_chat_client: AsyncDeapiClient) -> None:
        respx.post(CHAT_URL).mock(return_value=httpx.Response(200, content=STREAM_BODY))
        stream = await async_chat_client.chat.completions.create(
            model="seed-2.0-mini", messages=[{"role": "user", "content": "Hi"}], stream=True,
            stream_options={"include_usage": True},
        )
        assert isinstance(stream, AsyncChatCompletionStream)
        async with stream:
            text = "".join([c.choices[0].delta.content or "" async for c in stream if c.choices])
        assert text == "Hello!"
        assert stream.cost == 0.0000123
        assert stream.response.is_closed

    @respx.mock
    async def test_async_stream_error_status(self, async_chat_client: AsyncDeapiClient) -> None:
        route = respx.post(CHAT_URL).mock(return_value=_error(429, "insufficient_quota", "Not enough balance."))
        with pytest.raises(InsufficientBalanceError):
            await async_chat_client.chat.completions.create(
                model="m", messages=[{"role": "user", "content": "x"}], stream=True,
            )
        assert route.call_count == 1

    @respx.mock
    async def test_async_models(self, async_chat_client: AsyncDeapiClient) -> None:
        respx.get(MODELS_URL).mock(return_value=httpx.Response(200, json=MODELS))
        models = await async_chat_client.chat.models()
        assert len(models) == 2
