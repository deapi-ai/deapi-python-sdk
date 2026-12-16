"""Retired models (410), the final job price, and the job.failed refund state."""

from __future__ import annotations

import httpx
import pytest
import respx

from deapi_sdk import DeapiClient, DeapiError, JobResult, ModelRetiredError
from tests.conftest import TEST_BASE_URL

RETIRED = {
    "message": "Model OldModel has been retired. Use NewModel instead.",
    "code": "model_retired",
    "retired_at": "2026-11-30",
    "replacement": "NewModel",
}


class TestModelRetired:
    @respx.mock
    def test_410_on_a_job(self, client: DeapiClient) -> None:
        route = respx.post(f"{TEST_BASE_URL}/api/v2/images/generations").mock(
            return_value=httpx.Response(410, json=RETIRED),
        )
        with pytest.raises(ModelRetiredError) as info:
            client.images.generate(prompt="a cat", model="OldModel", width=512, height=512, steps=4, seed=1)

        err = info.value
        assert isinstance(err, DeapiError)
        assert err.status_code == 410
        assert err.code == "model_retired"
        assert err.message == RETIRED["message"]
        assert err.retired_at == "2026-11-30"
        assert err.replacement == "NewModel"
        assert route.call_count == 1  # not retried

    @respx.mock
    def test_410_on_a_price_quote_without_replacement(self, client: DeapiClient) -> None:
        body = {**RETIRED, "message": "Model OldModel has been retired.", "replacement": None}
        respx.post(f"{TEST_BASE_URL}/api/v2/audio/music/price").mock(return_value=httpx.Response(410, json=body))
        with pytest.raises(ModelRetiredError) as info:
            client.audio.compose_price(model="OldModel", duration=30, inference_steps=8)
        assert info.value.replacement is None
        assert info.value.message == "Model OldModel has been retired."

    @respx.mock
    def test_410_with_retired_at_but_no_code(self, client: DeapiClient) -> None:
        body = {"message": "Retired.", "retired_at": "2026-11-30"}
        respx.post(f"{TEST_BASE_URL}/api/v2/audio/music/price").mock(return_value=httpx.Response(410, json=body))
        with pytest.raises(ModelRetiredError) as info:
            client.audio.compose_price(model="OldModel", duration=30, inference_steps=8)
        assert info.value.retired_at == "2026-11-30"
        assert info.value.code is None

    @respx.mock
    @pytest.mark.parametrize(
        "response",
        [httpx.Response(410, text="Gone"), httpx.Response(410, json={"message": "Gone", "code": "other"})],
    )
    def test_other_410_stays_generic(self, client: DeapiClient, response: httpx.Response) -> None:
        respx.get(f"{TEST_BASE_URL}/api/v2/account/balance").mock(return_value=response)
        with pytest.raises(DeapiError) as info:
            client.balance()
        assert type(info.value) is DeapiError
        assert info.value.status_code == 410
        assert info.value.message == "Gone"


    @respx.mock
    def test_410_from_the_openai_compatible_api(self) -> None:
        # Retired chat models answer 410 in the OpenAI error shape, with the code inside "error".
        url = "https://oai.test.deapi.ai/v1/chat/completions"
        route = respx.post(url).mock(return_value=httpx.Response(410, json={"error": {
            "message": "Model old-chat has been retired.", "type": "invalid_request_error",
            "param": "model", "code": "model_retired",
        }}))
        client = DeapiClient(api_key="k", oai_base_url="https://oai.test.deapi.ai/v1")
        with client, pytest.raises(ModelRetiredError) as info:
            client.chat.completions.create(model="old-chat", messages=[{"role": "user", "content": "x"}])
        assert info.value.message == "Model old-chat has been retired."
        assert info.value.code == "model_retired"
        assert route.call_count == 1

    @respx.mock
    @pytest.mark.parametrize("replacement", ["new-chat", None])
    def test_410_from_the_openai_compatible_api_reads_retired_at_and_replacement(self, replacement: str | None) -> None:
        # The gateway's real shape: retired_at and replacement sit inside "error".
        url = "https://oai.test.deapi.ai/v1/chat/completions"
        respx.post(url).mock(return_value=httpx.Response(410, json={"error": {
            "message": "Model old-chat has been retired.", "type": "invalid_request_error",
            "param": "model", "code": "model_retired", "retired_at": "2026-12-30", "replacement": replacement,
        }}))
        client = DeapiClient(api_key="k", oai_base_url="https://oai.test.deapi.ai/v1")
        with client, pytest.raises(ModelRetiredError) as info:
            client.chat.completions.create(model="old-chat", messages=[{"role": "user", "content": "x"}])
        assert info.value.code == "model_retired"
        assert info.value.retired_at == "2026-12-30"
        assert info.value.replacement == replacement


class TestJobPrice:
    @pytest.mark.parametrize(
        ("price", "amount", "estimated"),
        [
            ({"amount": 0.0123, "is_estimated": False}, 0.0123, False),
            ({"amount": 0.05, "is_estimated": True}, 0.05, True),
            (0.02, 0.02, None),
            (None, None, None),
            ({"is_estimated": False}, None, False),
        ],
    )
    def test_price_helpers(self, price: object, amount: float | None, estimated: bool | None) -> None:
        result = JobResult.model_validate({"status": "done", "price": price})
        assert result.price_amount == amount
        assert result.price_is_estimated is estimated

    @respx.mock
    def test_music_job_reports_the_charged_amount(self, client: DeapiClient) -> None:
        # Quoted for 60 s; the song ended early, so the finished job carries the lower charge.
        respx.post(f"{TEST_BASE_URL}/api/v2/audio/music/price").mock(
            return_value=httpx.Response(200, json={"data": {"price": 0.06}}),
        )
        respx.get(f"{TEST_BASE_URL}/api/v2/jobs/music-1").mock(return_value=httpx.Response(200, json={"data": {
            "status": "done", "result_url": "https://cdn.example/song.mp3",
            "price": {"amount": 0.041, "is_estimated": False},
        }}))
        quote = client.audio.compose_price(model="SomeMusicModel", duration=60, inference_steps=8)
        result = client.jobs.get("music-1").status()
        assert quote.price == 0.06
        assert result.price_amount == 0.041
        assert result.price_is_estimated is False
