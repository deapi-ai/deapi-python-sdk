"""A quote is for the request its job sends: ``*_price()`` fills from the card exactly what the job fills.

Runs every job / price pair against real model cards (a trimmed copy of ``GET /api/v2/models``,
``tests/fixtures/models_catalogue.json``), with the card-driven parameters left unset, and compares
the card-filled fields of both requests, pinned values (``min == max``) included.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from deapi_sdk import AsyncDeapiClient, DeapiClient

BASE = "https://test.deapi.ai"
V2 = f"{BASE}/api/v2"
SUBMIT = {"data": {"request_id": "req-1"}}
PRICE = {"data": {"price": 0.5}}
PNG = b"\x89PNG-bytes"

CATALOGUE: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures" / "models_catalogue.json").read_text(encoding="utf-8")
)["data"]
TYPES = {m["slug"]: set(m["inference_types"]) for m in CATALOGUE}

IMAGE = ("width", "height", "steps")
VIDEO = ("width", "height", "frames", "fps", "steps")
TTS = ("lang", "speed", "format", "sample_rate", "mode", "voice")
MUSIC = ("format", "inference_steps", "guidance_scale")


def _fields(request: httpx.Request) -> dict[str, str]:
    """The request's fields as strings, from a JSON or a multipart body (files left out)."""
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("application/json"):
        return {k: str(v) for k, v in json.loads(request.content).items() if not isinstance(v, (dict, list))}
    message = BytesParser(policy=HTTP).parsebytes(
        b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + request.content
    )
    out: dict[str, str] = {}
    for part in message.iter_parts():
        if part.get_filename() is None:
            out[str(part.get_param("name", header="content-disposition"))] = str(part.get_content()).strip()
    return out


# (inference type, job path, price path, card keys, job call, price call)
Call = Callable[[Any, str], Any]
CASES: list[tuple[str, str, str, tuple[str, ...], Call, Call]] = [
    ("txt2img", "images/generations", "images/generations/price", IMAGE,
     lambda c, m: c.images.generate(prompt="a cat", model=m),
     lambda c, m: c.images.generate_price(prompt="a cat", model=m)),
    ("img2img", "images/edits", "images/edits/price", IMAGE,
     lambda c, m: c.images.transform(prompt="a cat", model=m, image=PNG),
     lambda c, m: c.images.transform_price(prompt="a cat", model=m, image=PNG)),
    ("img2img", "images/edits", "images/edits/price", IMAGE,
     lambda c, m: c.images.transform(prompt="a cat", model=m, image=PNG),
     lambda c, m: c.images.transform_price(prompt="a cat", model=m)),  # JSON quote without the file
    ("txt2video", "videos/generations", "videos/generations/price", VIDEO,
     lambda c, m: c.video.generate(prompt="waves", model=m),
     lambda c, m: c.video.generate_price(prompt="waves", model=m)),
    ("img2video", "videos/animations", "videos/animations/price", VIDEO,
     lambda c, m: c.video.animate(prompt="waves", model=m, first_frame_image=PNG),
     lambda c, m: c.video.animate_price(model=m)),
    ("audio2video", "videos/audio-syncs", "videos/audio-syncs/price", VIDEO,
     lambda c, m: c.video.generate_from_audio(prompt="waves", model=m, audio=b"ID3"),
     lambda c, m: c.video.generate_from_audio_price(model=m)),
    ("txt2audio", "audio/speech", "audio/speech/price", TTS,
     lambda c, m: c.audio.synthesize(text="Hello there", model=m),
     lambda c, m: c.audio.synthesize_price(text="Hello there", model=m)),
    ("txt2audio", "audio/speech", "audio/speech/price", TTS,  # a language other than the card's
     lambda c, m: c.audio.synthesize(text="Bonjour", model=m, lang=_other_lang(m)),
     lambda c, m: c.audio.synthesize_price(text="Bonjour", model=m, lang=_other_lang(m))),
    ("txt2music", "audio/music", "audio/music/price", MUSIC,
     lambda c, m: c.audio.compose(caption="calm piano", model=m, duration=30, lyrics="[Instrumental]"),
     lambda c, m: c.audio.compose_price(model=m, duration=30)),
    ("vid-upscale", "videos/upscales", "videos/upscales/price", ("scale",),
     lambda c, m: c.video.upscale(video=b"mp4", model=m),
     lambda c, m: c.video.upscale_price(model=m, video=b"mp4")),
    ("vid-upscale", "videos/upscales", "videos/upscales/price", ("scale",),
     lambda c, m: c.video.upscale(video=b"mp4", model=m),
     lambda c, m: c.video.upscale_price(model=m, width=640, height=360, duration=4)),
]


def _other_lang(slug: str) -> str:
    model = next(m for m in CATALOGUE if m["slug"] == slug)
    default = model["info"].get("defaults", {}).get("lang")
    return next(lang["slug"] for lang in model["languages"] if lang["slug"] != default)


PARAMS = [
    pytest.param(slug, *case, id=f"{slug}-{case[0]}-{i}")
    for i, case in enumerate(CASES)
    for slug in TYPES
    if case[0] in TYPES[slug]
]


def _mock_catalogue() -> None:
    respx.get(f"{V2}/models").mock(return_value=httpx.Response(
        200, json={"data": CATALOGUE, "meta": {"current_page": 1, "last_page": 1}},
    ))


def test_every_case_has_models() -> None:
    covered = {p.values[1] for p in PARAMS}
    assert covered == {case[0] for case in CASES}
    assert len(PARAMS) >= 20


@respx.mock
@pytest.mark.parametrize(("slug", "kind", "job_path", "price_path", "keys", "job", "price"), PARAMS)
def test_quote_fills_what_the_job_fills(
    slug: str, kind: str, job_path: str, price_path: str, keys: tuple[str, ...], job: Call, price: Call,
) -> None:
    _mock_catalogue()
    job_route = respx.post(f"{V2}/{job_path}").mock(return_value=httpx.Response(200, json=SUBMIT))
    price_route = respx.post(f"{V2}/{price_path}").mock(return_value=httpx.Response(200, json=PRICE))
    with DeapiClient(api_key="test-key-123", base_url=BASE) as client:
        job(client, slug)
        price(client, slug)
    job_fields = _fields(job_route.calls.last.request)
    price_fields = _fields(price_route.calls.last.request)
    assert {k: job_fields.get(k) for k in keys} == {k: price_fields.get(k) for k in keys}
    assert any(k in job_fields for k in keys) or kind in ("vid-upscale", "img2img")  # the card filled something


@respx.mock
async def test_async_quote_fills_what_the_job_fills() -> None:
    _mock_catalogue()
    job_route = respx.post(f"{V2}/audio/music").mock(return_value=httpx.Response(200, json=SUBMIT))
    price_route = respx.post(f"{V2}/audio/music/price").mock(return_value=httpx.Response(200, json=PRICE))
    async with AsyncDeapiClient(api_key="test-key-123", base_url=BASE) as client:
        await client.audio.compose(caption="calm piano", model="AceStep_1_5_XL_Turbo_INT8", duration=30, lyrics="x")
        await client.audio.compose_price(model="AceStep_1_5_XL_Turbo_INT8", duration=30)
    job_fields = _fields(job_route.calls.last.request)
    price_fields = _fields(price_route.calls.last.request)
    assert {k: job_fields.get(k) for k in MUSIC} == {k: price_fields.get(k) for k in MUSIC}
    assert price_fields["format"] == "mp3" and price_fields["inference_steps"] == "8"


@respx.mock
def test_pinned_and_language_values_from_real_cards() -> None:
    """Spot checks that the parity above compares real values, not two empty requests."""
    _mock_catalogue()
    music = respx.post(f"{V2}/audio/music/price").mock(return_value=httpx.Response(200, json=PRICE))
    speech = respx.post(f"{V2}/audio/speech/price").mock(return_value=httpx.Response(200, json=PRICE))
    upscale = respx.post(f"{V2}/videos/upscales/price").mock(return_value=httpx.Response(200, json=PRICE))
    edit = respx.post(f"{V2}/images/edits/price").mock(return_value=httpx.Response(200, json=PRICE))
    with DeapiClient(api_key="test-key-123", base_url=BASE) as client:
        client.audio.compose_price(model="MiniMaxMusic3_11B_INT8", duration=30)
        assert _fields(music.calls.last.request) == {
            "model": "MiniMaxMusic3_11B_INT8", "duration": "30", "format": "mp3",
            "inference_steps": "30", "guidance_scale": "1.7",  # pinned: min == max on the card
        }
        client.audio.synthesize_price(text="Bonjour", model="Kokoro", lang="fr-fr")
        assert _fields(speech.calls.last.request)["voice"] == "ff_siwis"
        client.video.upscale_price(model="FlashVSR_Tiny", width=640, height=360, duration=4)
        assert _fields(upscale.calls.last.request)["scale"] == "2"
        client.images.transform_price(prompt="x", model="Flux_2_Klein_4B_BF16")
        assert _fields(edit.calls.last.request) == {
            "prompt": "x", "model": "Flux_2_Klein_4B_BF16", "steps": "4", "seed": "-1",
        }
