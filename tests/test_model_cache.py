"""``ModelCardCache``: one model catalogue per account, shared between clients."""

from __future__ import annotations

import asyncio
import gc
import threading
import time as _time
import types
from typing import Any

import httpx
import pytest
import respx

from deapi_sdk import AsyncDeapiClient, AuthenticationError, DeapiClient, ModelCardCache, ModelInfo

BASE = "https://test.deapi.ai"
OTHER_BASE = "https://other.deapi.ai"
V2 = f"{BASE}/api/v2"
PRICE = {"data": {"price": 0.5}}


def _model(slug: str, steps: int = 4) -> dict[str, Any]:
    return {
        "name": slug,
        "slug": slug,
        "inference_types": ["txt2img"],
        "info": {"defaults": {"steps": steps, "width": 768, "height": 768}},
    }


# What each API key's account can see.
CATALOGUES: dict[str, list[dict[str, Any]]] = {
    "key-a": [_model("ModelA")],
    "key-b": [_model("ModelB", steps=8)],
    "key-a2": [_model("ModelA")],
}


def _models_route(base: str = BASE, delay: float = 0.0) -> respx.Route:
    """GET /models answering with the catalogue of the key on the request (401 for an unknown key)."""

    def handler(request: httpx.Request) -> httpx.Response:
        if delay:
            _time.sleep(delay)
        key = request.headers["Authorization"].removeprefix("Bearer ")
        if key not in CATALOGUES:
            return httpx.Response(401, json={"message": "Unauthenticated.", "code": "invalid_key"})
        return httpx.Response(200, json={"data": CATALOGUES[key], "meta": {"last_page": 1}})

    return respx.get(f"{base}/api/v2/models").mock(side_effect=handler)


def _async(key: str, cache: ModelCardCache | None, **kw: Any) -> AsyncDeapiClient:
    return AsyncDeapiClient(api_key=key, base_url=kw.pop("base_url", BASE), model_cache=cache, max_retries=0, **kw)


def _sync(key: str, cache: ModelCardCache | None, **kw: Any) -> DeapiClient:
    return DeapiClient(api_key=key, base_url=kw.pop("base_url", BASE), model_cache=cache, max_retries=0, **kw)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [1000.0]
    monkeypatch.setattr("deapi_sdk._cards.time.monotonic", lambda: now[0])
    return now


class TestSharing:
    @respx.mock
    async def test_ten_async_clients_fetch_once(self) -> None:
        models = _models_route()
        price = respx.post(f"{V2}/images/generations/price").mock(return_value=httpx.Response(200, json=PRICE))
        cache = ModelCardCache()
        shared = httpx.AsyncClient()

        async def call() -> None:
            async with AsyncDeapiClient(
                api_key="key-a", base_url=BASE, http_client=shared, model_cache=cache
            ) as client:
                await client.images.generate_price(prompt="cat", model="ModelA")

        await asyncio.gather(*(call() for _ in range(10)))
        await shared.aclose()
        assert models.call_count == 1
        assert price.call_count == 10
        # every client got the card defaults from the one shared catalogue
        assert all(b'"steps":4' in c.request.content.replace(b" ", b"") for c in price.calls)
        assert len(cache) == 1

    @respx.mock
    async def test_cached_list_concurrent_fetches_once(self) -> None:
        models = _models_route()
        cache = ModelCardCache()
        clients = [_async("key-a", cache) for _ in range(10)]
        results = await asyncio.gather(*(c.models.cached_list() for c in clients))
        assert models.call_count == 1
        assert all([m.slug for m in r] == ["ModelA"] for r in results)
        assert all(isinstance(m, ModelInfo) for m in results[0])

    @respx.mock
    def test_ten_sync_clients_in_threads_fetch_once(self) -> None:
        models = _models_route(delay=0.05)
        cache = ModelCardCache()
        errors: list[BaseException] = []
        found: list[ModelInfo | None] = []

        def work() -> None:
            try:
                with _sync("key-a", cache) as client:
                    found.append(client.models.cached_get("ModelA"))
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=work) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert models.call_count == 1
        assert len(found) == 10 and all(m is not None and m.slug == "ModelA" for m in found)

    @respx.mock
    async def test_without_a_shared_cache_each_client_fetches(self) -> None:
        models = _models_route()
        for _ in range(3):
            await _async("key-a", None).models.cached_list()
        assert models.call_count == 3


class TestIsolation:
    @respx.mock
    async def test_each_key_has_its_own_catalogue(self) -> None:
        models = _models_route()
        cache = ModelCardCache()
        a, b = _async("key-a", cache), _async("key-b", cache)
        assert [m.slug for m in await a.models.cached_list()] == ["ModelA"]
        assert [m.slug for m in await b.models.cached_list()] == ["ModelB"]
        assert await a.models.cached_get("ModelB") is None
        assert (await b.models.cached_get("ModelB")) is not None
        assert models.call_count == 2
        sent = {c.request.headers["Authorization"] for c in models.calls}
        assert sent == {"Bearer key-a", "Bearer key-b"}
        assert len(cache) == 2

    @respx.mock
    def test_card_defaults_come_from_the_callers_catalogue(self) -> None:
        _models_route()
        price = respx.post(f"{V2}/images/generations/price").mock(return_value=httpx.Response(200, json=PRICE))
        cache = ModelCardCache()
        CATALOGUES["key-b"] = [_model("Shared", steps=8)]
        CATALOGUES["key-a"] = [_model("Shared", steps=4)]
        try:
            with _sync("key-a", cache) as a, _sync("key-b", cache) as b:
                a.images.generate_price(prompt="x", model="Shared")
                assert b'"steps":4' in price.calls.last.request.content.replace(b" ", b"")
                b.images.generate_price(prompt="x", model="Shared")
                assert b'"steps":8' in price.calls.last.request.content.replace(b" ", b"")
        finally:
            CATALOGUES["key-a"] = [_model("ModelA")]
            CATALOGUES["key-b"] = [_model("ModelB", steps=8)]

    @respx.mock
    async def test_base_url_is_part_of_the_key(self) -> None:
        here, there = _models_route(), _models_route(OTHER_BASE)
        cache = ModelCardCache()
        await _async("key-a", cache).models.cached_list()
        await _async("key-a", cache, base_url=OTHER_BASE).models.cached_list()
        assert here.call_count == 1 and there.call_count == 1

    @respx.mock
    async def test_caller_key_shares_one_catalogue_between_api_keys(self) -> None:
        models = _models_route()
        cache = ModelCardCache()
        await _async("key-a", cache, model_cache_key="account-1").models.cached_list()
        await _async("key-a2", cache, model_cache_key="account-1").models.cached_list()
        assert models.call_count == 1
        # without the caller key, key-a has a catalogue of its own
        await _async("key-a", cache).models.cached_list()
        assert models.call_count == 2
        # a caller key never collides with an API key of the same text
        assert cache._key_for("account-1", BASE, None) != cache._key_for("key-a", BASE, "account-1")

    @respx.mock
    async def test_raw_keys_are_never_stored(self) -> None:
        _models_route()
        cache = ModelCardCache()
        await _async("key-a", cache).models.cached_list()
        await _async("key-b", cache, model_cache_key="account-9").models.cached_list()
        stored = list(cache._entries) + list(cache._unconfirmed)
        assert stored and all(len(k) == 64 for k in stored)
        assert not any(secret in k for k in stored for secret in ("key-a", "key-b", "account-9"))
        assert "key-a" not in repr(cache)
        # another cache derives other keys from the same API key
        assert ModelCardCache()._key_for("key-a", BASE, None) not in stored


class TestExpiry:
    @respx.mock
    async def test_ttl(self, clock: list[float]) -> None:
        models = _models_route()
        cache = ModelCardCache(ttl=100)
        client = _async("key-a", cache)
        await client.models.cached_list()
        clock[0] += 60
        await _async("key-a", cache).models.cached_list()  # another client, still fresh
        assert models.call_count == 1
        clock[0] += 41  # past the TTL
        await _async("key-a", cache).models.cached_list()
        assert models.call_count == 2

    @respx.mock
    def test_miss_refresh_is_throttled(self, clock: list[float]) -> None:
        models = _models_route()
        cache = ModelCardCache(miss_cooldown=30)
        with _sync("key-a", cache) as client:
            assert client.models.cached_get("Newer") is None
            assert client.models.cached_get("Newer") is None  # inside the cooldown: no refetch
            assert models.call_count == 1
            CATALOGUES["key-a"] = [_model("ModelA"), _model("Newer")]
            try:
                clock[0] += 31
                assert client.models.cached_get("Newer") is not None
            finally:
                CATALOGUES["key-a"] = [_model("ModelA")]
        assert models.call_count == 2

    @respx.mock
    async def test_failure_raises_and_is_not_refetched_inside_the_cooldown(self, clock: list[float]) -> None:
        models = _models_route()
        cache = ModelCardCache(retry_cooldown=300)
        for _ in range(3):
            with pytest.raises(AuthenticationError):
                await _async("wrong-key", cache).models.cached_list()
        assert models.call_count == 1
        clock[0] += 301
        with pytest.raises(AuthenticationError):
            await _async("wrong-key", cache).models.cached_list()
        assert models.call_count == 2
        assert len(cache) == 0  # never loaded, so not counted

    @respx.mock
    async def test_each_caller_gets_its_own_exception(self, clock: list[float]) -> None:
        _models_route()
        cache = ModelCardCache(retry_cooldown=300)
        caught = []
        for _ in range(3):
            with pytest.raises(AuthenticationError) as info:
                await _async("wrong-key", cache).models.cached_list()
            caught.append(info.value)
        assert len({id(e) for e in caught}) == 3  # never the same object twice
        for exc in caught:
            assert type(exc) is AuthenticationError and exc.message == "Unauthenticated." and exc.status_code == 401
            assert exc.__cause__ is None and exc.__suppress_context__
        assert caught[0].body == caught[1].body and caught[0].body is not caught[1].body  # own copies
        caught[0].body["message"] = "changed by one caller"  # type: ignore[index]
        assert caught[1].body["message"] == "Unauthenticated."  # type: ignore[index]

    @respx.mock
    async def test_stale_catalogue_served_when_refresh_fails(self, clock: list[float]) -> None:
        route = respx.get(f"{V2}/models").mock(side_effect=[
            httpx.Response(200, json={"data": [_model("ModelA")], "meta": {"last_page": 1}}),
            httpx.Response(503, json={"message": "down"}),
        ])
        cache = ModelCardCache(ttl=10)
        await _async("key-a", cache).models.cached_list()
        clock[0] += 11
        assert [m.slug for m in await _async("key-a", cache).models.cached_list()] == ["ModelA"]
        assert route.call_count == 2

    @respx.mock
    async def test_clear(self) -> None:
        models = _models_route()
        cache = ModelCardCache()
        await _async("key-a", cache).models.cached_list()
        cache.clear()
        assert len(cache) == 0
        await _async("key-a", cache).models.cached_list()
        assert models.call_count == 2


class TestBounds:
    @respx.mock
    async def test_least_recently_used_catalogue_is_evicted(self) -> None:
        models = _models_route()
        cache = ModelCardCache(max_entries=2)
        for key in ("key-a", "key-b", "key-a2"):
            await _async(key, cache).models.cached_list()
        assert len(cache) == 2
        assert models.call_count == 3
        await _async("key-b", cache).models.cached_list()  # still held
        assert models.call_count == 3
        await _async("key-a", cache).models.cached_list()  # evicted: fetched again
        assert models.call_count == 4

    @respx.mock
    async def test_unknown_keys_cannot_evict_loaded_catalogues(self) -> None:
        models = _models_route()
        cache = ModelCardCache(max_entries=1, max_unconfirmed=2)
        await _async("key-a", cache).models.cached_list()
        for i in range(10):
            with pytest.raises(AuthenticationError):
                await _async(f"junk-{i}", cache).models.cached_list()
        assert len(cache._unconfirmed) == 2
        calls = models.call_count
        await _async("key-a", cache).models.cached_list()
        assert models.call_count == calls  # still cached

    def test_invalid_settings(self) -> None:
        with pytest.raises(ValueError):
            ModelCardCache(ttl=-1)
        with pytest.raises(ValueError):
            ModelCardCache(max_entries=0)


class TestCachedReads:
    @respx.mock
    async def test_malformed_entries_are_skipped(self, caplog: pytest.LogCaptureFixture) -> None:
        respx.get(f"{V2}/models").mock(return_value=httpx.Response(200, json={
            "data": [_model("Good"), {"slug": "Bad", "info": {}}], "meta": {"last_page": 1},
        }))
        client = _async("key-a", ModelCardCache())
        with caplog.at_level("WARNING", logger="deapi"):
            assert [m.slug for m in await client.models.cached_list()] == ["Good"]
        assert "Bad" in caplog.text

    @respx.mock
    async def test_list_is_a_copy(self) -> None:
        _models_route()
        client = _async("key-a", ModelCardCache())
        first = await client.models.cached_list()
        first.clear()
        assert len(await client.models.cached_list()) == 1

    @respx.mock
    def test_default_cache_keeps_card_defaults_working(self) -> None:
        models = _models_route()
        price = respx.post(f"{V2}/images/generations/price").mock(return_value=httpx.Response(200, json=PRICE))
        with _sync("key-a", None) as client:
            client.images.generate_price(prompt="x", model="ModelA")
            client.images.generate_price(prompt="y", model="ModelA")
            assert client.models.cached_get("ModelA") is not None
        assert models.call_count == 1 and price.call_count == 2


SECRET_A = "sk-test-secret-of-client-a"


def _reachable_text(root: BaseException) -> list[str]:
    """Every str / bytes reachable from ``root``: its chain, tracebacks, frame locals and attributes."""
    found: list[str] = []
    seen: set[int] = set()
    stack: list[tuple[Any, int]] = [(root, 0)]
    while stack:
        obj, depth = stack.pop()
        if obj is None or id(obj) in seen or depth > 25 or len(seen) > 200_000:
            continue
        seen.add(id(obj))
        if isinstance(obj, str):
            found.append(obj)
        elif isinstance(obj, (bytes, bytearray)):
            found.append(bytes(obj).decode("latin-1"))
        elif isinstance(obj, BaseException):
            stack += [(obj.__cause__, depth + 1), (obj.__context__, depth + 1), (obj.__traceback__, depth + 1),
                      (obj.args, depth + 1), (vars(obj), depth + 1)]
        elif isinstance(obj, types.TracebackType):
            stack += [(obj.tb_frame, depth + 1), (obj.tb_next, depth)]
        elif isinstance(obj, types.FrameType):
            stack.append((dict(obj.f_locals), depth + 1))  # not f_back: the test's own frames are not the chain
        elif isinstance(obj, dict):
            stack += [(k, depth + 1) for k in obj] + [(v, depth + 1) for v in obj.values()]
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack += [(v, depth + 1) for v in obj]
        elif hasattr(obj, "__dict__") and not isinstance(obj, type):
            stack.append((vars(obj), depth + 1))
    return found


async def _fail_with_client_a(cache: ModelCardCache) -> None:
    """Client A (its key unknown to the fake API) fails to load the shared catalogue; nothing of it is kept here."""
    with pytest.raises(AuthenticationError):
        await _async(SECRET_A, cache, model_cache_key="account-1").models.cached_list()


class TestFailedFetchKeepsNothing:
    @respx.mock
    async def test_other_client_never_sees_the_first_clients_key(self, clock: list[float]) -> None:
        _models_route()
        cache = ModelCardCache(retry_cooldown=300)
        await _fail_with_client_a(cache)
        with pytest.raises(AuthenticationError) as info:  # client B, same model_cache_key, inside the cooldown
            await _async("key-b", cache, model_cache_key="account-1").models.cached_list()
        texts = _reachable_text(info.value)
        assert texts  # the walk saw the exception's fields and frames
        assert not any(SECRET_A in text for text in texts)

    @respx.mock
    def test_sync_other_client_never_sees_the_first_clients_key(self, clock: list[float]) -> None:
        _models_route()
        cache = ModelCardCache(retry_cooldown=300)

        def fail_a() -> None:
            with _sync(SECRET_A, cache, model_cache_key="account-1") as a, pytest.raises(AuthenticationError):
                a.models.cached_list()

        fail_a()
        with _sync("key-b", cache, model_cache_key="account-1") as b, pytest.raises(AuthenticationError) as info:
            b.models.cached_list()
        assert not any(SECRET_A in text for text in _reachable_text(info.value))

    @respx.mock
    async def test_recorded_failure_keeps_no_frame(self, clock: list[float]) -> None:
        _models_route()
        cache = ModelCardCache(retry_cooldown=300)
        await _fail_with_client_a(cache)
        recorded = cache._entry(cache._key_for(SECRET_A, BASE, "account-1")).last_error
        assert recorded is not None and recorded.__traceback__ is None
        assert recorded.__cause__ is None and recorded.__context__ is None
        gc.collect()
        fetch_frames = [
            obj for obj in gc.get_objects()
            if isinstance(obj, types.FrameType) and obj.f_code.co_name in ("_fetch_async", "_fetch_sync")
        ]
        assert fetch_frames == []

    def test_detached_copy_of_a_foreign_exception_drops_its_attributes(self) -> None:
        from deapi_sdk._cards import _detached_error

        original = httpx.ConnectError("connection refused", request=httpx.Request(
            "GET", "https://api.example.com/x", headers={"Authorization": f"Bearer {SECRET_A}"}))
        copy_ = _detached_error(original)
        assert type(copy_) is httpx.ConnectError and str(copy_) == "connection refused"
        assert not any(SECRET_A in text for text in _reachable_text(copy_))
