"""Fill unset model parameters from the model card (``info.defaults``).

The API still requires several card-driven parameters (width, height, seed, steps, ...),
so when the caller leaves one unset it is taken from the model's card. The whole
catalogue is fetched lazily (on the first call that needs it) and kept in a
:class:`ModelCardCache`: a private one per client by default, or one shared by many clients
(one catalogue per API key or caller-given account key). A catalogue is refreshed after the
cache's ``ttl``; a lookup of a slug missing from it refreshes it (at most once per
``miss_cooldown``). Defaulting never raises: if the catalogue cannot be fetched, or the model
is not in it, no card value is filled and the API answers with its normal validation error.
A failed fetch (any error, auth errors included, as they are per-request and may be fixed
later) is logged and retried after ``retry_cooldown``.

When the card has no default for a key but its ``limits`` pin it (``min_X == max_X``), that
value is used; nothing is derived when min and max differ.

Rules (same as the deAPI MCP server): a value the caller set always wins; a key the card
does not default is left out; free-text fields (prompt, negative_prompt, ...) are never
filled; ``seed`` falls back to ``-1`` (random) where the API requires it, even without a card.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import logging
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from deapi_sdk.types.common import ModelInfo

logger = logging.getLogger("deapi")

_PAGE_SIZE = 50  # the API caps ``limit`` at 50
_MAX_PAGES = 50  # safety bound on pagination
_RANDOM_SEED = -1
_RETRY_COOLDOWN = 60.0  # seconds before a failed catalogue fetch is retried
_CARD_TTL = 300.0  # seconds before the cached catalogue is refreshed
_MISS_COOLDOWN = 30.0  # min seconds between catalogue refreshes triggered by an unknown slug
_MAX_ENTRIES = 1000  # catalogues a shared cache keeps (least recently used evicted first)
_MAX_UNCONFIRMED = 256  # keys whose catalogue has not loaded yet, kept apart from the above

# Fillable keys per endpoint family (spec-required card-driven params; names match the card).
IMAGE_KEYS = ("width", "height", "steps")
# An image edit keeps the source image's size when width/height are omitted (and models without
# ``supports_custom_output_size`` ignore them), so the card's output size is never filled there.
IMAGE_EDIT_KEYS = ("steps",)
VIDEO_KEYS = ("width", "height", "frames", "fps", "steps")
TTS_KEYS = ("lang", "speed", "format", "sample_rate")
MUSIC_KEYS = ("format", "inference_steps", "guidance_scale")
# Video upscale: a model whose card has a ``min_scale``/``max_scale`` range requires ``scale``; a
# model without one has a fixed factor and refuses the field (so nothing is filled for it).
UPSCALE_KEYS = ("scale",)

# Request field -> card limit name (``min_X``/``max_X``) where they differ.
_LIMIT_NAMES = {"inference_steps": "steps", "guidance_scale": "guidance"}
# Keys that, with no card default, take the low end of the card's range (the cheapest value the
# API accepts) rather than only a pinned one. Only for keys the API requires whenever a range exists.
_RANGE_LOW_KEYS = frozenset({"scale"})

_FALSE_VALUES = ("0", "false", "no", "off")


def parse_flag(raw: str | None, default: bool = True) -> bool:
    """Parse a boolean env value: "0"/"false"/"no"/"off" disable, anything else enables."""
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in _FALSE_VALUES


def fill_from_card(
    payload: dict[str, Any], defaults: dict[str, Any], keys: Iterable[str]
) -> dict[str, Any]:
    """Return ``payload`` with each unset key in ``keys`` taken from ``defaults``.

    A key is unset when it is missing or ``None``; card values that are ``None`` are skipped.
    """
    for key in keys:
        if payload.get(key) is None and defaults.get(key) is not None:
            payload[key] = defaults[key]
    return payload


class ModelCardCache:
    """Model catalogue cache that many clients can share.

    By default every client keeps its own catalogue, fetched once and refreshed after five
    minutes. A server that builds a client per request (one per user, over a shared
    ``http_client``) passes one ``ModelCardCache`` to all of them, so each account's catalogue
    is fetched once and reused instead of once per client::

        cards = ModelCardCache()
        client = AsyncDeapiClient(api_key=user_key, http_client=pool, model_cache=cards)

    Accounts can see different models, so the cache holds one catalogue per key: by default
    the API key (with ``base_url``), or the client's ``model_cache_key`` (e.g. an account id,
    to share one catalogue between that account's keys). A ``model_cache_key`` must come from an
    authenticated identity (the account the key was verified to belong to), never from a value a
    caller chooses: clients that give the same ``model_cache_key`` share one catalogue and its
    fetch-failure state, so a wrong mapping shows one account's models to another. Keys are stored only as an HMAC under
    a random secret of this cache, never as given. At most ``max_entries`` catalogues are kept,
    least recently used evicted first. Keys whose catalogue has not loaded yet are held apart
    (at most ``max_unconfirmed``), so many unknown or wrong keys cannot evict loaded catalogues.

    ``ttl``: seconds before a catalogue is fetched again. ``miss_cooldown``: a lookup of a model
    missing from a catalogue at least this old refetches it (a model the account just gained).
    ``retry_cooldown``: seconds before a failed fetch is tried again; a stale catalogue keeps
    being used meanwhile. Only one fetch per key runs at a time (per event loop for async
    clients, across threads for sync ones). Safe to share between threads and tasks.
    """

    def __init__(
        self,
        *,
        ttl: float = _CARD_TTL,
        miss_cooldown: float = _MISS_COOLDOWN,
        retry_cooldown: float = _RETRY_COOLDOWN,
        max_entries: int = _MAX_ENTRIES,
        max_unconfirmed: int = _MAX_UNCONFIRMED,
    ) -> None:
        for name, value in (("ttl", ttl), ("miss_cooldown", miss_cooldown), ("retry_cooldown", retry_cooldown)):
            if value < 0:
                raise ValueError(f"{name} must not be negative")
        if max_entries < 1 or max_unconfirmed < 1:
            raise ValueError("max_entries and max_unconfirmed must be at least 1")
        self.ttl = float(ttl)
        self.miss_cooldown = float(miss_cooldown)
        self.retry_cooldown = float(retry_cooldown)
        self.max_entries = max_entries
        self.max_unconfirmed = max_unconfirmed
        self._secret = secrets.token_bytes(32)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _CardCache] = OrderedDict()
        self._unconfirmed: OrderedDict[str, _CardCache] = OrderedDict()

    def __repr__(self) -> str:
        return f"ModelCardCache(ttl={self.ttl}, catalogues={len(self)})"

    def __len__(self) -> int:
        """Number of catalogues loaded (keys still waiting for a first successful fetch excluded)."""
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        """Forget every catalogue; the next lookup of each key fetches again."""
        with self._lock:
            self._entries.clear()
            self._unconfirmed.clear()

    def _key_for(self, api_key: str, base_url: str, cache_key: str | None) -> str:
        kind, ident = ("key", cache_key) if cache_key is not None else ("token", api_key)
        message = "\0".join((base_url.rstrip("/"), kind, ident)).encode()
        return hmac.new(self._secret, message, hashlib.sha256).hexdigest()

    def _entry(self, key: str) -> _CardCache:
        with self._lock:
            for pool in (self._entries, self._unconfirmed):
                found = pool.get(key)
                if found is not None:
                    pool.move_to_end(key)
                    return found
            entry = _CardCache(self, key)
            _set_bounded(self._unconfirmed, key, entry, self.max_unconfirmed)
            return entry

    def _confirm(self, entry: _CardCache) -> None:
        """Move a catalogue that loaded into the main pool."""
        with self._lock:
            if self._unconfirmed.get(entry.key) is entry:
                del self._unconfirmed[entry.key]
            if entry.key not in self._entries:
                _set_bounded(self._entries, entry.key, entry, self.max_entries)


def _set_bounded(pool: OrderedDict[str, _CardCache], key: str, entry: _CardCache, limit: int) -> None:
    pool[key] = entry
    pool.move_to_end(key)
    while len(pool) > limit:
        pool.popitem(last=False)


class _CardCache:
    """One catalogue (slug -> model) of a :class:`ModelCardCache`, with a TTL and refresh on a slug miss."""

    def __init__(self, owner: ModelCardCache, key: str) -> None:
        self.owner = owner
        self.key = key
        self.models: dict[str, dict[str, Any]] | None = None  # slug -> the model as listed by the API
        self.cards: dict[str, dict[str, Any]] | None = None  # slug -> its ``info``
        self.parsed: dict[str, ModelInfo] | None = None  # slug -> ModelInfo, built on first use
        self.fetched_at = 0.0  # monotonic time of the last successful fetch
        self.retry_at = 0.0  # monotonic time before which a failed fetch is not retried
        self.last_error: BaseException | None = None  # why the last fetch failed (cleared by a success)
        self.tlock = threading.Lock()  # serialises the sync fetch
        self.lock: Any = None  # asyncio.Lock, created lazily inside a running loop
        self.lock_loop: Any = None  # the loop ``lock`` belongs to

    def needs_fetch(self, model: Any = None) -> bool:
        """True when the catalogue is absent, older than the TTL, or ``model`` is not in it."""
        now = time.monotonic()
        if now < self.retry_at:
            return False
        if self.cards is None or now - self.fetched_at >= self.owner.ttl:
            return True
        return model is not None and model not in self.cards and now - self.fetched_at >= self.owner.miss_cooldown

    def record_success(self, models: dict[str, dict[str, Any]]) -> None:
        self.models = models
        self.cards = {slug: _info(model) for slug, model in models.items()}
        self.parsed = None
        self.fetched_at = time.monotonic()
        self.retry_at = 0.0
        self.last_error = None
        self.owner._confirm(self)

    def record_failure(self, exc: Exception) -> None:
        """Log a failed fetch and hold off retrying for a cooldown; any stale cards are kept."""
        cooldown = self.owner.retry_cooldown
        self.retry_at = time.monotonic() + cooldown
        # Kept without its traceback or chain: the failed fetch's frames hold the client (and its key).
        self.last_error = _detached_error(exc)
        logger.warning(
            "Could not load the model catalogue (%s: %s); model card defaults %s "
            "(will retry in %d s).",
            type(exc).__name__, str(exc),  # text only: a log record must not keep the exception alive
            "may be stale" if self.cards is not None else
            "were not applied, so unset parameters (width, height, steps, ...) will be sent empty",
            int(cooldown),
        )

    def model_infos(self) -> dict[str, ModelInfo]:
        """The catalogue as ``ModelInfo`` objects (built once per fetch); unreadable entries are skipped."""
        parsed = self.parsed
        if parsed is None:
            from pydantic import ValidationError as _PydanticError

            from deapi_sdk.types.common import ModelInfo

            parsed = {}
            for slug, model in (self.models or {}).items():
                try:
                    parsed[slug] = ModelInfo.model_validate(model)
                except _PydanticError:
                    logger.warning("Skipping model %r: unexpected entry in the model catalogue.", slug)
            self.parsed = parsed
        return parsed

    def values(self, model: Any, keys: Iterable[str]) -> dict[str, Any] | None:
        """Card values for ``keys``: ``info.defaults``, else a value pinned by ``info.limits``.

        A limit pins a value when ``min_X == max_X`` (e.g. fixed steps or guidance). A key in
        ``_RANGE_LOW_KEYS`` takes the low end of its range (``min_X``, else ``max_X``). Returns
        ``None`` when the model/catalogue is unknown.
        """
        if self.cards is None or model not in self.cards:
            return None
        info = self.cards[model]
        defaults = info.get("defaults")
        limits = info.get("limits")
        values = dict(defaults) if isinstance(defaults, dict) else {}
        if isinstance(limits, dict):
            for key in keys:
                if values.get(key) is None:
                    name = _LIMIT_NAMES.get(key, key)
                    lo, hi = limits.get(f"min_{name}"), limits.get(f"max_{name}")
                    if lo is not None and lo == hi:
                        values[key] = lo
                    elif key in _RANGE_LOW_KEYS and (lo is not None or hi is not None):
                        values[key] = lo if lo is not None else hi
        return values


def _info(model: dict[str, Any]) -> dict[str, Any]:
    info = model.get("info")
    return info if isinstance(info, dict) else {}


def _cache(client: Any) -> _CardCache:
    """The catalogue of ``client``'s key in its model cache."""
    entry: _CardCache = client._model_cache._entry(client._model_cache_key)
    return entry


def _ingest(models: Any, store: dict[str, dict[str, Any]]) -> None:
    for model in models:
        slug = model.get("slug")
        if isinstance(slug, str):
            store[slug] = model


def _fill_tts_mode(cache: _CardCache, payload: dict[str, Any]) -> None:
    """Fill ``mode`` / ``voice`` of a TTS request from the model card.

    The API treats a missing ``mode`` as ``custom_voice`` (which then needs ``voice``), so a
    voice-design or voice-clone only model fails unless the mode is named, and a custom-voice
    model fails without a ``voice``. Explicit values always win.
    """
    if cache.cards is None or payload.get("model") not in cache.cards:
        return
    info = cache.cards[payload["model"]]
    _features = info.get("features")
    features = _features if isinstance(_features, dict) else {}
    _defaults = info.get("defaults")
    defaults = _defaults if isinstance(_defaults, dict) else {}
    if payload.get("mode") is None and features.get("supports_custom_voice") is False:
        if features.get("supports_voice_design") and not features.get("supports_voice_clone"):
            payload["mode"] = "voice_design"
        elif features.get("supports_voice_clone") and not features.get("supports_voice_design"):
            payload["mode"] = "voice_clone"
    if (payload.get("mode") or "custom_voice") == "custom_voice" and payload.get("voice") is None:
        model = (cache.models or {}).get(payload["model"]) or {}
        voice = _voice_for(model.get("languages"), payload.get("lang"), defaults.get("voice"))
        if voice is not None:
            payload["voice"] = voice


def _voice_for(languages: Any, lang: Any, default: Any) -> Any:
    """The voice to send for ``lang``: the card's default voice if that language offers it.

    The API checks the voice against the chosen language's own voice list (``languages`` on the
    model, next to ``info``), so a default voice of another language is refused (Kokoro's
    ``af_alloy`` with ``fr-fr``). Otherwise the language's first voice is used. A language the
    model does not list, or one without voices, gets none (the API then names the problem). A
    model without a language list, or a request without ``lang``, keeps the card's default voice.
    """
    if not isinstance(languages, list) or not languages or lang is None:
        return default
    language = next((x for x in languages if isinstance(x, dict) and x.get("slug") == lang), None)
    if language is None:
        return None
    voices = [
        v["slug"] for v in language.get("voices") or [] if isinstance(v, dict) and isinstance(v.get("slug"), str)
    ]
    if default in voices:
        return default
    return voices[0] if voices else None


def _apply(
    cache: _CardCache, payload: dict[str, Any], keys: Iterable[str], seed: bool, form: bool,
    tts: bool = False,
) -> dict[str, Any]:
    keys = tuple(keys)
    unset = {k for k in (*keys, "seed") if payload.get(k) is None}
    values = cache.values(payload.get("model"), keys)
    if values is not None:
        fill_from_card(payload, values, keys)
    if tts:
        _fill_tts_mode(cache, payload)
    if seed and payload.get("seed") is None:  # not card-derived: needs no catalogue
        payload["seed"] = _RANDOM_SEED
    if form:  # multipart fields are strings
        for key in unset:
            if payload.get(key) is not None:
                payload[key] = str(payload[key])
    return payload


def _wanted(client: Any, payload: dict[str, Any]) -> bool:
    return bool(getattr(client._config, "fill_model_defaults", True)) and bool(payload.get("model"))


def _needs_card(payload: dict[str, Any], keys: Iterable[str], tts: bool) -> bool:
    """True when some card-driven field is still unset, so the catalogue is worth fetching."""
    if any(payload.get(k) is None for k in keys):
        return True
    return tts and (payload.get("mode") is None or payload.get("voice") is None)


def _has_next(resp: Any, page: int) -> bool:
    """Whether another page follows ``page``.

    ``meta.last_page`` is authoritative when present. Without it the only safe signal is a full
    page (``_PAGE_SIZE`` items): a shorter one is the last. Never stop on a short page when
    ``last_page`` says more exist, or the catalogue comes back incomplete.
    """
    if not resp["data"] or page >= _MAX_PAGES:
        return False
    meta = resp.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("last_page"), int) and meta["last_page"] > 0:
        return bool(page < meta["last_page"])
    return len(resp["data"]) >= _PAGE_SIZE


def _fetch_sync(client: Any) -> dict[str, dict[str, Any]]:
    store: dict[str, dict[str, Any]] = {}
    page = 1
    while True:
        resp = client.get(client._resolve_endpoint("models"), params={"limit": _PAGE_SIZE, "page": page})
        _ingest(resp["data"], store)
        if not _has_next(resp, page):
            return store
        page += 1


async def _fetch_async(client: Any) -> dict[str, dict[str, Any]]:
    store: dict[str, dict[str, Any]] = {}
    page = 1
    while True:
        resp = await client.get(client._resolve_endpoint("models"), params={"limit": _PAGE_SIZE, "page": page})
        _ingest(resp["data"], store)
        if not _has_next(resp, page):
            return store
        page += 1


def _raise_if_unloaded(cache: _CardCache) -> None:
    """Raise why the catalogue could not be loaded, when there is none to serve (stale is served)."""
    if cache.models is None:
        error = cache.last_error
        if error is None:  # pragma: no cover - a fetch either loads or records an error
            from deapi_sdk._exceptions import DeapiError

            error = DeapiError("The model catalogue is not loaded")
        # A fresh copy per caller, raised without a chain: callers never share one exception object,
        # and nothing of the failed fetch (its traceback, or the client in its frames) reaches them.
        raise _detached_error(error) from None


_PLAIN = (str, int, float, bool, type(None))


def _detached_error(error: BaseException) -> BaseException:
    """A copy of ``error`` that holds nothing of where it was raised.

    Same type and message; no traceback, cause or context; its own copies of ``body`` / ``errors``
    and any other dict or list attribute. A ``DeapiError`` keeps its fields (status code, code,
    ...); another exception is rebuilt from plain ``args`` only, so attributes such as a request
    object (with its headers) are not carried over. When that is not possible it becomes a
    ``DeapiError`` with the same text.
    """
    from deapi_sdk._exceptions import DeapiError

    fresh: BaseException
    try:
        if isinstance(error, DeapiError):
            fresh = copy.copy(error)
            for name, value in vars(fresh).items():
                if isinstance(value, (dict, list)):
                    setattr(fresh, name, copy.deepcopy(value))
        elif all(isinstance(arg, _PLAIN) for arg in error.args):
            fresh = type(error)(*error.args)
        else:
            fresh = DeapiError(str(error))
    except Exception:
        fresh = DeapiError(str(error))
    if fresh is error:  # pragma: no cover - both branches build a new object
        fresh = DeapiError(str(error))
    fresh.__traceback__ = None
    fresh.__cause__ = None
    fresh.__context__ = None
    fresh.__suppress_context__ = True
    return fresh


def _ensure_sync(client: Any, model: Any) -> _CardCache:
    cache = _cache(client)
    if cache.needs_fetch(model):
        with cache.tlock:
            if cache.needs_fetch(model):
                try:
                    cache.record_success(_fetch_sync(client))
                except Exception as exc:
                    cache.record_failure(exc)
    return cache


async def _ensure_async(client: Any, model: Any) -> _CardCache:
    cache = _cache(client)
    if cache.needs_fetch(model):
        import asyncio

        loop = asyncio.get_running_loop()
        if cache.lock is None or cache.lock_loop is not loop:  # an asyncio.Lock is bound to one loop
            cache.lock, cache.lock_loop = asyncio.Lock(), loop
        async with cache.lock:
            if cache.needs_fetch(model):
                try:
                    cache.record_success(await _fetch_async(client))
                except Exception as exc:
                    cache.record_failure(exc)
    return cache


def catalogue(client: Any, slug: str | None = None) -> _CardCache:
    """The loaded catalogue of ``client``'s key (sync), fetching it when absent, stale or missing ``slug``.

    Unlike card defaulting this raises when there is no catalogue at all: the error of the
    failed fetch (re-raised for every call inside the retry cooldown). A stale catalogue is
    returned when a refresh fails.
    """
    cache = _ensure_sync(client, slug)
    _raise_if_unloaded(cache)
    return cache


async def acatalogue(client: Any, slug: str | None = None) -> _CardCache:
    """Async twin of :func:`catalogue`."""
    cache = await _ensure_async(client, slug)
    _raise_if_unloaded(cache)
    return cache


def get_card(client: Any, slug: str) -> dict[str, Any] | None:
    """The model's card (``info`` dict) from the cached catalogue, or ``None`` if unknown.

    Loads the catalogue on first use, refreshes it after the TTL and when ``slug`` is missing.
    ``client`` is the sync HTTP client (``DeapiClient._http_client``).
    """
    cache = _ensure_sync(client, slug)
    return cache.cards.get(slug) if cache.cards is not None else None


async def aget_card(client: Any, slug: str) -> dict[str, Any] | None:
    """Async twin of :func:`get_card`."""
    cache = await _ensure_async(client, slug)
    return cache.cards.get(slug) if cache.cards is not None else None


def fill_payload(
    client: Any, payload: dict[str, Any], keys: Iterable[str], *, seed: bool = False, form: bool = False,
    tts: bool = False,
) -> dict[str, Any]:
    """Fill unset ``keys`` of a request payload from the model card (sync client).

    ``seed=True`` also defaults an unset ``seed`` to -1 (random). ``form=True`` stringifies
    the filled values for multipart bodies. Mutates and returns ``payload``.
    """
    if not _wanted(client, payload):
        return payload
    keys = tuple(keys)
    cache = _ensure_sync(client, payload.get("model")) if _needs_card(payload, keys, tts) else _cache(client)
    return _apply(cache, payload, keys, seed, form, tts)


async def afill_payload(
    client: Any, payload: dict[str, Any], keys: Iterable[str], *, seed: bool = False, form: bool = False,
    tts: bool = False,
) -> dict[str, Any]:
    """Async twin of :func:`fill_payload` (uses the async HTTP client)."""
    if not _wanted(client, payload):
        return payload
    keys = tuple(keys)
    cache = await _ensure_async(client, payload.get("model")) if _needs_card(payload, keys, tts) else _cache(client)
    return _apply(cache, payload, keys, seed, form, tts)
