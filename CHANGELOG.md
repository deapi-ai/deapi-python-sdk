# Changelog

All notable changes to this project are documented in this file.
Versions follow [Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may contain breaking changes).

## [0.8.1] - 2026-12-16

Fixes `ModelRetiredError` for chat models.

### Fixed

- A retired chat model (HTTP 410 from the OpenAI-compatible API) now fills `retired_at` and
  `replacement` on `ModelRetiredError`. The API nests them inside `error`; the SDK read them only
  from the top level of the body, so they were empty for chat. The top level is still read first.

### Added

- `ChatModel.deprecation_date` (`YYYY-MM-DD`): set by `chat.models()` for a model with a scheduled
  retirement.

## [0.8.0] - 2026-12-01

Integrations that act for many users (one client per request, over a shared connection pool) can now
do everything through the public API: raw requests, a shared model catalogue cache, a bounded 429
policy and the request helpers. Several card defaults were fixed (image edits, TTS voice, video
upscale scale, music quotes), and the SDK no longer copies API limits it does not need.

### Breaking changes

Pre-1.0, so a minor release. Details in Changed and Fixed below.

- An explicit empty `api_key` raises `ValueError` (it used to fall back to `DEAPI_API_KEY`).
- A 429 with a `Retry-After` longer than `max_retry_after` raises `RateLimitError` at once instead
  of sleeping `max_retry_after` and retrying.
- `ClientConfig` refuses negative `max_retries`, `max_retry_after` and `post_rate_limit_retries`.
- Webhook lengths are no longer checked locally: a value of a length the API refuses is a
  `ValidationError` (422) instead of a `ValueError`.
- `ts_level` or `diarize` send `include_ts=True` even over an explicit `include_ts=False`.
- `WebResults.request_id` and `cost` are `Optional` (type checkers may flag code that assumes `str` /
  `float`).
- Requests change where card defaults were fixed: image edits no longer send the card's `width` /
  `height` (the result keeps the source size), TTS may send another `voice` for a non-default
  `lang`, video upscale sends `scale` for ranged models, and `audio.compose_price()` sends `format`
  and `guidance_scale`.
- `JobResult.progress` is `None` when the status response has no `progress` (it used to default to
  `0.0`), so "no progress reported" can be told from 0.
- `video.animate()` no longer refuses many reference files locally (`ValueError`); the API's 422
  (`ValidationError`) states its limit.
- `video.generate_price()` takes what the quote endpoint takes: `model`, `width`, `height`, `frames`,
  `fps`, `steps`, `guidance`. `prompt`, `seed` and `negative_prompt` are gone (the endpoint does not
  take them and they do not change the price); passing them is a `TypeError`.
- Values that could reach another endpoint are refused locally (`ValueError`): an id with anything
  but letters, digits, `-` and `_`; a `client.request()` path whose percent-decoded form has `..` segments, slashes at the
  start or backslashes; a `method` other than GET, POST, PUT, PATCH, DELETE, HEAD or OPTIONS.
  Realtime ignores a discovered `auth_endpoint` that is not on the API's origin.

### Added

- `client.request(method, path, *, json=None, data=None, files=None, params=None, timeout=None)` on the
  sync and async clients: a raw request to any endpoint (for endpoints without a typed method yet),
  with the typed methods' auth, error mapping and retry policy. `path` is relative to the API prefix
  (`"images/generations"`); a full URL, a `..` segment, a query or a fragment raises `ValueError`, so the
  key is only ever sent to `base_url`. Returns the parsed JSON body (`{}` when empty), not unwrapped.
  Multipart bodies take `data=` and `files=` (a mapping, or a sequence of pairs for a repeated field).
- `ModelCardCache`: a model catalogue cache that many clients can share (`model_cache=` on the sync and
  async clients). A server that builds a client per user over a shared `http_client` fetches each
  account's catalogue once instead of once per client. It keeps one catalogue per API key and
  `base_url` (or per `model_cache_key`, e.g. an account id), stored under an HMAC, never the raw key;
  bounded (`max_entries`, least recently used evicted, with keys that never loaded held apart in
  `max_unconfirmed`); one fetch per key at a time. `ttl`, `miss_cooldown` and `retry_cooldown` are
  settings of the cache. Without it every client keeps its own catalogue, as before.
- `client.models.cached_list()` and `cached_get(slug)`: the models from that cache (no request while
  it is fresh). They raise the fetch error when no catalogue could be loaded.
- `post_rate_limit_retries` client option: how often a POST, PATCH or DELETE refused with 429 is sent
  again (default: `max_retries`, as before; `0` raises the first 429). `GET` is not affected. With a
  small `max_retry_after`, a server whose callers time out can bound the wait of a paid request and
  report `RateLimitError.retry_after` instead.
- `DeapiError.detail`: the message followed by every field error the API listed
  (`message [field: error; field: error]`). The API's 422 message names only the first field error
  (`... (and 1 more error)`), and some answers carry a generic message. `message`, `errors` and the
  exception types are unchanged. `format_error_detail(message, errors)` builds the same text.
- Public helpers for requests built by hand (e.g. with `client.request()`), the ones the typed
  methods use: `form_bool()` (a multipart boolean, `"1"`/`"0"`), `webhook_fields()` (the webhook
  fields of a job, checked locally), `is_sync_transcription_unavailable(exc)` (a 404 or a 422 on
  `model` from a synchronous transcription endpoint) and `is_web_search_unavailable(exc)` (a 404 from
  a web endpoint).
- File parameters (`FileInput`) also take a `(filename, content)` or `(filename, content,
  content_type)` tuple, as httpx does: content is `bytes` or a binary file object; without a content
  type (or with `None`) it is guessed from the filename's extension. The filename is only a label;
  nothing is read from disk. A single tuple passed to a list parameter (`ref_images=`) is one file.

### Changed

- Synchronous (fast) transcription is now available to all accounts; the limited-availability
  notes were removed from the docstrings, README, API reference and example. A 404 / 422 on
  `model` is still raised as `SyncTranscriptionUnavailableError` (also a `NotFoundError` /
  `ValidationError`), now described as synchronous transcription not being available for the
  request.
- An explicit empty `api_key` (`""` or whitespace) now raises `ValueError` instead of falling back to
  `DEAPI_API_KEY`; the environment is read only when `api_key` is omitted. A server that builds a client
  per user can no longer send its own key for a user whose key is empty.
- A 429 whose `Retry-After` is longer than `max_retry_after` is raised at once as `RateLimitError`
  (with the server's `retry_after`) instead of sleeping `max_retry_after` and retrying early, which
  the API would refuse again. A `max_retry_after` set low to shorten the waits now means "do not wait
  longer than this; raise".
- `ClientConfig` refuses a negative `max_retries`, `max_retry_after` or `post_rate_limit_retries`
  (`ValueError`).
- `ts_level` or `diarize` now always send `include_ts=True` (transcription jobs, their quotes and
  `transcribe_sync()`), also over an explicit `include_ts=False`: without timestamps the API drops
  `ts_level` back to segments and returns none, and it turns them on for `diarize` itself, so the
  request and its quote now say what the API does.
- `WebResults.request_id` and `WebResults.cost` are optional (`None` when the API leaves them out),
  so a response without them still parses.
- Webhook lengths are left to the API: a `webhook_secret` or `webhook_url` of a length the API
  refuses is now its 422 (`ValidationError` with `errors["webhook_secret"]` / `["webhook_url"]`)
  instead of a local `ValueError`, so a change of the API's rules needs no SDK release. A secret
  without a URL, or a URL that is not https, still raises `ValueError` before anything is sent.
- `JobResult.status` accepts the API's values (`pending`, `processing`, `done`, `error`) as
  `JobStatus`; `failed`, which the current API does not send, is read as `error`, so a payload that
  uses it ends a wait as a failure. Any other value is kept as a plain string instead of failing to
  parse (it is not terminal). `JobResult.progress` is `None` when the response has none.
- `video.animate()` no longer checks the number of `ref_images` / `ref_videos` / `ref_audios`
  against copies of the API's limits; every file is sent and the API's 422 states its limit (the
  model card lists `max_ref_images`, `max_ref_videos`, `max_ref_audios`, `max_ref_files`).
- `video.generate_price()` no longer requires a `prompt`, which its endpoint does not take; its
  parameters are now the endpoint's (`model`, `width`, `height`, `frames`, `fps`, `steps`,
  `guidance`), filled from the card exactly as for `generate()`.
- Documented that `model_cache_key` must come from an authenticated identity (e.g. the account the
  key was verified to belong to): clients with the same one share a catalogue and its fetch-failure
  state. `video.get_description()` and `transcription.get_transcript()` document that a server must
  not pass them a URL from an untrusted source (the download follows redirects and honours proxy
  settings).

### Fixed

- Image edits (`images.transform()` and `transform_price()`) no longer fill `width` and `height` from
  the model card. The card's size is a text-to-image default, so on a model that accepts a custom
  output size the edit came back resized to it (a non-square photo returned square); without them
  the API keeps the size of the (first) source image. Explicit `width`/`height` are still sent
  (honoured by models whose card sets `supports_custom_output_size`). `steps` is still filled from
  the card.
- Text-to-speech picks a voice of the requested language. An unset `voice` used to be the card's
  default voice whatever `lang` was, which the API refuses when that language does not offer it
  (Kokoro with `lang="fr-fr"` got its English default `af_alloy`: a 422). Now the default voice is
  kept only when the language lists it, otherwise the language's first voice is sent; a language the
  model does not list, or one without voices, gets no voice. Models without a language list behave as
  before. Applies to `audio.synthesize()` and `synthesize_price()`.
- `audio.compose_price()` fills from the model card what `compose()` fills (`format`,
  `inference_steps`, `guidance_scale`), and takes `format`. It used to fill only `inference_steps`,
  so a quote could be checked against other values than its job (the API checks a quote as it checks
  the job, and the longest duration it accepts can depend on the format). Every `*_price()` method
  now fills exactly what its job method fills.
- `video.upscale()` and `upscale_price()` fill an unset `scale` from the model card. A model with a
  `min_scale` / `max_scale` range requires it, so leaving it unset was a 422 although the docstring
  said the smallest factor would be used. Now the card's default factor is sent, else the smallest of
  the range, for the job and its quote alike. Models without a range (fixed factor) get no `scale`.
- `transcription.transcribe_sync_price()`: a quote refused because the audio is too long now gets
  the same pointer to the regular transcription as `transcribe_sync()`, also when it was quoted from
  `duration_seconds` (a 422 on `duration_seconds`, not only on `source_file`). The pointer names
  `create_price()`; the error stays a `ValidationError` with the API's message, `errors` and `body`.
- Ids are validated before they go into a URL: `jobs.status()` / `jobs.get()` / `Job` and the
  `keys` methods accept only ids made of letters, digits, `-` and `_` (the API's ids are UUIDs and
  integers) and raise `ValueError` for anything else, so an id can no longer reach another endpoint
  or add a query.
- `client.request()` checks the path also in its fully percent-decoded form (`%2e%2e`, `%2f`, `%5c`,
  `..;x` and control characters are refused like their plain forms) and accepts only GET, POST, PUT,
  PATCH, DELETE, HEAD and OPTIONS as `method` (`ValueError` otherwise).
- A file tuple's content type with a line break or another control character is refused
  (`ValueError`) instead of being written into the multipart part's headers. The same check applies
  to the parts given to `client.request(files=...)` (their content type and extra part headers; a
  header name must not contain `:`).
- `client.request()` refuses a path whose percent-decoded form has a query or fragment (`%3F`,
  `%23`), as its docstring says, not only a literal `?` or `#`.
- Realtime: the channel authorization (which carries the API key) is only sent to the
  `auth_endpoint` from `GET /websocket` when it has the API's own origin (scheme, host and port of
  `base_url`); any other is ignored, with a warning, and `{base_url}/broadcasting/auth` is used.
- Error text built from a response body (`message`, `detail`) is cut to 2000 characters, ending in an
  ellipsis, so an unexpected body such as an HTML error page stays bounded (a client-side bound).
- A model catalogue that could not be loaded raises a fresh exception for each caller (same type and
  message, its own `body` / `errors`) instead of the same exception object for every caller. The
  failure is recorded and raised without its traceback, cause or context, and logged as text, so
  nothing of the failed fetch (its frames hold the client that ran it) is kept or reaches another
  client that shares the cache key.

## [0.7.0] - 2026-11-30

### Added

- `client.transcription.transcribe_sync()` (sync and async clients): fast transcription for short
  audio clips (voice notes, commands; use `create()` for longer audio). The transcript comes back
  in the response as the new
  `SyncTranscriptionResult` (`transcription`, `language`, `duration`, `price`, optional `segments`
  with `words`); there is no job to poll. `transcribe_sync_price()` quotes it from the file or from
  `duration_seconds`. The model defaults to `FluidSpeechPro`. Clip limits are set by the API: a
  422 on `source_file` (e.g. a clip that is too long) stays a `ValidationError` with the API's
  message, followed by a pointer to `create()`.
- `SyncTranscriptionUnavailableError`: synchronous transcription is in limited availability;
  accounts without access get a 404 or a 422 on `model`, raised as this error. It is also a
  `NotFoundError` or a `ValidationError`, so existing handlers keep catching it.
- Example `examples/transcription_sync.py`.
- `client.chat`: LLM chat through deAPI's OpenAI-compatible API (`https://oai.deapi.ai/v1`, same API
  key), on the sync and async clients.
  - `chat.completions.create(model=..., messages=[...], **params)` returns a `ChatCompletion` in the
    OpenAI shape with deAPI's extras: `usage.cost`, the `X-DeAPI-Cost` header (`header_cost`),
    `reasoning_content` and `reasoning_details`. Any other Chat Completions parameter is passed
    through; a message returned by the SDK can be appended to `messages` as is.
  - `stream=True` returns a `ChatCompletionStream` / `AsyncChatCompletionStream` of
    `ChatCompletionChunk`s. Unless `stream_options` is given, the SDK sends
    `{"include_usage": True}`, so the stream's `usage` and `cost` come from the final chunk.
  - `reasoning_effort` is typed as `ReasoningEffort` (`"none"` ... `"max"`), other strings allowed.
  - Chat requests are sent once and never retried automatically (every accepted request is billed).
  - `chat.models()` lists the chat models (`ChatModel`: context length, output limit, supported
    parameters, `pricing` with per-1M-token helpers).
- `oai_base_url` client option and `DEAPI_OAI_BASE_URL` environment variable.
- Errors in the OpenAI shape (`{"error": {...}}`) map to the SDK's exceptions; a 400 is a
  `ValidationError` and a 429 `insufficient_quota` an `InsufficientBalanceError` (not retried).
- Example `examples/chat.py`.
- `client.web.search()` and `client.web.contents()` (sync and async clients), with `search_price()`
  and `contents_price()`: web search and page contents returned in the response as `WebResults`
  (`request_id`, `cost`, `results` of `WebPage`). Web search and contents are in limited availability; accounts without access get a 404,
  raised as `WebSearchUnavailableError` (a `NotFoundError`). Like other POSTs, a web call is
  retried after a 429 and never resent after a timeout or a 5xx.
- `ModelRetiredError` (HTTP 410 `model_retired`): a request named a retired model. Keeps the API's
  message and exposes `retired_at` and `replacement`. Any other 410 stays a `DeapiError`.
- `JobResult.price_amount` and `JobResult.price_is_estimated`: the charge of a job, read from `price`.

### Changed

- Text-to-music is billed by the length actually generated: `compose_price()` is documented as a
  quote for the requested duration; the finished job carries the final charge.
- Webhooks: a refund is now booked before `job.failed` is sent, so its `refunded` reports it; the
  docs and `WebhookEventData` docstring say so.
### Fixed

- `client.realtime()` works again where the API does not provide realtime settings: when
  `GET /websocket` answers 404, `connect()` uses the built-in production WebSocket server and public
  app key for whatever is missing (production `base_url` only), so only the Client ID is needed
  (`client_id` or `DEAPI_CLIENT_ID`). Without it, or for another `base_url` without `ws_url` /
  `app_key`, `connect()` raises `RealtimeError` naming what to set (`status_code` 404). Other HTTP
  errors from discovery are raised as before; explicit, environment and discovered settings still
  win. 0.6.0 and 0.6.1 needed `ws_url` and `app_key` set by hand in that case.

## [0.6.1] - 2026-11-19

### Added

- Published on PyPI: `pip install deapi-sdk` (`pip install "deapi-sdk[ws]"` for real-time status).
  Releases are uploaded by GitHub Actions when a GitHub Release is published.

### Changed

- README links are absolute, so they also work on the PyPI project page.
- The product name is spelled deAPI throughout the docs and docstrings.

## [0.6.0] - 2026-11-19

### Added

- `client.websocket_config()` (sync and async) returns the account's realtime connection settings
  (`GET /websocket`) as the new `WebSocketConfig` / `WebSocketConnection` models. Works with any API key.

### Changed

- `client.realtime()` no longer needs any settings. `client_id`, `ws_url` and `app_key` are each taken
  from the argument, then `DEAPI_CLIENT_ID` / `DEAPI_WS_URL` / `DEAPI_WS_APP_KEY`, then `GET /websocket`.
  The discovery call is made once at connect time and only when something is still missing; with all
  three set, no extra request is made.
- Setting only `DEAPI_CLIENT_ID` now triggers one `GET /websocket` call at connect time instead of
  falling back to built-in WebSocket defaults. The hard-coded WebSocket URL and app key were removed.
- `Realtime.client_id` / `AsyncRealtime.client_id` is now `str | None`: `None` until connect when it was
  neither passed nor set in the environment.
- An unusable discovery response raises `RealtimeError`; HTTP errors from it raise the usual API exceptions.

## Earlier releases

See the [tags](https://github.com/deapi-ai/deapi-python-sdk/tags) for 0.5.2 and older.
