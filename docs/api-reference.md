# deAPI Python SDK — API Reference

Reference for the classes, methods and types in the `deapi_sdk` package. It describes deAPI API **v2**, the only version supported since 0.4.0 (see
[Upgrading to 0.5.0](../README.md#upgrading-to-050) and [Upgrading to 0.4.0](../README.md#upgrading-to-040) for the breaking changes). The HTTP API itself is documented at <https://docs.deapi.ai>.

Install: `pip install deapi-sdk` (`pip install deapi` is an unrelated package).

## Table of Contents

- [Client Classes](#client-classes)
- [Conventions](#conventions)
- [Resource: images](#resource-images)
- [Resource: audio](#resource-audio)
- [Resource: video](#resource-video)
- [Resource: transcription](#resource-transcription)
- [Resource: chat](#resource-chat)
- [Resource: web](#resource-web)
- [Resource: embeddings](#resource-embeddings)
- [Resource: ocr](#resource-ocr)
- [Resource: prompts](#resource-prompts)
- [Resource: models](#resource-models)
- [Resource: jobs](#resource-jobs)
- [Resource: account](#resource-account)
- [Resource: keys](#resource-keys)
- [Job Polling](#job-polling)
- [Realtime (WebSocket)](#realtime-websocket)
- [Types & Models](#types--models)
- [Exceptions](#exceptions)
- [Webhook Utilities](#webhook-utilities)
- [Environment Variables](#environment-variables)

---

## Client Classes

### `DeapiClient`

```python
from deapi_sdk import DeapiClient

client = DeapiClient(
    *,
    api_key: str | None = None,            # Falls back to DEAPI_API_KEY. Format: sk-dp-<id>-<secret>
    base_url: str | None = None,           # Falls back to DEAPI_BASE_URL (default "https://api.deapi.ai")
    oai_base_url: str | None = None,       # client.chat; falls back to DEAPI_OAI_BASE_URL
                                           # (default "https://oai.deapi.ai/v1")
    timeout: float | None = None,          # Request timeout in seconds (default 30.0)
    max_retries: int | None = None,        # Retry attempts (default 3), see "Retry policy"
    api_version: str | None = None,        # Falls back to DEAPI_API_VERSION (only "v2" is accepted, default)
    fill_model_defaults: bool | None = None,  # Falls back to DEAPI_FILL_MODEL_DEFAULTS (default on)
    max_retry_after: float | None = None,  # Longest 429 Retry-After waited out, in seconds (default 60.0);
                                           # a longer one raises RateLimitError at once
    post_rate_limit_retries: int | None = None,  # Retries of a POST/PATCH/DELETE refused with 429
                                           # (default: max_retries; 0 = raise the first 429)
    http_client: httpx.Client | None = None,  # Share one httpx client (connection pool) across SDK clients
    owns_http_client: bool | None = None,  # Close the injected http_client on close() (default: no)
    model_cache: ModelCardCache | None = None,  # Model catalogue cache shared by many clients
                                           # (default: one per client), see "Model-card defaults"
    model_cache_key: str | None = None,    # Catalogue key in a shared model_cache (default: the API key)
)
```

`api_key` falls back to `DEAPI_API_KEY` only when it is omitted (`None`): an explicit empty key is
a `ValueError`, so a server building a client per user never sends its own key instead.

API keys look like `sk-dp-<id>-<secret>`; older `<id>|<secret>` keys keep working. Keys have a
role: ADMIN keys can use every endpoint, API keys get 403 `insufficient_permissions` on balance,
account and key-management endpoints.

| Method | Returns | Description |
|--------|---------|-------------|
| `client.balance()` | `Balance` | Account balance (ADMIN key) |
| `client.websocket_config()` | `WebSocketConfig` | Realtime WebSocket parameters of the account (`GET /websocket`, any key) |
| `client.request(method, path, ...)` | `Any` | Raw request to any endpoint, see [Raw requests](#raw-requests) |
| `client.close()` | `None` | Close the HTTP connection |

**Resources:** `images`, `audio`, `video`, `transcription`, `chat`, `web`, `embeddings`, `ocr`, `prompts`,
`models`, `jobs`, `account` and `keys`.

```python
with DeapiClient() as client:
    ...  # client.close() on exit
```

### `AsyncDeapiClient`

Same API surface, every method is `async`.

```python
from deapi_sdk import AsyncDeapiClient

async with AsyncDeapiClient() as client:
    balance = await client.balance()
```

### Raw requests

```python
client.request(
    method: str,                           # GET, POST, PUT, PATCH, DELETE, HEAD or OPTIONS (case-insensitive)
    path: str,                             # relative to /api/v2/, e.g. "images/generations", "jobs/<id>"
    *,
    json: dict[str, Any] | None = None,    # JSON body
    data: dict[str, Any] | None = None,    # form fields (multipart with files=)
    files: RequestFiles | None = None,     # deapi_sdk.RequestFiles: {field: part} or [(field, part), ...]; part = content or
                                           # (filename, content[, mime type[, headers]]), content = bytes | IO[bytes]
    params: dict[str, Any] | None = None,  # query string
    timeout: float | None = None,          # overrides the client's timeout for this request
) -> Any                                   # parsed JSON body ({} when empty); nothing is unwrapped
```

For endpoints that have no typed method yet. Auth, error mapping (see [Exceptions](#exceptions)) and
the [Retry policy](#retry-policy) are those of the typed methods. A path that is a full or
scheme-relative URL, has a `.` / `..` segment (also as `..;x`), a backslash, a control character, a
query or a fragment raises `ValueError`, also when percent-encoded (`%2e%2e`, `%2f`, `%5c`, `%3F`,
`%23`), so a request never leaves `base_url` + `/api/v2/`. A `files` part whose content type or extra
headers contain a line break or another control character raises `ValueError` before anything is sent. Any other method raises `ValueError` too. `AsyncDeapiClient.request()` is the awaitable twin. Use a
sequence of pairs for a repeated multipart field such as `images[]`. The body is sent as given (no
model-card defaults are filled in).

Helpers for building such requests the way the typed methods do:

```python
from deapi_sdk import form_bool, webhook_fields, is_sync_transcription_unavailable, is_web_search_unavailable

form_bool(True)                          # "1": a multipart boolean (the API's form validation accepts only "1"/"0")
webhook_fields(webhook_url, webhook_secret)  # {} or {"webhook_url": ..., "webhook_secret": ...}; ValueError
                                         # for a secret without a URL or a URL that is not https
is_sync_transcription_unavailable(exc)   # a 404, or a 422 on `model`, from a synchronous transcription endpoint
is_web_search_unavailable(exc)           # a 404 from a web search / web contents endpoint
```

The typed methods already raise `SyncTranscriptionUnavailableError` / `WebSearchUnavailableError`
for those cases.

### Model-card defaults

Parameters that depend on the model (`width`, `height`, `steps`, `frames`, `fps`, `seed`, `lang`,
`speed`, `format`, `sample_rate`, `inference_steps`, `guidance_scale`, ...) are optional in the
method signatures. When one is unset, the SDK fills it from the model's `info.defaults` in
`GET /models` (one catalogue request per client, cached) and `seed` defaults to `-1` (random).
Every `*_price()` method fills exactly what its job method fills, so a quote is for the request
the job will send. Explicit values always win. An image edit (`images.transform()` and its price) never fills `width`
and `height`: left unset, the result keeps the size of the source image. Disable with
`DeapiClient(fill_model_defaults=False)` or `DEAPI_FILL_MODEL_DEFAULTS=0`; the API then applies its
own defaults.

The catalogue lives in a `ModelCardCache`. Each client has its own unless one is passed as
`model_cache`; clients that share a cache fetch each account's catalogue once:

```python
from deapi_sdk import ModelCardCache

cards = ModelCardCache(
    *,
    ttl: float = 300.0,            # seconds before a catalogue is fetched again
    miss_cooldown: float = 30.0,   # a slug missing from a catalogue at least this old refetches it
    retry_cooldown: float = 60.0,  # seconds before a failed fetch is tried again
    max_entries: int = 1000,       # catalogues kept, least recently used evicted first
    max_unconfirmed: int = 256,    # keys whose catalogue has not loaded yet (kept apart)
)
client = AsyncDeapiClient(api_key=user_key, http_client=pool, model_cache=cards)
```

- One catalogue per key: the API key with `base_url`, or `model_cache_key` when given (e.g. an account
  id, so an account's keys share one). Accounts can see different models, so a catalogue fetched
  with one key never fills another key's requests.
- `model_cache_key` must come from an authenticated identity (the account the API key was verified
  to belong to), never from a value the caller picks: clients with the same `model_cache_key` share
  one catalogue and its fetch-failure state.
- Keys are stored only as an HMAC under a random per-cache secret, never as given.
- Only one fetch per key runs at a time (per event loop for async clients, across threads for sync
  clients); concurrent callers wait for it and reuse the result.
- Keys whose first fetch has not succeeded are held in a separate pool of `max_unconfirmed`, so many
  wrong keys cannot evict loaded catalogues.
- A failed refresh keeps serving the stale catalogue. `len(cards)` counts loaded catalogues;
  `cards.clear()` forgets them all.

Read the cached catalogue with [`models.cached_list()` / `models.cached_get()`](#resource-models).

---

## Conventions

- `FileInput` is `Path`, `bytes`, a binary file object, or a `(filename, content)` /
  `(filename, content, content_type)` tuple as httpx takes it (content `bytes` or a binary file
  object; without a content type, or with `None`, it is guessed from the filename's extension; the
  filename is only a label, nothing is read from disk). A plain `str` is rejected (wrap a path in
  `Path(...)`), so untrusted input can never make the SDK read a local file.
- Every job method returns a `Job` and has a `*_price` counterpart returning `PriceResult`. Price
  methods take the same model parameters (not `webhook_*`). The `enhance_prompt` fee is billed on
  the job and is **not** included in a price quote.
- **Webhook parameters** on every job method: `webhook_url: str | None` (must be `https`) and
  `webhook_secret: str | None` (requires `webhook_url`). The secret is a per-job HMAC key used to
  sign that job's deliveries; verify with [`construct_event`](#webhook-utilities). A secret without
  a URL, or a URL that is not https, raises `ValueError` before any request is sent; length rules are
  the API's (a value it refuses is a `ValidationError`).
- Methods are keyword-only.

---

## Resource: images

### `generate()`

Text-to-image.

```python
job = client.images.generate(
    *,
    prompt: str,
    model: str,
    width: int | None = None,
    height: int | None = None,
    seed: int | None = None,
    steps: int | None = None,
    guidance: float | None = None,
    negative_prompt: str | None = None,
    loras: list[LoraWeight | dict] | None = None,   # [{"name": "...", "weight": 0.8}]
    quality: str | None = None,                     # model tier, e.g. "low" | "medium" | "high"
    enhance_prompt: bool | None = None,             # boost the prompt inside the job
    webhook_url: str | None = None,
    webhook_secret: str | None = None,
) -> Job
```

`generate_price()` takes the same parameters except `enhance_prompt` and `webhook_*`.

### `transform()`

Image edit (image-to-image).

```python
job = client.images.transform(
    *,
    prompt: str,
    model: str,
    image: FileInput | None = None,          # one source ...
    images: list[FileInput] | None = None,   # ... or several (sent as images[]); not both
    steps: int | None = None,
    seed: int | None = None,
    negative_prompt: str | None = None,
    loras: list[LoraWeight | dict] | None = None,
    width: int | None = None,
    height: int | None = None,
    guidance: float | None = None,
    quality: str | None = None,
    enhance_prompt: bool | None = None,
    webhook_url: str | None = None,
    webhook_secret: str | None = None,
) -> Job
```

The per-model maximum number of sources is `max_input_images` on the model card. Without `width`
and `height` the result keeps the size of the (first) source image; only models whose card sets
`supports_custom_output_size` honour them. An unset `steps` comes from the model card.
`transform_price()` takes the same parameters (pass the same `image` / `images`: some models price
by input size).

### `upscale()` / `remove_background()`

```python
client.images.upscale(*, image: FileInput, model: str, webhook_url=None, webhook_secret=None) -> Job
client.images.remove_background(*, image: FileInput, model: str, webhook_url=None, webhook_secret=None) -> Job
```

`upscale_price()` / `remove_background_price()`: `model`, plus `image` **or** `width` + `height`.

---

## Resource: audio

### `synthesize()`

Text-to-speech, with voice cloning via `ref_audio`.

```python
job = client.audio.synthesize(
    *,
    text: str,
    model: str,
    lang: str | None = None,            # e.g. "en-us"
    format: str | None = None,          # "wav" | "flac" | "mp3"
    speed: float | None = None,
    sample_rate: float | None = None,
    mode: str | None = None,            # "custom_voice" | "voice_clone" | "voice_design"
    voice: str | None = None,           # for "custom_voice"
    ref_audio: FileInput | None = None, # for "voice_clone"
    ref_text: str | None = None,
    instruct: str | None = None,        # for "voice_design"
    webhook_url: str | None = None,
    webhook_secret: str | None = None,
) -> Job
```

An unset `voice` (custom voice) is the card's default voice when `lang` offers it, otherwise the
first voice of that language (the API accepts only a voice of the chosen language, e.g. Kokoro with
`lang="fr-fr"` gets `ff_siwis`, not its English default).

`synthesize_price()`: same, but pass `text` **or** `count_text` (character count), no `ref_*`.

### `compose()`

Text-to-music, optionally conditioned on a style reference clip.

```python
job = client.audio.compose(
    *,
    caption: str,
    model: str,
    duration: float,                        # seconds
    inference_steps: int | None = None,
    guidance_scale: float | None = None,
    seed: int | None = None,
    format: str | None = None,              # "wav" | "flac" | "mp3"
    lyrics: str | None = None,              # use "[Instrumental]" for instrumentals
    bpm: int | None = None,                 # 30-300
    keyscale: str | None = None,
    timesignature: int | None = None,       # 2, 3, 4 or 6
    vocal_language: str | None = None,
    reference_audio: FileInput | None = None,   # style reference; switches the request to multipart
    webhook_url: str | None = None,
    webhook_secret: str | None = None,
) -> Job
```

`compose_price()`: `model`, `duration`, and optionally `inference_steps`, `guidance_scale`,
`caption`, `lyrics`, `bpm`, `keyscale`, `timesignature`, `vocal_language`, `format`. Unset
`format`, `inference_steps` and `guidance_scale` are filled from the card as for `compose()` (the
API checks a quote as it checks the job; the longest duration can depend on the format). It quotes the requested
`duration`; the job is billed by the length actually generated, so a song that ends early costs less
than the quote (never more). Read the final charge from the finished job (`JobResult.price_amount`).

---

## Resource: video

### `generate()`

Text-to-video.

```python
job = client.video.generate(
    *,
    prompt: str,
    model: str,
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    seed: int | None = None,
    frames: int | None = None,
    fps: int | None = None,
    negative_prompt: str | None = None,
    guidance: float | None = None,
    enhance_prompt: bool | None = None,     # needs a prompt-booster guide for the model
    webhook_url: str | None = None,
    webhook_secret: str | None = None,
) -> Job
```

`generate_price()` takes what the quote endpoint takes: `model`, `width`, `height`, `frames`, `fps`,
`steps`, `guidance` (no `prompt`, `seed` or `negative_prompt`); the card fills it as for `generate()`.

### `animate()`

Image-to-video. Two input modes, pick one:

- **Keyframes**: `first_frame_image` and, on models that support it, `last_frame_image`.
- **Reference mode**: `ref_images` and/or `ref_videos`, optionally with `ref_audios`. Mutually
  exclusive with first/last frame; audio alone is not enough.

```python
job = client.video.animate(
    *,
    prompt: str,
    model: str,
    first_frame_image: FileInput | None = None,
    last_frame_image: FileInput | None = None,
    ref_images: list[FileInput] | None = None,
    ref_videos: list[FileInput] | None = None,
    ref_audios: list[FileInput] | None = None,
    width: int | None = None, height: int | None = None,
    frames: int | None = None, fps: int | None = None,
    steps: int | None = None, seed: int | None = None,
    negative_prompt: str | None = None, guidance: float | None = None,
    enhance_prompt: bool | None = None,
    webhook_url: str | None = None, webhook_secret: str | None = None,
) -> Job
```

List order binds files to prompt tags: `ref_images[0]` is `<Picture 1>`, `ref_videos[0]` is
`<Video 1>`, `ref_audios[0]` is `<Audio 1>` (`<Audio 2>` if the reference video has its own audio
track). Numbering is independent per type. How many references a model takes is on its card
(`max_ref_images`, `max_ref_videos`, `max_ref_audios`, `max_ref_files`); the API checks the counts
(a 422 states its limit). Raises `ValueError` for mixed modes, audio-only references or no image source.

`animate_price()`: `model`, `width`, `height`, `frames`, `fps`, `steps`, `guidance`, plus the
*counts* `ref_images_count`, `ref_videos_count`, `ref_audios_count` (reference images and videos can
raise the price; the API checks the counts).

### `generate_from_audio()`

Audio-to-video: `prompt`, `audio` (MP3/WAV/OGG/FLAC), `model`, optional `first_frame_image`,
`last_frame_image`, `width`, `height`, `frames`, `fps`, `steps`, `seed`, `negative_prompt`,
`guidance`, webhook params. `generate_from_audio_price()` takes the sizing parameters.

### `describe()` / `describe_price()` / `get_description()`

Timestamped index of what happens on screen (reads the picture, not the audio).

```python
job = client.video.describe(
    *,
    model: str,                                  # e.g. "Marlin_2B"
    video_url: str | None = None,                # exactly one of video_url / video_file
    video_file: FileInput | None = None,
    preset: str | None = None,                   # "fast" | "balanced" | "detail" (models with supports_presets)
    include_metadata: bool | None = None,        # URL sources only
    return_result_in_response: bool | None = None,
    webhook_url: str | None = None, webhook_secret: str | None = None,
) -> Job

price = client.video.describe_price(
    *, model, video_url=None, video_file=None, duration_seconds=None,
    platform=None,      # youtube | twitter | twitch | kick | tiktok | instagram; only with duration_seconds
    preset=None, include_metadata=None,
) -> PriceResult

description = client.video.get_description(result: JobResult | str) -> VideoDescription
```

`VideoDescription` has `events`, `scenes` and `meta`. `get_description` uses the inline result when
present, else downloads `result_url` without the API key.

### `upscale()`

```python
client.video.upscale(*, video: FileInput, model: str, scale: int | None = None, webhook_url=None, webhook_secret=None) -> Job
```

`upscale_price()` takes `model` plus `video` **or** `width` + `height` + `duration` (seconds), and
`scale`. A model whose card has a `min_scale` / `max_scale` range (FlashVSR_Tiny: 2-4) requires
`scale`: left unset, the SDK sends the card's default factor, else the smallest of the range (job and
quote alike). A model without a range has a fixed factor (RealESRGAN_Vid_x4) and refuses `scale`.

Video character replacement and video background removal were removed in 0.5.0; use `animate()`
with the character as `ref_images` and the source motion as `ref_videos` to replace a character.

---

## Resource: transcription

### `create()`

Unified endpoint for URLs and file uploads.

```python
job = client.transcription.create(
    *,
    model: str,
    source_url: str | None = None,              # exactly one of source_url / source_file
    source_file: FileInput | None = None,
    include_ts: bool | None = None,             # sent as True when ts_level or diarize is set
    ts_level: str | None = None,                # "segment" | "word" | "char" (per model card timestamp_levels)
    diarize: bool | None = None,                # label speakers (models with supports_diarization)
    lang: str | None = None,                    # ISO code; unset or "auto" = detect
    include_metadata: bool | None = None,       # URL sources only
    return_result_in_response: bool | None = None,
    webhook_url: str | None = None,
    webhook_secret: str | None = None,
) -> Job
```

`create_price()` takes the same options plus `platform` and `duration_seconds` (quote without a
source). Pass the same `ts_level` / `diarize` / `lang` / `include_metadata` as the job, otherwise
the quote is lower than the charge.

### `transcribe_sync()` / `transcribe_sync_price()`

Fast transcription for **short audio clips** (currently up to 60 seconds; see the
[deAPI docs](https://docs.deapi.ai) for the current limits). The transcript is in the response; there is no job
to poll. For voice notes, commands and short clips; for longer audio use the regular
transcription, `create()`.

```python
result = client.transcription.transcribe_sync(
    *,
    source_file: FileInput,                     # short clip: aac, mpeg, mp4/m4a, ogg, wav, webm, flac
    model: str = "FluidSpeechPro",
    include_ts: bool | None = None,             # sent as True when ts_level is set
    ts_level: str | None = None,                # "segment" (default with timestamps) | "word"
) -> SyncTranscriptionResult

price = client.transcription.transcribe_sync_price(
    *,
    model: str = "FluidSpeechPro",
    source_file: FileInput | None = None,       # exactly one of source_file / duration_seconds
    duration_seconds: float | None = None,
) -> PriceResult
```

There is no language parameter: the language is detected and returned. Billed per second of audio.

```python
class SyncTranscriptionResult(BaseModel):
    request_id: str
    transcription: str
    duration: float | None                # seconds of audio (the billing unit)
    language: str | None                  # detected language, e.g. "en"
    price: float | None                   # USD charged
    ts_level: str | None                  # only with timestamps
    segments: list[TranscriptSegment] | None   # only with timestamps; words only at ts_level="word"
```

A 404 or a 422 on `model` means synchronous transcription is not available for the request; it is
raised as `SyncTranscriptionUnavailableError` (also a `NotFoundError` / `ValidationError`). The SDK does not check clip limits itself (the API sets them and they can
change): a clip that is too long or a bad file is a `ValidationError` on `source_file`, with the
API's message (which states the limit) followed by a pointer to `create()`.
Missing credit is an `InsufficientBalanceError`, and the rate limit (shared with `create()`) a
`RateLimitError`.

### `get_transcript()`

```python
transcript = client.transcription.get_transcript(
    result: JobResult,
    *,
    output_format: str | None = None,   # model card info.limits.output_format; "text" forces plain text
    alt_format: str | None = None,      # pick a rendition from results_alt_formats, e.g. "txt"
) -> Transcript
```

Uses the inline `result` if present, otherwise downloads `result_url` with a plain GET that sends
**no** Authorization header.

**Two result formats**, decided by the model card:

| `info.limits.output_format` | Example model | Result |
|-----------------------------|---------------|--------|
| `"json"` | `WhisperLargeV3Ct2` | Always a JSON document: `text`, `language`, `segments` (`start`, `end`, `speaker`, `words`) |
| `null` | — | Plain text; timestamps inline (`[0:50 - 1:49] ...`) when requested |

`deapi_sdk.parse_transcript(raw, output_format=None)` does the parsing without a client and never
raises. `deapi_sdk.transcript_output_format(model_card)` reads the card field.

```python
class Transcript(BaseModel):
    text: str
    format: Literal["json", "text"]
    language: str | None
    ts_level: str | None
    diarization_available: bool | None
    segments: list[TranscriptSegment]     # empty for format "text"
    raw: str                              # untouched result string

class TranscriptSegment(BaseModel):       # start, end, text, speaker, words
class TranscriptWord(BaseModel):          # word, start, end, speaker, score
```

---

## Resource: chat

LLM chat through deAPI's OpenAI-compatible API at `oai_base_url` (default
`https://oai.deapi.ai/v1`, env `DEAPI_OAI_BASE_URL`), with the same API key and retry policy.

### `chat.completions.create()`

```python
completion = client.chat.completions.create(
    *,
    model: str,                                  # e.g. "seed-2.0-mini"; see chat.models()
    messages: Sequence[dict | BaseModel],        # OpenAI-style dicts, or a message returned by the SDK
    stream: bool = False,                        # True -> ChatCompletionStream
    reasoning_effort: ReasoningEffort | str | None = None,
                                                 # "none" (off) | "minimal" | "low" | "medium" | "high"
                                                 # | "xhigh" | "max"; not every model takes every value
    timeout: float | None = None,                # per request; for a stream, the longest gap between chunks
    **params,                                    # any other Chat Completions parameter: max_tokens,
                                                 # temperature, tools, tool_choice, response_format,
                                                 # stream_options, ...
) -> ChatCompletion | ChatCompletionStream
```

With `stream=True` and no `stream_options`, the SDK sends `stream_options={"include_usage": True}`, so
the last chunk (empty `choices`) carries `usage` and `cost`; pass `{"include_usage": False}` to opt out.
`None` values in `params` are left out. `max_tokens` counts reasoning tokens too. A message model (e.g. `completion.choices[0].message`) is
sent back with all its fields, including `reasoning_details`. On `AsyncDeapiClient` the call is
awaited and a stream is an `AsyncChatCompletionStream` (`async for`, `async with`).

```python
class ChatCompletion(BaseModel):          # extra fields allowed
    id: str | None; created: int | None; model: str | None
    choices: list[ChatCompletionChoice]   # index, message, finish_reason
    usage: ChatCompletionUsage | None
    header_cost: float | None             # property: the X-DeAPI-Cost header (USD)
    cost: float | None                    # property: usage.cost, else header_cost
    text: str | None                      # property: choices[0].message.content

class ChatCompletionMessage(BaseModel):
    role: str; content: str | None; refusal: str | None
    tool_calls: list[ChatCompletionToolCall] | None    # id, type, function.name, function.arguments
    reasoning_content: str | None         # reasoning text
    reasoning_details: list[dict] | None  # send back in the next turn (some models)

class ChatCompletionUsage(BaseModel):
    prompt_tokens: int | None; completion_tokens: int | None; total_tokens: int | None
    cost: float | None                    # USD charged
    prompt_tokens_details: dict | None; completion_tokens_details: dict | None

class ChatCompletionStream:               # iterator of ChatCompletionChunk; context manager; close()
    usage: ChatCompletionUsage | None     # from the final usage chunk (requested by default)
    cost: float | None                    # property: usage.cost
    response: httpx.Response

class ChatCompletionChunk(BaseModel):
    id; created; model
    choices: list[ChatCompletionChunkChoice]  # index, delta (role, content, reasoning_content,
                                              # reasoning_details, tool_calls), finish_reason
    usage: ChatCompletionUsage | None     # only on the final usage chunk (empty choices)
```

Errors in the OpenAI shape (`{"error": {"message", "type", "code", "param"}}`) map to the SDK's
exceptions: 401 `AuthenticationError`, 400 `ValidationError` (`errors = {param: [message]}`),
402 `PaymentRequiredError`, 404 `NotFoundError`, `insufficient_quota` / `insufficient_balance`
`InsufficientBalanceError` (not retried), other 429s `RateLimitError`, 5xx `ServerError`. An error event inside a stream
raises `DeapiError`. A chat request is sent once and **never retried** automatically (not even after
a 429): every accepted request is billed. `chat.models()` is a GET and follows the usual retry policy.

### `chat.models()`

```python
models = client.chat.models() -> list[ChatModel]   # GET /models, the entries that have pricing

class ChatModel(BaseModel):
    id: str
    context_length: int | None
    architecture: ChatModelArchitecture | None   # input_modalities, output_modalities
    top_provider: ChatModelTopProvider | None    # context_length, max_completion_tokens
    supported_parameters: list[str]
    deprecation_date: str | None                 # YYYY-MM-DD when a retirement is scheduled; after it, ModelRetiredError
    pricing: ChatModelPricing
    max_completion_tokens: int | None            # property
    input_modalities: list[str]                  # property
    def supports(self, parameter: str) -> bool   # e.g. "structured_outputs"

class ChatModelPricing(BaseModel):              # USD per token, as listed
    prompt: float | None; completion: float | None
    input_cache_read: float | None; input_cache_write: float | None
    prompt_per_1m; completion_per_1m; input_cache_read_per_1m; input_cache_write_per_1m   # USD per 1M tokens
```

The official `openai` package also works against `https://oai.deapi.ai/v1` with a deAPI key.

---

## Resource: web

Web search and page contents, returned in the response (no job, no polling). Web search and contents are in limited availability; accounts without access get a 404,
raised as `WebSearchUnavailableError` (a `NotFoundError`).

```python
results = client.web.search(
    *,
    query: str,
    goal: str | None = None,                    # what the results are for (ranking only)
    mode: "quick" | "balanced" | None = None,   # API default "balanced"; quick: no summary / freshness_hours
    limit: int | None = None,                   # API default 10
    only_domains: Sequence[str] | None = None,
    skip_domains: Sequence[str] | None = None,
    published_after: str | date | datetime | None = None,
    published_before: str | date | datetime | None = None,
    country: str | None = None,                 # ISO 3166-1 alpha-2; a ranking preference
    text: bool | int | dict | None = None,      # True, a max_length, or {"max_length": N}
    excerpts: bool | str | dict | None = None,  # True, a query, or {"query": "..."}
    summary: bool | str | dict | None = None,   # True, a query, or {"query": "..."} (balanced only)
    freshness_hours: int | None = None,         # re-fetch copies older than this; 0 = live
) -> WebResults

results = client.web.contents(
    *,
    urls: Sequence[str],                        # http(s), no duplicates
    text=None, excerpts=None, summary=None,     # at least one (ValueError otherwise); same forms as above
    freshness_hours: int | None = None,
) -> WebResults

client.web.search_price(...same as search...) -> PriceResult      # free
client.web.contents_price(...same as contents...) -> PriceResult  # assumes every page can be read
```

For `search()`, `text` / `excerpts` / `summary` / `freshness_hours` are sent as the API's `include`.

```python
class WebResults(BaseModel):          # extra fields allowed
    request_id: str | None            # identifies the call (usage report, support)
    cost: float | None                # USD charged; 0 when not charged (None when the API leaves it out)
    results: list[WebPage]

class WebPage(BaseModel):             # fields a page does not provide are None
    url: str
    status: str | None                # contents: ok | not_found | target_error | timeout | blocked
                                      #           | unsupported_url | unknown (not-ok pages are not charged)
    reason: str | None                # why a page could not be read, when given (e.g. "fetch_failed")
    title, published_at, author, image, favicon: str | None
    text: str | None; excerpts: list[str] | None; summary: str | None
    ok: bool                          # property: status is None or "ok"
```

A failed call is not charged. Retries follow the POST policy: a 429 is retried (a refused call is not
charged), a timeout or a 5xx is never resent. Errors: 404 `WebSearchUnavailableError`, 422 `ValidationError` (`code`
`content_rejected` for a query refused by the content policy) or `InsufficientBalanceError`, 429
`RateLimitError` (`code` `concurrency_limited`: too many web calls in progress), 503 `ServerError`
(`code` `capacity` | `timeout` | `unavailable` | `upstream_error`).

---

## Resource: embeddings

```python
job = client.embeddings.create(
    *, input: str | list[str], model: str,
    return_result_in_response: bool | None = None,
    webhook_url: str | None = None, webhook_secret: str | None = None,
) -> Job
```

`create_price()`: `input`, `model`, `return_result_in_response`.

---

## Resource: ocr

```python
job = client.ocr.extract(
    *, image: FileInput, model: str,
    language: str | None = None, format: str | None = None,
    return_result_in_response: bool | None = None,
    webhook_url: str | None = None, webhook_secret: str | None = None,
) -> Job
```

`extract_price()`: `model`, `image` **or** `width` + `height`, optional `language`.

---

## Resource: prompts

Prompt methods return their result **immediately** (no polling).

### `enhance()`

```python
result = client.prompts.enhance(
    *,
    prompt: str,                         # min 3 chars
    type: str,
    model_slug: str,
    negative_prompt: str | None = None,
    image: FileInput | None = None,      # required for images.edits and videos.animations
) -> EnhancePromptResult
```

`type` is one of `images.generations`, `images.edits`, `videos.generations`, `videos.animations`,
`audio.speech`, `audio.music` (`images.edits` and `videos.animations` also need `image`). Other
inference types have no prompt booster and are rejected with 422. `enhance_price()` takes the same
parameters.

---

## Resource: models

```python
response = client.models.list(
    *,
    limit: int | None = None,                  # page size (default 50, server cap 50)
    page: int = 1,
    inference_types: list[str] | None = None,  # e.g. ["txt2img", "img2img"]
    tags: list[str] | None = None,             # e.g. ["new", "beta"]
    sort: str | None = None,                   # id | name | created_at | updated_at, "-" prefix = descending
    per_page: int | None = None,               # deprecated alias for limit
) -> ModelsResponse

models = client.models.list_all(*, inference_types=None, tags=None, sort=None) -> list[ModelInfo]
model = client.models.get(slug: str) -> ModelInfo | None

# From the client's model cache (the catalogue used for card defaults), no request when fresh
models = client.models.cached_list() -> list[ModelInfo]
model = client.models.cached_get(slug: str) -> ModelInfo | None
```

`list()`, `list_all()` and `get()` always call the API. `cached_list()` and `cached_get()` read the
client's [model cache](#model-card-defaults): fetched on first use, refreshed after its `ttl`, shared
by clients on one `ModelCardCache`. `cached_get()` refetches a catalogue older than `miss_cooldown`
that lacks the slug, so a model the account just gained is found. Both raise the fetch error (e.g.
`AuthenticationError`) when no catalogue could be loaded, also during the retry cooldown; a stale
catalogue is returned when a refresh fails. Treat the returned models as read-only.

`ModelInfo` has `name`, `slug`, `inference_types`, `status`, `tags`, `info` (with `limits`,
`features`, `defaults`), `loras`, `languages`. Helper properties: `limits`, `features`.

---

## Resource: jobs

Resume or inspect a job by id, for example after a `JobTimeoutError`.

```python
job = client.jobs.get(request_id)       # Job handle, no HTTP request
result = client.jobs.status(request_id) # poll once -> JobResult
result = client.jobs.get(request_id).wait()
```

---

## Resource: account

**Every call needs an ADMIN key**; an API key gets 403 `insufficient_permissions`
(`InsufficientPermissionsError`).

| Method | Returns | Endpoint |
|--------|---------|----------|
| `account.get()` | `Account` (`balance`, `currency`, `auto_top_up`) | `GET /account` |
| `account.balance()` | `Balance` | `GET /account/balance` |
| `account.usage(*, from_=None, to=None, group_by=None)` | `UsageReport` | `GET /account/usage` |
| `account.payments(*, limit=None, page=None, per_page=None)` | `PaymentsPage` | `GET /account/payments` |

`group_by` is `day`, `hour`, `key`, `type` or `model`. `from_` / `to` accept ISO strings, `date` or
`datetime`. `limit` defaults to 50 (max 100); `per_page` is an alias.

---

## Resource: keys

`current()` and `current_usage()` work with any key; everything else needs an ADMIN key.

| Method | Returns |
|--------|---------|
| `keys.current()` | `ApiKey` (the calling key) |
| `keys.current_usage(*, from_=None, to=None, group_by=None)` | `UsageReport` (`group_by`: day, hour, type, model) |
| `keys.list(*, limit=None, page=None, per_page=None)` | `ApiKeysPage` |
| `keys.get(key_id)` | `ApiKey` |
| `keys.usage(key_id, *, from_=None, to=None, group_by=None)` | `UsageReport` |
| `keys.create(*, name, expires_at=None, limit=None, reset_interval=None, ip_whitelist=None, role=None)` | `ApiKeyCreated` |
| `keys.update(key_id, *, active=..., expires_at=..., limit=..., reset_interval=..., ip_whitelist=...)` | `ApiKey` |
| `keys.delete(key_id)` | `None` |

- `create()` makes an API-role key. `reset_interval`: `none` (default), `daily`, `weekly`,
  `monthly`. `limit` is the spend cap (`None` = unlimited). `ip_whitelist` holds at most 20 entries.
  The returned `secret` is shown **once**; store it immediately.
- `update()` sends only the fields you pass; pass `None` to clear `expires_at` / `limit`.
  `active=False` disables the key (status `revoked`), `active=True` re-enables it.
- Creating beyond the account's cap raises `ActiveKeyLimitReachedError`.
- `list()` returns the account's API-role keys only; ADMIN keys (managed in the dashboard) are not listed.

---

## Job Polling

### `Job`

```python
class Job:
    request_id: str

    def status() -> JobResult           # poll once
    def wait(
        *,
        poll_interval: float = 1.0,
        max_wait: float = 300.0,
        backoff_factor: float = 1.5,
        max_interval: float = 10.0,
    ) -> JobResult                      # raises JobTimeoutError (has .request_id) on timeout
    def is_done() -> bool               # each makes an HTTP request
    def is_error() -> bool
```

A timeout does not cancel the job: resume with `client.jobs.get(request_id).wait()`. `AsyncJob`
has the same interface with `async` methods.

---

## Realtime (WebSocket)

Live job status over one WebSocket connection. Needs the optional extra:
`pip install "deapi-sdk[ws]"` (installs
`websockets` 17.x). Without it, connecting raises `ImportError`.

### `client.realtime()`

```python
rt = client.realtime(
    client_id: str | int | None = None,  # "Client ID" from the dashboard; falls back to DEAPI_CLIENT_ID, then discovery
    *,
    ws_url: str | None = None,           # falls back to DEAPI_WS_URL, then discovery
    app_key: str | None = None,          # falls back to DEAPI_WS_APP_KEY, then discovery
    connect_timeout: float = 30.0,
) -> Realtime                            # AsyncDeapiClient: AsyncRealtime
```

Every parameter is optional. Per field the precedence is: explicit argument, then the environment
variable, then the value from `GET /websocket` (`client.websocket_config()`, below).
When `client_id`, `ws_url` and `app_key` are all set (arguments or environment), no extra request is
made. Otherwise the SDK fetches the parameters **once at connect time** (`connect()` / `with` /
`await connect()` / `async with`; constructors do no I/O), fills only the missing fields and keeps the
result for reconnects. When discovery ran, the returned `auth_endpoint` is used to authorize the channel
when it is on the API's own origin (the scheme, host and port of `base_url`); any other is ignored
and the default `{base_url}/broadcasting/auth` is used, since the authorization carries the API key.

When the API does not provide these settings (`GET /websocket` answers 404), the SDK uses the
built-in production WebSocket server and its public app key for whatever is missing, so only the
Client ID is needed (`client_id` or `DEAPI_CLIENT_ID`). This applies to the production `base_url`
only; for another `base_url`, or without a Client ID, `connect()` raises `RealtimeError` naming the
settings to pass.
The error has `status_code` 404 and the `NotFoundError` as its `__cause__`. Discovered and explicit
values always win over the built-in ones.

`client_id` is an opaque string; servers handling many users should pass it per user. Until connect,
`rt.client_id` is `None` if it was neither passed nor set in the environment. A failed discovery call
raises the normal API exception (for example `AuthenticationError`), except a 404 (see above); a
malformed response, an unsupported
`connection.protocol` or an unexpected `event` raises `RealtimeError`.

### `client.websocket_config()`

```python
cfg = client.websocket_config()          # AsyncDeapiClient: await client.websocket_config()
cfg.client_id                            # UUID string of the account's channel owner
cfg.channel                              # "private-client.<client_id>"
cfg.event                                # "request.status.updated"
cfg.auth_endpoint                        # URL that authorizes the private channel
cfg.connection.url                       # "wss://host" (port only when non-default)
```

`GET /websocket` works with any API key and returns no secrets. See `WebSocketConfig` under Types.

### `Realtime` / `AsyncRealtime`

```python
class Realtime:
    def connect() -> None               # open the socket and subscribe to your channel
    def close() -> None
    connected: bool                     # property: is the socket currently up
    def wait(
        job_or_request_id: Job | str,
        *,
        on_progress: Callable[[JobStatusEvent], None] | None = None,
        max_wait: float = 300.0,
        poll_interval: float = 10.0,
    ) -> JobResult                      # raises JobTimeoutError (has .request_id) after max_wait
    def events() -> Iterator[JobStatusEvent]   # all status events on the channel; ends when closed
```

`with client.realtime(...) as rt:` connects on enter and closes on exit (`connect()` / `close()` do
the same explicitly). `AsyncRealtime` has the same interface with `async` methods: `async with`,
`await rt.connect()`, `await rt.close()`, `await rt.wait(...)` (`on_progress` may be a plain or async
function) and `async for event in rt.events()`.

`wait()` accepts a `Job` / `AsyncJob` or a request id:

- WebSocket events drive progress and completion. On `done` the SDK fetches the final `JobResult`
  over HTTP (fresh signed `result_url`, all fields).
- Failed jobs are **usually not** announced over WebSocket. `wait()` checks the job status over HTTP right
  away, every `poll_interval` seconds, and right after every reconnect. A failed job is returned
  with `status == "error"`, exactly like `Job.wait()`; it is not raised.
- Open the connection **before** submitting jobs so no event is missed. A job that finished earlier
  is still returned thanks to the immediate check.

The connection reconnects automatically with exponential backoff and re-subscribes. Events sent
while disconnected are lost; `wait()` compensates with the HTTP check after reconnecting.

---

## Types & Models

```python
class JobResult(BaseModel):
    status: JobStatus | str                 # "pending" | "processing" | "done" | "error"; "failed" is read as
                                            # "error"; an unknown value stays a str (not terminal)
    preview: str | None
    result_url: str | None
    results_alt_formats: dict | None        # {"jpg": "...", "webp": "..."}
    result: str | None                      # inline result (return_result_in_response=True)
    progress: float | None                  # 0-100 as reported; None when the response has none
    error_code: str | None                  # on failure: WORKER_TIMEOUT | WORKER_ERROR | PROCESSING_ERROR
    error_reason: str | None
    retryable: bool | None
    refunded: bool | None
    failed_at: str | None
    price: dict | float | None              # actual cost, e.g. {"amount": 0.01, "is_estimated": False}
    metadata: dict | None
    prompt_boosted: bool | None
    prompt_boost: PromptBoost | None
    price_amount: float | None              # property: price.amount (or a bare number); the final charge once done
    price_is_estimated: bool | None         # property: price.is_estimated

class JobStatusEvent(BaseModel):            # realtime status event
    request_id: str
    status: JobStatus | str                 # "processing" (repeated with growing progress) | "done"; unknown values kept as str
    progress: float | None                  # 0-100
    preview: str | None                     # base64 data URI preview (image jobs)
    result_url: str | None                  # only on "done"; signed, expires

class PriceResult(BaseModel):  price: float
class Balance(BaseModel):      balance: float

class WebSocketConnection(BaseModel):
    protocol: str                           # "pusher"
    key: str                                # public application key
    host: str
    port: int
    tls: bool
    url: str                                # property: "wss://host" / "ws://host[:port]"

class WebSocketConfig(BaseModel):
    client_id: str
    channel: str                            # "private-client.<client_id>"
    event: str                              # "request.status.updated"
    auth_endpoint: str | None
    connection: WebSocketConnection
class ModelsResponse(BaseModel):  data: list[ModelInfo]; links; meta   # meta.current_page, last_page, per_page, total
class EnhancePromptResult(BaseModel):  prompt: str; negative_prompt: str | None
```

Account and key types: `Account`, `AutoTopUp`, `Payment`, `PaymentsPage`, `UsageReport`
(`totals`, `groups`, shortcuts `cost` / `requests` / `errors`), `ApiKey` (never contains the
secret), `ApiKeyCreated` (adds `secret`), `ApiKeysPage`; import from `deapi_sdk.types`.

```python
class JobStatus(StrEnum):  PENDING, PROCESSING, DONE, ERROR
class InferenceType(StrEnum):  TXT2IMG, IMG2IMG, TXT2AUDIO, TXT2MUSIC, ...   # see deapi_sdk._types
```

---

## Exceptions

Import everything from the top-level package: `from deapi_sdk import ...`.

```
DeapiError                              # .message  .status_code  .body  .code
├── AuthenticationError                 # 401  missing_key | invalid_key | key_expired | key_revoked
├── PaymentRequiredError                # 402
│   └── KeyLimitExceededError           # 402  key_limit_exceeded - the KEY's spend limit
├── PermissionDeniedError               # 403  unknown code
│   ├── IpNotAllowedError               # 403  ip_not_allowed
│   ├── InsufficientPermissionsError    # 403  insufficient_permissions
│   └── AccountSuspendedError           # 403  without a code
├── NotFoundError                       # 404
│   └── WebSearchUnavailableError       # 404 from client.web (no access to web search)
├── ModelRetiredError                   # 410  model_retired; .retired_at  .replacement (other 410s: DeapiError)
├── PayloadTooLargeError                # 413
├── ValidationError                     # 422  .errors
│   ├── InsufficientBalanceError        # 422  insufficient_balance - the ACCOUNT is out of credit
│   └── ActiveKeyLimitReachedError      # 422  active_key_limit_reached
├── RateLimitError                      # 429  .retry_after  .limit_type
├── ServerError                         # 5xx
├── NetworkError                        # connection failure / timeout
├── RealtimeError                       # fatal WebSocket connection / subscription failure; .close_code
└── JobTimeoutError                     # polling exceeded max_wait; .request_id
```

| Attribute | Meaning |
|-----------|---------|
| `code` | Machine-readable code from the API body (`None` if absent) |
| `status_code` | HTTP status (`None` for `NetworkError` / `JobTimeoutError`) |
| `message` | Human-readable message, as the API sent it |
| `detail` | `message` plus every field error in the body: `message [field: error; field: error]` |
| `body` | Parsed response body, if any |

The API's 422 message repeats only the first field error (`... (and 1 more error)`) and some
answers carry a generic message, so show `detail` to a person or an LLM: it lists every field error
(and is just `message` when the body lists none, or only the one `message` already states).
`format_error_detail(message, errors)` builds the same text from a `{field: [messages]}` mapping.

Specific attributes:

```python
class ValidationError(DeapiError):
    errors: dict[str, list[str]]        # {"field": ["message", ...]}

class ModelRetiredError(DeapiError):
    retired_at: str | None              # ISO date
    replacement: str | None             # model slug to use instead, when there is one

class KeyLimitExceededError(PaymentRequiredError):
    limit: float | None; used: float | None; remaining: float | None
    resets_at: str | None               # ISO datetime or None

class RateLimitError(DeapiError):
    retry_after: float                  # seconds (Retry-After header)
    limit_type: str                     # e.g. "minute" or "daily"

class JobTimeoutError(DeapiError):
    request_id: str | None              # resume: client.jobs.get(request_id).wait()

class RealtimeError(DeapiError):
    close_code: int | None              # WebSocket close code, when caused by one
```

`RealtimeError` covers fatal realtime failures, such as the channel authorization being refused
(a `client_id` that does not belong to this API key) or the server refusing the connection. HTTP
authentication failures during the channel authorization surface as the usual `AuthenticationError`
/ `PermissionDeniedError`.

`KeyLimitExceededError` (402) is the **key's** spend limit; `InsufficientBalanceError` (422) means
the **account** has no credit. They need different fixes (raise the key's limit vs. top up).

`SyncTranscriptionUnavailableError` is raised by `transcription.transcribe_sync()` /
`transcribe_sync_price()` when synchronous transcription is not available for the request. Each
instance is also a `NotFoundError` (404) or a `ValidationError` (422 on `model`).

Backward compatibility: `except AccountSuspendedError` (it used to catch every 403) and
`except ValidationError` (still catches `InsufficientBalanceError`) keep working. Catch
`PermissionDeniedError` to handle every 403.

### Retry policy

Up to `max_retries` retries with exponential backoff (429 waits for `Retry-After`).

| Request | Retried on |
|---------|-----------|
| `GET` (job status, models, account, keys) | 429, 5xx, network errors |
| Every other method: job-creating `POST` (price quotes are POSTs too), `PATCH`, `DELETE` | 429, or when the connection was never established |
| Chat completions (`client.chat.completions.create()`) | never |

Non-idempotent requests are **never** retried after a timeout or a 5xx, because the server may
already have accepted (and billed) the job. After a `NetworkError` / `ServerError` on submission,
check your jobs before resubmitting.

**429 (rate limited).** The request was refused before processing, so sending it again cannot charge
twice; the only cost is the wait. The client waits the `Retry-After` (at least 1 s) and retries,
when that is at most `max_retry_after` (default 60 s). A longer `Retry-After` (a daily limit, a
far-future date) raises `RateLimitError` at once, since a retry before then would be refused again;
`retry_after` holds the server's value in seconds. `post_rate_limit_retries` caps the retries of a
POST, PATCH or DELETE after a 429 (default: as many as `max_retries`; `GET` is not affected). The
default suits scripts that wait for their result. A server whose own callers time out should bound
the wait, so a job is not submitted after its caller gave up and retried, e.g.
`max_retry_after=10.0, post_rate_limit_retries=1`.

---

## Webhook Utilities

```python
from deapi_sdk.webhook import verify_signature, construct_event, InvalidSignatureError
```

### `verify_signature()`

Verify a webhook's HMAC-SHA256 signature; raises `InvalidSignatureError` on failure.

```python
verify_signature(
    *,
    payload: bytes | str,           # raw request body
    signature: str,                 # X-DeAPI-Signature header
    timestamp: str,                 # X-DeAPI-Timestamp header
    secret: str,                    # the webhook_secret you passed when creating the job
    tolerance: int = 300,           # max age in seconds (0 = disable)
) -> None
```

### `construct_event()`

Verify and parse into a `WebhookEvent`. Same parameters as `verify_signature()`.

```python
class WebhookEvent(BaseModel):
    event: str                      # "job.completed", "job.processing", "job.failed"
    delivery_id: str
    timestamp: str
    data: WebhookEventData
    type: str                       # property, alias for event

class JobPrice(BaseModel):
    amount: float
    is_estimated: bool                  # job.completed may report an estimate first

class WebhookEventData(BaseModel):     # unknown extra fields are kept (model_extra)
    job_request_id: str
    status: str                         # "processing" | "done" | "error"
    previous_status: str | None
    job_type: str | None
    started_at: str | None              # job.processing
    completed_at: str | None            # job.completed
    result_url: str | None              # job.completed
    processing_time_ms: int | None      # job.completed
    price: JobPrice | None              # job.completed, job.failed (on failure: the charge before the refund)
    failed_at: str | None               # job.failed
    error_code: str | None              # job.failed: WORKER_TIMEOUT | WORKER_ERROR | PROCESSING_ERROR
    error_reason: str | None            # job.failed: open list, e.g. SOURCE_PRIVATE, TIMEOUT
    retryable: bool | None              # job.failed: resubmitting the same request could succeed
    refunded: bool | None               # job.failed: the charge was returned (booked before the webhook is sent;
                                        # False can also mean it was never charged). jobs.status is authoritative.
```

`construct_event()` rejects bad signatures and timestamps outside `tolerance`, but an identical
delivery replayed within that window still verifies. Deduplicate on `event.delivery_id` (e.g. store
it with a TTL longer than `tolerance`) so a retried or replayed delivery is processed once.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DEAPI_API_KEY` | *(required)* | API key, `sk-dp-<id>-<secret>` |
| `DEAPI_BASE_URL` | `https://api.deapi.ai` | API base URL |
| `DEAPI_OAI_BASE_URL` | `https://oai.deapi.ai/v1` | OpenAI-compatible API base URL (`client.chat`) |
| `DEAPI_API_VERSION` | `v2` | API version (only `v2` is accepted) |
| `DEAPI_FILL_MODEL_DEFAULTS` | on | `0` stops the SDK filling unset parameters from model-card defaults |
| `DEAPI_CLIENT_ID` | *(discovered)* | Client ID for `client.realtime()` when `client_id` is not passed |
| `DEAPI_WS_URL` | *(discovered, else production)* | WebSocket URL override for `client.realtime()` |
| `DEAPI_WS_APP_KEY` | *(discovered, else production)* | WebSocket app key override for `client.realtime()` |

Unset realtime values are fetched from `GET /websocket` at connect time. If that answers 404, the
production WebSocket server and app key fill `ws_url` / `app_key` (production `base_url` only); the
Client ID must then be set.
