from __future__ import annotations

import os
from dataclasses import dataclass, field

from deapi_sdk._cards import parse_flag
from deapi_sdk._constants import API_PREFIX, API_VERSION
from deapi_sdk._version import __version__

_DEFAULT_BASE_URL = "https://api.deapi.ai"
# OpenAI-compatible API (chat completions and the OpenAI-shaped /models list).
_DEFAULT_OAI_BASE_URL = "https://oai.deapi.ai/v1"
_DEFAULT_TIMEOUT = 30.0
_DEFAULT_MAX_RETRIES = 3
# Longest 429 `Retry-After` the client waits out before retrying. A 429 asking for longer
# (a day bucket, a far-future HTTP-date) is raised at once rather than slept on, since an
# early retry would only be refused again; the server's value is on RateLimitError.retry_after.
_DEFAULT_MAX_RETRY_AFTER = 60.0


@dataclass(frozen=True)
class ClientConfig:
    api_key: str = field(repr=False)
    base_url: str = _DEFAULT_BASE_URL
    timeout: float = _DEFAULT_TIMEOUT
    max_retries: int = _DEFAULT_MAX_RETRIES
    api_version: str = API_VERSION
    fill_model_defaults: bool = True
    max_retry_after: float = _DEFAULT_MAX_RETRY_AFTER
    oai_base_url: str = _DEFAULT_OAI_BASE_URL
    # Retries of a POST / PATCH / DELETE refused with 429; None = as many as max_retries.
    post_rate_limit_retries: int | None = None
    _user_agent: str = field(init=False, default=f"deapi-sdk/{__version__}")

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must not be negative")
        if self.max_retry_after < 0:
            raise ValueError("max_retry_after must not be negative")
        if self.post_rate_limit_retries is not None and self.post_rate_limit_retries < 0:
            raise ValueError("post_rate_limit_retries must not be negative")

    @classmethod
    def from_env(
        cls,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        api_version: str | None = None,
        fill_model_defaults: bool | None = None,
        max_retry_after: float | None = None,
        oai_base_url: str | None = None,
        post_rate_limit_retries: int | None = None,
    ) -> ClientConfig:
        if api_key is not None:
            # An explicit key is used as given, never replaced by DEAPI_API_KEY: a server building
            # a client per user must not fall back to its own key when a user's key is empty.
            resolved_key = api_key.strip()
            if not resolved_key:
                raise ValueError("api_key is empty. Pass a deAPI API key, or omit api_key to read DEAPI_API_KEY.")
        else:
            resolved_key = os.environ.get("DEAPI_API_KEY", "").strip()
        if not resolved_key:
            raise ValueError(
                "API key is required. Pass api_key= or set the DEAPI_API_KEY environment variable."
            )
        return cls(
            api_key=resolved_key,
            base_url=base_url or os.environ.get("DEAPI_BASE_URL", _DEFAULT_BASE_URL),
            timeout=timeout if timeout is not None else _DEFAULT_TIMEOUT,
            max_retries=max_retries if max_retries is not None else _DEFAULT_MAX_RETRIES,
            api_version=_check_api_version(api_version or os.environ.get("DEAPI_API_VERSION")),
            fill_model_defaults=(
                fill_model_defaults
                if fill_model_defaults is not None
                else parse_flag(os.environ.get("DEAPI_FILL_MODEL_DEFAULTS"))
            ),
            max_retry_after=(
                max_retry_after if max_retry_after is not None else _DEFAULT_MAX_RETRY_AFTER
            ),
            oai_base_url=oai_base_url or os.environ.get("DEAPI_OAI_BASE_URL", _DEFAULT_OAI_BASE_URL),
            post_rate_limit_retries=post_rate_limit_retries,
        )

    @property
    def api_prefix(self) -> str:
        return API_PREFIX


def _check_api_version(value: str | None) -> str:
    """Only deAPI API v2 is supported; anything else is a configuration error."""
    version = (value or API_VERSION).strip().lower()
    if version != API_VERSION:
        raise ValueError(
            f"Unsupported API version {value!r}: this SDK supports deAPI API {API_VERSION} only "
            "(API v1 support was removed in 0.4.0). Omit api_version / DEAPI_API_VERSION or set it to 'v2'."
        )
    return version
