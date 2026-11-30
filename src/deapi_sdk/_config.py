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
# Upper bound on how long we actually sleep for a 429 `Retry-After`, regardless of
# the value (or absolute HTTP-date) the server sends. Keeps a long/day-bucket
# Retry-After from parking a request for minutes/hours; the true server value is
# still carried on the raised RateLimitError for the caller to inspect.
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
    _user_agent: str = field(init=False, default=f"deapi-sdk/{__version__}")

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
