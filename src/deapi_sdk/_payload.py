"""Helpers shared by resource payload builders."""

from __future__ import annotations

from typing import Any


def webhook_fields(webhook_url: str | None, webhook_secret: str | None) -> dict[str, str]:
    """Return the webhook fields to add to a job payload, checked locally.

    Every job method of the SDK uses it; it is public for requests built by hand (e.g. with
    ``client.request()``). A secret needs a URL, and the URL must be https: failing here gives a
    clear message before any file is uploaded. Length rules are the API's (a value it refuses is a
    ``ValidationError``). Returns an empty dict when neither is set.

    Raises:
        ValueError: a secret without a URL, or a URL that is not https.
    """
    if not webhook_url and not webhook_secret:
        return {}
    if not webhook_url:
        raise ValueError("webhook_secret requires webhook_url")
    if not webhook_url.lower().startswith("https://"):
        raise ValueError("webhook_url must use https")
    fields = {"webhook_url": webhook_url}
    if webhook_secret:
        fields["webhook_secret"] = webhook_secret
    return fields


def drop_none(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of payload without None values (unset optional fields)."""
    return {k: v for k, v in payload.items() if v is not None}


def form_bool(value: bool) -> str:
    """Encode a bool for a multipart form field: ``"1"`` or ``"0"``.

    A multipart field is a string, and the API's form validation accepts only ``"1"``/``"0"`` for a
    boolean (``"true"``/``"false"`` are refused). JSON bodies take real booleans.
    """
    return "1" if value else "0"
