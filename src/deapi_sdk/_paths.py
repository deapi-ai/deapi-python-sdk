"""Building request paths from caller values."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote


def path_segment(value: Any, name: str = "id") -> str:
    """``value`` as one URL path segment: validated, then percent-encoded.

    An id goes into the path as exactly one segment, so it can never name another endpoint or add
    a query: an empty value, ``.`` or ``..`` is a ``ValueError``, and every other character outside
    the unreserved set (``/``, ``?``, ``#``, ``%``, ...) is percent-encoded.
    """
    text = str(value)
    if not text.strip() or text in (".", ".."):
        raise ValueError(f"{name} must be a non-empty id, not {text!r}")
    return quote(text, safe="")
