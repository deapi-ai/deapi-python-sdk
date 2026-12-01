"""Building request paths from caller values."""

from __future__ import annotations

import re
from typing import Any

# What the API's ids look like: job request ids are UUIDs, API key ids are integers.
_ID = re.compile(r"[A-Za-z0-9_-]+")


def path_segment(value: Any, name: str = "id") -> str:
    """``value`` as one URL path segment, after checking it is a plain id.

    An id goes into the path as exactly one segment, so it can never name another endpoint or add
    a query: only letters, digits, ``-`` and ``_`` are accepted (what the API's ids are made of:
    UUIDs and integers). Anything else, an empty value included, is a ``ValueError``.
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an id, not {value!r}")
    text = str(value)
    if not _ID.fullmatch(text):
        raise ValueError(f"{name} must be an id made of letters, digits, '-' and '_', not {text!r}")
    return text
