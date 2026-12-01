"""Web search and web contents results."""

from __future__ import annotations

from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict

WebSearchMode: TypeAlias = Literal["quick", "balanced"]


class WebPage(BaseModel):
    """One page of a web search or web contents call.

    Fields the page does not provide are left out by the API, so they are None here.
    ``status`` is set on web contents results: ``ok`` (content returned), ``not_found``,
    ``target_error``, ``timeout``, ``blocked``, ``unsupported_url`` or ``unknown``; a page that is
    not ``ok`` carries only ``url`` and ``status`` and is not charged. ``text``, ``excerpts`` and
    ``summary`` are present when requested.
    """

    model_config = ConfigDict(extra="allow")

    url: str
    status: str | None = None
    reason: str | None = None  # why a page could not be read, when the API says (e.g. "fetch_failed")
    title: str | None = None
    published_at: str | None = None
    author: str | None = None
    image: str | None = None
    favicon: str | None = None
    text: str | None = None
    excerpts: list[str] | None = None
    summary: str | None = None

    @property
    def ok(self) -> bool:
        """True unless the page has a ``status`` other than ``ok`` (search results have no status)."""
        return self.status in (None, "ok")


class WebResults(BaseModel):
    """Result of ``client.web.search()`` / ``client.web.contents()``: no job, no polling.

    ``cost`` is what the call was charged in USD (``0`` when it was not charged). ``request_id``
    identifies the call in your usage report and for support. Both are ``None`` when the API leaves
    them out, so a response without them still parses.
    """

    model_config = ConfigDict(extra="allow")

    request_id: str | None = None
    cost: float | None = None
    results: list[WebPage] = []
