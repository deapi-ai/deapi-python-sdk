"""Web search and web contents: synchronous, results in the response (no job, no polling).

Web search and contents are in limited availability; accounts without access get a 404,
raised as ``WebSearchUnavailableError``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any, TypeAlias

from deapi_sdk._client import AsyncHTTPClient, SyncHTTPClient
from deapi_sdk._exceptions import NotFoundError, WebSearchUnavailableError
from deapi_sdk._payload import drop_none
from deapi_sdk.types.common import PriceResult
from deapi_sdk.types.web import WebResults, WebSearchMode

# ``text``: True, a max_length in characters, or the API's object ({"max_length": N}).
TextOption: TypeAlias = bool | int | Mapping[str, Any]
# ``excerpts`` / ``summary``: True, a query to steer them, or the API's object ({"query": "..."}).
QueryOption: TypeAlias = bool | str | Mapping[str, Any]
DateInput: TypeAlias = str | date | datetime


def _text_option(value: TextOption | None) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return {"max_length": value}
    return dict(value)


def _query_option(value: QueryOption | None) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return {"query": value}
    return dict(value)


def _date(value: DateInput | None) -> str | None:
    if value is None or isinstance(value, str):
        return value
    return value.isoformat()


def _content_options(
    text: TextOption | None,
    excerpts: QueryOption | None,
    summary: QueryOption | None,
    freshness_hours: int | None,
) -> dict[str, Any]:
    return drop_none({
        "text": _text_option(text),
        "excerpts": _query_option(excerpts),
        "summary": _query_option(summary),
        "freshness_hours": freshness_hours,
    })


def _search_body(
    *,
    query: str,
    goal: str | None,
    mode: WebSearchMode | str | None,
    limit: int | None,
    only_domains: Sequence[str] | None,
    skip_domains: Sequence[str] | None,
    published_after: DateInput | None,
    published_before: DateInput | None,
    country: str | None,
    text: TextOption | None,
    excerpts: QueryOption | None,
    summary: QueryOption | None,
    freshness_hours: int | None,
) -> dict[str, Any]:
    body = drop_none({
        "query": query,
        "goal": goal,
        "mode": mode,
        "limit": limit,
        "only_domains": list(only_domains) if only_domains is not None else None,
        "skip_domains": list(skip_domains) if skip_domains is not None else None,
        "published_after": _date(published_after),
        "published_before": _date(published_before),
        "country": country,
    })
    include = _content_options(text, excerpts, summary, freshness_hours)
    if include:
        body["include"] = include
    return body


def _contents_body(
    *,
    urls: Sequence[str],
    text: TextOption | None,
    excerpts: QueryOption | None,
    summary: QueryOption | None,
    freshness_hours: int | None,
) -> dict[str, Any]:
    if isinstance(urls, str):
        raise TypeError("'urls' must be a list of URLs, not a single string.")
    options = _content_options(text, excerpts, summary, freshness_hours)
    if not any(options.get(k) for k in ("text", "excerpts", "summary")):
        raise ValueError("Request at least one of 'text', 'excerpts' or 'summary' (each is billed per page).")
    return {"urls": list(urls), **options}


def _unavailable(exc: NotFoundError) -> WebSearchUnavailableError:
    return WebSearchUnavailableError(exc.message, status_code=exc.status_code, body=exc.body, code=exc.code)


class Web:
    """``client.web``: web search and page contents, returned in the response.

    Web search and contents are in limited availability; accounts without access get a 404,
    raised as ``WebSearchUnavailableError`` (a ``NotFoundError``). A call that fails is not charged.
    Like other POSTs, a call is retried after a 429 (a refused call is not charged) or when the
    connection was never established, and never resent after a timeout or a 5xx.
    """

    def __init__(self, client: SyncHTTPClient) -> None:
        self._client = client

    def _post(self, operation: str, body: dict[str, Any]) -> Any:
        try:
            return self._client.post(self._client._resolve_endpoint(operation), json=body)
        except NotFoundError as exc:
            raise _unavailable(exc) from exc

    def search(
        self,
        *,
        query: str,
        goal: str | None = None,
        mode: WebSearchMode | str | None = None,
        limit: int | None = None,
        only_domains: Sequence[str] | None = None,
        skip_domains: Sequence[str] | None = None,
        published_after: DateInput | None = None,
        published_before: DateInput | None = None,
        country: str | None = None,
        text: TextOption | None = None,
        excerpts: QueryOption | None = None,
        summary: QueryOption | None = None,
        freshness_hours: int | None = None,
    ) -> WebResults:
        """Search the web (``POST /web/search``) and return ranked results with ``cost``.

        Args:
            query: What to search for, in natural language.
            goal: What the results are for; helps ranking, not searched for itself.
            mode: ``"balanced"`` (API default) or ``"quick"`` (faster and cheaper; no ``summary``
                or ``freshness_hours``).
            limit: Maximum number of results (API default 10).
            only_domains / skip_domains: Bare hostnames to restrict to / exclude.
            published_after / published_before: ISO 8601 string, ``date`` or ``datetime``.
            country: ISO 3166-1 alpha-2 code; a ranking preference, not a filter.
            text: Each page's clean text: ``True``, or a ``max_length`` in characters.
            excerpts: The most relevant passages: ``True``, or a query to steer them.
            summary: An AI-written summary per result: ``True``, or a query to focus it.
            freshness_hours: Re-fetch a stored copy older than this many hours (``0`` = live).

        ``text`` / ``excerpts`` / ``summary`` / ``freshness_hours`` are sent as the API's ``include``.
        Quote the same arguments with ``search_price()``. Never resent after a timeout or a 5xx.
        """
        body = _search_body(
            query=query, goal=goal, mode=mode, limit=limit, only_domains=only_domains,
            skip_domains=skip_domains, published_after=published_after, published_before=published_before,
            country=country, text=text, excerpts=excerpts, summary=summary, freshness_hours=freshness_hours,
        )
        return WebResults.model_validate(self._post("web_search", body))

    def search_price(
        self,
        *,
        query: str,
        goal: str | None = None,
        mode: WebSearchMode | str | None = None,
        limit: int | None = None,
        only_domains: Sequence[str] | None = None,
        skip_domains: Sequence[str] | None = None,
        published_after: DateInput | None = None,
        published_before: DateInput | None = None,
        country: str | None = None,
        text: TextOption | None = None,
        excerpts: QueryOption | None = None,
        summary: QueryOption | None = None,
        freshness_hours: int | None = None,
    ) -> PriceResult:
        """Quote ``search()`` with the same arguments (free). The price depends on ``mode``, ``limit``
        and ``summary``."""
        body = _search_body(
            query=query, goal=goal, mode=mode, limit=limit, only_domains=only_domains,
            skip_domains=skip_domains, published_after=published_after, published_before=published_before,
            country=country, text=text, excerpts=excerpts, summary=summary, freshness_hours=freshness_hours,
        )
        resp = self._post("web_search_price", body)
        return PriceResult.model_validate(resp.get("data", resp))

    def contents(
        self,
        *,
        urls: Sequence[str],
        text: TextOption | None = None,
        excerpts: QueryOption | None = None,
        summary: QueryOption | None = None,
        freshness_hours: int | None = None,
    ) -> WebResults:
        """Read known pages (``POST /web/contents``): text, excerpts and/or summary per URL.

        Results come back in the order of ``urls``, each with a ``status``; pages that are not
        ``ok`` are not charged. Request at least one of ``text``, ``excerpts`` or ``summary``
        (``ValueError`` otherwise; each is billed per page read).

        Args:
            urls: http(s) URLs, no duplicates.
            text: Each page's clean text: ``True``, or a ``max_length`` in characters.
            excerpts: The most relevant passages: ``True``, or a query to steer them.
            summary: An AI-written summary: ``True``, or a query to focus it.
            freshness_hours: Re-fetch a stored copy older than this many hours (``0`` = live).

        Quote it with ``contents_price()``. Never resent after a timeout or a 5xx.
        """
        body = _contents_body(urls=urls, text=text, excerpts=excerpts, summary=summary, freshness_hours=freshness_hours)
        return WebResults.model_validate(self._post("web_contents", body))

    def contents_price(
        self,
        *,
        urls: Sequence[str],
        text: TextOption | None = None,
        excerpts: QueryOption | None = None,
        summary: QueryOption | None = None,
        freshness_hours: int | None = None,
    ) -> PriceResult:
        """Quote ``contents()`` with the same arguments (free), assuming every page can be read.

        The actual ``cost`` can be lower (unread pages are not charged), never higher.
        """
        body = _contents_body(urls=urls, text=text, excerpts=excerpts, summary=summary, freshness_hours=freshness_hours)
        resp = self._post("web_contents_price", body)
        return PriceResult.model_validate(resp.get("data", resp))


class AsyncWeb:
    """``client.web`` on ``AsyncDeapiClient``. See ``Web``."""

    def __init__(self, client: AsyncHTTPClient) -> None:
        self._client = client

    async def _post(self, operation: str, body: dict[str, Any]) -> Any:
        try:
            return await self._client.post(self._client._resolve_endpoint(operation), json=body)
        except NotFoundError as exc:
            raise _unavailable(exc) from exc

    async def search(
        self,
        *,
        query: str,
        goal: str | None = None,
        mode: WebSearchMode | str | None = None,
        limit: int | None = None,
        only_domains: Sequence[str] | None = None,
        skip_domains: Sequence[str] | None = None,
        published_after: DateInput | None = None,
        published_before: DateInput | None = None,
        country: str | None = None,
        text: TextOption | None = None,
        excerpts: QueryOption | None = None,
        summary: QueryOption | None = None,
        freshness_hours: int | None = None,
    ) -> WebResults:
        """Search the web. See ``Web.search``."""
        body = _search_body(
            query=query, goal=goal, mode=mode, limit=limit, only_domains=only_domains,
            skip_domains=skip_domains, published_after=published_after, published_before=published_before,
            country=country, text=text, excerpts=excerpts, summary=summary, freshness_hours=freshness_hours,
        )
        return WebResults.model_validate(await self._post("web_search", body))

    async def search_price(
        self,
        *,
        query: str,
        goal: str | None = None,
        mode: WebSearchMode | str | None = None,
        limit: int | None = None,
        only_domains: Sequence[str] | None = None,
        skip_domains: Sequence[str] | None = None,
        published_after: DateInput | None = None,
        published_before: DateInput | None = None,
        country: str | None = None,
        text: TextOption | None = None,
        excerpts: QueryOption | None = None,
        summary: QueryOption | None = None,
        freshness_hours: int | None = None,
    ) -> PriceResult:
        """Quote ``search()``. See ``Web.search_price``."""
        body = _search_body(
            query=query, goal=goal, mode=mode, limit=limit, only_domains=only_domains,
            skip_domains=skip_domains, published_after=published_after, published_before=published_before,
            country=country, text=text, excerpts=excerpts, summary=summary, freshness_hours=freshness_hours,
        )
        resp = await self._post("web_search_price", body)
        return PriceResult.model_validate(resp.get("data", resp))

    async def contents(
        self,
        *,
        urls: Sequence[str],
        text: TextOption | None = None,
        excerpts: QueryOption | None = None,
        summary: QueryOption | None = None,
        freshness_hours: int | None = None,
    ) -> WebResults:
        """Read known pages. See ``Web.contents``."""
        body = _contents_body(urls=urls, text=text, excerpts=excerpts, summary=summary, freshness_hours=freshness_hours)
        return WebResults.model_validate(await self._post("web_contents", body))

    async def contents_price(
        self,
        *,
        urls: Sequence[str],
        text: TextOption | None = None,
        excerpts: QueryOption | None = None,
        summary: QueryOption | None = None,
        freshness_hours: int | None = None,
    ) -> PriceResult:
        """Quote ``contents()``. See ``Web.contents_price``."""
        body = _contents_body(urls=urls, text=text, excerpts=excerpts, summary=summary, freshness_hours=freshness_hours)
        resp = await self._post("web_contents_price", body)
        return PriceResult.model_validate(resp.get("data", resp))
