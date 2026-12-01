# CLAUDE.md

Guidance for Claude Code in this repository: `deapi-sdk`, the official Python SDK for
the [deAPI](https://deapi.ai) REST API (package `deapi_sdk`, sources in `src/deapi_sdk/`). The API
reference is at https://docs.deapi.ai/.

## Development commands

The same steps as `.github/workflows/ci.yml` (Python 3.11-3.14):

- `python -m pip install -e ".[dev]"` - install with dev dependencies
- `ruff check src tests examples` - lint
- `mypy src tests/fake_pusher.py tests/test_request_files.py` - type-check (strict)
- `python -m pytest -q -m "not integration"` - tests; `integration` tests call the real API and need a key

pytest-asyncio runs in auto mode. HTTP is mocked with `respx`. `tests/fixtures/models_catalogue.json`
is a trimmed copy of the public `GET /api/v2/models` for tests that need real model cards.

## New endpoints: SDK first

- New endpoints and changes in API behaviour land in this SDK first. The deAPI MCP server then calls
  the SDK method (or `client.request()` with the SDK's helpers) instead of keeping its own copy.
- No hard-coded API limits (lengths, sizes, counts, durations, prices). The API validates and its
  422 states the current limit. Allowed: trivial sanity floors, and values a model card pins
  (`min_X == max_X`).
- Card-driven defaults: parameters that depend on the model are filled from the model card
  (`info.defaults`, else a pinned limit) in `src/deapi_sdk/_cards.py`; an explicit value always wins.
  A `*_price()` method fills exactly the keys its job method fills, so a quote is for the request the
  job sends (`tests/test_price_job_parity.py`).
- Each change gets tests, a `CHANGELOG.md` entry, and `README.md` / `docs/api-reference.md` updates.

## Public repository

This repository is public. Commits, code, tests, fixtures and docs carry no API keys or tokens, no
internal hosts or addresses, no internal task or ticket numbers and no internal repository names.
Describe API behaviour as the public API shows it (e.g. "the API keeps the source size when width
and height are omitted"), not by the backend's code. Use `example.com`-style placeholders.
