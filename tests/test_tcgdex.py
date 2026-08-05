from __future__ import annotations

import asyncio

import httpx
import pytest

from tcg_arena_intake_app.tcgdex import TCGdexClient, TCGdexError, card_image_url


@pytest.mark.parametrize(
    ("method_name", "identifier", "expected_path"),
    [
        ("get_set", "SM1+", b"/v2/ja/sets/SM1%2B"),
        ("get_card", "exu-!", b"/v2/ja/cards/exu-%21"),
        ("get_series", "sv", b"/v2/ja/series/sv"),
    ],
)
def test_encodes_dynamic_identifiers_as_single_path_segments(
    method_name: str,
    identifier: str,
    expected_path: bytes,
) -> None:
    requested_paths: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.raw_path)
        return httpx.Response(200, request=request, json={"id": identifier})

    async def run() -> dict[str, object]:
        client = TCGdexClient(
            language="ja",
            transport=httpx.MockTransport(handler),
        )
        try:
            method = getattr(client, method_name)
            return await method(identifier)
        finally:
            await client.aclose()

    assert asyncio.run(run()) == {"id": identifier}
    assert requested_paths == [expected_path]


def test_retries_transient_responses_then_returns_json() -> None:
    calls = 0
    delays: list[float] = []

    async def sleep(delay: float) -> None:
        delays.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, request=request)
        return httpx.Response(200, request=request, json=[{"id": "sv", "name": "SV"}])

    async def run() -> list[dict[str, object]]:
        client = TCGdexClient(
            language="en",
            retry_attempts=3,
            sleep=sleep,
            transport=httpx.MockTransport(handler),
        )
        try:
            return await client.list_series()
        finally:
            await client.aclose()

    assert asyncio.run(run()) == [{"id": "sv", "name": "SV"}]
    assert calls == 2
    assert delays == [0.5]


def test_does_not_retry_permanent_not_found() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404, request=request)

    async def run() -> None:
        client = TCGdexClient(
            language="ja",
            retry_attempts=3,
            transport=httpx.MockTransport(handler),
        )
        try:
            await client.get_set("missing")
        finally:
            await client.aclose()

    with pytest.raises(TCGdexError, match="HTTP 404"):
        asyncio.run(run())
    assert calls == 1


def test_builds_documented_card_image_asset_urls() -> None:
    base = "https://assets.tcgdex.net/en/me/me04/116"

    assert card_image_url(base) == f"{base}/high.png"
    assert card_image_url(base + "/", quality="low", extension="webp") == (
        f"{base}/low.webp"
    )

    with pytest.raises(ValueError, match="quality"):
        card_image_url(base, quality="original")
    with pytest.raises(ValueError, match="extension"):
        card_image_url(base, extension="gif")
