from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Any
from urllib.parse import quote

import httpx

from tcg_arena_intake_app.config import (
    APP_VERSION,
    TCGDEX_BASE_URL,
    TCGDEX_RETRY_ATTEMPTS,
)

SleepFunction = Callable[[float], Awaitable[None]]


def _encode_path_segment(value: str) -> str:
    """Encode one opaque TCGdex identifier without altering static resource paths."""
    return quote(value, safe="")


def card_image_url(
    base_url: str,
    *,
    quality: str = "high",
    extension: str = "png",
) -> str:
    """Build one documented TCGdex card asset URL from its stored base URL."""
    if quality not in {"high", "low"}:
        raise ValueError("TCGdex image quality must be 'high' or 'low'")
    if extension not in {"png", "webp", "jpg"}:
        raise ValueError("TCGdex image extension must be png, webp, or jpg")
    return f"{base_url.rstrip('/')}/{quality}.{extension}"


class TCGdexError(RuntimeError):
    """Raised when TCGdex returns an unusable response."""


class TCGdexClient:
    def __init__(
        self,
        *,
        language: str,
        base_url: str = TCGDEX_BASE_URL,
        timeout_seconds: float = 60.0,
        retry_attempts: int = TCGDEX_RETRY_ATTEMPTS,
        sleep: SleepFunction = asyncio.sleep,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.language = language
        self._resource_base = f"{base_url.rstrip('/')}/{language}"
        self._retry_attempts = max(1, retry_attempts)
        self._sleep = sleep
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=15.0),
            follow_redirects=True,
            transport=transport,
            headers={
                "Accept": "application/json",
                "User-Agent": f"tcg-arena-intake-app/{APP_VERSION}",
            },
        )

    async def __aenter__(self) -> TCGdexClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
        if response is not None:
            retry_after = response.headers.get("retry-after")
            if retry_after:
                with suppress(ValueError):
                    return min(max(float(retry_after), 0.0), 10.0)
        return min(0.5 * (2**attempt), 4.0)

    async def _get_json(self, resource: str) -> Any:
        url = f"{self._resource_base}/{resource.lstrip('/')}"
        last_error: Exception | None = None

        for attempt in range(self._retry_attempts):
            response: httpx.Response | None = None
            try:
                response = await self._client.get(url)
                if response.status_code == 429 or response.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        "Retryable TCGdex response",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                return response.json()
            except (httpx.RequestError, httpx.HTTPStatusError, ValueError) as error:
                last_error = error
                retryable = isinstance(error, httpx.RequestError) or (
                    isinstance(error, httpx.HTTPStatusError)
                    and (error.response.status_code == 429 or error.response.status_code >= 500)
                )
                if not retryable or attempt + 1 >= self._retry_attempts:
                    break
                await self._sleep(self._retry_delay(response, attempt))

        if isinstance(last_error, httpx.HTTPStatusError):
            status_code = last_error.response.status_code
            raise TCGdexError(
                f"TCGdex request failed with HTTP {status_code}: {resource}"
            ) from last_error
        if isinstance(last_error, ValueError):
            raise TCGdexError(f"TCGdex returned invalid JSON: {resource}") from last_error
        raise TCGdexError(f"TCGdex request failed: {resource}") from last_error

    async def list_series(self) -> list[dict[str, Any]]:
        payload = await self._get_json("series")
        if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
            raise TCGdexError("TCGdex series response was not a list of objects")
        return payload

    async def list_sets(self) -> list[dict[str, Any]]:
        payload = await self._get_json("sets")
        if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
            raise TCGdexError("TCGdex sets response was not a list of objects")
        return payload

    async def list_cards(self) -> list[dict[str, Any]]:
        payload = await self._get_json("cards")
        if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
            raise TCGdexError("TCGdex cards response was not a list of objects")
        return payload

    async def get_series(self, series_id: str) -> dict[str, Any]:
        payload = await self._get_json(f"series/{_encode_path_segment(series_id)}")
        if not isinstance(payload, dict):
            raise TCGdexError(f"TCGdex series response was not an object: {series_id}")
        return payload

    async def get_set(self, set_id: str) -> dict[str, Any]:
        payload = await self._get_json(f"sets/{_encode_path_segment(set_id)}")
        if not isinstance(payload, dict):
            raise TCGdexError(f"TCGdex set response was not an object: {set_id}")
        return payload

    async def get_card(self, card_id: str) -> dict[str, Any]:
        payload = await self._get_json(f"cards/{_encode_path_segment(card_id)}")
        if not isinstance(payload, dict):
            raise TCGdexError(f"TCGdex card response was not an object: {card_id}")
        return payload
