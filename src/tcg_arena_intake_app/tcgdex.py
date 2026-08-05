from __future__ import annotations

from typing import Any

import httpx

from tcg_arena_intake_app.config import API_LANGUAGE, APP_VERSION, TCGDEX_BASE_URL


class TCGdexError(RuntimeError):
    """Raised when TCGdex returns an unusable response."""


class TCGdexClient:
    def __init__(
        self,
        *,
        language: str = API_LANGUAGE,
        base_url: str = TCGDEX_BASE_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._resource_base = f"{base_url.rstrip('/')}/{language}"
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=True,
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

    async def _get_json(self, resource: str) -> Any:
        response = await self._client.get(f"{self._resource_base}/{resource.lstrip('/')}")
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise TCGdexError(
                f"TCGdex request failed with HTTP {response.status_code}: {resource}"
            ) from error

        try:
            return response.json()
        except ValueError as error:
            raise TCGdexError(f"TCGdex returned invalid JSON: {resource}") from error

    async def list_series(self) -> list[dict[str, Any]]:
        payload = await self._get_json("series")
        if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
            raise TCGdexError("TCGdex series response was not a list of objects")
        return payload

    async def get_series(self, series_id: str) -> dict[str, Any]:
        payload = await self._get_json(f"series/{series_id}")
        if not isinstance(payload, dict):
            raise TCGdexError(f"TCGdex series response was not an object: {series_id}")
        return payload

    async def get_set(self, set_id: str) -> dict[str, Any]:
        payload = await self._get_json(f"sets/{set_id}")
        if not isinstance(payload, dict):
            raise TCGdexError(f"TCGdex set response was not an object: {set_id}")
        return payload
