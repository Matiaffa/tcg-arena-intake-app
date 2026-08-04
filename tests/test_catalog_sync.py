from __future__ import annotations

import asyncio
from copy import deepcopy
from typing import Any

import pytest

from tcg_arena_intake_app.services.catalog_sync import CatalogSyncError, build_catalog


class FakeClient:
    def __init__(self, fixture_data: dict[str, Any]) -> None:
        self.data = deepcopy(fixture_data)
        self.closed = False

    async def list_series(self) -> list[dict[str, Any]]:
        return self.data["series"]

    async def get_series(self, series_id: str) -> dict[str, Any]:
        return self.data["serie"][series_id]

    async def get_set(self, set_id: str) -> dict[str, Any]:
        return self.data["set"][set_id]

    async def aclose(self) -> None:
        self.closed = True


def test_build_catalog_selects_exact_supported_series(fixture_data) -> None:
    catalog = asyncio.run(build_catalog(FakeClient(fixture_data)))

    assert [series.name for series in catalog.supported_series] == [
        "Mega Evolution",
        "Scarlet & Violet",
    ]
    assert [series.id for series in catalog.supported_series] == ["me", "sv"]
    assert {card.series_name for card in catalog.cards} == {
        "Mega Evolution",
        "Scarlet & Violet",
    }


def test_build_catalog_rejects_missing_supported_series(fixture_data) -> None:
    fixture_data["series"] = [
        item for item in fixture_data["series"] if item["name"] != "Mega Evolution"
    ]

    with pytest.raises(CatalogSyncError, match="Mega Evolution"):
        asyncio.run(build_catalog(FakeClient(fixture_data)))


def test_build_catalog_deduplicates_cards_and_allows_missing_images(fixture_data) -> None:
    catalog = asyncio.run(build_catalog(FakeClient(fixture_data)))
    card_ids = [card.id for card in catalog.cards]

    assert len(card_ids) == len(set(card_ids)) == 4
    assert next(card for card in catalog.cards if card.id == "me01-002").image is None
    assert next(card for card in catalog.cards if card.id == "sv01-002").image is None
