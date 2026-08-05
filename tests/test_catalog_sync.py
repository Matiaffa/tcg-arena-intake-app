from __future__ import annotations

import asyncio
from copy import deepcopy
from typing import Any

import pytest

from tcg_arena_intake_app.services.catalog_sync import CatalogSyncError, build_catalog


class FakeClient:
    def __init__(self, fixture_data: dict[str, Any], *, language: str = "en") -> None:
        self.data = deepcopy(fixture_data)
        self.language = language
        self.closed = False
        self.active_set_calls = 0
        self.max_active_set_calls = 0

    async def list_series(self) -> list[dict[str, Any]]:
        return self.data["series"]

    async def list_sets(self) -> list[dict[str, Any]]:
        return [
            {
                "id": payload["id"],
                "name": payload["name"],
                "cardCount": payload.get("cardCount", {}),
            }
            for payload in self.data["set"].values()
        ]

    async def list_cards(self) -> list[dict[str, Any]]:
        cards: list[dict[str, Any]] = []
        seen: set[str] = set()
        for set_payload in self.data["set"].values():
            for card in set_payload.get("cards", []):
                if card["id"] not in seen:
                    cards.append(card)
                    seen.add(card["id"])
        return cards

    async def get_series(self, series_id: str) -> dict[str, Any]:
        return self.data["serie"][series_id]

    async def get_set(self, set_id: str) -> dict[str, Any]:
        self.active_set_calls += 1
        self.max_active_set_calls = max(self.max_active_set_calls, self.active_set_calls)
        await asyncio.sleep(0)
        try:
            return self.data["set"][set_id]
        finally:
            self.active_set_calls -= 1

    async def aclose(self) -> None:
        self.closed = True


def test_selected_catalog_uses_ids_and_language_qualified_keys(fixture_data) -> None:
    client = FakeClient(fixture_data)
    catalog = asyncio.run(
        build_catalog(
            client,
            language="en",
            scope="selected",
            selected_series_ids=("me", "sv"),
            concurrency=2,
        )
    )

    assert catalog.schema_version == 2
    assert catalog.scope == "selected"
    assert [series.id for series in catalog.series] == ["me", "sv"]
    assert all(record.language == "en" for record in catalog.cards)
    assert all(record.catalog_key == f"en:{record.id}" for record in catalog.cards)
    assert len(catalog.cards) == 4
    assert catalog.validation.duplicate_card_count == 1
    assert catalog.validation.incomplete_set_count == 1
    assert catalog.validation.declared_missing_card_count == 1
    assert {card.id for card in catalog.cards} == {
        "me01-001",
        "me01-002",
        "sv01-001",
        "sv01-002",
    }
    assert client.max_active_set_calls == 2


def test_all_scope_normalizes_numeric_local_ids() -> None:
    data = {
        "series": [{"id": "SV", "name": "スカーレット＆バイオレット"}],
        "serie": {
            "SV": {
                "id": "SV",
                "name": "スカーレット＆バイオレット",
                "sets": [{"id": "SV3", "name": "拡張パック"}],
            }
        },
        "set": {
            "SV3": {
                "id": "SV3",
                "name": "拡張パック",
                "serie": {"id": "SV", "name": "スカーレット＆バイオレット"},
                "cardCount": {"total": 1, "official": 108},
                "cards": [
                    {
                        "id": "SV3-001",
                        "localId": 1,
                        "name": "ナゾノクサ",
                        "image": "https://assets.tcgdex.net/ja/SV/SV3/001",
                    }
                ],
            }
        },
    }

    catalog = asyncio.run(
        build_catalog(FakeClient(data, language="ja"), language="ja", scope="all")
    )

    assert catalog.language == "ja"
    assert catalog.cards[0].local_id == "1"
    assert catalog.cards[0].catalog_key == "ja:SV3-001"
    assert catalog.validation.missing_image_count == 0


def test_selected_scope_rejects_unconfigured_or_missing_series(fixture_data) -> None:
    with pytest.raises(CatalogSyncError, match="No selected-series configuration"):
        asyncio.run(
            build_catalog(
                FakeClient(fixture_data, language="ja"),
                language="ja",
                scope="selected",
            )
        )

    with pytest.raises(CatalogSyncError, match="missing selected series"):
        asyncio.run(
            build_catalog(
                FakeClient(fixture_data),
                language="en",
                scope="selected",
                selected_series_ids=("missing",),
            )
        )


def test_conflicting_duplicate_card_is_rejected(fixture_data) -> None:
    fixture_data["set"]["sv01"]["cards"][1]["name"] = "Different card"

    with pytest.raises(CatalogSyncError, match="Conflicting duplicate card"):
        asyncio.run(
            build_catalog(
                FakeClient(fixture_data),
                language="en",
                scope="selected",
                selected_series_ids=("me", "sv"),
            )
        )


def test_all_scope_keeps_unmapped_index_cards_searchable() -> None:
    data = {
        "series": [{"id": "SV", "name": "Series"}],
        "serie": {},
        "set": {
            "SV1": {
                "id": "SV1",
                "name": "Set",
                "serie": {"id": "SV", "name": "Series"},
                "cardCount": {"total": 1, "official": 1},
                "cards": [
                    {"id": "SV1-001", "localId": "001", "name": "Mapped"}
                ],
            }
        },
    }
    client = FakeClient(data, language="ja")

    async def list_cards() -> list[dict[str, Any]]:
        return [
            {"id": "SV1-001", "localId": "001", "name": "Mapped"},
            {
                "id": "ORPHAN-999",
                "localId": "999",
                "name": "未割り当て",
                "image": "https://assets.example/orphan",
            },
        ]

    client.list_cards = list_cards  # type: ignore[method-assign]
    catalog = asyncio.run(build_catalog(client, language="ja", scope="all"))

    orphan = next(card for card in catalog.cards if card.id == "ORPHAN-999")
    assert orphan.metadata_complete is False
    assert orphan.set_id is None
    assert catalog.validation.unmapped_card_count == 1
    assert catalog.validation.source_card_count == 2


def test_all_scope_marks_index_set_conflicts_as_incomplete() -> None:
    data = {
        "series": [{"id": "SV", "name": "Series"}],
        "serie": {},
        "set": {
            "SV1": {
                "id": "SV1",
                "name": "Set",
                "serie": {"id": "SV", "name": "Series"},
                "cardCount": {"total": 1, "official": 1},
                "cards": [
                    {"id": "SV1-001", "localId": "1", "name": "Set name"}
                ],
            }
        },
    }
    client = FakeClient(data)

    async def list_cards() -> list[dict[str, Any]]:
        return [{"id": "SV1-001", "localId": "001", "name": "Index name"}]

    client.list_cards = list_cards  # type: ignore[method-assign]
    catalog = asyncio.run(build_catalog(client, language="en", scope="all"))

    card = catalog.cards[0]
    assert card.name == "Index name"
    assert card.local_id == "001"
    assert card.metadata_complete is False
    assert card.set_id == "SV1"
    assert catalog.validation.conflicting_card_count == 1
