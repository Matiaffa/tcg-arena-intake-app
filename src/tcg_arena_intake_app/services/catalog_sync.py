from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from tcg_arena_intake_app.cache import write_catalog_atomic
from tcg_arena_intake_app.config import (
    API_LANGUAGE,
    CACHE_SCHEMA_VERSION,
    SUPPORTED_SERIES_NAMES,
    catalog_cache_path,
)
from tcg_arena_intake_app.models import CardRecord, CatalogCache, SeriesRecord, SetRecord
from tcg_arena_intake_app.tcgdex import TCGdexClient


class CatalogSyncError(RuntimeError):
    """Raised when the supported catalog cannot be synchronized safely."""


class CatalogClient(Protocol):
    async def list_series(self) -> list[dict[str, Any]]: ...

    async def get_series(self, series_id: str) -> dict[str, Any]: ...

    async def get_set(self, set_id: str) -> dict[str, Any]: ...

    async def aclose(self) -> None: ...


ClientFactory = Callable[[], CatalogClient]


def _required_text(payload: dict[str, Any], field: str, context: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise CatalogSyncError(f"Missing text field '{field}' in {context}")
    return value.strip()


def _optional_text(payload: dict[str, Any], field: str) -> str | None:
    value = payload.get(field)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _card_count(payload: dict[str, Any], field: str) -> int:
    card_count = payload.get("cardCount")
    if not isinstance(card_count, dict):
        return 0
    value = card_count.get(field)
    return value if isinstance(value, int) and value >= 0 else 0


def _select_supported_series(series: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {
        item.get("name"): item
        for item in series
        if isinstance(item.get("name"), str) and isinstance(item.get("id"), str)
    }
    missing = [name for name in SUPPORTED_SERIES_NAMES if name not in by_name]
    if missing:
        raise CatalogSyncError(f"TCGdex is missing supported series: {', '.join(missing)}")
    return [by_name[name] for name in SUPPORTED_SERIES_NAMES]


async def build_catalog(client: CatalogClient) -> CatalogCache:
    selected = _select_supported_series(await client.list_series())
    series_records: list[SeriesRecord] = []
    set_records_by_id: dict[str, SetRecord] = {}
    card_records_by_id: dict[str, CardRecord] = {}

    for series_summary in selected:
        series_id = _required_text(series_summary, "id", "series summary")
        series_name = _required_text(series_summary, "name", f"series {series_id}")
        series_payload = await client.get_series(series_id)
        set_summaries = series_payload.get("sets")
        if not isinstance(set_summaries, list):
            raise CatalogSyncError(f"Series {series_id} did not contain a set list")

        series_set_ids: list[str] = []
        for set_summary in set_summaries:
            if not isinstance(set_summary, dict):
                raise CatalogSyncError(f"Series {series_id} contained an invalid set entry")

            set_id = _required_text(set_summary, "id", f"series {series_id} set summary")
            set_payload = await client.get_set(set_id)
            set_name = _required_text(set_payload, "name", f"set {set_id}")

            if set_id not in set_records_by_id:
                set_records_by_id[set_id] = SetRecord(
                    id=set_id,
                    name=set_name,
                    series_id=series_id,
                    series_name=series_name,
                    card_count_total=_card_count(set_payload, "total"),
                    card_count_official=_card_count(set_payload, "official"),
                    logo=_optional_text(set_payload, "logo"),
                    symbol=_optional_text(set_payload, "symbol"),
                )
                series_set_ids.append(set_id)

            cards = set_payload.get("cards")
            if not isinstance(cards, list):
                raise CatalogSyncError(f"Set {set_id} did not contain a card list")

            for card_payload in cards:
                if not isinstance(card_payload, dict):
                    raise CatalogSyncError(f"Set {set_id} contained an invalid card entry")
                card_id = _required_text(card_payload, "id", f"set {set_id} card")
                if card_id in card_records_by_id:
                    continue
                card_records_by_id[card_id] = CardRecord(
                    id=card_id,
                    local_id=_required_text(card_payload, "localId", f"card {card_id}"),
                    name=_required_text(card_payload, "name", f"card {card_id}"),
                    set_id=set_id,
                    set_name=set_name,
                    series_id=series_id,
                    series_name=series_name,
                    image=_optional_text(card_payload, "image"),
                )

        series_records.append(
            SeriesRecord(id=series_id, name=series_name, set_ids=series_set_ids)
        )

    return CatalogCache(
        schema_version=CACHE_SCHEMA_VERSION,
        synced_at=datetime.now(UTC),
        language=API_LANGUAGE,
        supported_series=series_records,
        sets=list(set_records_by_id.values()),
        cards=list(card_records_by_id.values()),
    )


async def synchronize_catalog(
    *,
    destination: Path | None = None,
    client_factory: ClientFactory = TCGdexClient,
) -> CatalogCache:
    client = client_factory()
    try:
        catalog = await build_catalog(client)
    finally:
        await client.aclose()

    write_catalog_atomic(catalog, destination or catalog_cache_path())
    return catalog
