from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from tcg_arena_intake_app.cache import activate_catalogs
from tcg_arena_intake_app.config import (
    CATALOG_SCHEMA_VERSION,
    SELECTED_SERIES_IDS_BY_LANGUAGE,
    TCGDEX_BASE_URL,
    TCGDEX_SYNC_CONCURRENCY,
    catalog_manifest_path,
)
from tcg_arena_intake_app.models import (
    CardRecord,
    CatalogCache,
    CatalogManifest,
    CatalogScope,
    CatalogValidationSummary,
    SeriesRecord,
    SetRecord,
)
from tcg_arena_intake_app.tcgdex import TCGdexClient


class CatalogSyncError(RuntimeError):
    """Raised when a catalog cannot be synchronized safely."""


class CatalogClient(Protocol):
    language: str

    async def list_series(self) -> list[dict[str, Any]]: ...

    async def list_sets(self) -> list[dict[str, Any]]: ...

    async def list_cards(self) -> list[dict[str, Any]]: ...

    async def get_series(self, series_id: str) -> dict[str, Any]: ...

    async def get_set(self, set_id: str) -> dict[str, Any]: ...

    async def aclose(self) -> None: ...


ClientFactory = Callable[[str], CatalogClient]


def _client_factory(language: str) -> CatalogClient:
    return TCGdexClient(language=language)


def _required_text(payload: dict[str, Any], field: str, context: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise CatalogSyncError(f"Missing text field '{field}' in {context}")
    return value.strip()


def _required_identifier(payload: dict[str, Any], field: str, context: str) -> str:
    value = payload.get(field)
    if isinstance(value, str | int) and not isinstance(value, bool):
        normalized = str(value).strip()
        if normalized:
            return normalized
    raise CatalogSyncError(f"Missing identifier field '{field}' in {context}")


def _optional_text(payload: dict[str, Any], field: str) -> str | None:
    value = payload.get(field)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _card_count(payload: dict[str, Any], field: str) -> int:
    card_count = payload.get("cardCount")
    if not isinstance(card_count, dict):
        return 0
    value = card_count.get(field)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _select_series(
    series: list[dict[str, Any]],
    *,
    language: str,
    selected_series_ids: tuple[str, ...] | None,
) -> list[dict[str, Any]]:
    valid = [
        item
        for item in series
        if isinstance(item.get("id"), str) and isinstance(item.get("name"), str)
    ]
    configured = selected_series_ids or SELECTED_SERIES_IDS_BY_LANGUAGE.get(language)
    if not configured:
        raise CatalogSyncError(
            f"No selected-series configuration exists for language {language!r}; use scope 'all'"
        )

    by_id = {item["id"]: item for item in valid}
    missing = [series_id for series_id in configured if series_id not in by_id]
    if missing:
        raise CatalogSyncError(
            f"TCGdex is missing selected series for {language}: {', '.join(missing)}"
        )
    return [by_id[series_id] for series_id in configured]


async def _bounded_map(
    values: Iterable[str],
    function: Callable[[str], Awaitable[Any]],
    *,
    concurrency: int,
) -> dict[str, Any]:
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def run(value: str) -> tuple[str, Any]:
        async with semaphore:
            return value, await function(value)

    results = await asyncio.gather(*(run(value) for value in values))
    return dict(results)


def _series_from_set_payload(
    set_payload: dict[str, Any],
    *,
    language: str,
    set_id: str,
) -> tuple[str, str]:
    serie = set_payload.get("serie")
    if not isinstance(serie, dict):
        raise CatalogSyncError(f"Set {language}:{set_id} did not contain series metadata")
    return (
        _required_identifier(serie, "id", f"{language} set {set_id} series"),
        _required_text(serie, "name", f"{language} set {set_id} series"),
    )


def _normalize_set(
    payload: dict[str, Any],
    *,
    language: str,
    expected_set_id: str,
    series_id: str,
    series_name: str,
) -> SetRecord:
    set_id = _required_identifier(payload, "id", f"{language} set")
    if set_id != expected_set_id:
        raise CatalogSyncError(
            f"Requested set {language}:{expected_set_id} returned ID {set_id!r}"
        )
    set_name = _required_text(payload, "name", f"{language} set {set_id}")
    declared_series = payload.get("serie")
    if isinstance(declared_series, dict):
        declared_series_id = _required_identifier(
            declared_series,
            "id",
            f"{language} set {set_id} series",
        )
        if declared_series_id != series_id:
            raise CatalogSyncError(
                f"Set {language}:{set_id} belongs to series {declared_series_id!r}, "
                f"not {series_id!r}"
            )
    return SetRecord(
        catalog_key=f"{language}:{set_id}",
        language=language,
        id=set_id,
        name=set_name,
        series_id=series_id,
        series_name=series_name,
        card_count_total=_card_count(payload, "total"),
        card_count_official=_card_count(payload, "official"),
        logo=_optional_text(payload, "logo"),
        symbol=_optional_text(payload, "symbol"),
    )


def _normalize_card(
    payload: dict[str, Any],
    *,
    language: str,
    set_record: SetRecord,
) -> CardRecord:
    card_id = _required_identifier(payload, "id", f"{language} set {set_record.id} card")
    return CardRecord(
        catalog_key=f"{language}:{card_id}",
        language=language,
        id=card_id,
        local_id=_required_identifier(payload, "localId", f"{language} card {card_id}"),
        name=_required_text(payload, "name", f"{language} card {card_id}"),
        set_id=set_record.id,
        set_name=set_record.name,
        series_id=set_record.series_id,
        series_name=set_record.series_name,
        image=_optional_text(payload, "image"),
        metadata_complete=True,
    )


def _normalize_unmapped_card(payload: dict[str, Any], *, language: str) -> CardRecord:
    card_id = _required_identifier(payload, "id", f"{language} card index")
    return CardRecord(
        catalog_key=f"{language}:{card_id}",
        language=language,
        id=card_id,
        local_id=_required_identifier(payload, "localId", f"{language} card {card_id}"),
        name=_required_text(payload, "name", f"{language} card {card_id}"),
        image=_optional_text(payload, "image"),
        metadata_complete=False,
    )


def _merge_indexed_card(
    indexed: CardRecord,
    detailed: CardRecord,
) -> tuple[CardRecord, bool]:
    conflict = indexed.local_id != detailed.local_id or indexed.name != detailed.name
    image = indexed.image or detailed.image
    if conflict:
        return (
            detailed.model_copy(
                update={
                    "local_id": indexed.local_id,
                    "name": indexed.name,
                    "image": image,
                    "metadata_complete": False,
                }
            ),
            True,
        )
    return detailed.model_copy(update={"image": image}), False


async def _selected_scope_inputs(
    client: CatalogClient,
    *,
    language: str,
    selected_series_ids: tuple[str, ...] | None,
    concurrency: int,
) -> tuple[
    list[tuple[str, str]],
    list[str],
    dict[str, tuple[str, str]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]] | None,
]:
    selected = _select_series(
        await client.list_series(),
        language=language,
        selected_series_ids=selected_series_ids,
    )
    selected_ids = [
        _required_identifier(item, "id", f"{language} series summary")
        for item in selected
    ]
    series_payloads = await _bounded_map(
        selected_ids,
        client.get_series,
        concurrency=concurrency,
    )

    series_order: list[tuple[str, str]] = []
    set_owner: dict[str, tuple[str, str]] = {}
    ordered_set_ids: list[str] = []

    for summary in selected:
        series_id = _required_identifier(summary, "id", f"{language} series summary")
        series_name = _required_text(summary, "name", f"{language} series {series_id}")
        series_order.append((series_id, series_name))
        set_summaries = series_payloads[series_id].get("sets")
        if not isinstance(set_summaries, list):
            raise CatalogSyncError(f"Series {language}:{series_id} did not contain a set list")

        for set_summary in set_summaries:
            if not isinstance(set_summary, dict):
                raise CatalogSyncError(
                    f"Series {language}:{series_id} contained an invalid set entry"
                )
            set_id = _required_identifier(
                set_summary,
                "id",
                f"{language} series {series_id} set summary",
            )
            existing_owner = set_owner.get(set_id)
            if existing_owner is not None and existing_owner[0] != series_id:
                raise CatalogSyncError(
                    f"Set {language}:{set_id} appears in two series: "
                    f"{existing_owner[0]} and {series_id}"
                )
            if existing_owner is None:
                set_owner[set_id] = (series_id, series_name)
                ordered_set_ids.append(set_id)

    set_payloads = await _bounded_map(
        ordered_set_ids,
        client.get_set,
        concurrency=concurrency,
    )
    return series_order, ordered_set_ids, set_owner, set_payloads, None


async def _all_scope_inputs(
    client: CatalogClient,
    *,
    language: str,
    concurrency: int,
) -> tuple[
    list[tuple[str, str]],
    list[str],
    dict[str, tuple[str, str]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
]:
    series_summaries, set_summaries, card_summaries = await asyncio.gather(
        client.list_series(),
        client.list_sets(),
        client.list_cards(),
    )
    if not series_summaries or not set_summaries or not card_summaries:
        raise CatalogSyncError(f"TCGdex returned an empty {language} catalog index")

    series_order: list[tuple[str, str]] = []
    series_names: dict[str, str] = {}
    for summary in series_summaries:
        series_id = _required_identifier(summary, "id", f"{language} series index")
        series_name = _required_text(summary, "name", f"{language} series {series_id}")
        if series_id not in series_names:
            series_names[series_id] = series_name
            series_order.append((series_id, series_name))

    ordered_set_ids: list[str] = []
    seen_set_ids: set[str] = set()
    for summary in set_summaries:
        set_id = _required_identifier(summary, "id", f"{language} set index")
        if set_id in seen_set_ids:
            raise CatalogSyncError(f"Duplicate set in {language} index: {set_id}")
        seen_set_ids.add(set_id)
        ordered_set_ids.append(set_id)

    set_payloads = await _bounded_map(
        ordered_set_ids,
        client.get_set,
        concurrency=concurrency,
    )
    set_owner: dict[str, tuple[str, str]] = {}
    for set_id in ordered_set_ids:
        series_id, payload_series_name = _series_from_set_payload(
            set_payloads[set_id],
            language=language,
            set_id=set_id,
        )
        series_name = series_names.get(series_id, payload_series_name)
        if series_id not in series_names:
            series_names[series_id] = series_name
            series_order.append((series_id, series_name))
        set_owner[set_id] = (series_id, series_name)

    return series_order, ordered_set_ids, set_owner, set_payloads, card_summaries


async def build_catalog(
    client: CatalogClient,
    *,
    language: str,
    scope: CatalogScope,
    selected_series_ids: tuple[str, ...] | None = None,
    concurrency: int = TCGDEX_SYNC_CONCURRENCY,
) -> CatalogCache:
    if scope == "all":
        inputs = await _all_scope_inputs(
            client,
            language=language,
            concurrency=concurrency,
        )
    else:
        inputs = await _selected_scope_inputs(
            client,
            language=language,
            selected_series_ids=selected_series_ids,
            concurrency=concurrency,
        )

    series_order, ordered_set_ids, set_owner, set_payloads, card_index = inputs
    set_ids_by_series: dict[str, list[str]] = {series_id: [] for series_id, _ in series_order}
    set_records: list[SetRecord] = []
    detailed_cards: dict[str, CardRecord] = {}
    detailed_card_order: list[str] = []
    duplicate_card_count = 0
    incomplete_set_count = 0
    declared_missing_card_count = 0

    for set_id in ordered_set_ids:
        series_id, series_name = set_owner[set_id]
        set_record = _normalize_set(
            set_payloads[set_id],
            language=language,
            expected_set_id=set_id,
            series_id=series_id,
            series_name=series_name,
        )
        set_records.append(set_record)
        set_ids_by_series.setdefault(series_id, []).append(set_id)

        cards = set_payloads[set_id].get("cards")
        if not isinstance(cards, list):
            raise CatalogSyncError(f"Set {language}:{set_id} did not contain a card list")

        set_card_keys: set[str] = set()
        for card_payload in cards:
            if not isinstance(card_payload, dict):
                raise CatalogSyncError(f"Set {language}:{set_id} contained an invalid card entry")
            card = _normalize_card(card_payload, language=language, set_record=set_record)
            set_card_keys.add(card.catalog_key)
            existing = detailed_cards.get(card.catalog_key)
            if existing is None:
                detailed_cards[card.catalog_key] = card
                detailed_card_order.append(card.catalog_key)
                continue
            if existing != card:
                raise CatalogSyncError(
                    f"Conflicting duplicate card record: {card.catalog_key}"
                )
            duplicate_card_count += 1

        missing_from_set = max(set_record.card_count_total - len(set_card_keys), 0)
        if missing_from_set:
            incomplete_set_count += 1
            declared_missing_card_count += missing_from_set

    series_records = [
        SeriesRecord(
            catalog_key=f"{language}:{series_id}",
            language=language,
            id=series_id,
            name=series_name,
            set_ids=set_ids_by_series.get(series_id, []),
        )
        for series_id, series_name in series_order
    ]

    unmapped_card_count = 0
    unlisted_card_count = 0
    conflicting_card_count = 0
    if card_index is None:
        cards = [detailed_cards[key] for key in detailed_card_order]
        source_card_count = len(cards)
    else:
        cards = []
        indexed_keys: set[str] = set()
        for payload in card_index:
            indexed = _normalize_unmapped_card(payload, language=language)
            if indexed.catalog_key in indexed_keys:
                raise CatalogSyncError(f"Duplicate card in {language} index: {indexed.id}")
            indexed_keys.add(indexed.catalog_key)
            detailed = detailed_cards.get(indexed.catalog_key)
            if detailed is None:
                cards.append(indexed)
                unmapped_card_count += 1
            else:
                merged, conflict = _merge_indexed_card(indexed, detailed)
                cards.append(merged)
                conflicting_card_count += int(conflict)

        for key in detailed_card_order:
            if key not in indexed_keys:
                cards.append(detailed_cards[key])
                unlisted_card_count += 1
        source_card_count = len(card_index)

    if not series_records or not set_records or not cards:
        raise CatalogSyncError(f"TCGdex produced an empty {language} catalog")

    return CatalogCache(
        schema_version=CATALOG_SCHEMA_VERSION,
        synced_at=datetime.now(UTC),
        language=language,
        scope=scope,
        source_base_url=TCGDEX_BASE_URL,
        series=series_records,
        sets=set_records,
        cards=cards,
        validation=CatalogValidationSummary(
            source_set_count=len(ordered_set_ids),
            source_card_count=source_card_count,
            missing_image_count=sum(card.image is None for card in cards),
            duplicate_card_count=duplicate_card_count,
            incomplete_set_count=incomplete_set_count,
            declared_missing_card_count=declared_missing_card_count,
            unmapped_card_count=unmapped_card_count,
            unlisted_card_count=unlisted_card_count,
            conflicting_card_count=conflicting_card_count,
        ),
    )


async def synchronize_catalogs(
    *,
    languages: tuple[str, ...],
    scope: CatalogScope,
    manifest_path: Path | None = None,
    client_factory: ClientFactory = _client_factory,
    concurrency: int = TCGDEX_SYNC_CONCURRENCY,
) -> CatalogManifest:
    if not languages:
        raise CatalogSyncError("Choose at least one catalog language")
    if len(languages) != len(set(languages)):
        raise CatalogSyncError("Catalog languages must be unique")

    catalogs: list[CatalogCache] = []
    for language in languages:
        client = client_factory(language)
        try:
            catalog = await build_catalog(
                client,
                language=language,
                scope=scope,
                concurrency=concurrency,
            )
        finally:
            await client.aclose()
        catalogs.append(catalog)

    return activate_catalogs(
        catalogs,
        manifest_path=manifest_path or catalog_manifest_path(),
    )


async def synchronize_catalog(
    *,
    destination: Path | None = None,
    client_factory: Callable[[], CatalogClient] | None = None,
) -> CatalogCache:
    """Compatibility wrapper for the original English selected-scope synchronizer."""
    factory = client_factory or (lambda: _client_factory("en"))
    client = factory()
    try:
        catalog = await build_catalog(
            client,
            language="en",
            scope="selected",
        )
    finally:
        await client.aclose()

    if destination is not None:
        from tcg_arena_intake_app.cache import write_catalog_atomic

        write_catalog_atomic(catalog, destination)
    return catalog
