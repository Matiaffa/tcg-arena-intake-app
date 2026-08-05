from __future__ import annotations

import hashlib
import re
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

from tcg_arena_intake_app.cache import CatalogCacheError, read_active_catalogs
from tcg_arena_intake_app.models import CardRecord, CatalogCache, SetRecord

NAME_SEPARATOR_PATTERN = re.compile(r"[^\w\u3040-\u30ff\u3400-\u9fff]+", re.UNICODE)
WHITESPACE_PATTERN = re.compile(r"\s+")


class CatalogIndexUnavailable(RuntimeError):
    """Raised when trusted active catalog data cannot be indexed."""


def normalize_identifier(value: str) -> str:
    """Normalize a printed local identifier while preserving meaningful symbols."""
    normalized = unicodedata.normalize("NFKC", unquote(value)).strip().casefold()
    normalized = "".join(normalized.split())
    if normalized.isdigit():
        return str(int(normalized))
    return normalized


def normalize_name(value: str) -> str:
    """Create a Unicode-safe comparison form for English and Japanese card names."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = NAME_SEPARATOR_PATTERN.sub(" ", normalized)
    return WHITESPACE_PATTERN.sub(" ", normalized).strip()


def collector_ratio_key(value: str) -> tuple[str, str] | None:
    normalized = unicodedata.normalize("NFKC", value).replace("\\", "/")
    if normalized.count("/") != 1:
        return None
    numerator, denominator = normalized.split("/", 1)
    numerator_key = normalize_identifier(numerator)
    denominator_key = normalize_identifier(denominator)
    if not numerator_key or not denominator_key or not denominator_key.isdigit():
        return None
    return numerator_key, denominator_key


def display_collector_number(card: CardRecord, set_record: SetRecord | None) -> str | None:
    if set_record is None or set_record.card_count_official <= 0:
        return None
    local_id = unicodedata.normalize("NFKC", card.local_id).strip()
    if not local_id.isdigit():
        return f"{local_id}/{set_record.card_count_official}"
    numerator = local_id.zfill(max(3, len(local_id)))
    denominator = str(set_record.card_count_official).zfill(
        max(3, len(str(set_record.card_count_official)))
    )
    return f"{numerator}/{denominator}"


@dataclass(frozen=True)
class IndexedCard:
    card: CardRecord
    normalized_name: str
    normalized_local_id: str
    collector_number: str | None
    collector_key: tuple[str, str] | None


@dataclass(frozen=True)
class LanguageCatalogIndex:
    language: str
    cards: dict[str, IndexedCard]
    normalized_names: dict[str, str]
    local_ids: dict[str, tuple[str, ...]]
    collector_ratios: dict[tuple[str, str], tuple[str, ...]]


@dataclass(frozen=True)
class CatalogIndex:
    fingerprint: str
    languages: dict[str, LanguageCatalogIndex]
    cards_by_key: dict[str, IndexedCard]


def build_catalog_index(
    catalogs: dict[str, CatalogCache],
    *,
    fingerprint: str,
) -> CatalogIndex:
    language_indexes: dict[str, LanguageCatalogIndex] = {}

    for language, catalog in sorted(catalogs.items()):
        sets_by_id = {set_record.id: set_record for set_record in catalog.sets}
        cards: dict[str, IndexedCard] = {}
        normalized_names: dict[str, str] = {}
        local_ids_mutable: dict[str, list[str]] = {}
        collector_ratios_mutable: dict[tuple[str, str], list[str]] = {}

        for card in catalog.cards:
            set_record = sets_by_id.get(card.set_id) if card.set_id is not None else None
            local_id_key = normalize_identifier(card.local_id)
            collector_number = display_collector_number(card, set_record)
            collector_key = (
                collector_ratio_key(collector_number)
                if collector_number is not None and card.local_id.strip().isdigit()
                else None
            )
            indexed = IndexedCard(
                card=card,
                normalized_name=normalize_name(card.name),
                normalized_local_id=local_id_key,
                collector_number=collector_number,
                collector_key=collector_key,
            )
            cards[card.catalog_key] = indexed
            normalized_names[card.catalog_key] = indexed.normalized_name
            local_ids_mutable.setdefault(local_id_key, []).append(card.catalog_key)
            if collector_key is not None:
                collector_ratios_mutable.setdefault(collector_key, []).append(card.catalog_key)

        language_indexes[language] = LanguageCatalogIndex(
            language=language,
            cards=cards,
            normalized_names=normalized_names,
            local_ids={key: tuple(values) for key, values in local_ids_mutable.items()},
            collector_ratios={
                key: tuple(values) for key, values in collector_ratios_mutable.items()
            },
        )

    return CatalogIndex(
        fingerprint=fingerprint,
        languages=language_indexes,
        cards_by_key={
            key: card
            for language_index in language_indexes.values()
            for key, card in language_index.cards.items()
        },
    )


class CatalogIndexStore:
    """Cache one immutable matching index until the active manifest changes."""

    def __init__(self, manifest_path: Path) -> None:
        self._manifest_path = manifest_path
        self._lock = threading.RLock()
        self._index: CatalogIndex | None = None

    def invalidate(self) -> None:
        with self._lock:
            self._index = None

    def get(self) -> CatalogIndex:
        with self._lock:
            try:
                manifest_payload = self._manifest_path.read_bytes()
            except OSError as error:
                raise CatalogIndexUnavailable(
                    "No trusted multilingual catalog manifest is available."
                ) from error

            fingerprint = hashlib.sha256(manifest_payload).hexdigest()
            if self._index is not None and self._index.fingerprint == fingerprint:
                return self._index

            try:
                catalogs = read_active_catalogs(self._manifest_path)
            except CatalogCacheError as error:
                raise CatalogIndexUnavailable(str(error)) from error
            if not catalogs:
                raise CatalogIndexUnavailable(
                    "No trusted multilingual catalog snapshots are active."
                )

            self._index = build_catalog_index(catalogs, fingerprint=fingerprint)
            return self._index
