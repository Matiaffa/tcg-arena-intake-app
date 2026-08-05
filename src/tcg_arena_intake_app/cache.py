from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from tcg_arena_intake_app.models import (
    CatalogCache,
    CatalogLanguageStatus,
    CatalogManifest,
    CatalogSnapshotReference,
    CatalogStatus,
    LegacyCatalogCache,
)


class CatalogCacheError(RuntimeError):
    """Raised when an active catalog snapshot cannot be trusted."""


def _model_bytes(model: CatalogCache | CatalogManifest) -> bytes:
    payload = model.model_dump(mode="json")
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    with suppress(OSError):
        descriptor = os.open(path, flags)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _write_bytes_atomic(payload: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary_path, path)
        _fsync_directory(path.parent)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_catalog(path: Path) -> CatalogCache | LegacyCatalogCache | None:
    """Read either a schema-v2 snapshot or the legacy schema-v1 cache."""
    if not path.exists():
        return None

    try:
        payload = _read_json(path)
    except (OSError, ValueError) as error:
        raise CatalogCacheError(f"Catalog file could not be read: {path}") from error
    if not isinstance(payload, dict):
        raise CatalogCacheError(f"Catalog file is not a JSON object: {path}")

    schema_version = payload.get("schema_version")
    try:
        if schema_version == 2:
            return CatalogCache.model_validate(payload)
        if schema_version == 1:
            return LegacyCatalogCache.model_validate(payload)
    except ValidationError as error:
        raise CatalogCacheError(f"Catalog validation failed: {path}") from error

    raise CatalogCacheError(
        f"Unsupported catalog schema version {schema_version!r}: {path}"
    )


def read_manifest(path: Path) -> CatalogManifest | None:
    if not path.exists():
        return None
    try:
        return CatalogManifest.model_validate(_read_json(path))
    except (OSError, ValueError, ValidationError) as error:
        raise CatalogCacheError(f"Catalog manifest validation failed: {path}") from error


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_catalog_snapshot(
    catalog: CatalogCache,
    cache_dir: Path,
) -> CatalogSnapshotReference:
    """Write an immutable content-addressed snapshot and return its manifest entry."""
    payload = _model_bytes(catalog)
    digest = _sha256(payload)
    filename = f"tcgdex-{catalog.language}-{catalog.scope}-{digest}.json"
    destination = cache_dir / filename

    if destination.exists():
        existing = destination.read_bytes()
        if _sha256(existing) != digest:
            raise CatalogCacheError(f"Existing snapshot checksum mismatch: {destination}")
    else:
        _write_bytes_atomic(payload, destination)

    return CatalogSnapshotReference(
        language=catalog.language,
        scope=catalog.scope,
        filename=filename,
        sha256=digest,
        synced_at=catalog.synced_at,
        series_count=len(catalog.series),
        set_count=len(catalog.sets),
        card_count=len(catalog.cards),
        missing_image_count=catalog.validation.missing_image_count,
        incomplete_set_count=catalog.validation.incomplete_set_count,
        declared_missing_card_count=_declared_missing_card_count(catalog),
        validation_issue_count=(
            catalog.validation.incomplete_set_count
            + catalog.validation.unmapped_card_count
            + catalog.validation.unlisted_card_count
            + catalog.validation.conflicting_card_count
        ),
    )


def activate_catalogs(
    catalogs: list[CatalogCache],
    *,
    manifest_path: Path,
    activated_at: datetime | None = None,
) -> CatalogManifest:
    """Write all snapshots first, then atomically activate one manifest."""
    if not catalogs:
        raise CatalogCacheError("At least one catalog is required for activation")

    languages = [catalog.language for catalog in catalogs]
    if len(languages) != len(set(languages)):
        raise CatalogCacheError("Cannot activate two snapshots for the same language")

    cache_dir = manifest_path.parent
    existing = read_manifest(manifest_path)
    if existing is not None:
        read_active_catalogs(manifest_path)
    references = dict(existing.snapshots) if existing is not None else {}

    new_references = [write_catalog_snapshot(catalog, cache_dir) for catalog in catalogs]
    for reference in new_references:
        references[reference.language] = reference

    manifest = CatalogManifest(
        activated_at=activated_at or datetime.now(UTC),
        snapshots=dict(sorted(references.items())),
    )
    _write_bytes_atomic(_model_bytes(manifest), manifest_path)

    active_filenames = {reference.filename for reference in manifest.snapshots.values()}
    for stale_path in cache_dir.glob("tcgdex-*-*-*.json"):
        if stale_path.name not in active_filenames:
            # A stale generated file is harmless; never invalidate an activated manifest.
            with suppress(OSError):
                stale_path.unlink()
    return manifest


def _verified_snapshot_path(
    manifest_path: Path,
    reference: CatalogSnapshotReference,
) -> Path:
    filename = Path(reference.filename)
    if filename.name != reference.filename:
        raise CatalogCacheError("Manifest snapshot filename must not contain a path")

    snapshot_path = manifest_path.parent / filename
    try:
        payload = snapshot_path.read_bytes()
    except OSError as error:
        raise CatalogCacheError(f"Catalog snapshot is unavailable: {snapshot_path}") from error

    digest = _sha256(payload)
    if digest != reference.sha256:
        raise CatalogCacheError(f"Catalog snapshot checksum mismatch: {snapshot_path}")
    return snapshot_path


def read_active_catalogs(manifest_path: Path) -> dict[str, CatalogCache]:
    manifest = read_manifest(manifest_path)
    if manifest is None:
        return {}

    catalogs: dict[str, CatalogCache] = {}
    for language, reference in manifest.snapshots.items():
        snapshot_path = _verified_snapshot_path(manifest_path, reference)
        catalog = read_catalog(snapshot_path)
        if not isinstance(catalog, CatalogCache):
            raise CatalogCacheError(f"Active snapshot is not schema v2: {snapshot_path}")
        if catalog.language != language or catalog.scope != reference.scope:
            raise CatalogCacheError(f"Manifest metadata mismatch: {snapshot_path}")
        validation_issue_count = (
            catalog.validation.incomplete_set_count
            + catalog.validation.unmapped_card_count
            + catalog.validation.unlisted_card_count
            + catalog.validation.conflicting_card_count
        )
        if (
            len(catalog.series) != reference.series_count
            or len(catalog.sets) != reference.set_count
            or len(catalog.cards) != reference.card_count
            or catalog.validation.missing_image_count != reference.missing_image_count
            or (
                reference.incomplete_set_count is not None
                and catalog.validation.incomplete_set_count
                != reference.incomplete_set_count
            )
            or (
                reference.declared_missing_card_count is not None
                and _declared_missing_card_count(catalog)
                != reference.declared_missing_card_count
            )
            or validation_issue_count != reference.validation_issue_count
        ):
            raise CatalogCacheError(f"Manifest counts do not match snapshot: {snapshot_path}")
        catalogs[language] = catalog
    return catalogs


def write_catalog_atomic(catalog: CatalogCache, path: Path) -> None:
    """Compatibility helper for tests and direct schema-v2 snapshot writes."""
    _write_bytes_atomic(_model_bytes(catalog), path)


def _declared_missing_card_count(catalog: CatalogCache) -> int:
    recorded = catalog.validation.declared_missing_card_count
    if recorded is not None:
        return recorded

    cards_per_set = Counter(
        card.set_id
        for card in catalog.cards
        if card.set_id is not None
    )
    return sum(
        max(set_record.card_count_total - cards_per_set[set_record.id], 0)
        for set_record in catalog.sets
    )


def _coverage_percent(card_count: int, declared_missing_card_count: int) -> float:
    declared_total = card_count + declared_missing_card_count
    if declared_total == 0:
        return 100.0
    return round(card_count / declared_total * 100, 1)


def _catalog_warning(languages: list[CatalogLanguageStatus]) -> str | None:
    missing_cards = sum(item.declared_missing_card_count for item in languages)
    incomplete_sets = sum(item.incomplete_set_count for item in languages)
    available_cards = sum(item.card_count for item in languages)
    relationship_issues = sum(
        max(item.validation_issue_count - item.incomplete_set_count, 0)
        for item in languages
    )

    messages: list[str] = []
    if missing_cards:
        messages.append(
            f"TCGdex set data omits {missing_cards:,} declared card records across "
            f"{incomplete_sets:,} incomplete sets. Cards absent from the available "
            "catalog cannot be searched or automatically matched. "
            f"The {available_cards:,} available records remain searchable and require "
            "review before publishing."
        )
    if relationship_issues:
        messages.append(
            f"TCGdex also supplied {relationship_issues:,} unmapped, unlisted, or "
            "conflicting card relationships. Available affected records require review."
        )
    return " ".join(messages) or None


def catalog_status(
    manifest_path: Path,
    *,
    legacy_path: Path | None = None,
) -> CatalogStatus:
    """Return aggregate status, falling back to the old English cache if needed."""
    try:
        manifest = read_manifest(manifest_path)
        if manifest is not None:
            catalogs = read_active_catalogs(manifest_path)
            languages = [
                CatalogLanguageStatus(
                    language=language,
                    scope=catalog.scope,
                    synced_at=catalog.synced_at,
                    series_count=len(catalog.series),
                    set_count=len(catalog.sets),
                    card_count=len(catalog.cards),
                    missing_image_count=catalog.validation.missing_image_count,
                    incomplete_set_count=catalog.validation.incomplete_set_count,
                    declared_missing_card_count=_declared_missing_card_count(catalog),
                    coverage_percent=_coverage_percent(
                        len(catalog.cards),
                        _declared_missing_card_count(catalog),
                    ),
                    validation_issue_count=manifest.snapshots[language].validation_issue_count,
                )
                for language, catalog in sorted(catalogs.items())
            ]
            declared_missing_card_count = sum(
                item.declared_missing_card_count for item in languages
            )
            return CatalogStatus(
                available=bool(languages),
                cache_path=str(manifest_path),
                schema_version=manifest.schema_version,
                activated_at=manifest.activated_at,
                languages=languages,
                series_count=sum(item.series_count for item in languages),
                set_count=sum(item.set_count for item in languages),
                card_count=sum(item.card_count for item in languages),
                incomplete_set_count=sum(item.incomplete_set_count for item in languages),
                declared_missing_card_count=declared_missing_card_count,
                coverage_percent=_coverage_percent(
                    sum(item.card_count for item in languages),
                    declared_missing_card_count,
                ),
                warning=_catalog_warning(languages),
            )
    except CatalogCacheError as error:
        return CatalogStatus(
            available=False,
            cache_path=str(manifest_path),
            schema_version=2,
            warning=str(error),
        )

    if legacy_path is not None and legacy_path.exists():
        try:
            legacy = read_catalog(legacy_path)
        except CatalogCacheError as error:
            return CatalogStatus(
                available=False,
                cache_path=str(manifest_path),
                warning=str(error),
            )
        if isinstance(legacy, LegacyCatalogCache):
            language = CatalogLanguageStatus(
                language=legacy.language,
                scope="legacy-selected",
                synced_at=legacy.synced_at,
                series_count=len(legacy.supported_series),
                set_count=len(legacy.sets),
                card_count=len(legacy.cards),
                missing_image_count=sum(card.image is None for card in legacy.cards),
                coverage_percent=None,
                validation_issue_count=0,
            )
            return CatalogStatus(
                available=True,
                cache_path=str(legacy_path),
                schema_version=legacy.schema_version,
                activated_at=legacy.synced_at,
                languages=[language],
                series_count=language.series_count,
                set_count=language.set_count,
                card_count=language.card_count,
                legacy=True,
                warning=(
                    "Using the legacy English test-scope cache. Synchronize the "
                    "multilingual schema-v2 catalogs before ranked matching."
                ),
            )

    return CatalogStatus(available=False, cache_path=str(manifest_path))
