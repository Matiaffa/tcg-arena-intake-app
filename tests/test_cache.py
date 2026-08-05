from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tcg_arena_intake_app import cache
from tcg_arena_intake_app.models import (
    CardRecord,
    CatalogCache,
    CatalogValidationSummary,
    SeriesRecord,
    SetRecord,
)


def _catalog(language: str = "en", scope: str = "all") -> CatalogCache:
    return CatalogCache(
        synced_at=datetime(2026, 8, 5, tzinfo=UTC),
        language=language,
        scope=scope,
        source_base_url="https://api.tcgdex.net/v2",
        series=[
            SeriesRecord(
                catalog_key=f"{language}:series",
                language=language,
                id="series",
                name="Series",
                set_ids=["set"],
            )
        ],
        sets=[
            SetRecord(
                catalog_key=f"{language}:set",
                language=language,
                id="set",
                name="Set",
                series_id="series",
                series_name="Series",
                card_count_total=1,
                card_count_official=1,
            )
        ],
        cards=[
            CardRecord(
                catalog_key=f"{language}:set-001",
                language=language,
                id="set-001",
                local_id="001",
                name="Card",
                set_id="set",
                set_name="Set",
                series_id="series",
                series_name="Series",
            )
        ],
        validation=CatalogValidationSummary(missing_image_count=1),
    )


def test_content_addressed_snapshots_and_atomic_manifest(tmp_path: Path) -> None:
    manifest_path = tmp_path / "catalog-manifest.json"
    manifest = cache.activate_catalogs(
        [_catalog("en"), _catalog("ja")],
        manifest_path=manifest_path,
        activated_at=datetime(2026, 8, 5, 1, tzinfo=UTC),
    )

    assert manifest_path.exists()
    assert set(manifest.snapshots) == {"en", "ja"}
    assert manifest.snapshots["en"].filename.startswith("tcgdex-en-all-")
    assert manifest.snapshots["ja"].filename.startswith("tcgdex-ja-all-")
    assert all(reference.filename.endswith(".json") for reference in manifest.snapshots.values())
    assert list(tmp_path.glob("*.tmp")) == []

    active = cache.read_active_catalogs(manifest_path)
    assert set(active) == {"en", "ja"}
    assert active["ja"].cards[0].catalog_key == "ja:set-001"

    status = cache.catalog_status(manifest_path)
    assert status.available is True
    assert status.schema_version == 2
    assert status.card_count == 2
    assert status.declared_missing_card_count == 0
    assert status.incomplete_set_count == 0
    assert status.coverage_percent == 100.0
    assert status.warning is None
    assert [item.language for item in status.languages] == ["en", "ja"]
    assert all(item.coverage_percent == 100.0 for item in status.languages)


def test_manifest_checksum_prevents_untrusted_snapshot_use(tmp_path: Path) -> None:
    manifest_path = tmp_path / "catalog-manifest.json"
    manifest = cache.activate_catalogs([_catalog()], manifest_path=manifest_path)
    snapshot_path = tmp_path / manifest.snapshots["en"].filename
    snapshot_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(cache.CatalogCacheError, match="checksum mismatch"):
        cache.read_active_catalogs(manifest_path)

    status = cache.catalog_status(manifest_path)
    assert status.available is True
    assert status.warning is None
    assert status.card_count == manifest.snapshots["en"].card_count


def test_status_uses_manifest_metadata_without_reading_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = tmp_path / "catalog-manifest.json"
    manifest = cache.activate_catalogs(
        [_catalog("en"), _catalog("ja")],
        manifest_path=manifest_path,
        activated_at=datetime(2026, 8, 5, 1, tzinfo=UTC),
    )
    snapshot_paths = {tmp_path / reference.filename for reference in manifest.snapshots.values()}
    original_read_bytes = Path.read_bytes

    def fail_on_snapshot_read(path: Path) -> bytes:
        if path in snapshot_paths:
            raise AssertionError(f"status read snapshot payload: {path.name}")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", fail_on_snapshot_read)

    status = cache.catalog_status(manifest_path)

    assert status.available is True
    assert status.card_count == 2
    assert [item.language for item in status.languages] == ["en", "ja"]
    assert all(item.missing_image_count == 1 for item in status.languages)


def test_legacy_cache_remains_read_only_fallback(tmp_path: Path) -> None:
    legacy_path = tmp_path / "tcgdex-en.json"
    legacy_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "synced_at": "2026-08-05T00:00:00Z",
                "language": "en",
                "supported_series": [{"id": "sv", "name": "Scarlet & Violet", "set_ids": []}],
                "sets": [],
                "cards": [],
            }
        ),
        encoding="utf-8",
    )

    status = cache.catalog_status(
        tmp_path / "catalog-manifest.json",
        legacy_path=legacy_path,
    )

    assert status.available is True
    assert status.legacy is True
    assert status.schema_version == 1
    assert status.languages[0].scope == "legacy-selected"
    assert "legacy English" in (status.warning or "")


def test_successful_activation_removes_stale_generated_snapshots(tmp_path: Path) -> None:
    manifest_path = tmp_path / "catalog-manifest.json"
    cache.activate_catalogs([_catalog()], manifest_path=manifest_path)
    first_files = set(tmp_path.glob("tcgdex-*-*-*.json"))

    updated = _catalog().model_copy(
        update={"synced_at": datetime(2026, 8, 6, tzinfo=UTC)}
    )
    cache.activate_catalogs([updated], manifest_path=manifest_path)
    second_files = set(tmp_path.glob("tcgdex-*-*-*.json"))

    assert len(first_files) == 1
    assert len(second_files) == 1
    assert first_files != second_files


def test_status_reports_catalog_coverage_and_precise_missing_card_warning(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "catalog-manifest.json"
    english = _catalog("en").model_copy(
        update={
            "validation": CatalogValidationSummary(
                missing_image_count=1,
                incomplete_set_count=1,
                declared_missing_card_count=2,
            )
        }
    )
    japanese = _catalog("ja").model_copy(
        update={
            "validation": CatalogValidationSummary(
                missing_image_count=1,
                incomplete_set_count=2,
                declared_missing_card_count=3,
            )
        }
    )

    manifest = cache.activate_catalogs(
        [english, japanese],
        manifest_path=manifest_path,
    )
    status = cache.catalog_status(manifest_path)

    assert manifest.snapshots["en"].declared_missing_card_count == 2
    assert manifest.snapshots["ja"].incomplete_set_count == 2
    assert status.card_count == 2
    assert status.declared_missing_card_count == 5
    assert status.incomplete_set_count == 3
    assert status.coverage_percent == 28.6

    by_language = {item.language: item for item in status.languages}
    assert by_language["en"].card_count == 1
    assert by_language["en"].declared_missing_card_count == 2
    assert by_language["en"].incomplete_set_count == 1
    assert by_language["en"].coverage_percent == 33.3
    assert by_language["ja"].declared_missing_card_count == 3
    assert by_language["ja"].incomplete_set_count == 2
    assert by_language["ja"].coverage_percent == 25.0

    warning = status.warning or ""
    assert "5 declared card records" in warning
    assert "3 incomplete sets" in warning
    assert "cannot be searched or automatically matched" in warning
    assert "2 available records remain searchable" in warning
    assert "Those records remain searchable" not in warning
