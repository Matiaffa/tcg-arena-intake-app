from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from tcg_arena_intake_app import cache
from tcg_arena_intake_app.models import CatalogCache


def _catalog() -> CatalogCache:
    return CatalogCache(
        schema_version=1,
        synced_at=datetime(2026, 8, 5, tzinfo=UTC),
        language="en",
        supported_series=[],
        sets=[],
        cards=[],
    )


def test_missing_cache_status(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    status = cache.catalog_status(path)

    assert status.available is False
    assert status.cache_path == str(path)
    assert status.card_count == 0


def test_atomic_cache_write_uses_replace(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "catalog.json"
    calls: list[tuple[Path, Path]] = []
    real_replace = cache.os.replace

    def recording_replace(source: Path, destination: Path) -> None:
        calls.append((Path(source), Path(destination)))
        real_replace(source, destination)

    monkeypatch.setattr(cache.os, "replace", recording_replace)
    cache.write_catalog_atomic(_catalog(), path)

    assert calls and calls[0][1] == path
    assert calls[0][0].parent == path.parent
    assert cache.read_catalog(path) == _catalog()
    assert list(tmp_path.glob("*.tmp")) == []
