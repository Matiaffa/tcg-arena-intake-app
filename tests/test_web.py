from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from tcg_arena_intake_app.app import create_app
from tcg_arena_intake_app.cache import write_catalog_atomic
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


def test_health_and_empty_catalog_status(tmp_path: Path) -> None:
    app = create_app(cache_path=tmp_path / "catalog.json")

    with TestClient(app) as client:
        health = client.get("/api/health")
        status = client.get("/api/catalog/status")
        page = client.get("/")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert status.json()["available"] is False
    assert "No local catalog yet" in page.text
    assert "Shopify disabled" in page.text


def test_api_sync_writes_cache_and_returns_status(tmp_path: Path) -> None:
    cache_path = tmp_path / "catalog.json"

    async def fake_sync(*, destination: Path) -> CatalogCache:
        catalog = _catalog()
        write_catalog_atomic(catalog, destination)
        return catalog

    app = create_app(cache_path=cache_path, sync_function=fake_sync)

    with TestClient(app) as client:
        response = client.post("/api/catalog/sync")

    assert response.status_code == 200
    assert response.json()["available"] is True
    assert cache_path.exists()
