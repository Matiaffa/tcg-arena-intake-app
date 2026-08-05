from __future__ import annotations

from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from tcg_arena_intake_app.app import create_app
from tcg_arena_intake_app.cache import write_catalog_atomic
from tcg_arena_intake_app.config import MAX_UPLOAD_BYTES
from tcg_arena_intake_app.models import (
    CardDetection,
    CatalogCache,
    ImagePreview,
    OcrAnalysis,
    ScanResult,
)
from tcg_arena_intake_app.services.image_pipeline import ImagePipelineError


def _catalog() -> CatalogCache:
    return CatalogCache(
        schema_version=1,
        synced_at=datetime(2026, 8, 5, tzinfo=UTC),
        language="en",
        supported_series=[],
        sets=[],
        cards=[],
    )


def _scan_result(*, raw_text: str = "Pikachu ex\n025/165") -> ScanResult:
    preview = ImagePreview(
        mime_type="image/jpeg",
        data_url="data:image/jpeg;base64,ZmFrZQ==",
        width=440,
        height=620,
    )
    return ScanResult(
        filename="card.jpg",
        content_type="image/jpeg",
        original=preview,
        corrected=preview,
        detection=CardDetection(
            detected=True,
            confidence=0.91,
            rotation_degrees=0,
            method="perspective",
        ),
        ocr=OcrAnalysis(
            orientation_degrees=0,
            confidence=0.86,
            card_name_hint="Pikachu ex",
            collector_numbers=["025/165"],
            raw_text=raw_text,
        ),
        processing_ms=123,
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
    assert "Scan one Pokémon card" in page.text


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


def test_browser_and_api_upload_return_scan_result(tmp_path: Path, jpeg_card_bytes: bytes) -> None:
    def fake_scan(_payload: bytes, **_kwargs: object) -> ScanResult:
        return _scan_result()

    app = create_app(cache_path=tmp_path / "catalog.json", scan_function=fake_scan)
    upload = {"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")}

    with TestClient(app) as client:
        browser = client.post("/scan", files=upload)
        api = client.post("/api/scan", files=upload)

    assert browser.status_code == 200
    assert "Pikachu ex" in browser.text
    assert "025/165" in browser.text
    assert "Corrected card" in browser.text
    assert api.status_code == 200
    assert api.json()["ocr"]["collector_numbers"] == ["025/165"]


def test_scan_rejects_empty_unsupported_corrupt_and_oversized_uploads(
    tmp_path: Path,
) -> None:
    app = create_app(cache_path=tmp_path / "catalog.json")

    with TestClient(app) as client:
        empty = client.post("/api/scan", files={"image": ("empty.jpg", b"", "image/jpeg")})
        unsupported = client.post(
            "/api/scan", files={"image": ("card.txt", b"text", "text/plain")}
        )
        gif_payload = BytesIO()
        Image.new("RGB", (8, 8), "white").save(gif_payload, format="GIF")
        unsupported_format = client.post(
            "/api/scan",
            files={"image": ("card.gif", gif_payload.getvalue(), "application/octet-stream")},
        )
        corrupt = client.post(
            "/api/scan", files={"image": ("card.jpg", b"not-a-jpeg", "image/jpeg")}
        )
        oversized = client.post(
            "/api/scan",
            files={"image": ("huge.jpg", b"x" * (MAX_UPLOAD_BYTES + 1), "image/jpeg")},
        )

    assert empty.status_code == 400
    assert unsupported.status_code == 415
    assert unsupported_format.status_code == 415
    assert corrupt.status_code == 400
    assert oversized.status_code == 413


def test_browser_escapes_ocr_and_error_text(tmp_path: Path, jpeg_card_bytes: bytes) -> None:
    def unsafe_scan(_payload: bytes, **_kwargs: object) -> ScanResult:
        return _scan_result(raw_text="<script>alert('ocr')</script>")

    unsafe_app = create_app(cache_path=tmp_path / "catalog.json", scan_function=unsafe_scan)
    with TestClient(unsafe_app) as client:
        page = client.post(
            "/scan", files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")}
        )

    assert "<script>alert" not in page.text
    assert "&lt;script&gt;alert" in page.text

    def failing_scan(_payload: bytes, **_kwargs: object) -> ScanResult:
        raise ImagePipelineError("<b>invalid</b>")

    failing_app = create_app(cache_path=tmp_path / "catalog.json", scan_function=failing_scan)
    with TestClient(failing_app) as client:
        error_page = client.post(
            "/scan", files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")}
        )

    assert error_page.status_code == 400
    assert "<b>invalid</b>" not in error_page.text
    assert "&lt;b&gt;invalid&lt;/b&gt;" in error_page.text
