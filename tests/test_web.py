from __future__ import annotations

from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from tcg_arena_intake_app.app import create_app
from tcg_arena_intake_app.cache import activate_catalogs
from tcg_arena_intake_app.config import MAX_UPLOAD_BYTES
from tcg_arena_intake_app.models import (
    CardDetection,
    CatalogCache,
    CatalogManifest,
    CatalogValidationSummary,
    ImagePreview,
    OcrAnalysis,
    ScanResult,
)
from tcg_arena_intake_app.services.image_pipeline import ImagePipelineError


def _catalog(
    language: str = "en",
    *,
    declared_missing_card_count: int = 0,
) -> CatalogCache:
    return CatalogCache(
        synced_at=datetime(2026, 8, 5, tzinfo=UTC),
        language=language,
        scope="all",
        source_base_url="https://api.tcgdex.net/v2",
        series=[
            {
                "catalog_key": f"{language}:series",
                "language": language,
                "id": "series",
                "name": "Series",
                "set_ids": ["set"],
            }
        ],
        sets=[
            {
                "catalog_key": f"{language}:set",
                "language": language,
                "id": "set",
                "name": "Set",
                "series_id": "series",
                "series_name": "Series",
                "card_count_total": 1 + declared_missing_card_count,
                "card_count_official": 1,
            }
        ],
        cards=[
            {
                "catalog_key": f"{language}:set-001",
                "language": language,
                "id": "set-001",
                "local_id": "001",
                "name": "Card",
                "set_id": "set",
                "set_name": "Set",
                "series_id": "series",
                "series_name": "Series",
            }
        ],
        validation=CatalogValidationSummary(
            missing_image_count=1,
            incomplete_set_count=int(declared_missing_card_count > 0),
            declared_missing_card_count=declared_missing_card_count,
        ),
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
    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=tmp_path / "manifest.json",
    )

    with TestClient(app) as client:
        health = client.get("/api/health")
        status = client.get("/api/catalog/status")
        page = client.get("/")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert status.json()["available"] is False
    assert "No trusted catalog yet" in page.text
    assert "Shopify disabled" in page.text
    assert "Scan one Pokémon card" in page.text


def test_api_sync_activates_english_and_japanese_catalogs(tmp_path: Path) -> None:
    manifest_path = tmp_path / "catalog-manifest.json"
    captured: dict[str, object] = {}

    async def fake_sync(**kwargs: object) -> CatalogManifest:
        captured.update(kwargs)
        return activate_catalogs(
            [_catalog("en"), _catalog("ja")],
            manifest_path=manifest_path,
        )

    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=manifest_path,
        sync_function=fake_sync,
    )

    with TestClient(app) as client:
        response = client.post("/api/catalog/sync")
        page = client.get("/")

    assert response.status_code == 200
    assert response.json()["available"] is True
    assert [item["language"] for item in response.json()["languages"]] == ["en", "ja"]
    assert captured["languages"] == ("en", "ja")
    assert captured["scope"] == "all"
    assert response.json()["warning"] is None
    assert response.json()["coverage_percent"] == 100.0
    assert "EN" in page.text
    assert "JA" in page.text
    assert "Known cards" in page.text
    assert "100.0%" in page.text


def test_browser_and_api_upload_return_scan_result(tmp_path: Path, jpeg_card_bytes: bytes) -> None:
    def fake_scan(_payload: bytes, **_kwargs: object) -> ScanResult:
        return _scan_result()

    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=tmp_path / "manifest.json",
        scan_function=fake_scan,
    )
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
    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=tmp_path / "manifest.json",
    )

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

    unsafe_app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=tmp_path / "manifest.json",
        scan_function=unsafe_scan,
    )
    with TestClient(unsafe_app) as client:
        page = client.post(
            "/scan", files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")}
        )

    assert "<script>alert" not in page.text
    assert "&lt;script&gt;alert" in page.text

    def failing_scan(_payload: bytes, **_kwargs: object) -> ScanResult:
        raise ImagePipelineError("<b>invalid</b>")

    failing_app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=tmp_path / "manifest.json",
        scan_function=failing_scan,
    )
    with TestClient(failing_app) as client:
        error_page = client.post(
            "/scan", files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")}
        )

    assert error_page.status_code == 400
    assert "<b>invalid</b>" not in error_page.text
    assert "&lt;b&gt;invalid&lt;/b&gt;" in error_page.text


def test_catalog_sync_errors_are_safe_and_do_not_replace_status(tmp_path: Path) -> None:
    from tcg_arena_intake_app.services.catalog_sync import CatalogSyncError

    async def failing_sync(**_kwargs: object) -> CatalogManifest:
        raise CatalogSyncError("<b>catalog unavailable</b>")

    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=tmp_path / "manifest.json",
        sync_function=failing_sync,
    )

    with TestClient(app) as client:
        browser = client.post("/catalog/sync")
        api = client.post("/api/catalog/sync")

    assert browser.status_code == 502
    assert "<b>catalog unavailable</b>" not in browser.text
    assert "&lt;b&gt;catalog unavailable&lt;/b&gt;" in browser.text
    assert api.status_code == 502
    assert api.json()["detail"] == "<b>catalog unavailable</b>"


def test_catalog_coverage_warning_and_language_metrics_are_rendered(tmp_path: Path) -> None:
    manifest_path = tmp_path / "catalog-manifest.json"
    activate_catalogs(
        [
            _catalog("en", declared_missing_card_count=2),
            _catalog("ja", declared_missing_card_count=1),
        ],
        manifest_path=manifest_path,
    )
    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=manifest_path,
    )

    with TestClient(app) as client:
        status = client.get("/api/catalog/status")
        page = client.get("/")

    assert status.status_code == 200
    payload = status.json()
    assert payload["card_count"] == 2
    assert payload["declared_missing_card_count"] == 3
    assert payload["incomplete_set_count"] == 2
    assert payload["coverage_percent"] == 40.0

    by_language = {item["language"]: item for item in payload["languages"]}
    assert by_language["en"]["coverage_percent"] == 33.3
    assert by_language["en"]["declared_missing_card_count"] == 2
    assert by_language["ja"]["coverage_percent"] == 50.0
    assert by_language["ja"]["incomplete_set_count"] == 1

    assert "Declared missing" in page.text
    assert "Incomplete sets" in page.text
    assert "Missing reference images" in page.text
    assert "33.3%" in page.text
    assert "50.0%" in page.text
    assert "cannot be searched or automatically matched" in page.text
    assert "Those records remain searchable" not in page.text
