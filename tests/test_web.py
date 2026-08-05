from __future__ import annotations

import re
import threading
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from tcg_arena_intake_app.app import ScanArtifactStore, create_app
from tcg_arena_intake_app.cache import activate_catalogs
from tcg_arena_intake_app.config import MAX_UPLOAD_BYTES
from tcg_arena_intake_app.models import (
    CardDetection,
    CardMatchingResult,
    CatalogCache,
    CatalogManifest,
    CatalogValidationSummary,
    ImagePreview,
    MatchSignal,
    OcrAnalysis,
    OcrLanguagePass,
    OcrScriptEvidence,
    ScanResult,
)
from tcg_arena_intake_app.services.image_pipeline import ImagePipelineError, ProcessedScan
from tcg_arena_intake_app.services.review_store import ReviewContextStore, SQLiteReviewStore
from tcg_arena_intake_app.services.visual_matching import (
    VisualReferenceError,
    VisualReferenceMatcher,
)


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
            selected_language="en",
            language_confidence=1.0,
            card_name_hint="Pikachu ex",
            collector_numbers=["025/165"],
            identifier_hints=["025"],
            raw_text=raw_text,
            passes=[
                OcrLanguagePass(
                    catalog_language="en",
                    tesseract_language="eng",
                    orientation_degrees=0,
                    confidence=0.86,
                    language_score=1.0,
                    card_name_hint="Pikachu ex",
                    collector_numbers=["025/165"],
                    identifier_hints=["025"],
                    raw_text=raw_text,
                    script_evidence=OcrScriptEvidence(latin_count=9),
                )
            ],
        ),
        processing_ms=123,
    )


def _review_ready_app(
    tmp_path: Path,
    *,
    review_context_store: ReviewContextStore | None = None,
) -> tuple[FastAPI, Path]:
    manifest_path = tmp_path / "catalog-manifest.json"
    catalog = _catalog("en")
    catalog = catalog.model_copy(
        update={
            "sets": [
                catalog.sets[0].model_copy(
                    update={
                        "card_count_total": 165,
                        "card_count_official": 165,
                    }
                )
            ],
            "cards": [
                catalog.cards[0].model_copy(
                    update={
                        "catalog_key": "en:set-025",
                        "id": "set-025",
                        "local_id": "025",
                        "name": "Pikachu ex",
                        "image": "https://assets.tcgdex.net/en/sv/set/025",
                    }
                )
            ],
        }
    )
    activate_catalogs([catalog], manifest_path=manifest_path)

    def fake_scan(_payload: bytes, **_kwargs: object) -> ScanResult:
        return _scan_result()

    review_path = tmp_path / "reviews" / "reviews.sqlite3"
    return (
        create_app(
            cache_path=tmp_path / "legacy.json",
            manifest_path=manifest_path,
            scan_function=fake_scan,
            review_path=review_path,
            review_context_store=review_context_store,
        ),
        review_path,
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
        for _ in range(50):
            job = client.get("/api/catalog/sync")
            if job.json()["state"] == "succeeded":
                break
            sleep(0.01)
        page = client.get("/")

    assert response.status_code == 202
    assert response.json()["state"] == "queued"
    assert job.json() == {"state": "succeeded", "detail": None}
    assert captured["languages"] == ("en", "ja")
    assert captured["scope"] == "all"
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
    assert "data_url" not in api.json()["original"]
    assert "data_url" not in api.json()["corrected"]
    assert "data:image" not in api.text
    assert "/scan-artifacts/" in browser.text
    assert api.json()["matching"]["status"] == "catalog_unavailable"
    assert api.json()["review_id"] is None


def test_browser_scan_artifact_serves_preview_without_embedding_base64(
    tmp_path: Path, jpeg_card_bytes: bytes
) -> None:
    def fake_scan(_payload: bytes, **_kwargs: object) -> ScanResult:
        return _scan_result()

    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=tmp_path / "manifest.json",
        scan_function=fake_scan,
    )

    with TestClient(app) as client:
        page = client.post("/scan", files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")})
        artifact_path = page.text.split('src="/scan-artifacts/', 1)[1].split('"', 1)[0]
        artifact = client.get(f"/scan-artifacts/{artifact_path}")

    assert "data:image" not in page.text
    assert artifact.status_code == 200
    assert artifact.headers["content-type"] == "image/jpeg"
    assert artifact.headers["cache-control"] == "no-store, max-age=0"
    assert artifact.content == b"fake"


def test_scan_artifact_store_expires_and_bounds_items() -> None:
    store = ScanArtifactStore(ttl_seconds=60, max_items=2)
    first = store.put_data_url("data:image/jpeg;base64,Zmlyc3Q=", mime_type="image/jpeg")
    second = store.put_data_url("data:image/jpeg;base64,c2Vjb25k", mime_type="image/jpeg")
    third = store.put_data_url("data:image/jpeg;base64,dGhpcmQ=", mime_type="image/jpeg")

    assert store.get(first) is None
    assert store.get(second) is not None
    assert store.get(third) is not None

    expiring = ScanArtifactStore(ttl_seconds=0, max_items=2)
    artifact_id = expiring.put_data_url("data:image/jpeg;base64,ZmFrZQ==", mime_type="image/jpeg")
    assert expiring.get(artifact_id) is None


def test_scan_admission_rejects_when_concurrency_slot_is_busy(
    tmp_path: Path, jpeg_card_bytes: bytes
) -> None:
    entered = threading.Event()
    release = threading.Event()

    def blocking_scan(_payload: bytes, **_kwargs: object) -> ScanResult:
        entered.set()
        release.wait(timeout=2)
        return _scan_result()

    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=tmp_path / "manifest.json",
        scan_function=blocking_scan,
        scan_concurrency_limit=1,
        scan_admission_timeout_seconds=0.01,
    )
    upload = {"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")}

    with TestClient(app) as client:
        first_response: dict[str, object] = {}

        def run_first_scan() -> None:
            first_response["response"] = client.post("/api/scan", files=upload)

        thread = threading.Thread(target=run_first_scan)
        thread.start()
        assert entered.wait(timeout=1)
        started = monotonic()
        second = client.post("/api/scan", files=upload)
        elapsed = monotonic() - started
        release.set()
        thread.join(timeout=2)

    assert second.status_code == 503
    assert "Scanner is busy" in second.json()["detail"]
    assert elapsed < 0.5
    assert first_response["response"].status_code == 200


def test_scan_rejects_empty_unsupported_corrupt_and_oversized_uploads(
    tmp_path: Path,
) -> None:
    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=tmp_path / "manifest.json",
    )

    with TestClient(app) as client:
        empty = client.post("/api/scan", files={"image": ("empty.jpg", b"", "image/jpeg")})
        unsupported = client.post("/api/scan", files={"image": ("card.txt", b"text", "text/plain")})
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
        page = client.post("/scan", files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")})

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
        browser = client.post("/catalog/sync", follow_redirects=False)
        for _ in range(50):
            job = client.get("/api/catalog/sync")
            if job.json()["state"] == "failed":
                break
            sleep(0.01)
        api = client.post("/api/catalog/sync")

    assert browser.status_code == 303
    assert "<b>catalog unavailable</b>" not in browser.text
    assert job.json() == {"state": "failed", "detail": "<b>catalog unavailable</b>"}
    assert api.status_code == 202


def test_catalog_sync_mutations_require_local_client(tmp_path: Path) -> None:
    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=tmp_path / "manifest.json",
    )

    with TestClient(app, client=("203.0.113.1", 12345)) as client:
        browser = client.post("/catalog/sync")
        api = client.post("/api/catalog/sync")

    assert browser.status_code == 403
    assert "only available from the local app" in browser.text
    assert api.status_code == 403
    assert api.json()["detail"] == "Catalog sync is only available from the local app."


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


def test_browser_and_api_render_explainable_ranked_candidate(
    tmp_path: Path,
    jpeg_card_bytes: bytes,
) -> None:
    manifest_path = tmp_path / "catalog-manifest.json"
    catalog = _catalog("en")
    catalog = catalog.model_copy(
        update={
            "sets": [
                catalog.sets[0].model_copy(
                    update={
                        "card_count_total": 165,
                        "card_count_official": 165,
                    }
                )
            ],
            "cards": [
                catalog.cards[0].model_copy(
                    update={
                        "catalog_key": "en:set-025",
                        "id": "set-025",
                        "local_id": "025",
                        "name": "Pikachu ex",
                        "image": "https://assets.tcgdex.net/en/sv/set/025",
                    }
                )
            ],
        }
    )
    activate_catalogs([catalog], manifest_path=manifest_path)

    def fake_scan(_payload: bytes, **_kwargs: object) -> ScanResult:
        return _scan_result()

    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=manifest_path,
        scan_function=fake_scan,
    )

    with TestClient(app) as client:
        browser = client.post(
            "/scan",
            files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")},
        )
        api = client.post(
            "/api/scan",
            files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")},
        )

    assert browser.status_code == 200
    assert "Reliable candidate" in browser.text
    assert "Pikachu ex" in browser.text
    assert "Exact collector number" in browser.text
    assert "/high.png" in browser.text

    payload = api.json()
    assert payload["matching"]["status"] == "reliable"
    assert payload["matching"]["candidates"][0]["catalog_key"] == "en:set-025"
    assert payload["matching"]["candidates"][0]["reference_image_url"].endswith(
        "/high.png"
    )


def test_browser_review_actions_persist_confirmation_and_remove_previews(
    tmp_path: Path,
    jpeg_card_bytes: bytes,
) -> None:
    app, review_path = _review_ready_app(tmp_path)

    with TestClient(app) as client:
        page = client.post(
            "/scan",
            files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")},
        )
        review_match = re.search(r'action="/reviews/([0-9a-f]{32})"', page.text)
        artifact_match = re.search(r'src="(/scan-artifacts/[0-9a-f]{32})"', page.text)
        assert review_match is not None
        assert artifact_match is not None
        review_id = review_match.group(1)
        artifact_path = artifact_match.group(1)
        assert client.get(artifact_path).status_code == 200

        response = client.post(
            f"/reviews/{review_id}",
            data={"decision": "correct", "catalog_key": "en:set-025"},
            follow_redirects=False,
        )
        assert response.status_code == 303
        assert response.headers["location"] == f"/?review_saved={review_id}"
        assert client.get(artifact_path).status_code == 404

        success = client.get(response.headers["location"])
        forged_success = client.get("/?review_saved=00000000000000000000000000000000")

    assert "Correct — confirm this card" in page.text
    assert "Incorrect — none of these candidates" in page.text
    assert "Review saved." in success.text
    assert "confirmed catalog candidate was recorded locally" in success.text
    assert "/scan-artifacts/" not in success.text
    assert "Review saved." not in forged_success.text

    record = SQLiteReviewStore(review_path).get(review_id)
    assert record is not None
    assert record.decision == "correct"
    assert record.confirmed_catalog_key == "en:set-025"
    assert record.evidence.image_sha256 == sha256(jpeg_card_bytes).hexdigest()
    assert record.evidence.candidates[0].catalog_key == "en:set-025"


def test_api_review_validation_idempotency_conflict_and_incorrect_persistence(
    tmp_path: Path,
    jpeg_card_bytes: bytes,
) -> None:
    app, review_path = _review_ready_app(tmp_path)
    upload = {"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")}

    with TestClient(app) as client:
        scan = client.post("/api/scan", files=upload)
        review_id = scan.json()["review_id"]
        assert review_id is not None

        invalid = client.post(
            f"/api/reviews/{review_id}",
            json={"decision": "correct"},
        )
        unoffered = client.post(
            f"/api/reviews/{review_id}",
            json={"decision": "correct", "catalog_key": "en:not-offered"},
        )
        first = client.post(
            f"/api/reviews/{review_id}",
            json={"decision": "incorrect", "catalog_key": None},
        )
        replay = client.post(
            f"/api/reviews/{review_id}",
            json={"decision": "incorrect", "catalog_key": None},
        )
        conflict = client.post(
            f"/api/reviews/{review_id}",
            json={"decision": "correct", "catalog_key": "en:set-025"},
        )
        unknown = client.post(
            "/api/reviews/00000000000000000000000000000000",
            json={"decision": "incorrect", "catalog_key": None},
        )

    assert invalid.status_code == 400
    assert unoffered.status_code == 400
    assert "not offered" in unoffered.json()["detail"]
    assert first.status_code == 201
    assert first.json() == {
        "review_id": review_id,
        "decision": "incorrect",
        "catalog_key": None,
        "created": True,
    }
    assert replay.status_code == 200
    assert replay.json()["created"] is False
    assert conflict.status_code == 409
    assert unknown.status_code == 410

    record = SQLiteReviewStore(review_path).get(review_id)
    assert record is not None
    assert record.decision == "incorrect"
    assert record.confirmed_catalog_key is None


def test_review_context_expiry_returns_gone(
    tmp_path: Path,
    jpeg_card_bytes: bytes,
) -> None:
    app, _review_path = _review_ready_app(
        tmp_path,
        review_context_store=ReviewContextStore(ttl_seconds=0),
    )

    with TestClient(app) as client:
        scan = client.post(
            "/api/scan",
            files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")},
        )
        review_id = scan.json()["review_id"]
        response = client.post(
            f"/api/reviews/{review_id}",
            json={"decision": "incorrect", "catalog_key": None},
        )

    assert response.status_code == 410
    assert "expired or is unknown" in response.json()["detail"]


def test_review_mutations_require_local_client(
    tmp_path: Path,
    jpeg_card_bytes: bytes,
) -> None:
    app, _review_path = _review_ready_app(tmp_path)

    with TestClient(app, client=("203.0.113.1", 12345)) as client:
        scan = client.post(
            "/api/scan",
            files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")},
        )
        review_id = scan.json()["review_id"]
        api = client.post(
            f"/api/reviews/{review_id}",
            json={"decision": "incorrect", "catalog_key": None},
        )
        browser = client.post(
            f"/reviews/{review_id}",
            data={"decision": "incorrect"},
        )

    assert api.status_code == 403
    assert api.json()["detail"] == "Review decisions are only available from the local app."
    assert browser.status_code == 403
    assert "only available from the local app" in browser.text


def test_processed_scan_runs_visual_enrichment_and_keeps_pixels_private(
    tmp_path: Path,
    jpeg_card_bytes: bytes,
) -> None:
    manifest_path = tmp_path / "catalog-manifest.json"
    catalog = _catalog("en")
    catalog = catalog.model_copy(
        update={
            "sets": [
                catalog.sets[0].model_copy(
                    update={"card_count_total": 165, "card_count_official": 165}
                )
            ],
            "cards": [
                catalog.cards[0].model_copy(
                    update={
                        "catalog_key": "en:set-025",
                        "id": "set-025",
                        "local_id": "025",
                        "name": "Pikachu ex",
                        "image": "https://assets.tcgdex.net/en/sv/set/025",
                    }
                )
            ],
        }
    )
    activate_catalogs([catalog], manifest_path=manifest_path)
    corrected_pixels = np.full((620, 440, 3), 127, dtype=np.uint8)
    captured: dict[str, object] = {}

    def fake_scan(_payload: bytes, **_kwargs: object) -> ProcessedScan:
        return ProcessedScan(
            result=_scan_result(),
            corrected_image=corrected_pixels,
        )

    def fake_visual_match(
        image: np.ndarray,
        detection: CardDetection,
        matching: CardMatchingResult,
    ) -> CardMatchingResult:
        captured["same_pixels"] = image is corrected_pixels
        captured["detection"] = detection
        sleep(0.02)
        candidate = matching.candidates[0]
        candidate = candidate.model_copy(
            update={
                "signals": [
                    *candidate.signals,
                    MatchSignal(
                        code="visual_reference_similarity",
                        label="Visual reference similarity 91%",
                        contribution=0.06,
                    ),
                ],
                "evidence_score": min(candidate.evidence_score + 0.06, 1.0),
            }
        )
        return matching.model_copy(update={"candidates": [candidate]})

    review_path = tmp_path / "reviews.sqlite3"
    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=manifest_path,
        scan_function=fake_scan,
        visual_match_function=fake_visual_match,
        review_path=review_path,
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/scan",
            files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")},
        )
        payload = response.json()
        review = client.post(
            f"/api/reviews/{payload['review_id']}",
            json={"decision": "correct", "catalog_key": "en:set-025"},
        )

    assert response.status_code == 200
    assert captured["same_pixels"] is True
    assert captured["detection"] == _scan_result().detection
    assert payload["matching"]["processing_ms"] >= 15
    assert payload["matching"]["candidates"][0]["signals"][-1]["code"] == (
        "visual_reference_similarity"
    )
    assert "corrected_image" not in payload
    assert "corrected_image" not in response.text
    assert review.status_code == 201

    record = SQLiteReviewStore(review_path).get(payload["review_id"])
    assert record is not None
    assert record.evidence.candidates[0].signals[-1].code == "visual_reference_similarity"


def test_legacy_injected_scan_result_skips_visual_enrichment(
    tmp_path: Path,
    jpeg_card_bytes: bytes,
) -> None:
    manifest_path = tmp_path / "catalog-manifest.json"
    catalog = _catalog("en")
    catalog = catalog.model_copy(
        update={
            "sets": [
                catalog.sets[0].model_copy(
                    update={"card_count_total": 165, "card_count_official": 165}
                )
            ],
            "cards": [
                catalog.cards[0].model_copy(
                    update={
                        "catalog_key": "en:set-025",
                        "id": "set-025",
                        "local_id": "025",
                        "name": "Pikachu ex",
                    }
                )
            ],
        }
    )
    activate_catalogs([catalog], manifest_path=manifest_path)
    visual_calls = 0

    def fake_scan(_payload: bytes, **_kwargs: object) -> ScanResult:
        return _scan_result()

    def count_visual_calls(
        _image: np.ndarray,
        _detection: CardDetection,
        matching: CardMatchingResult,
    ) -> CardMatchingResult:
        nonlocal visual_calls
        visual_calls += 1
        return matching

    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=manifest_path,
        scan_function=fake_scan,
        visual_match_function=count_visual_calls,
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/scan",
            files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")},
        )

    assert response.status_code == 200
    assert response.json()["matching"]["status"] == "reliable"
    assert visual_calls == 0


def test_visual_reference_failure_falls_back_to_metadata_matching(
    tmp_path: Path,
    jpeg_card_bytes: bytes,
) -> None:
    manifest_path = tmp_path / "catalog-manifest.json"
    catalog = _catalog("en")
    catalog = catalog.model_copy(
        update={
            "sets": [
                catalog.sets[0].model_copy(
                    update={"card_count_total": 165, "card_count_official": 165}
                )
            ],
            "cards": [
                catalog.cards[0].model_copy(
                    update={
                        "catalog_key": "en:set-025",
                        "id": "set-025",
                        "local_id": "025",
                        "name": "Pikachu ex",
                        "image": "https://assets.tcgdex.net/en/sv/set/025",
                    }
                )
            ],
        }
    )
    activate_catalogs([catalog], manifest_path=manifest_path)

    def fake_scan(_payload: bytes, **_kwargs: object) -> ProcessedScan:
        return ProcessedScan(
            result=_scan_result(),
            corrected_image=np.full((620, 440, 3), 127, dtype=np.uint8),
        )

    def fail_fetch(_url: str) -> np.ndarray:
        raise VisualReferenceError("offline")

    app = create_app(
        cache_path=tmp_path / "legacy.json",
        manifest_path=manifest_path,
        scan_function=fake_scan,
        visual_match_function=VisualReferenceMatcher(fetcher=fail_fetch).enrich,
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/scan",
            files={"image": ("card.jpg", jpeg_card_bytes, "image/jpeg")},
        )

    payload = response.json()
    assert response.status_code == 200
    assert payload["matching"]["status"] == "reliable"
    assert payload["matching"]["candidates"][0]["warnings"] == [
        "Visual reference unavailable: offline"
    ]
