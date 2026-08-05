from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from tcg_arena_intake_app.models import (
    CardDetection,
    MatchSignal,
    OcrAnalysis,
    ReviewCandidateSnapshot,
    ReviewDecisionRequest,
    ReviewEvidence,
)
from tcg_arena_intake_app.services.review_store import (
    REVIEW_SCHEMA_VERSION,
    ReviewConflictError,
    ReviewContextStore,
    ReviewStoreError,
    SQLiteReviewStore,
)


def _evidence() -> ReviewEvidence:
    return ReviewEvidence(
        image_sha256="a" * 64,
        filename="card.jpg",
        content_type="image/jpeg",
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
            raw_text="Pikachu ex\n025/165",
        ),
        matching_status="reliable",
        catalog_fingerprint="catalog-sha256",
        candidates=[
            ReviewCandidateSnapshot(
                rank=1,
                catalog_key="en:set-025",
                language="en",
                card_id="set-025",
                local_id="025",
                name="Pikachu ex",
                set_id="set",
                set_name="Set",
                series_id="series",
                series_name="Series",
                collector_number="025/165",
                reference_image_url="https://assets.tcgdex.net/en/sv/set/025/high.png",
                evidence_score=0.98,
                name_similarity=100.0,
                identifier_matched=True,
                signals=[
                    MatchSignal(
                        code="collector_ratio",
                        label="Exact collector number",
                        contribution=0.68,
                    ),
                    MatchSignal(
                        code="visual_reference_similarity",
                        label="Visual reference similarity 84%",
                        contribution=0.06,
                    ),
                ],
                warnings=["Visual reference used a lower-resolution catalog asset."],
            )
        ],
        scan_processing_ms=123,
        matching_processing_ms=4,
    )


def test_review_context_store_expires_bounds_and_tracks_artifacts() -> None:
    store = ReviewContextStore(ttl_seconds=60, max_items=2)
    first = store.put(_evidence())
    second = store.put(_evidence())
    third = store.put(_evidence())

    assert store.get(first) is None
    assert store.get(second) is not None
    assert store.get(third) is not None
    assert store.attach_artifacts(second, ("original", "corrected")) is True
    assert store.complete(second) == ("original", "corrected")
    assert store.get(second) is None

    expiring = ReviewContextStore(ttl_seconds=0, max_items=2)
    review_id = expiring.put(_evidence())
    assert expiring.get(review_id) is None
    assert expiring.attach_artifacts(review_id, ("preview",)) is False


def test_sqlite_review_store_persists_and_round_trips_complete_evidence(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "reviews" / "reviews.sqlite3"
    contexts = ReviewContextStore()
    review_id = contexts.put(_evidence())
    context = contexts.get(review_id)
    assert context is not None
    store = SQLiteReviewStore(database_path)

    result = store.persist(
        context=context,
        decision=ReviewDecisionRequest(
            decision="correct",
            catalog_key="en:set-025",
        ),
    )
    loaded = store.get(review_id)

    assert result.created is True
    assert loaded == result.record
    assert loaded is not None
    assert loaded.schema_version == REVIEW_SCHEMA_VERSION
    assert loaded.confirmed_catalog_key == "en:set-025"
    assert loaded.evidence.ocr.raw_text == "Pikachu ex\n025/165"
    assert [signal.code for signal in loaded.evidence.candidates[0].signals] == [
        "collector_ratio",
        "visual_reference_similarity",
    ]
    assert loaded.evidence.candidates[0].warnings == [
        "Visual reference used a lower-resolution catalog asset."
    ]

    with sqlite3.connect(database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == REVIEW_SCHEMA_VERSION
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        row = connection.execute(
            "SELECT decision, image_sha256, matching_status FROM reviews"
        ).fetchone()
    assert row == ("correct", "a" * 64, "reliable")


def test_sqlite_review_store_is_idempotent_and_rejects_conflicting_replays(
    tmp_path: Path,
) -> None:
    contexts = ReviewContextStore()
    review_id = contexts.put(_evidence())
    context = contexts.get(review_id)
    assert context is not None
    store = SQLiteReviewStore(tmp_path / "reviews.sqlite3")
    correct = ReviewDecisionRequest(decision="correct", catalog_key="en:set-025")

    first = store.persist(context=context, decision=correct)
    replay = store.persist(context=context, decision=correct)

    assert first.created is True
    assert replay.created is False
    assert replay.record == first.record

    with pytest.raises(ReviewConflictError, match="different persisted decision"):
        store.persist(
            context=context,
            decision=ReviewDecisionRequest(decision="incorrect"),
        )


def test_review_database_schema_cannot_store_uploaded_images_or_preview_urls(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "reviews.sqlite3"
    contexts = ReviewContextStore()
    review_id = contexts.put(_evidence())
    context = contexts.get(review_id)
    assert context is not None
    store = SQLiteReviewStore(database_path)
    store.persist(
        context=context,
        decision=ReviewDecisionRequest(decision="incorrect"),
    )

    with sqlite3.connect(database_path) as connection:
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(reviews)").fetchall()
        }
    database_bytes = database_path.read_bytes()

    assert "payload" not in columns
    assert "data_url" not in columns
    assert "artifact_url" not in columns
    assert b"data:image" not in database_bytes
    assert b"/scan-artifacts/" not in database_bytes


def test_review_store_missing_database_read_has_no_side_effect(tmp_path: Path) -> None:
    database_path = tmp_path / "reviews" / "reviews.sqlite3"
    store = SQLiteReviewStore(database_path)

    assert store.get("0" * 32) is None
    assert database_path.exists() is False


def test_review_store_rejects_incompatible_existing_schema(tmp_path: Path) -> None:
    database_path = tmp_path / "reviews.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute("CREATE TABLE reviews (unexpected TEXT)")

    store = SQLiteReviewStore(database_path)
    with pytest.raises(ReviewStoreError, match="incompatible reviews table"):
        store.get("0" * 32)


def test_review_store_rejects_corrupt_persisted_record(tmp_path: Path) -> None:
    database_path = tmp_path / "reviews.sqlite3"
    contexts = ReviewContextStore()
    review_id = contexts.put(_evidence())
    context = contexts.get(review_id)
    assert context is not None
    store = SQLiteReviewStore(database_path)
    store.persist(
        context=context,
        decision=ReviewDecisionRequest(decision="incorrect"),
    )
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "UPDATE reviews SET candidates_json = ? WHERE review_id = ?",
            ("not-json", review_id),
        )

    with pytest.raises(ReviewStoreError, match="invalid review record"):
        store.get(review_id)
