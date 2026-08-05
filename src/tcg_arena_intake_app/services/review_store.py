from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from uuid import uuid4

from tcg_arena_intake_app.models import (
    ReviewCandidateSnapshot,
    ReviewDecisionRequest,
    ReviewEvidence,
    ReviewRecord,
    ScanResult,
)

REVIEW_SCHEMA_VERSION = 1
REVIEW_CONTEXT_TTL_SECONDS = 10 * 60
MAX_REVIEW_CONTEXTS = 24
SQLITE_BUSY_TIMEOUT_MILLISECONDS = 5_000
REVIEW_TABLE_COLUMNS = (
    "schema_version",
    "review_id",
    "reviewed_at",
    "decision",
    "confirmed_catalog_key",
    "image_sha256",
    "filename",
    "content_type",
    "detection_json",
    "ocr_json",
    "matching_status",
    "matching_warning",
    "catalog_fingerprint",
    "candidates_json",
    "scan_processing_ms",
    "matching_processing_ms",
)


class ReviewStoreError(RuntimeError):
    """Raised when a review database cannot be initialized, read, or written."""


class ReviewConflictError(ReviewStoreError):
    """Raised when a review ID already has a different persisted decision."""


@dataclass(frozen=True)
class ReviewContext:
    review_id: str
    evidence: ReviewEvidence
    offered_catalog_keys: frozenset[str]
    artifact_ids: tuple[str, ...]
    expires_at: float


class ReviewContextStore:
    """Bounded in-memory evidence store for pending operator review decisions."""

    def __init__(
        self,
        *,
        ttl_seconds: int = REVIEW_CONTEXT_TTL_SECONDS,
        max_items: int = MAX_REVIEW_CONTEXTS,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_items = max_items
        self._items: dict[str, ReviewContext] = {}

    def cleanup(self) -> None:
        now = monotonic()
        expired = [key for key, item in self._items.items() if item.expires_at <= now]
        for key in expired:
            self._items.pop(key, None)
        while len(self._items) > self.max_items:
            oldest = min(self._items, key=lambda key: self._items[key].expires_at)
            self._items.pop(oldest, None)

    def put(self, evidence: ReviewEvidence) -> str:
        self.cleanup()
        review_id = uuid4().hex
        self._items[review_id] = ReviewContext(
            review_id=review_id,
            evidence=evidence,
            offered_catalog_keys=frozenset(
                candidate.catalog_key for candidate in evidence.candidates
            ),
            artifact_ids=(),
            expires_at=monotonic() + self.ttl_seconds,
        )
        self.cleanup()
        return review_id

    def get(self, review_id: str) -> ReviewContext | None:
        self.cleanup()
        return self._items.get(review_id)

    def attach_artifacts(self, review_id: str, artifact_ids: tuple[str, ...]) -> bool:
        self.cleanup()
        context = self._items.get(review_id)
        if context is None:
            return False
        self._items[review_id] = replace(context, artifact_ids=artifact_ids)
        return True

    def complete(self, review_id: str) -> tuple[str, ...]:
        self.cleanup()
        context = self._items.pop(review_id, None)
        return context.artifact_ids if context is not None else ()


@dataclass(frozen=True)
class ReviewPersistenceResult:
    record: ReviewRecord
    created: bool


def build_review_evidence(*, result: ScanResult, image_sha256: str) -> ReviewEvidence:
    matching = result.matching
    if matching is None or not matching.candidates:
        raise ValueError("Review evidence requires at least one matching candidate.")

    return ReviewEvidence(
        image_sha256=image_sha256,
        filename=result.filename,
        content_type=result.content_type,
        detection=result.detection,
        ocr=result.ocr,
        matching_status=matching.status,
        matching_warning=matching.warning,
        catalog_fingerprint=matching.catalog_fingerprint,
        candidates=[
            ReviewCandidateSnapshot.model_validate(candidate.model_dump())
            for candidate in matching.candidates
        ],
        scan_processing_ms=result.processing_ms,
        matching_processing_ms=matching.processing_ms,
    )


def decisions_match(record: ReviewRecord, decision: ReviewDecisionRequest) -> bool:
    return (
        record.decision == decision.decision
        and record.confirmed_catalog_key == decision.catalog_key
    )


class SQLiteReviewStore:
    """Append-only SQLite persistence for immutable operator review decisions."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def get(self, review_id: str) -> ReviewRecord | None:
        if not self.path.exists():
            return None
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM reviews WHERE review_id = ?",
                (review_id,),
            ).fetchone()
            return self._row_to_record(row) if row is not None else None
        except sqlite3.Error as error:
            raise ReviewStoreError(f"Could not read the local review database: {error}") from error
        finally:
            connection.close()

    def persist(
        self,
        *,
        context: ReviewContext,
        decision: ReviewDecisionRequest,
    ) -> ReviewPersistenceResult:
        record = ReviewRecord(
            review_id=context.review_id,
            reviewed_at=datetime.now(UTC),
            decision=decision.decision,
            confirmed_catalog_key=decision.catalog_key,
            evidence=context.evidence,
        )
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            existing_row = connection.execute(
                "SELECT * FROM reviews WHERE review_id = ?",
                (context.review_id,),
            ).fetchone()
            if existing_row is not None:
                existing = self._row_to_record(existing_row)
                if decisions_match(existing, decision):
                    connection.commit()
                    return ReviewPersistenceResult(record=existing, created=False)
                connection.rollback()
                raise ReviewConflictError(
                    "This review already has a different persisted decision."
                )

            connection.execute(
                """
                INSERT INTO reviews (
                    schema_version,
                    review_id,
                    reviewed_at,
                    decision,
                    confirmed_catalog_key,
                    image_sha256,
                    filename,
                    content_type,
                    detection_json,
                    ocr_json,
                    matching_status,
                    matching_warning,
                    catalog_fingerprint,
                    candidates_json,
                    scan_processing_ms,
                    matching_processing_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.schema_version,
                    record.review_id,
                    record.reviewed_at.isoformat(),
                    record.decision,
                    record.confirmed_catalog_key,
                    record.evidence.image_sha256,
                    record.evidence.filename,
                    record.evidence.content_type,
                    self._json(record.evidence.detection.model_dump(mode="json")),
                    self._json(record.evidence.ocr.model_dump(mode="json")),
                    record.evidence.matching_status,
                    record.evidence.matching_warning,
                    record.evidence.catalog_fingerprint,
                    self._json(
                        [
                            candidate.model_dump(mode="json")
                            for candidate in record.evidence.candidates
                        ]
                    ),
                    record.evidence.scan_processing_ms,
                    record.evidence.matching_processing_ms,
                ),
            )
            connection.commit()
            return ReviewPersistenceResult(record=record, created=True)
        except ReviewConflictError:
            raise
        except ReviewStoreError:
            connection.rollback()
            raise
        except sqlite3.Error as error:
            connection.rollback()
            raise ReviewStoreError(f"Could not write the local review database: {error}") from error
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        connection: sqlite3.Connection | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, timeout=5.0)
            connection.row_factory = sqlite3.Row
            connection.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MILLISECONDS}")
            journal_mode = connection.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            if str(journal_mode).lower() != "wal":
                raise ReviewStoreError(
                    "The local review database could not enable SQLite WAL mode."
                )
            connection.execute("PRAGMA synchronous = FULL")
            schema_version = connection.execute("PRAGMA user_version").fetchone()[0]
            if schema_version not in (0, REVIEW_SCHEMA_VERSION):
                raise ReviewStoreError(
                    "The local review database uses an unsupported schema version."
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS reviews (
                    schema_version INTEGER NOT NULL CHECK (schema_version = 1),
                    review_id TEXT PRIMARY KEY,
                    reviewed_at TEXT NOT NULL,
                    decision TEXT NOT NULL CHECK (decision IN ('correct', 'incorrect')),
                    confirmed_catalog_key TEXT,
                    image_sha256 TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    detection_json TEXT NOT NULL,
                    ocr_json TEXT NOT NULL,
                    matching_status TEXT NOT NULL,
                    matching_warning TEXT,
                    catalog_fingerprint TEXT,
                    candidates_json TEXT NOT NULL,
                    scan_processing_ms INTEGER NOT NULL CHECK (scan_processing_ms >= 0),
                    matching_processing_ms INTEGER NOT NULL
                        CHECK (matching_processing_ms >= 0),
                    CHECK (
                        (decision = 'correct' AND confirmed_catalog_key IS NOT NULL)
                        OR
                        (decision = 'incorrect' AND confirmed_catalog_key IS NULL)
                    )
                )
                """
            )
            columns = tuple(
                row["name"] for row in connection.execute("PRAGMA table_info(reviews)")
            )
            if columns != REVIEW_TABLE_COLUMNS:
                raise ReviewStoreError(
                    "The local review database has an incompatible reviews table."
                )
            if schema_version == 0:
                connection.execute(f"PRAGMA user_version = {REVIEW_SCHEMA_VERSION}")
            connection.commit()
            return connection
        except ReviewStoreError:
            if connection is not None:
                connection.close()
            raise
        except (OSError, sqlite3.Error) as error:
            if connection is not None:
                connection.close()
            raise ReviewStoreError(
                f"Could not initialize the local review database: {error}"
            ) from error

    @staticmethod
    def _json(value: object) -> str:
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ReviewRecord:
        try:
            return ReviewRecord.model_validate(
                {
                    "schema_version": row["schema_version"],
                    "review_id": row["review_id"],
                    "reviewed_at": row["reviewed_at"],
                    "decision": row["decision"],
                    "confirmed_catalog_key": row["confirmed_catalog_key"],
                    "evidence": {
                        "schema_version": row["schema_version"],
                        "image_sha256": row["image_sha256"],
                        "filename": row["filename"],
                        "content_type": row["content_type"],
                        "detection": json.loads(row["detection_json"]),
                        "ocr": json.loads(row["ocr_json"]),
                        "matching_status": row["matching_status"],
                        "matching_warning": row["matching_warning"],
                        "catalog_fingerprint": row["catalog_fingerprint"],
                        "candidates": json.loads(row["candidates_json"]),
                        "scan_processing_ms": row["scan_processing_ms"],
                        "matching_processing_ms": row["matching_processing_ms"],
                    },
                }
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ReviewStoreError(
                "The local review database contains an invalid review record."
            ) from error
