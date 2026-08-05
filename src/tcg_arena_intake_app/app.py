from __future__ import annotations

import asyncio
import base64
import binascii
import fcntl
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from hashlib import sha256
from json import JSONDecodeError
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from tcg_arena_intake_app.cache import CatalogCacheError, catalog_status
from tcg_arena_intake_app.config import (
    ALLOWED_IMAGE_MIME_TYPES,
    APP_NAME,
    APP_VERSION,
    ENABLED_CATALOG_LANGUAGES,
    MAX_UPLOAD_BYTES,
    SCAN_ADMISSION_TIMEOUT_SECONDS,
    SCAN_CONCURRENCY_LIMIT,
    catalog_manifest_path,
    legacy_catalog_cache_path,
    review_database_path,
)
from tcg_arena_intake_app.models import (
    CardDetection,
    CardMatchingResult,
    CatalogManifest,
    OcrAnalysis,
    ReviewDecisionRequest,
    ReviewRecord,
    ScanResult,
)
from tcg_arena_intake_app.services.card_matching import match_ocr_to_catalog
from tcg_arena_intake_app.services.catalog_index import (
    CatalogIndex,
    CatalogIndexStore,
    CatalogIndexUnavailable,
)
from tcg_arena_intake_app.services.catalog_sync import CatalogSyncError, synchronize_catalogs
from tcg_arena_intake_app.services.image_pipeline import (
    ImagePipelineError,
    ProcessedScan,
    process_card_image_with_pixels,
)
from tcg_arena_intake_app.services.review_store import (
    ReviewConflictError,
    ReviewContextStore,
    ReviewPersistenceResult,
    ReviewStoreError,
    SQLiteReviewStore,
    build_review_evidence,
    decisions_match,
)
from tcg_arena_intake_app.services.visual_matching import VisualReferenceMatcher
from tcg_arena_intake_app.tcgdex import TCGdexError

PACKAGE_DIR = Path(__file__).resolve().parent
SyncFunction = Callable[..., Awaitable[CatalogManifest]]
ScanFunction = Callable[..., ScanResult | ProcessedScan]
MatchFunction = Callable[[OcrAnalysis, CatalogIndex], CardMatchingResult]
VisualMatchFunction = Callable[
    [np.ndarray, CardDetection, CardMatchingResult], CardMatchingResult
]
MAX_MULTIPART_OVERHEAD = 128 * 1024
SCAN_ARTIFACT_TTL_SECONDS = 10 * 60
MAX_SCAN_ARTIFACTS = 24
LOCAL_CLIENT_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}
REVIEW_SUCCESS_MESSAGES = {
    "correct": "The confirmed catalog candidate was recorded locally.",
    "incorrect": "The rejected candidate set was recorded locally.",
}


class UploadValidationError(ValueError):
    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class ScanAdmissionError(RuntimeError):
    def __init__(self, message: str, *, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


class ReviewRequestError(RuntimeError):
    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class InMemoryUpload:
    filename: str
    content_type: str
    payload: bytes


@dataclass(frozen=True)
class ScanArtifact:
    payload: bytes
    mime_type: str
    expires_at: float


class ScanArtifactStore:
    """Small request-scoped preview cache for browser scan results."""

    def __init__(
        self,
        *,
        ttl_seconds: int = SCAN_ARTIFACT_TTL_SECONDS,
        max_items: int = MAX_SCAN_ARTIFACTS,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_items = max_items
        self._items: dict[str, ScanArtifact] = {}

    def cleanup(self) -> None:
        now = monotonic()
        expired = [key for key, item in self._items.items() if item.expires_at <= now]
        for key in expired:
            self._items.pop(key, None)
        while len(self._items) > self.max_items:
            oldest = min(self._items, key=lambda key: self._items[key].expires_at)
            self._items.pop(oldest, None)

    def put_data_url(self, data_url: str, *, mime_type: str) -> str:
        self.cleanup()
        prefix = f"data:{mime_type};base64,"
        if not data_url.startswith(prefix):
            raise UploadValidationError("The scan preview could not be prepared.", status_code=500)
        artifact_id = uuid4().hex
        try:
            payload = base64.b64decode(data_url.removeprefix(prefix), validate=True)
        except (ValueError, binascii.Error) as error:
            raise UploadValidationError(
                "The scan preview could not be prepared.", status_code=500
            ) from error
        self._items[artifact_id] = ScanArtifact(
            payload=payload, mime_type=mime_type, expires_at=monotonic() + self.ttl_seconds
        )
        self.cleanup()
        return artifact_id

    def get(self, artifact_id: str) -> ScanArtifact | None:
        self.cleanup()
        return self._items.get(artifact_id)

    def delete_many(self, artifact_ids: tuple[str, ...]) -> None:
        for artifact_id in artifact_ids:
            self._items.pop(artifact_id, None)


@dataclass(frozen=True)
class CatalogSyncJobState:
    state: str = "idle"
    detail: str | None = None

    def model_dump(self) -> dict[str, str | None]:
        return {"state": self.state, "detail": self.detail}


class CatalogSyncJobManager:
    def __init__(self, *, lock_path: Path, sync_function: SyncFunction) -> None:
        self._lock_path = lock_path
        self._sync_function = sync_function
        self._state = CatalogSyncJobState()
        self._state_lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None

    async def status(self) -> CatalogSyncJobState:
        async with self._state_lock:
            return self._state

    async def start(self, **sync_kwargs: object) -> CatalogSyncJobState:
        async with self._state_lock:
            if self._task is not None and not self._task.done():
                return CatalogSyncJobState(state="running", detail=self._state.detail)
            self._state = CatalogSyncJobState(state="queued")
            self._task = asyncio.create_task(self._run(sync_kwargs))
            return self._state

    async def _run(self, sync_kwargs: dict[str, object]) -> None:
        try:
            await self._set_state("running", None)
            await asyncio.to_thread(self._run_with_file_lock, sync_kwargs)
        except (CatalogSyncError, TCGdexError, CatalogCacheError) as error:
            await self._set_state("failed", str(error))
        except Exception as error:  # noqa: BLE001 - background failures must remain observable.
            await self._set_state("failed", f"Unexpected catalog sync failure: {error}")
        else:
            await self._set_state("succeeded", None)

    def _run_with_file_lock(self, sync_kwargs: dict[str, object]) -> None:
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock_path.open("w") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                asyncio.run(self._sync_function(**sync_kwargs))
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    async def _set_state(self, state: str, detail: str | None) -> None:
        async with self._state_lock:
            self._state = CatalogSyncJobState(state=state, detail=detail)


def _is_local_request(request: Request) -> bool:
    return request.client is None or request.client.host in LOCAL_CLIENT_HOSTS


def _validate_review_decision(payload: object) -> ReviewDecisionRequest:
    try:
        return ReviewDecisionRequest.model_validate(payload)
    except ValidationError as error:
        raise ReviewRequestError(
            "Submit a valid Correct or Incorrect review decision.", status_code=400
        ) from error


async def _read_review_json(request: Request) -> ReviewDecisionRequest:
    try:
        payload = await request.json()
    except (JSONDecodeError, UnicodeDecodeError) as error:
        raise ReviewRequestError("Submit a valid JSON review decision.", status_code=400) from error
    return _validate_review_decision(payload)


async def _read_review_form(request: Request) -> ReviewDecisionRequest:
    form = await request.form()
    return _validate_review_decision(
        {
            "decision": form.get("decision"),
            "catalog_key": form.get("catalog_key"),
        }
    )


async def _read_request_body(request: Request) -> bytes:
    maximum_body_size = MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            parsed_content_length = int(content_length)
        except ValueError as error:
            raise UploadValidationError(
                "The request contained an invalid content length."
            ) from error
        if parsed_content_length > maximum_body_size:
            raise UploadValidationError(
                "The uploaded image exceeds the 15 MiB limit.", status_code=413
            )

    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > maximum_body_size:
            raise UploadValidationError(
                "The uploaded image exceeds the 15 MiB limit.", status_code=413
            )
    return bytes(body)


async def _read_single_image_upload(request: Request) -> InMemoryUpload:
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        raise UploadValidationError("Submit one image using multipart form data.", status_code=415)

    body = await _read_request_body(request)
    if not body:
        raise UploadValidationError("Choose a card image before scanning.")

    try:
        envelope = (
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
        )
        message = BytesParser(policy=policy.default).parsebytes(envelope)
    except (UnicodeEncodeError, ValueError) as error:
        raise UploadValidationError("The multipart upload could not be parsed.") from error

    matching_parts = [
        part
        for part in message.iter_parts()
        if part.get_param("name", header="content-disposition") == "image"
    ]
    if len(matching_parts) != 1:
        raise UploadValidationError("Upload exactly one card image.")

    part = matching_parts[0]
    payload = part.get_payload(decode=True) or b""
    if not payload:
        raise UploadValidationError("The selected image is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise UploadValidationError("The uploaded image exceeds the 15 MiB limit.", status_code=413)

    part_content_type = part.get_content_type().lower()
    if (
        part_content_type not in ALLOWED_IMAGE_MIME_TYPES
        and part_content_type != "application/octet-stream"
    ):
        raise UploadValidationError(
            "Unsupported image type. Upload a JPEG, PNG, or WebP image.", status_code=415
        )

    return InMemoryUpload(
        filename=part.get_filename() or "uploaded-card",
        content_type=part_content_type,
        payload=payload,
    )


def create_app(
    *,
    cache_path: Path | None = None,
    manifest_path: Path | None = None,
    sync_function: SyncFunction = synchronize_catalogs,
    scan_function: ScanFunction = process_card_image_with_pixels,
    scan_concurrency_limit: int = SCAN_CONCURRENCY_LIMIT,
    scan_admission_timeout_seconds: float = SCAN_ADMISSION_TIMEOUT_SECONDS,
    match_function: MatchFunction = match_ocr_to_catalog,
    visual_match_function: VisualMatchFunction | None = None,
    catalog_index_store: CatalogIndexStore | None = None,
    review_path: Path | None = None,
    review_context_store: ReviewContextStore | None = None,
    review_store: SQLiteReviewStore | None = None,
) -> FastAPI:
    app = FastAPI(title=APP_NAME, version=APP_VERSION)
    resolved_legacy_path = cache_path or legacy_catalog_cache_path()
    resolved_manifest_path = manifest_path or catalog_manifest_path()
    resolved_review_path = review_path or review_database_path()
    templates = Jinja2Templates(directory=PACKAGE_DIR / "templates")
    index_store = catalog_index_store or CatalogIndexStore(resolved_manifest_path)

    async def sync_and_invalidate(**sync_kwargs: object) -> CatalogManifest:
        manifest = await sync_function(**sync_kwargs)
        index_store.invalidate()
        return manifest

    sync_jobs = CatalogSyncJobManager(
        lock_path=resolved_manifest_path.with_suffix(resolved_manifest_path.suffix + ".lock"),
        sync_function=sync_and_invalidate,
    )
    scan_slots = asyncio.Semaphore(max(1, scan_concurrency_limit))
    artifacts = ScanArtifactStore()
    review_contexts = review_context_store or ReviewContextStore()
    reviews = review_store or SQLiteReviewStore(resolved_review_path)
    visual_match = visual_match_function or VisualReferenceMatcher().enrich

    app.mount("/static", StaticFiles(directory=PACKAGE_DIR / "static"), name="static")

    async def start_sync_job() -> CatalogSyncJobState:
        return await sync_jobs.start(
            languages=ENABLED_CATALOG_LANGUAGES,
            scope="all",
            manifest_path=resolved_manifest_path,
        )

    def render_home(
        request: Request,
        *,
        scan: ScanResult | None = None,
        error: str | None = None,
        catalog_error: str | None = None,
        review_saved: str | None = None,
        review_error: str | None = None,
        status_code: int = 200,
    ) -> Response:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "app_name": APP_NAME,
                "app_version": APP_VERSION,
                "status": catalog_status(
                    resolved_manifest_path,
                    legacy_path=resolved_legacy_path,
                ),
                "scan": scan,
                "error": error,
                "catalog_error": catalog_error,
                "review_saved": review_saved,
                "review_error": review_error,
                "max_upload_mib": MAX_UPLOAD_BYTES // (1024 * 1024),
            },
            status_code=status_code,
        )

    async def run_scan(request: Request) -> ScanResult:
        try:
            await asyncio.wait_for(
                scan_slots.acquire(),
                timeout=max(0.001, scan_admission_timeout_seconds),
            )
        except TimeoutError as error:
            raise ScanAdmissionError(
                "Scanner is busy. Please retry when the current scan finishes."
            ) from error

        try:
            upload = await _read_single_image_upload(request)
            scan_output = await asyncio.to_thread(
                scan_function,
                upload.payload,
                filename=upload.filename,
                declared_content_type=upload.content_type,
            )
            if isinstance(scan_output, ProcessedScan):
                result = scan_output.result
                corrected_image = scan_output.corrected_image
            else:
                result = scan_output
                corrected_image = None

            matching_started = time.perf_counter()
            try:
                index = await asyncio.to_thread(index_store.get)
                matching = await asyncio.to_thread(match_function, result.ocr, index)
                if corrected_image is not None and matching.candidates:
                    matching = await asyncio.to_thread(
                        visual_match,
                        corrected_image,
                        result.detection,
                        matching,
                    )
            except CatalogIndexUnavailable as error:
                matching = CardMatchingResult(
                    status="catalog_unavailable",
                    warning=str(error),
                )
            matching = matching.model_copy(
                update={
                    "processing_ms": max(
                        0,
                        round((time.perf_counter() - matching_started) * 1000),
                    )
                }
            )
            result = result.model_copy(update={"matching": matching})
            if matching.candidates:
                evidence = build_review_evidence(
                    result=result,
                    image_sha256=sha256(upload.payload).hexdigest(),
                )
                result = result.model_copy(update={"review_id": review_contexts.put(evidence)})
            return result
        finally:
            scan_slots.release()

    def attach_browser_artifacts(result: ScanResult) -> ScanResult:
        data = result.model_dump()
        artifact_ids: list[str] = []
        try:
            for key in ("original", "corrected"):
                preview = data[key]
                data_url = preview.pop("data_url")
                if not data_url:
                    raise UploadValidationError(
                        "The scan preview could not be prepared.", status_code=500
                    )
                artifact_id = artifacts.put_data_url(data_url, mime_type=preview["mime_type"])
                artifact_ids.append(artifact_id)
                preview["artifact_url"] = f"/scan-artifacts/{artifact_id}"
        except UploadValidationError:
            artifacts.delete_many(tuple(artifact_ids))
            raise

        if result.review_id:
            review_contexts.attach_artifacts(result.review_id, tuple(artifact_ids))
        return ScanResult.model_validate(data)

    def scan_metadata(result: ScanResult) -> dict[str, object]:
        return result.model_dump(
            mode="json", exclude={"original": {"data_url"}, "corrected": {"data_url"}}
        )

    def discard_review_context(review_id: str) -> None:
        artifacts.delete_many(review_contexts.complete(review_id))

    async def persist_review(
        review_id: str,
        decision: ReviewDecisionRequest,
    ) -> ReviewPersistenceResult:
        try:
            existing = await asyncio.to_thread(reviews.get, review_id)
        except ReviewStoreError as error:
            raise ReviewRequestError(str(error), status_code=500) from error

        if existing is not None:
            if not decisions_match(existing, decision):
                raise ReviewRequestError(
                    "This review already has a different saved decision.", status_code=409
                )
            discard_review_context(review_id)
            return ReviewPersistenceResult(record=existing, created=False)

        context = review_contexts.get(review_id)
        if context is None:
            raise ReviewRequestError(
                "This review has expired or is unknown. Scan the card again.", status_code=410
            )
        if (
            decision.decision == "correct"
            and decision.catalog_key not in context.offered_catalog_keys
        ):
            raise ReviewRequestError(
                "The selected catalog candidate was not offered for this review.",
                status_code=400,
            )

        try:
            result = await asyncio.to_thread(
                reviews.persist,
                context=context,
                decision=decision,
            )
        except ReviewConflictError as error:
            raise ReviewRequestError(str(error), status_code=409) from error
        except ReviewStoreError as error:
            raise ReviewRequestError(str(error), status_code=500) from error

        discard_review_context(review_id)
        return result

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request) -> Response:
        review_saved: str | None = None
        saved_review_id = request.query_params.get("review_saved", "")
        if (
            len(saved_review_id) == 32
            and saved_review_id.isascii()
            and all(character in "0123456789abcdef" for character in saved_review_id)
        ):
            try:
                saved_record = await asyncio.to_thread(reviews.get, saved_review_id)
            except ReviewStoreError as error:
                return render_home(
                    request,
                    review_error=str(error),
                    status_code=500,
                )
            if saved_record is not None:
                review_saved = REVIEW_SUCCESS_MESSAGES[saved_record.decision]
        return render_home(request, review_saved=review_saved)

    @app.post("/scan", response_class=HTMLResponse)
    async def scan_from_browser(request: Request) -> Response:
        try:
            result = attach_browser_artifacts(await run_scan(request))
        except (UploadValidationError, ImagePipelineError, ScanAdmissionError) as error:
            return render_home(
                request,
                error=str(error),
                status_code=error.status_code,
            )
        return render_home(request, scan=result)

    @app.post("/reviews/{review_id}", response_class=HTMLResponse)
    async def review_from_browser(review_id: str, request: Request) -> Response:
        if not _is_local_request(request):
            return render_home(
                request,
                review_error="Review decisions are only available from the local app.",
                status_code=403,
            )
        try:
            decision = await _read_review_form(request)
            await persist_review(review_id, decision)
        except ReviewRequestError as error:
            return render_home(
                request,
                review_error=str(error),
                status_code=error.status_code,
            )
        return RedirectResponse(
            url=f"/?review_saved={review_id}",
            status_code=303,
        )

    @app.get("/scan-artifacts/{artifact_id}")
    async def scan_artifact(artifact_id: str) -> Response:
        artifact = artifacts.get(artifact_id)
        if artifact is None:
            return Response(status_code=404)
        return Response(
            artifact.payload,
            media_type=artifact.mime_type,
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    @app.post("/catalog/sync")
    async def sync_from_browser(request: Request) -> Response:
        if not _is_local_request(request):
            return render_home(
                request,
                catalog_error="Catalog sync is only available from the local app.",
                status_code=403,
            )
        await start_sync_job()
        return RedirectResponse(url="/", status_code=303)

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "app": APP_NAME, "version": APP_VERSION}

    @app.get("/api/catalog/status")
    async def get_catalog_status() -> dict[str, object]:
        return catalog_status(
            resolved_manifest_path,
            legacy_path=resolved_legacy_path,
        ).model_dump(mode="json")

    @app.post("/api/catalog/sync")
    async def sync_from_api(request: Request) -> JSONResponse:
        if not _is_local_request(request):
            return JSONResponse(
                {"detail": "Catalog sync is only available from the local app."},
                status_code=403,
            )
        job = await start_sync_job()
        return JSONResponse(job.model_dump(), status_code=202)

    @app.get("/api/catalog/sync")
    async def get_sync_job_status() -> dict[str, str | None]:
        return (await sync_jobs.status()).model_dump()

    @app.post("/api/scan")
    async def scan_from_api(request: Request) -> JSONResponse:
        try:
            result = await run_scan(request)
        except (UploadValidationError, ImagePipelineError, ScanAdmissionError) as error:
            return JSONResponse({"detail": str(error)}, status_code=error.status_code)
        return JSONResponse(scan_metadata(result))

    @app.post("/api/reviews/{review_id}")
    async def review_from_api(review_id: str, request: Request) -> JSONResponse:
        if not _is_local_request(request):
            return JSONResponse(
                {"detail": "Review decisions are only available from the local app."},
                status_code=403,
            )
        try:
            decision = await _read_review_json(request)
            result = await persist_review(review_id, decision)
        except ReviewRequestError as error:
            return JSONResponse({"detail": str(error)}, status_code=error.status_code)

        record: ReviewRecord = result.record
        return JSONResponse(
            {
                "review_id": record.review_id,
                "decision": record.decision,
                "catalog_key": record.confirmed_catalog_key,
                "created": result.created,
            },
            status_code=201 if result.created else 200,
        )

    return app


app = create_app()
