from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from tcg_arena_intake_app.cache import CatalogCacheError, catalog_status
from tcg_arena_intake_app.config import (
    ALLOWED_IMAGE_MIME_TYPES,
    APP_NAME,
    APP_VERSION,
    ENABLED_CATALOG_LANGUAGES,
    MAX_UPLOAD_BYTES,
    catalog_manifest_path,
    legacy_catalog_cache_path,
)
from tcg_arena_intake_app.models import CatalogManifest, ScanResult
from tcg_arena_intake_app.services.catalog_sync import CatalogSyncError, synchronize_catalogs
from tcg_arena_intake_app.services.image_pipeline import ImagePipelineError, process_card_image
from tcg_arena_intake_app.tcgdex import TCGdexError

PACKAGE_DIR = Path(__file__).resolve().parent
SyncFunction = Callable[..., Awaitable[CatalogManifest]]
ScanFunction = Callable[..., ScanResult]
MAX_MULTIPART_OVERHEAD = 128 * 1024


class UploadValidationError(ValueError):
    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class InMemoryUpload:
    filename: str
    content_type: str
    payload: bytes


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
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
            + body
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
    scan_function: ScanFunction = process_card_image,
) -> FastAPI:
    app = FastAPI(title=APP_NAME, version=APP_VERSION)
    resolved_legacy_path = cache_path or legacy_catalog_cache_path()
    resolved_manifest_path = manifest_path or catalog_manifest_path()
    templates = Jinja2Templates(directory=PACKAGE_DIR / "templates")
    sync_lock = asyncio.Lock()

    app.mount("/static", StaticFiles(directory=PACKAGE_DIR / "static"), name="static")

    async def run_sync() -> CatalogManifest:
        async with sync_lock:
            return await sync_function(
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
                "max_upload_mib": MAX_UPLOAD_BYTES // (1024 * 1024),
            },
            status_code=status_code,
        )

    async def run_scan(request: Request) -> ScanResult:
        upload = await _read_single_image_upload(request)
        return await asyncio.to_thread(
            scan_function,
            upload.payload,
            filename=upload.filename,
            declared_content_type=upload.content_type,
        )

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request) -> Response:
        return render_home(request)

    @app.post("/scan", response_class=HTMLResponse)
    async def scan_from_browser(request: Request) -> Response:
        try:
            result = await run_scan(request)
        except (UploadValidationError, ImagePipelineError) as error:
            return render_home(
                request,
                error=str(error),
                status_code=error.status_code,
            )
        return render_home(request, scan=result)

    @app.post("/catalog/sync")
    async def sync_from_browser(request: Request) -> Response:
        try:
            await run_sync()
        except (CatalogSyncError, TCGdexError, CatalogCacheError) as error:
            return render_home(
                request,
                catalog_error=str(error),
                status_code=502,
            )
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
    async def sync_from_api() -> JSONResponse:
        try:
            await run_sync()
        except (CatalogSyncError, TCGdexError, CatalogCacheError) as error:
            return JSONResponse({"detail": str(error)}, status_code=502)
        status = catalog_status(
            resolved_manifest_path,
            legacy_path=resolved_legacy_path,
        )
        return JSONResponse(status.model_dump(mode="json"))

    @app.post("/api/scan")
    async def scan_from_api(request: Request) -> JSONResponse:
        try:
            result = await run_scan(request)
        except (UploadValidationError, ImagePipelineError) as error:
            return JSONResponse({"detail": str(error)}, status_code=error.status_code)
        return JSONResponse(result.model_dump(mode="json"))

    return app


app = create_app()
