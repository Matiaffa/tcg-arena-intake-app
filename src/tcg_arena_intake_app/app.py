from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from tcg_arena_intake_app.cache import catalog_status
from tcg_arena_intake_app.config import APP_NAME, APP_VERSION, catalog_cache_path
from tcg_arena_intake_app.models import CatalogCache
from tcg_arena_intake_app.services.catalog_sync import synchronize_catalog

PACKAGE_DIR = Path(__file__).resolve().parent
SyncFunction = Callable[..., Awaitable[CatalogCache]]


def create_app(
    *,
    cache_path: Path | None = None,
    sync_function: SyncFunction = synchronize_catalog,
) -> FastAPI:
    app = FastAPI(title=APP_NAME, version=APP_VERSION)
    resolved_cache_path = cache_path or catalog_cache_path()
    templates = Jinja2Templates(directory=PACKAGE_DIR / "templates")
    sync_lock = asyncio.Lock()

    app.mount("/static", StaticFiles(directory=PACKAGE_DIR / "static"), name="static")

    async def run_sync() -> CatalogCache:
        async with sync_lock:
            return await sync_function(destination=resolved_cache_path)

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "app_name": APP_NAME,
                "app_version": APP_VERSION,
                "status": catalog_status(resolved_cache_path),
            },
        )

    @app.post("/catalog/sync")
    async def sync_from_browser() -> RedirectResponse:
        await run_sync()
        return RedirectResponse(url="/", status_code=303)

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "app": APP_NAME, "version": APP_VERSION}

    @app.get("/api/catalog/status")
    async def get_catalog_status() -> dict[str, object]:
        return catalog_status(resolved_cache_path).model_dump(mode="json")

    @app.post("/api/catalog/sync")
    async def sync_from_api() -> JSONResponse:
        await run_sync()
        status = catalog_status(resolved_cache_path)
        return JSONResponse(status.model_dump(mode="json"))

    return app


app = create_app()
