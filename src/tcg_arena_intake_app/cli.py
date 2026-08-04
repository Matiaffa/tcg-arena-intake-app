from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence

import uvicorn

from tcg_arena_intake_app.cache import catalog_status
from tcg_arena_intake_app.config import catalog_cache_path
from tcg_arena_intake_app.services.catalog_sync import synchronize_catalog


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TCG Arena local intake prototype")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve", help="Start the local browser application")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", default=8000, type=int)
    serve_parser.add_argument("--reload", action="store_true")

    subparsers.add_parser("sync", help="Synchronize the supported TCGdex catalog")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)

    if args.command == "serve":
        uvicorn.run(
            "tcg_arena_intake_app.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return

    destination = catalog_cache_path()
    asyncio.run(synchronize_catalog(destination=destination))
    print(json.dumps(catalog_status(destination).model_dump(mode="json"), indent=2))
