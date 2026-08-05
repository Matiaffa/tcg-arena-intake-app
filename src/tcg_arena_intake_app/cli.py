from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence

import uvicorn

from tcg_arena_intake_app.cache import catalog_status
from tcg_arena_intake_app.config import (
    ENABLED_CATALOG_LANGUAGES,
    SUPPORTED_TCGDEX_LANGUAGES,
    catalog_manifest_path,
    legacy_catalog_cache_path,
)
from tcg_arena_intake_app.services.catalog_sync import synchronize_catalogs


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TCG Arena local intake prototype")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve", help="Start the local browser application")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", default=8000, type=int)
    serve_parser.add_argument("--reload", action="store_true")

    sync_parser = subparsers.add_parser(
        "sync",
        help="Synchronize language-specific TCGdex catalog snapshots",
    )
    language_group = sync_parser.add_mutually_exclusive_group()
    language_group.add_argument(
        "--language",
        action="append",
        choices=SUPPORTED_TCGDEX_LANGUAGES,
        help="Language to synchronize; repeat for more than one language",
    )
    language_group.add_argument(
        "--configured-languages",
        action="store_true",
        help="Synchronize the configured operational languages (English and Japanese)",
    )
    sync_parser.add_argument(
        "--scope",
        choices=("selected", "all"),
        default="selected",
        help="Use the development series selection or the complete language catalog",
    )
    sync_parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        choices=range(1, 9),
        metavar="1-8",
        help="Maximum simultaneous TCGdex set requests per language (default: 4)",
    )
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

    if args.configured_languages:
        languages = ENABLED_CATALOG_LANGUAGES
    elif args.language:
        languages = tuple(args.language)
    else:
        languages = ("en",)

    if args.scope == "selected" and any(language != "en" for language in languages):
        raise SystemExit(
            "Selected scope is currently configured only for English. "
            "Use --scope all for Japanese or other languages."
        )

    asyncio.run(
        synchronize_catalogs(
            languages=languages,
            scope=args.scope,
            manifest_path=catalog_manifest_path(),
            concurrency=args.concurrency,
        )
    )
    status = catalog_status(
        catalog_manifest_path(),
        legacy_path=legacy_catalog_cache_path(),
    )
    print(json.dumps(status.model_dump(mode="json"), indent=2))
