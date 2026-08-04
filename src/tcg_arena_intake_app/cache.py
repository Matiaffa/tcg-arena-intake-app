from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from tcg_arena_intake_app.models import CatalogCache, CatalogStatus


def read_catalog(path: Path) -> CatalogCache | None:
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as handle:
        return CatalogCache.model_validate(json.load(handle))


def write_catalog_atomic(catalog: CatalogCache, path: Path) -> None:
    """Write a complete cache beside the destination, then replace it atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = catalog.model_dump(mode="json")

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def catalog_status(path: Path) -> CatalogStatus:
    catalog = read_catalog(path)
    if catalog is None:
        return CatalogStatus(available=False, cache_path=str(path))

    return CatalogStatus(
        available=True,
        cache_path=str(path),
        schema_version=catalog.schema_version,
        synced_at=catalog.synced_at,
        language=catalog.language,
        series_count=len(catalog.supported_series),
        set_count=len(catalog.sets),
        card_count=len(catalog.cards),
    )
