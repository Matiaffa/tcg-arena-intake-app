from __future__ import annotations

import os
from pathlib import Path

from tcg_arena_intake_app import __version__

APP_NAME = "TCG Arena Intake App"
APP_VERSION = __version__
API_LANGUAGE = "en"
TCGDEX_BASE_URL = "https://api.tcgdex.net/v2"
SUPPORTED_SERIES_NAMES = ("Mega Evolution", "Scarlet & Violet")
CACHE_SCHEMA_VERSION = 1
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def data_dir() -> Path:
    """Return the application data directory, with a test-friendly override."""
    override = os.environ.get("TCG_ARENA_DATA_DIR")
    return Path(override).expanduser().resolve() if override else DEFAULT_DATA_DIR


def catalog_cache_path() -> Path:
    return data_dir() / "cache" / f"tcgdex-{API_LANGUAGE}.json"
