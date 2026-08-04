from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "TCG Arena Intake App"
APP_VERSION = "0.1.0"
API_LANGUAGE = "en"
TCGDEX_BASE_URL = "https://api.tcgdex.net/v2"
SUPPORTED_SERIES_NAMES = ("Mega Evolution", "Scarlet & Violet")
CACHE_SCHEMA_VERSION = 1

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def data_dir() -> Path:
    """Return the application data directory, with a test-friendly override."""
    override = os.environ.get("TCG_ARENA_DATA_DIR")
    return Path(override).expanduser().resolve() if override else DEFAULT_DATA_DIR


def catalog_cache_path() -> Path:
    return data_dir() / "cache" / f"tcgdex-{API_LANGUAGE}.json"
