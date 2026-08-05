from __future__ import annotations

import os
from pathlib import Path

from tcg_arena_intake_app import __version__

APP_NAME = "TCG Arena Intake App"
APP_VERSION = __version__
OCR_LANGUAGE_MAP: dict[str, str] = {"en": "eng", "ja": "jpn"}
TCGDEX_BASE_URL = "https://api.tcgdex.net/v2"
CATALOG_SCHEMA_VERSION = 2
LEGACY_CACHE_SCHEMA_VERSION = 1
ENABLED_CATALOG_LANGUAGES = ("en", "ja")
SUPPORTED_TCGDEX_LANGUAGES = (
    "de",
    "en",
    "es",
    "fr",
    "id",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "pt-br",
    "pt-pt",
    "ru",
    "th",
    "zh-cn",
    "zh-tw",
)
SELECTED_SERIES_IDS_BY_LANGUAGE: dict[str, tuple[str, ...]] = {
    "en": ("me", "sv"),
}
TCGDEX_SYNC_CONCURRENCY = 4
TCGDEX_RETRY_ATTEMPTS = 3
MATCH_RELIABLE_SCORE = 0.82
MATCH_RELIABLE_LEAD = 0.08
MATCH_CANDIDATE_CUTOFF = 0.25
MATCH_FUZZY_CANDIDATES_PER_LANGUAGE = 12
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
MAX_IMAGE_DIMENSION = 6000
MAX_IMAGE_PIXELS = 24_000_000
SCAN_CONCURRENCY_LIMIT = 2
SCAN_ADMISSION_TIMEOUT_SECONDS = 0.25
OCR_TESSERACT_TIMEOUT_SECONDS = 8.0

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def data_dir() -> Path:
    """Return the application data directory, with a test-friendly override."""
    override = os.environ.get("TCG_ARENA_DATA_DIR")
    return Path(override).expanduser().resolve() if override else DEFAULT_DATA_DIR


def catalog_cache_dir() -> Path:
    return data_dir() / "cache"


def catalog_manifest_path() -> Path:
    return catalog_cache_dir() / "catalog-manifest.json"


def legacy_catalog_cache_path() -> Path:
    return catalog_cache_dir() / "tcgdex-en.json"


def catalog_cache_path() -> Path:
    """Compatibility alias for callers that still need the schema-v1 path."""
    return legacy_catalog_cache_path()


def review_database_path() -> Path:
    override = os.environ.get("TCG_ARENA_REVIEW_DATABASE_PATH")
    if override:
        return Path(override).expanduser().resolve()
    return data_dir() / "reviews" / "reviews.sqlite3"
