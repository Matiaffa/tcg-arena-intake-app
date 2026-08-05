from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CardRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    local_id: str
    name: str
    set_id: str
    set_name: str
    series_id: str
    series_name: str
    image: str | None = None


class SetRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    series_id: str
    series_name: str
    card_count_total: int = 0
    card_count_official: int = 0
    logo: str | None = None
    symbol: str | None = None


class SeriesRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    set_ids: list[str] = Field(default_factory=list)


class CatalogCache(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    synced_at: datetime
    language: str
    supported_series: list[SeriesRecord]
    sets: list[SetRecord]
    cards: list[CardRecord]


class CatalogStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    available: bool
    cache_path: str
    schema_version: int | None = None
    synced_at: datetime | None = None
    language: str | None = None
    series_count: int = 0
    set_count: int = 0
    card_count: int = 0


class ImagePreview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mime_type: str
    data_url: str
    width: int
    height: int


class CardDetection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detected: bool
    confidence: float = Field(ge=0.0, le=1.0)
    rotation_degrees: int
    method: Literal["perspective", "min_area_rect", "already_cropped", "fallback"]
    warning: str | None = None


class OcrAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    orientation_degrees: int
    confidence: float = Field(ge=0.0, le=1.0)
    card_name_hint: str | None = None
    collector_numbers: list[str] = Field(default_factory=list)
    raw_text: str = ""
    warning: str | None = None


class ScanResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str
    content_type: str
    original: ImagePreview
    corrected: ImagePreview
    detection: CardDetection
    ocr: OcrAnalysis
    processing_ms: int = Field(ge=0)
