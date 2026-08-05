from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CatalogScope = Literal["selected", "all"]
ReviewDecision = Literal["correct", "incorrect"]


class CardRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    catalog_key: str
    language: str
    id: str
    local_id: str
    name: str
    set_id: str | None = None
    set_name: str | None = None
    series_id: str | None = None
    series_name: str | None = None
    image: str | None = None
    metadata_complete: bool = True

    @model_validator(mode="after")
    def validate_catalog_key(self) -> CardRecord:
        expected = f"{self.language}:{self.id}"
        if self.catalog_key != expected:
            raise ValueError(f"catalog_key must be {expected!r}")
        return self


class SetRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    catalog_key: str
    language: str
    id: str
    name: str
    series_id: str
    series_name: str
    card_count_total: int = 0
    card_count_official: int = 0
    logo: str | None = None
    symbol: str | None = None

    @model_validator(mode="after")
    def validate_catalog_key(self) -> SetRecord:
        expected = f"{self.language}:{self.id}"
        if self.catalog_key != expected:
            raise ValueError(f"catalog_key must be {expected!r}")
        return self


class SeriesRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    catalog_key: str
    language: str
    id: str
    name: str
    set_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_catalog_key(self) -> SeriesRecord:
        expected = f"{self.language}:{self.id}"
        if self.catalog_key != expected:
            raise ValueError(f"catalog_key must be {expected!r}")
        return self


class CatalogValidationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_set_count: int = Field(ge=0, default=0)
    source_card_count: int = Field(ge=0, default=0)
    missing_image_count: int = Field(ge=0, default=0)
    duplicate_card_count: int = Field(ge=0, default=0)
    incomplete_set_count: int = Field(ge=0, default=0)
    declared_missing_card_count: int | None = Field(default=None, ge=0)
    unmapped_card_count: int = Field(ge=0, default=0)
    unlisted_card_count: int = Field(ge=0, default=0)
    conflicting_card_count: int = Field(ge=0, default=0)


class CatalogCache(BaseModel):
    """One immutable, language-specific TCGdex catalog snapshot."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[2] = 2
    synced_at: datetime
    language: str
    scope: CatalogScope
    source_base_url: str
    series: list[SeriesRecord]
    sets: list[SetRecord]
    cards: list[CardRecord]
    validation: CatalogValidationSummary = Field(default_factory=CatalogValidationSummary)


class LegacyCardRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    local_id: str
    name: str
    set_id: str
    set_name: str
    series_id: str
    series_name: str
    image: str | None = None


class LegacySetRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    series_id: str
    series_name: str
    card_count_total: int = 0
    card_count_official: int = 0
    logo: str | None = None
    symbol: str | None = None


class LegacySeriesRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    set_ids: list[str] = Field(default_factory=list)


class LegacyCatalogCache(BaseModel):
    """Read-only compatibility model for the original schema-v1 cache."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    synced_at: datetime
    language: str
    supported_series: list[LegacySeriesRecord]
    sets: list[LegacySetRecord]
    cards: list[LegacyCardRecord]


class CatalogSnapshotReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: str
    scope: CatalogScope
    filename: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    synced_at: datetime
    series_count: int = Field(ge=0)
    set_count: int = Field(ge=0)
    card_count: int = Field(ge=0)
    missing_image_count: int = Field(ge=0)
    incomplete_set_count: int | None = Field(default=None, ge=0)
    declared_missing_card_count: int | None = Field(default=None, ge=0)
    validation_issue_count: int = Field(ge=0)


class CatalogManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[2] = 2
    activated_at: datetime
    snapshots: dict[str, CatalogSnapshotReference]

    @model_validator(mode="after")
    def validate_snapshot_languages(self) -> CatalogManifest:
        for language, reference in self.snapshots.items():
            if language != reference.language:
                raise ValueError("manifest snapshot key must equal reference language")
        return self


class CatalogLanguageStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: str
    scope: CatalogScope | Literal["legacy-selected"]
    synced_at: datetime
    series_count: int = Field(ge=0)
    set_count: int = Field(ge=0)
    card_count: int = Field(ge=0)
    missing_image_count: int = Field(ge=0)
    incomplete_set_count: int = Field(ge=0, default=0)
    declared_missing_card_count: int = Field(ge=0, default=0)
    coverage_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    validation_issue_count: int = Field(ge=0)


class CatalogStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    available: bool
    cache_path: str
    schema_version: int | None = None
    activated_at: datetime | None = None
    languages: list[CatalogLanguageStatus] = Field(default_factory=list)
    series_count: int = 0
    set_count: int = 0
    card_count: int = 0
    incomplete_set_count: int = 0
    declared_missing_card_count: int = 0
    coverage_percent: float | None = None
    legacy: bool = False
    warning: str | None = None


class ImagePreview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mime_type: str
    data_url: str | None = None
    artifact_url: str | None = None
    width: int
    height: int


class CardDetection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detected: bool
    confidence: float = Field(ge=0.0, le=1.0)
    rotation_degrees: int
    method: Literal["perspective", "min_area_rect", "already_cropped", "fallback"]
    warning: str | None = None


class OcrScriptEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latin_count: int = Field(ge=0, default=0)
    hiragana_count: int = Field(ge=0, default=0)
    katakana_count: int = Field(ge=0, default=0)
    han_count: int = Field(ge=0, default=0)


class OcrLanguagePass(BaseModel):
    model_config = ConfigDict(extra="forbid")

    catalog_language: str
    tesseract_language: str
    orientation_degrees: int
    confidence: float = Field(ge=0.0, le=1.0)
    language_score: float = Field(ge=0.0, le=1.0)
    card_name_hint: str | None = None
    collector_numbers: list[str] = Field(default_factory=list)
    identifier_hints: list[str] = Field(default_factory=list)
    raw_text: str = ""
    script_evidence: OcrScriptEvidence = Field(default_factory=OcrScriptEvidence)


class OcrAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    orientation_degrees: int
    confidence: float = Field(ge=0.0, le=1.0)
    selected_language: str | None = None
    language_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    card_name_hint: str | None = None
    collector_numbers: list[str] = Field(default_factory=list)
    identifier_hints: list[str] = Field(default_factory=list)
    raw_text: str = ""
    passes: list[OcrLanguagePass] = Field(default_factory=list)
    warning: str | None = None


class MatchSignal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    label: str
    contribution: float = Field(ge=-1.0, le=1.0)


class CardMatchCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    catalog_key: str
    language: str
    card_id: str
    local_id: str
    name: str
    set_id: str | None = None
    set_name: str | None = None
    series_id: str | None = None
    series_name: str | None = None
    collector_number: str | None = None
    reference_image_url: str | None = None
    evidence_score: float = Field(ge=0.0, le=1.0)
    name_similarity: float = Field(ge=0.0, le=100.0)
    identifier_matched: bool = False
    metadata_complete: bool = True
    signals: list[MatchSignal] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CardMatchingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["reliable", "review", "no_match", "catalog_unavailable"]
    candidates: list[CardMatchCandidate] = Field(default_factory=list)
    warning: str | None = None
    catalog_fingerprint: str | None = None
    processing_ms: int = Field(ge=0, default=0)


class ScanResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str
    content_type: str
    original: ImagePreview
    corrected: ImagePreview
    detection: CardDetection
    ocr: OcrAnalysis
    matching: CardMatchingResult | None = None
    processing_ms: int = Field(ge=0)
    review_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class ReviewDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: ReviewDecision
    catalog_key: str | None = None

    @model_validator(mode="after")
    def validate_decision(self) -> ReviewDecisionRequest:
        if self.decision == "correct" and not self.catalog_key:
            raise ValueError("A correct decision requires a catalog key.")
        if self.decision == "incorrect" and self.catalog_key is not None:
            raise ValueError("An incorrect decision cannot include a catalog key.")
        return self


class ReviewCandidateSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    catalog_key: str
    language: str
    card_id: str
    local_id: str
    name: str
    set_id: str | None = None
    set_name: str | None = None
    series_id: str | None = None
    series_name: str | None = None
    collector_number: str | None = None
    reference_image_url: str | None = None
    evidence_score: float = Field(ge=0.0, le=1.0)
    name_similarity: float = Field(ge=0.0, le=100.0)
    identifier_matched: bool = False
    metadata_complete: bool = True
    signals: list[MatchSignal] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ReviewEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    filename: str
    content_type: str
    detection: CardDetection
    ocr: OcrAnalysis
    matching_status: Literal["reliable", "review", "no_match", "catalog_unavailable"]
    matching_warning: str | None = None
    catalog_fingerprint: str | None = None
    candidates: list[ReviewCandidateSnapshot] = Field(min_length=1)
    scan_processing_ms: int = Field(ge=0)
    matching_processing_ms: int = Field(ge=0)


class ReviewRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    review_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    reviewed_at: datetime
    decision: ReviewDecision
    confirmed_catalog_key: str | None = None
    evidence: ReviewEvidence

    @model_validator(mode="after")
    def validate_confirmed_catalog_key(self) -> ReviewRecord:
        if self.decision == "correct" and not self.confirmed_catalog_key:
            raise ValueError("A correct review requires a confirmed catalog key.")
        if self.decision == "incorrect" and self.confirmed_catalog_key is not None:
            raise ValueError("An incorrect review cannot include a confirmed catalog key.")
        if self.confirmed_catalog_key is not None and self.confirmed_catalog_key not in {
            candidate.catalog_key for candidate in self.evidence.candidates
        }:
            raise ValueError("The confirmed catalog key must be one of the reviewed candidates.")
        return self
