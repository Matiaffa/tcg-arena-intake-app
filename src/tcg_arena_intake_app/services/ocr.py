from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from tcg_arena_intake_app.config import OCR_TESSERACT_TIMEOUT_SECONDS
from tcg_arena_intake_app.models import OcrAnalysis

COLLECTOR_NUMBER_PATTERN = re.compile(r"(?<!\d)(\d{1,4})\s*[/\\]\s*(\d{1,4})(?!\d)")
COMPACT_COLLECTOR_PATTERN = re.compile(r"(?<!\d)(\d{4,8})(?!\d)")
TRAILING_HP_PATTERN = re.compile(r"\s+\d{2,3}\s*HP\b.*$", re.IGNORECASE)
LEADING_STAGE_PATTERN = re.compile(r"^(?:BASIC|STAGE\s*[12])\s+", re.IGNORECASE)
NON_NAME_LABEL_PATTERN = re.compile(
    r"\b(?:evolves?\s+from|ability|weakness|resistance|retreat|illustrator|illus\.)\b",
    re.IGNORECASE,
)
TRAILING_EX_GLYPH_PATTERN = re.compile(r"(?i)(?<=\w)\s*[@©®(]?[e3]?\s*x\s*[\"'’”]*$")


class OcrProcessingError(RuntimeError):
    """Raised when Tesseract cannot analyze an otherwise valid image."""


@dataclass(frozen=True)
class OcrRead:
    text: str
    mean_confidence: float


@dataclass(frozen=True)
class OrientationCandidate:
    degrees: int
    score: float
    confidence: float
    card_name_hint: str | None
    collector_numbers: list[str]
    raw_text: str


RegionReader = Callable[[np.ndarray, int], OcrRead]


def _compact_collector_number(digits: str) -> str | None:
    if len(digits) == 4:
        return f"{digits[:2]}/{digits[2:]}"
    if len(digits) == 5:
        return f"{digits[:2]}/{digits[2:]}"
    if len(digits) == 6:
        return f"{digits[:3]}/{digits[3:]}"
    if len(digits) == 8:
        return f"{digits[:4]}/{digits[4:]}"
    return None


def extract_collector_numbers(text: str) -> list[str]:
    """Return unique collector-number ratios while preserving OCR digit padding."""
    matches: list[str] = []
    for numerator, denominator in COLLECTOR_NUMBER_PATTERN.findall(text):
        value = f"{numerator}/{denominator}"
        if value not in matches:
            matches.append(value)

    if matches:
        return matches

    compact_text = re.sub(r"[^0-9\s]", " ", text)
    for digits in COMPACT_COLLECTOR_PATTERN.findall(compact_text):
        value = _compact_collector_number(digits)
        if value and value not in matches:
            matches.append(value)
    return matches


def _normalize_name_line(raw_line: str) -> str:
    line = " ".join(raw_line.strip().split())
    line = LEADING_STAGE_PATTERN.sub("", line)
    line = TRAILING_HP_PATTERN.sub("", line)
    line = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", line)
    line = TRAILING_EX_GLYPH_PATTERN.sub(" ex", line)
    return " ".join(line.split())


def _name_quality(line: str) -> float:
    if not 2 <= len(line) <= 48 or NON_NAME_LABEL_PATTERN.search(line):
        return 0.0

    letters = sum(character.isalpha() for character in line)
    digits = sum(character.isdigit() for character in line)
    if letters < 2 or digits / max(len(line), 1) > 0.30:
        return 0.0

    if any(character in line for character in "|\\()[]{}"):
        return 0.0

    words = re.findall(r"[A-Za-z][A-Za-z0-9'’-]*", line)
    if not words or len(words) > 6:
        return 0.0
    single_character_words = sum(len(word) == 1 for word in words)
    if single_character_words > 1 or single_character_words / len(words) > 0.25:
        return 0.0

    punctuation = sum(not character.isalnum() and not character.isspace() for character in line)
    if punctuation / max(len(line), 1) > 0.20:
        return 0.0

    meaningful_words = sum(len(word) >= 2 for word in words)
    return (
        letters + meaningful_words * 7 - single_character_words * 8 - digits * 8 - punctuation * 2
    )


def extract_card_name_hint(text: str) -> str | None:
    """Choose a plausible card-name line from OCR taken near the top of a card."""
    candidates: list[tuple[float, str]] = []
    for raw_line in text.splitlines():
        line = _normalize_name_line(raw_line)
        quality = _name_quality(line)
        if quality > 0:
            candidates.append((quality, line))

    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[0], -len(item[1])))[1]


def _crop_relative(
    image: np.ndarray,
    *,
    top: float,
    bottom: float,
    left: float,
    right: float,
) -> np.ndarray:
    height, width = image.shape[:2]
    y0 = min(max(round(height * top), 0), height - 1)
    y1 = min(max(round(height * bottom), y0 + 1), height)
    x0 = min(max(round(width * left), 0), width - 1)
    x1 = min(max(round(width * right), x0 + 1), width)
    return image[y0:y1, x0:x1]


def _upscaled_gray(image: np.ndarray, *, scale: float) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _preprocess_region(image: np.ndarray) -> np.ndarray:
    gray = _upscaled_gray(image, scale=max(1.0, min(3.0, 1400 / max(image.shape[1], 1))))
    contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.adaptiveThreshold(
        contrast,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )


def _reconstruct_text(data: dict[str, list[object]]) -> tuple[str, float]:
    lines: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    confidences: list[float] = []

    texts = data.get("text", [])
    for index, value in enumerate(texts):
        token = str(value).strip()
        if not token:
            continue

        key = (
            int(data["block_num"][index]),
            int(data["par_num"][index]),
            int(data["line_num"][index]),
        )
        lines[key].append(token)

        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            continue
        if confidence >= 0:
            confidences.append(confidence)

    text = "\n".join(" ".join(tokens) for tokens in lines.values())
    mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return text, mean_confidence


def _read_processed(
    image: np.ndarray,
    *,
    page_segmentation_mode: int,
    whitelist: str | None = None,
    timeout_seconds: float = OCR_TESSERACT_TIMEOUT_SECONDS,
) -> OcrRead:
    config = f"--oem 3 --psm {page_segmentation_mode}"
    if whitelist:
        config += f" -c tessedit_char_whitelist={whitelist}"

    try:
        data = pytesseract.image_to_data(
            image,
            lang="eng",
            config=config,
            output_type=Output.DICT,
            timeout=timeout_seconds,
        )
    except RuntimeError as error:
        raise OcrProcessingError("Tesseract timed out while analyzing the card image.") from error
    except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError) as error:
        raise OcrProcessingError("Tesseract could not analyze the corrected card image.") from error

    text, confidence = _reconstruct_text(data)
    return OcrRead(text=text, mean_confidence=confidence)


def _read_region(image: np.ndarray, page_segmentation_mode: int) -> OcrRead:
    return _read_processed(
        _preprocess_region(image),
        page_segmentation_mode=page_segmentation_mode,
    )


def _best_read(reads: list[OcrRead], *, prefer_name: bool = False) -> OcrRead:
    def score(read: OcrRead) -> tuple[float, float, float, int]:
        useful = sum(character.isalnum() for character in read.text)
        name_hint = extract_card_name_hint(read.text) if prefer_name else None
        name_quality = _name_quality(name_hint) if name_hint else 0.0
        return (
            name_quality,
            read.mean_confidence,
            float(useful),
            -len(read.text),
        )

    return max(reads, key=score, default=OcrRead(text="", mean_confidence=0.0))


def _read_title(image: np.ndarray) -> OcrRead:
    tight_region = _crop_relative(
        image,
        top=0.015,
        bottom=0.105,
        left=0.08,
        right=0.76,
    )
    tight_upscaled = cv2.resize(
        tight_region,
        None,
        fx=4.0,
        fy=4.0,
        interpolation=cv2.INTER_CUBIC,
    )
    tight_hsv = cv2.cvtColor(tight_upscaled, cv2.COLOR_BGR2HSV)
    tight_yellow_mask = cv2.inRange(
        tight_hsv,
        np.array([10, 40, 50]),
        np.array([60, 255, 255]),
    )

    broad_region = _crop_relative(
        image,
        top=0.01,
        bottom=0.13,
        left=0.08,
        right=0.82,
    )
    broad_upscaled = cv2.resize(
        broad_region,
        None,
        fx=4.0,
        fy=4.0,
        interpolation=cv2.INTER_CUBIC,
    )
    broad_gray = cv2.cvtColor(broad_upscaled, cv2.COLOR_BGR2GRAY)
    broad_hsv = cv2.cvtColor(broad_upscaled, cv2.COLOR_BGR2HSV)
    broad_yellow_mask = cv2.inRange(
        broad_hsv,
        np.array([15, 70, 75]),
        np.array([48, 255, 255]),
    )

    reads = [
        _read_processed(tight_yellow_mask, page_segmentation_mode=7),
        _read_processed(broad_gray, page_segmentation_mode=6),
        _read_processed(broad_yellow_mask, page_segmentation_mode=6),
    ]
    return _best_read(reads, prefer_name=True)


def _best_collector_read(reads: list[OcrRead]) -> OcrRead:
    def score(read: OcrRead) -> tuple[int, int, float, int, int]:
        collector_numbers = extract_collector_numbers(read.text)
        has_explicit_number = bool(collector_numbers and COLLECTOR_NUMBER_PATTERN.search(read.text))
        useful = sum(character.isdigit() or character in "/\\" for character in read.text)
        return (
            int(has_explicit_number),
            int(bool(collector_numbers)),
            read.mean_confidence,
            useful,
            -len(read.text),
        )

    return max(reads, key=score, default=OcrRead(text="", mean_confidence=0.0))


def _read_collector(image: np.ndarray) -> OcrRead:
    precise = _crop_relative(
        image,
        top=0.92,
        bottom=0.985,
        left=0.12,
        right=0.35,
    )
    precise_read = _read_processed(
        _upscaled_gray(precise, scale=6.0),
        page_segmentation_mode=6,
        whitelist="0123456789/",
    )

    verified_broad = _crop_relative(
        image,
        top=0.93,
        bottom=0.99,
        left=0.11,
        right=0.35,
    )
    verified_broad_read = _read_processed(
        _upscaled_gray(verified_broad, scale=8.0),
        page_segmentation_mode=11,
        whitelist="0123456789/",
    )

    fallback_broad = _crop_relative(
        image,
        top=0.89,
        bottom=0.995,
        left=0.05,
        right=0.43,
    )
    fallback_broad_read = _read_processed(
        _upscaled_gray(fallback_broad, scale=4.0),
        page_segmentation_mode=6,
        whitelist="0123456789/",
    )

    return _best_collector_read(
        [
            precise_read,
            verified_broad_read,
            fallback_broad_read,
        ]
    )


def _orientation_candidate_with_reader(
    image: np.ndarray,
    degrees: int,
    reader: RegionReader,
) -> OrientationCandidate:
    oriented = image if degrees == 0 else cv2.rotate(image, cv2.ROTATE_180)
    height = oriented.shape[0]
    top = oriented[: max(1, round(height * 0.34))]
    bottom = oriented[min(height - 1, round(height * 0.70)) :]

    top_read = reader(top, 6)
    bottom_read = reader(bottom, 6)
    full_read = reader(oriented, 11)
    return _build_candidate(degrees, top_read, bottom_read, full_read)


def _targeted_orientation_candidate(image: np.ndarray, degrees: int) -> OrientationCandidate:
    oriented = image if degrees == 0 else cv2.rotate(image, cv2.ROTATE_180)
    title_read = _read_title(oriented)
    collector_read = _read_collector(oriented)
    card_name_hint = extract_card_name_hint(title_read.text)
    collector_numbers = extract_collector_numbers(collector_read.text)

    full_read = OcrRead(text="", mean_confidence=0.0)
    if not card_name_hint and not collector_numbers:
        full_read = _read_region(oriented, 11)

    return _build_candidate(degrees, title_read, collector_read, full_read)


def _build_candidate(
    degrees: int,
    title_read: OcrRead,
    collector_read: OcrRead,
    full_read: OcrRead,
) -> OrientationCandidate:
    collector_numbers = extract_collector_numbers(f"{collector_read.text}\n{full_read.text}")
    card_name_hint = extract_card_name_hint(title_read.text)
    raw_sections = [
        f"[Title]\n{title_read.text.strip()}",
        f"[Collector]\n{collector_read.text.strip()}",
    ]
    if full_read.text.strip():
        raw_sections.append(f"[Full card]\n{full_read.text.strip()}")
    raw_text = "\n\n".join(raw_sections).strip()

    confidence_values = [title_read.mean_confidence, collector_read.mean_confidence]
    if full_read.text.strip():
        confidence_values.append(full_read.mean_confidence)
    mean_confidence = sum(confidence_values) / len(confidence_values)
    confidence_score = min(max(mean_confidence, 0.0) / 100, 1.0)
    score = confidence_score * 0.55
    if card_name_hint:
        score += 0.22
    if collector_numbers:
        score += 0.23

    return OrientationCandidate(
        degrees=degrees,
        score=min(score, 1.0),
        confidence=confidence_score,
        card_name_hint=card_name_hint,
        collector_numbers=collector_numbers,
        raw_text=raw_text,
    )


def analyze_ocr(
    image: np.ndarray,
    *,
    reader: RegionReader | None = None,
) -> OcrAnalysis:
    """Analyze targeted upright regions and retry at 180 degrees when needed."""
    if reader is not None:
        candidates = [
            _orientation_candidate_with_reader(image, degrees, reader) for degrees in (0, 180)
        ]
    else:
        upright = _targeted_orientation_candidate(image, 0)
        if upright.card_name_hint and upright.collector_numbers and upright.score >= 0.55:
            candidates = [upright]
        else:
            candidates = [upright, _targeted_orientation_candidate(image, 180)]

    selected = max(candidates, key=lambda candidate: (candidate.score, -candidate.degrees))

    warning = None
    text_without_labels = re.sub(
        r"\[(?:Title|Collector|Full card)\]", "", selected.raw_text
    ).strip()
    if not text_without_labels:
        warning = "No useful text was detected. Try a sharper image with less glare."
    elif not selected.card_name_hint and not selected.collector_numbers:
        warning = "Text was detected, but no reliable card name or collector number was found."

    return OcrAnalysis(
        orientation_degrees=selected.degrees,
        confidence=selected.score,
        card_name_hint=selected.card_name_hint,
        collector_numbers=selected.collector_numbers,
        raw_text=selected.raw_text,
        warning=warning,
    )
