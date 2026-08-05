from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from tcg_arena_intake_app.config import OCR_LANGUAGE_MAP, OCR_TESSERACT_TIMEOUT_SECONDS
from tcg_arena_intake_app.models import (
    OcrAnalysis,
    OcrLanguagePass,
    OcrScriptEvidence,
)

COLLECTOR_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z0-9!?%.-]{1,8})\s*[/\\]\s*(\d{1,4})(?!\d)"
)
COMPACT_COLLECTOR_PATTERN = re.compile(r"(?<!\d)(\d{4,8})(?!\d)")
STANDALONE_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9!?%.-]{1,8}$")
TRAILING_HP_PATTERN = re.compile(r"\s+\d{2,3}\s*HP\b.*$", re.IGNORECASE)
LEADING_STAGE_PATTERN = re.compile(r"^(?:B?ASIC|STAGE\s*[12])\s+", re.IGNORECASE)
NON_NAME_LABEL_PATTERN_EN = re.compile(
    r"\b(?:evolves?\s+from|evolved\s+form|ability|weakness|resistance|retreat|"
    r"illustrator|illus\.)\b",
    re.IGNORECASE,
)
NON_NAME_LABEL_PATTERN_JA = re.compile(r"(?:特性|弱点|抵抗力|にげる|イラスト|ワザ|進化)")
TRAILING_EX_GLYPH_PATTERN = re.compile(r"(?i)(?<=\w)\s*[@©®(]?[e3]?\s*x\s*[\"'’”]*$")
LATIN_WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9'’-]*")
IDENTIFIER_STOP_WORDS = {
    "basic",
    "stage",
    "hp",
    "ex",
    "gx",
    "v",
    "vmax",
    "vstar",
    "ability",
}
NON_NAME_EXACT_LABELS = {
    "basic",
    "stage 1",
    "stage 2",
    "trainer",
    "supporter",
    "item",
    "energy",
}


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
    catalog_language: str
    tesseract_language: str
    language_score: float
    card_name_hint: str | None
    collector_numbers: list[str]
    identifier_hints: list[str]
    raw_text: str
    script_evidence: OcrScriptEvidence


RegionReader = Callable[[np.ndarray, int], OcrRead]
LanguageReaders = Mapping[str, RegionReader]


def _compact_collector_number(digits: str) -> str | None:
    if len(digits) == 4 and 1900 <= int(digits) <= 2099:
        return None
    if len(digits) in {4, 5}:
        return f"{digits[:2]}/{digits[2:]}"
    if len(digits) == 6:
        return f"{digits[:3]}/{digits[3:]}"
    if len(digits) == 8:
        return f"{digits[:4]}/{digits[4:]}"
    return None


def extract_collector_numbers(text: str) -> list[str]:
    """Return unique printed collector ratios, including non-numeric local IDs."""
    normalized_text = unicodedata.normalize("NFKC", text)
    matches: list[str] = []
    for numerator, denominator in COLLECTOR_NUMBER_PATTERN.findall(normalized_text):
        value = f"{numerator}/{denominator}"
        if value not in matches:
            matches.append(value)

    if matches:
        return matches

    compact_text = re.sub(r"[^0-9\s]", " ", normalized_text)
    for digits in COMPACT_COLLECTOR_PATTERN.findall(compact_text):
        value = _compact_collector_number(digits)
        if value and value not in matches:
            matches.append(value)
    return matches


def extract_identifier_hints(text: str) -> list[str]:
    """Extract local-card identifier hints without presenting OCR corrections as facts."""
    normalized_text = unicodedata.normalize("NFKC", text)
    matches: list[str] = []

    for collector_number in extract_collector_numbers(normalized_text):
        numerator = collector_number.replace("\\", "/").split("/", 1)[0]
        if numerator not in matches:
            matches.append(numerator)

    for raw_line in normalized_text.splitlines():
        line = raw_line.strip().strip("[](){}:;,|_")
        if not STANDALONE_IDENTIFIER_PATTERN.fullmatch(line):
            continue
        if line.casefold() in IDENTIFIER_STOP_WORDS:
            continue
        if len(line) == 1 and line.isdigit():
            continue
        has_identifier_shape = (
            any(character.isdigit() for character in line)
            or any(character in "!?%" for character in line)
            or (line.isupper() and len(line) <= 4)
        )
        if has_identifier_shape and line not in matches:
            matches.append(line)

    return matches


def _is_japanese_character(character: str) -> bool:
    codepoint = ord(character)
    return (
        "\u3040" <= character <= "\u30ff"
        or 0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
    )


def _strip_outer_noise(value: str) -> str:
    start = 0
    end = len(value)
    while start < end:
        category = unicodedata.category(value[start])
        if (
            value[start].isalnum()
            or _is_japanese_character(value[start])
            or category.startswith("L")
        ):
            break
        start += 1
    while end > start:
        category = unicodedata.category(value[end - 1])
        if (
            value[end - 1].isalnum()
            or _is_japanese_character(value[end - 1])
            or category.startswith("L")
        ):
            break
        end -= 1
    return value[start:end]


def _normalize_name_line(raw_line: str, *, language: str = "en") -> str:
    line = unicodedata.normalize("NFKC", raw_line)
    line = " ".join(line.strip().split())
    line = LEADING_STAGE_PATTERN.sub("", line)
    line = TRAILING_HP_PATTERN.sub("", line)
    line = _strip_outer_noise(line)
    if language == "en":
        line = TRAILING_EX_GLYPH_PATTERN.sub(" ex", line)
    else:
        japanese_range = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
        line = re.sub(
            rf"(?<=[{japanese_range}])\s+(?=[{japanese_range}])",
            "",
            line,
        )
    return " ".join(line.split())


def _name_quality(line: str, *, language: str = "en") -> float:
    if not 1 <= len(line) <= 48:
        return 0.0
    if line.casefold() in NON_NAME_EXACT_LABELS:
        return 0.0
    if language == "ja" and NON_NAME_LABEL_PATTERN_JA.search(line):
        return 0.0
    if language != "ja" and NON_NAME_LABEL_PATTERN_EN.search(line):
        return 0.0

    letters = sum(character.isalpha() for character in line)
    japanese = sum(_is_japanese_character(character) for character in line)
    digits = sum(character.isdigit() for character in line)
    visible_length = sum(not character.isspace() for character in line)
    if letters < 1 or digits / max(visible_length, 1) > 0.30:
        return 0.0
    if any(character in line for character in "|\\()[]{}"):
        return 0.0

    punctuation = sum(
        not character.isalnum()
        and not character.isspace()
        and not _is_japanese_character(character)
        for character in line
    )
    if punctuation / max(len(line), 1) > 0.20:
        return 0.0

    if language == "ja":
        tokens = line.split()
        meaningful_japanese = sum(
            _is_japanese_character(character) and character not in "ー・"
            for character in line
        )
        japanese_characters = [
            character
            for character in line
            if _is_japanese_character(character) and character not in "ー・"
        ]
        japanese_density = japanese / max(visible_length, 1)
        longest_japanese_run = max(
            (
                len(value)
                for value in re.findall(
                    r"[\u3041-\u3096\u30a1-\u30fa\u30fd-\u30ff\u3400-\u4dbf\u4e00-\u9fff]+",
                    line,
                )
            ),
            default=0,
        )
        single_character_tokens = sum(len(token) == 1 for token in tokens)
        if meaningful_japanese < 3 or japanese_density < 0.45 or longest_japanese_run < 2:
            return 0.0
        if (
            meaningful_japanese >= 3
            and max(Counter(japanese_characters).values(), default=0) / meaningful_japanese > 0.5
        ):
            return 0.0
        if len(tokens) > 4 or (len(tokens) >= 3 and single_character_tokens >= 2):
            return 0.0
        if len(tokens) >= 2 and max(map(len, tokens), default=0) < 3:
            return 0.0
        return japanese * 6 + letters - digits * 6 - punctuation * 3 - max(len(tokens) - 1, 0) * 4

    words = LATIN_WORD_PATTERN.findall(line)
    if not words or len(words) > 5:
        return 0.0
    if letters < 3 or max(map(len, words), default=0) < 3:
        return 0.0
    allowed_short_words = {"ex", "gx", "v", "vmax", "vstar"}
    short_words = [
        word
        for word in words
        if len(word) <= 2 and word.casefold() not in allowed_short_words
    ]
    if len(short_words) > 1:
        return 0.0
    single_character_words = sum(len(word) == 1 for word in words)
    if single_character_words > 1 or single_character_words / len(words) > 0.25:
        return 0.0
    meaningful_words = sum(len(word) >= 3 for word in words)
    longest_word = max(map(len, words), default=0)
    return (
        letters
        + longest_word * 4
        + meaningful_words * 4
        - max(len(words) - 1, 0) * 5
        - single_character_words * 8
        - digits * 8
        - punctuation * 3
    )


def extract_card_name_hints(text: str, *, language: str = "en") -> list[str]:
    """Return plausible Unicode card-name lines ordered by quality."""
    candidates: list[tuple[float, str]] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        line = _normalize_name_line(raw_line, language=language)
        quality = _name_quality(line, language=language)
        key = line.casefold()
        if quality > 0 and key not in seen:
            seen.add(key)
            candidates.append((quality, line))

    candidates.sort(key=lambda item: (-item[0], len(item[1]), item[1].casefold()))
    return [line for _, line in candidates]


def extract_card_name_hint(text: str, *, language: str = "en") -> str | None:
    """Choose the strongest plausible card-name line for one catalog language."""
    hints = extract_card_name_hints(text, language=language)
    return hints[0] if hints else None


def _script_evidence(text: str) -> OcrScriptEvidence:
    latin = hiragana = katakana = han = 0
    for character in unicodedata.normalize("NFKC", text):
        codepoint = ord(character)
        if "\u3040" <= character <= "\u309f":
            hiragana += 1
        elif "\u30a0" <= character <= "\u30ff":
            katakana += 1
        elif 0x3400 <= codepoint <= 0x4DBF or 0x4E00 <= codepoint <= 0x9FFF:
            han += 1
        elif "LATIN" in unicodedata.name(character, "") and character.isalpha():
            latin += 1
    return OcrScriptEvidence(
        latin_count=latin,
        hiragana_count=hiragana,
        katakana_count=katakana,
        han_count=han,
    )


def _language_score(
    evidence: OcrScriptEvidence,
    language: str,
    *,
    card_name_hint: str | None = None,
) -> float:
    japanese = evidence.hiragana_count + evidence.katakana_count + evidence.han_count
    latin = evidence.latin_count
    total = japanese + latin
    if total == 0:
        return 0.0
    if language == "ja":
        raw_score = (
            0.05
            if japanese == 0
            else min(1.0, 0.55 + 0.45 * japanese / total)
        )
    elif latin == 0:
        raw_score = 0.05
    elif japanese == 0:
        raw_score = 1.0
    else:
        raw_score = max(0.05, latin / total)

    if card_name_hint is None:
        return min(raw_score, 0.30)
    quality = _name_quality(card_name_hint, language=language)
    if quality <= 0:
        return min(raw_score, 0.15)
    return raw_score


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
    tesseract_language: str = "eng",
    whitelist: str | None = None,
    timeout_seconds: float = OCR_TESSERACT_TIMEOUT_SECONDS,
) -> OcrRead:
    config = f"--oem 3 --psm {page_segmentation_mode}"
    if whitelist:
        config += f" -c tessedit_char_whitelist={whitelist}"

    try:
        data = pytesseract.image_to_data(
            image,
            lang=tesseract_language,
            config=config,
            output_type=Output.DICT,
            timeout=timeout_seconds,
        )
    except RuntimeError as error:
        raise OcrProcessingError("Tesseract timed out while analyzing the card image.") from error
    except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError) as error:
        raise OcrProcessingError(
            f"Tesseract language {tesseract_language!r} could not analyze the corrected image."
        ) from error

    text, confidence = _reconstruct_text(data)
    return OcrRead(text=text, mean_confidence=confidence)


def _read_region(
    image: np.ndarray,
    page_segmentation_mode: int,
    *,
    tesseract_language: str = "eng",
) -> OcrRead:
    return _read_processed(
        _preprocess_region(image),
        page_segmentation_mode=page_segmentation_mode,
        tesseract_language=tesseract_language,
    )


def _best_read(
    reads: list[OcrRead],
    *,
    prefer_name: bool = False,
    language: str = "en",
) -> OcrRead:
    def score(read: OcrRead) -> tuple[float, float, float, int]:
        useful = sum(character.isalnum() for character in read.text)
        name_hint = (
            extract_card_name_hint(read.text, language=language) if prefer_name else None
        )
        name_quality = _name_quality(name_hint, language=language) if name_hint else 0.0
        return (
            name_quality,
            read.mean_confidence,
            float(useful),
            -len(read.text),
        )

    return max(reads, key=score, default=OcrRead(text="", mean_confidence=0.0))


def _merge_name_reads(reads: list[OcrRead], *, language: str) -> OcrRead:
    ranked_lines: list[tuple[float, float, str]] = []
    seen: set[str] = set()
    for read in reads:
        for hint in extract_card_name_hints(read.text, language=language):
            key = hint.casefold()
            if key in seen:
                continue
            seen.add(key)
            ranked_lines.append(
                (_name_quality(hint, language=language), read.mean_confidence, hint)
            )

    if not ranked_lines:
        return _best_read(reads, prefer_name=True, language=language)

    ranked_lines.sort(key=lambda item: (-item[0], -item[1], len(item[2])))
    selected_lines = [item[2] for item in ranked_lines[:8]]
    selected_confidences = [item[1] for item in ranked_lines[:8]]
    return OcrRead(
        text="\n".join(selected_lines),
        mean_confidence=max(selected_confidences, default=0.0),
    )


def _read_title(
    image: np.ndarray,
    *,
    tesseract_language: str = "eng",
    catalog_language: str = "en",
) -> OcrRead:
    precise_region = _crop_relative(
        image,
        top=0.005,
        bottom=0.095,
        left=0.14,
        right=0.74,
    )
    precise_upscaled = cv2.resize(
        precise_region,
        None,
        fx=4.0,
        fy=4.0,
        interpolation=cv2.INTER_CUBIC,
    )
    precise_gray = cv2.cvtColor(precise_upscaled, cv2.COLOR_BGR2GRAY)
    precise_red = precise_upscaled[:, :, 2]
    precise_blue = precise_upscaled[:, :, 0]

    broad_region = _crop_relative(
        image,
        top=0.0,
        bottom=0.15,
        left=0.04,
        right=0.90,
    )
    broad_upscaled = cv2.resize(
        broad_region,
        None,
        fx=2.5,
        fy=2.5,
        interpolation=cv2.INTER_CUBIC,
    )
    broad_gray = cv2.cvtColor(broad_upscaled, cv2.COLOR_BGR2GRAY)
    broad_red = broad_upscaled[:, :, 2]

    reads = [
        _read_processed(
            precise_gray,
            page_segmentation_mode=7,
            tesseract_language=tesseract_language,
        ),
        _read_processed(
            precise_red,
            page_segmentation_mode=11,
            tesseract_language=tesseract_language,
        ),
        _read_processed(
            precise_blue,
            page_segmentation_mode=11,
            tesseract_language=tesseract_language,
        ),
        _read_processed(
            precise_gray,
            page_segmentation_mode=11,
            tesseract_language=tesseract_language,
        ),
        _read_processed(
            broad_gray,
            page_segmentation_mode=6,
            tesseract_language=tesseract_language,
        ),
        _read_processed(
            broad_red,
            page_segmentation_mode=11,
            tesseract_language=tesseract_language,
        ),
    ]
    if image.shape[1] >= image.shape[0] * 0.90:
        partial_region = _crop_relative(
            image,
            top=0.02,
            bottom=0.14,
            left=0.25,
            right=0.68,
        )
        partial_upscaled = cv2.resize(
            partial_region,
            None,
            fx=5.0,
            fy=5.0,
            interpolation=cv2.INTER_CUBIC,
        )
        reads.extend(
            [
                _read_processed(
                    cv2.cvtColor(partial_upscaled, cv2.COLOR_BGR2GRAY),
                    page_segmentation_mode=7,
                    tesseract_language=tesseract_language,
                ),
                _read_processed(
                    partial_upscaled[:, :, 2],
                    page_segmentation_mode=7,
                    tesseract_language=tesseract_language,
                ),
            ]
        )
    if catalog_language == "ja":
        yellow_mask = cv2.inRange(
            cv2.cvtColor(precise_upscaled, cv2.COLOR_BGR2HSV),
            np.array([15, 70, 75]),
            np.array([48, 255, 255]),
        )
        reads.extend(
            [
                _read_processed(
                    yellow_mask,
                    page_segmentation_mode=7,
                    tesseract_language=tesseract_language,
                ),
                _read_processed(
                    yellow_mask,
                    page_segmentation_mode=13,
                    tesseract_language=tesseract_language,
                ),
            ]
        )
    return _merge_name_reads(reads, language=catalog_language)


def _best_collector_read(
    reads: list[OcrRead],
    *,
    weights: list[float] | None = None,
) -> OcrRead:
    resolved_weights = weights or [1.0] * len(reads)
    if len(resolved_weights) != len(reads):
        raise ValueError("Collector read weights must match the read count")

    ratio_votes: dict[str, list[tuple[float, float, bool]]] = defaultdict(list)
    for read, weight in zip(reads, resolved_weights, strict=True):
        explicit = bool(COLLECTOR_NUMBER_PATTERN.search(unicodedata.normalize("NFKC", read.text)))
        for collector_number in extract_collector_numbers(read.text):
            ratio_votes[collector_number].append((weight, read.mean_confidence, explicit))

    if ratio_votes:
        selected_number, votes = max(
            ratio_votes.items(),
            key=lambda item: (
                sum(weight for weight, _, explicit in item[1] if explicit),
                sum(weight for weight, _, _ in item[1]),
                len(item[1]),
                max((confidence for _, confidence, _ in item[1]), default=0.0),
                -len(item[0]),
            ),
        )
        return OcrRead(
            text=selected_number,
            mean_confidence=max((confidence for _, confidence, _ in votes), default=0.0),
        )

    def score(read: OcrRead) -> tuple[int, int, float, int, int]:
        collector_numbers = extract_collector_numbers(read.text)
        identifiers = extract_identifier_hints(read.text)
        has_explicit_number = bool(
            collector_numbers and COLLECTOR_NUMBER_PATTERN.search(read.text)
        )
        useful = sum(character.isalnum() or character in "/\\!?%.-" for character in read.text)
        return (
            int(has_explicit_number),
            int(bool(collector_numbers or identifiers)),
            read.mean_confidence,
            useful,
            -len(read.text),
        )

    return max(reads, key=score, default=OcrRead(text="", mean_confidence=0.0))


def _read_collector(
    image: np.ndarray,
    *,
    tesseract_language: str = "eng",
) -> OcrRead:
    del tesseract_language
    broad = _crop_relative(image, top=0.88, bottom=1.0, left=0.02, right=0.52)
    broad_upscaled = cv2.resize(
        broad,
        None,
        fx=4.0,
        fy=4.0,
        interpolation=cv2.INTER_CUBIC,
    )
    broad_gray = cv2.cvtColor(broad_upscaled, cv2.COLOR_BGR2GRAY)

    precise = _crop_relative(image, top=0.92, bottom=1.0, left=0.04, right=0.43)
    precise_upscaled = cv2.resize(
        precise,
        None,
        fx=6.0,
        fy=6.0,
        interpolation=cv2.INTER_CUBIC,
    )

    tight = _crop_relative(image, top=0.94, bottom=0.985, left=0.12, right=0.31)
    tight_upscaled = cv2.resize(
        tight,
        None,
        fx=9.0,
        fy=9.0,
        interpolation=cv2.INTER_CUBIC,
    )
    tight_gray = cv2.cvtColor(tight_upscaled, cv2.COLOR_BGR2GRAY)

    reads = [
        _read_processed(
            broad_gray,
            page_segmentation_mode=11,
            tesseract_language="eng",
            whitelist="0123456789/",
        ),
        _read_processed(
            precise_upscaled[:, :, 2],
            page_segmentation_mode=6,
            tesseract_language="eng",
            whitelist="0123456789/",
        ),
        _read_processed(
            tight_gray,
            page_segmentation_mode=13,
            tesseract_language="eng",
            whitelist="0123456789/",
        ),
        _read_processed(
            tight_upscaled[:, :, 2],
            page_segmentation_mode=13,
            tesseract_language="eng",
            whitelist="0123456789/",
        ),
        _read_processed(
            broad_upscaled,
            page_segmentation_mode=6,
            tesseract_language="eng",
        ),
    ]
    return _best_collector_read(
        reads,
        weights=[0.75, 1.50, 1.25, 1.25, 0.50],
    )


def _orientation_candidate_with_reader(
    image: np.ndarray,
    degrees: int,
    reader: RegionReader,
    *,
    catalog_language: str,
    tesseract_language: str,
) -> OrientationCandidate:
    oriented = image if degrees == 0 else cv2.rotate(image, cv2.ROTATE_180)
    height = oriented.shape[0]
    top = oriented[: max(1, round(height * 0.34))]
    bottom = oriented[min(height - 1, round(height * 0.70)) :]

    top_read = reader(top, 6)
    bottom_read = reader(bottom, 6)
    full_read = reader(oriented, 11)
    return _build_candidate(
        degrees,
        top_read,
        bottom_read,
        full_read,
        catalog_language=catalog_language,
        tesseract_language=tesseract_language,
    )


def _targeted_orientation_candidate(
    image: np.ndarray,
    degrees: int,
    *,
    catalog_language: str,
    tesseract_language: str,
    collector_read: OcrRead | None = None,
) -> OrientationCandidate:
    oriented = image if degrees == 0 else cv2.rotate(image, cv2.ROTATE_180)
    title_read = _read_title(
        oriented,
        tesseract_language=tesseract_language,
        catalog_language=catalog_language,
    )
    collector_read = collector_read or _read_collector(oriented)
    card_name_hint = extract_card_name_hint(title_read.text, language=catalog_language)
    collector_numbers = extract_collector_numbers(collector_read.text)
    identifier_hints = extract_identifier_hints(collector_read.text)

    full_read = OcrRead(text="", mean_confidence=0.0)
    if not card_name_hint and not collector_numbers and not identifier_hints:
        full_read = _read_region(
            oriented,
            11,
            tesseract_language=tesseract_language,
        )

    return _build_candidate(
        degrees,
        title_read,
        collector_read,
        full_read,
        catalog_language=catalog_language,
        tesseract_language=tesseract_language,
    )


def _build_candidate(
    degrees: int,
    title_read: OcrRead,
    collector_read: OcrRead,
    full_read: OcrRead,
    *,
    catalog_language: str,
    tesseract_language: str,
) -> OrientationCandidate:
    combined_identifier_text = f"{collector_read.text}\n{full_read.text}"
    collector_numbers = extract_collector_numbers(combined_identifier_text)
    identifier_hints = extract_identifier_hints(combined_identifier_text)
    card_name_hints = extract_card_name_hints(title_read.text, language=catalog_language)
    card_name_hint = card_name_hints[0] if card_name_hints else None
    name_consensus = max(
        (
            SequenceMatcher(None, left.casefold(), right.casefold()).ratio()
            for index, left in enumerate(card_name_hints)
            for right in card_name_hints[index + 1 :]
        ),
        default=0.0,
    )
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
    script_evidence = _script_evidence(f"{title_read.text}\n{full_read.text}")
    language_score = _language_score(
        script_evidence,
        catalog_language,
        card_name_hint=card_name_hint,
    )
    score = confidence_score * 0.48 + language_score * 0.07
    if card_name_hint:
        score += 0.22
        if name_consensus >= 0.50:
            score += min(name_consensus * 0.04, 0.04)
    if collector_numbers or identifier_hints:
        score += 0.23

    return OrientationCandidate(
        degrees=degrees,
        score=min(score, 1.0),
        confidence=confidence_score,
        catalog_language=catalog_language,
        tesseract_language=tesseract_language,
        language_score=language_score,
        card_name_hint=card_name_hint,
        collector_numbers=collector_numbers,
        identifier_hints=identifier_hints,
        raw_text=raw_text,
        script_evidence=script_evidence,
    )


def _candidate_to_pass(candidate: OrientationCandidate) -> OcrLanguagePass:
    return OcrLanguagePass(
        catalog_language=candidate.catalog_language,
        tesseract_language=candidate.tesseract_language,
        orientation_degrees=candidate.degrees,
        confidence=candidate.score,
        language_score=candidate.language_score,
        card_name_hint=candidate.card_name_hint,
        collector_numbers=candidate.collector_numbers,
        identifier_hints=candidate.identifier_hints,
        raw_text=candidate.raw_text,
        script_evidence=candidate.script_evidence,
    )


def analyze_ocr(
    image: np.ndarray,
    *,
    reader: RegionReader | None = None,
    language_readers: LanguageReaders | None = None,
) -> OcrAnalysis:
    """Analyze English and Japanese OCR passes and preserve explainable evidence."""
    candidates_by_language: dict[str, list[OrientationCandidate]] = {}

    if reader is not None:
        candidates_by_language["en"] = [
            _orientation_candidate_with_reader(
                image,
                degrees,
                reader,
                catalog_language="en",
                tesseract_language="eng",
            )
            for degrees in (0, 180)
        ]
    else:
        upright_collector = _read_collector(image)
        for catalog_language, tesseract_language in OCR_LANGUAGE_MAP.items():
            injected_reader = (
                language_readers.get(catalog_language)
                if language_readers is not None
                else None
            )
            if injected_reader is not None:
                upright = _orientation_candidate_with_reader(
                    image,
                    0,
                    injected_reader,
                    catalog_language=catalog_language,
                    tesseract_language=tesseract_language,
                )
            else:
                upright = _targeted_orientation_candidate(
                    image,
                    0,
                    catalog_language=catalog_language,
                    tesseract_language=tesseract_language,
                    collector_read=upright_collector,
                )
            candidates_by_language[catalog_language] = [upright]

        strongest_upright = max(
            (candidate for values in candidates_by_language.values() for candidate in values),
            key=lambda candidate: candidate.score,
        )
        has_strong_upright_name = bool(
            strongest_upright.card_name_hint
            and strongest_upright.language_score >= 0.55
            and strongest_upright.score >= 0.40
        )
        has_complete_upright_evidence = bool(
            strongest_upright.card_name_hint
            and (strongest_upright.collector_numbers or strongest_upright.identifier_hints)
            and strongest_upright.score >= 0.58
        )
        needs_rotation_retry = not (
            has_strong_upright_name or has_complete_upright_evidence
        )
        if needs_rotation_retry:
            rotated_image = cv2.rotate(image, cv2.ROTATE_180)
            rotated_collector = _read_collector(rotated_image)
            for catalog_language, tesseract_language in OCR_LANGUAGE_MAP.items():
                injected_reader = (
                    language_readers.get(catalog_language)
                    if language_readers is not None
                    else None
                )
                if injected_reader is not None:
                    rotated = _orientation_candidate_with_reader(
                        image,
                        180,
                        injected_reader,
                        catalog_language=catalog_language,
                        tesseract_language=tesseract_language,
                    )
                else:
                    rotated = _targeted_orientation_candidate(
                        image,
                        180,
                        catalog_language=catalog_language,
                        tesseract_language=tesseract_language,
                        collector_read=rotated_collector,
                    )
                candidates_by_language[catalog_language].append(rotated)

    selected_by_language = [
        max(values, key=lambda candidate: (candidate.score, -candidate.degrees))
        for values in candidates_by_language.values()
    ]
    selected = max(
        selected_by_language,
        key=lambda candidate: (
            candidate.score + candidate.language_score * 0.08,
            -candidate.degrees,
            candidate.catalog_language == "en",
        ),
    )
    passes = [_candidate_to_pass(candidate) for candidate in selected_by_language]

    warning = None
    text_without_labels = re.sub(
        r"\[(?:Title|Collector|Full card)\]", "", selected.raw_text
    ).strip()
    if not text_without_labels:
        warning = "No useful text was detected. Try a sharper image with less glare."
    elif (
        not selected.card_name_hint
        and not selected.collector_numbers
        and not selected.identifier_hints
    ):
        warning = "Text was detected, but no reliable card name or identifier was found."

    selected_language = (
        selected.catalog_language
        if selected.language_score >= 0.55 and selected.card_name_hint
        else None
    )
    return OcrAnalysis(
        orientation_degrees=selected.degrees,
        confidence=selected.score,
        selected_language=selected_language,
        language_confidence=selected.language_score,
        card_name_hint=selected.card_name_hint,
        collector_numbers=selected.collector_numbers,
        identifier_hints=selected.identifier_hints,
        raw_text=selected.raw_text,
        passes=passes,
        warning=warning,
    )
