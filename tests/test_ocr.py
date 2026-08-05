from __future__ import annotations

import numpy as np
import pytest

from tcg_arena_intake_app.services import ocr
from tcg_arena_intake_app.services.ocr import (
    OcrProcessingError,
    OcrRead,
    analyze_ocr,
    extract_card_name_hint,
    extract_collector_numbers,
)


def test_extracts_unique_collector_numbers() -> None:
    text = "Pikachu ex 025 / 165\nIllustration Rare 025/165\nPromo 7\\12"

    assert extract_collector_numbers(text) == ["025/165", "7/12"]


def test_recovers_compact_collector_number() -> None:
    assert extract_collector_numbers("116086") == ["116/086"]


def test_rejects_fragmented_ocr_garbage() -> None:
    assert extract_card_name_hint("Y e O\\ O et TR NS S7Cd W PI S") is None


def test_normalizes_stylized_ex_suffix() -> None:
    assert extract_card_name_hint("Mega Greninja@X") == "Mega Greninja ex"


def test_name_selection_prefers_better_hint_over_higher_confidence() -> None:
    selected = ocr._best_read(
        [
            OcrRead(text="Mega Grenina", mean_confidence=90.0),
            OcrRead(text="Mega Greninja", mean_confidence=35.0),
        ],
        prefer_name=True,
    )

    assert extract_card_name_hint(selected.text) == "Mega Greninja"


def test_title_reader_includes_tight_single_line_pass(monkeypatch) -> None:
    page_segmentation_modes: list[int] = []

    def fake_read_processed(
        _image: np.ndarray,
        *,
        page_segmentation_mode: int,
        whitelist: str | None = None,
    ) -> OcrRead:
        del whitelist
        page_segmentation_modes.append(page_segmentation_mode)
        if page_segmentation_mode == 7:
            return OcrRead(text="Mega Greninja", mean_confidence=35.0)
        return OcrRead(text="Mega Grenina", mean_confidence=90.0)

    monkeypatch.setattr(ocr, "_read_processed", fake_read_processed)

    selected = ocr._read_title(np.zeros((1048, 752, 3), dtype=np.uint8))

    assert selected.text == "Mega Greninja"
    assert page_segmentation_modes == [7, 6, 6]


def test_tesseract_timeout_is_domain_error(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def timeout_image_to_data(*_args: object, **kwargs: object) -> object:
        captured.update(kwargs)
        raise RuntimeError("Tesseract process timeout")

    monkeypatch.setattr(ocr.pytesseract, "image_to_data", timeout_image_to_data)

    with pytest.raises(OcrProcessingError, match="timed out"):
        ocr._read_processed(np.zeros((20, 20), dtype=np.uint8), page_segmentation_mode=6)

    assert captured["timeout"] > 0


def test_explicit_collector_number_beats_compact_high_confidence_read() -> None:
    selected = ocr._best_collector_read(
        [
            OcrRead(text="167086", mean_confidence=90.0),
            OcrRead(text="0 116/086", mean_confidence=7.5),
        ]
    )

    assert extract_collector_numbers(selected.text) == ["116/086"]


def test_orientation_scoring_prefers_useful_rotated_text() -> None:
    calls = 0

    def reader(_image: np.ndarray, _psm: int) -> OcrRead:
        nonlocal calls
        calls += 1
        if calls <= 3:
            return OcrRead(text="x", mean_confidence=5.0)
        if calls == 4:
            return OcrRead(text="Pikachu ex 120 HP", mean_confidence=88.0)
        return OcrRead(text="025/165", mean_confidence=84.0)

    result = analyze_ocr(np.zeros((600, 420, 3), dtype=np.uint8), reader=reader)

    assert result.orientation_degrees == 180
    assert result.card_name_hint == "Pikachu ex"
    assert result.collector_numbers == ["025/165"]
    assert result.confidence > 0.7
