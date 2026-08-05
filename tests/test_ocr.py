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
    extract_identifier_hints,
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
        tesseract_language: str = "eng",
        whitelist: str | None = None,
    ) -> OcrRead:
        del tesseract_language, whitelist
        page_segmentation_modes.append(page_segmentation_mode)
        if page_segmentation_mode == 7:
            return OcrRead(text="Mega Greninja", mean_confidence=35.0)
        return OcrRead(text="Mega Grenina", mean_confidence=90.0)

    monkeypatch.setattr(ocr, "_read_processed", fake_read_processed)

    selected = ocr._read_title(np.zeros((1048, 752, 3), dtype=np.uint8))

    assert extract_card_name_hint(selected.text) == "Mega Greninja"
    assert page_segmentation_modes == [7, 11, 11, 11, 6, 11]



def test_similar_title_readings_add_consensus_without_hiding_raw_evidence() -> None:
    single = ocr._build_candidate(
        0,
        OcrRead(text="Eom lantis", mean_confidence=60.0),
        OcrRead(text="085/084", mean_confidence=60.0),
        OcrRead(text="", mean_confidence=0.0),
        catalog_language="en",
        tesseract_language="eng",
    )
    consensus = ocr._build_candidate(
        0,
        OcrRead(text="Eom lantis\nFom antis", mean_confidence=60.0),
        OcrRead(text="085/084", mean_confidence=60.0),
        OcrRead(text="", mean_confidence=0.0),
        catalog_language="en",
        tesseract_language="eng",
    )

    assert consensus.score > single.score
    assert consensus.card_name_hint == "Eom lantis"
    assert "Fom antis" in consensus.raw_text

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


def test_compact_year_is_not_recovered_as_collector_number() -> None:
    assert extract_collector_numbers("©2023 Pokémon / Nintendo") == []


def test_isolated_single_digit_is_not_a_local_identifier_hint() -> None:
    assert extract_identifier_hints("7") == []
    assert extract_identifier_hints("7/12") == ["7"]


def test_weighted_collector_regions_can_override_noisy_broad_read() -> None:
    selected = ocr._best_collector_read(
        [
            OcrRead(text="3/7", mean_confidence=50.0),
            OcrRead(text="177/165", mean_confidence=0.0),
        ],
        weights=[0.75, 1.50],
    )

    assert extract_collector_numbers(selected.text) == ["177/165"]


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


def test_preserves_japanese_names_and_nfkc_suffixes() -> None:
    assert extract_card_name_hint("ゲッコウガｅｘ", language="ja") == "ゲッコウガex"
    assert extract_card_name_hint("特性", language="ja") is None
    assert extract_card_name_hint("ぷぷやぷぷ", language="ja") is None


def test_extracts_alphanumeric_and_symbolic_identifiers() -> None:
    assert extract_collector_numbers("AR1 / 99") == ["AR1/99"]
    assert extract_identifier_hints("AR1 / 99") == ["AR1"]
    assert extract_identifier_hints("!") == ["!"]


def test_multilingual_passes_select_japanese_script() -> None:
    calls = {"en": 0, "ja": 0}

    def english_reader(_image: np.ndarray, _psm: int) -> OcrRead:
        calls["en"] += 1
        return OcrRead(text="noise", mean_confidence=20.0)

    def japanese_reader(_image: np.ndarray, _psm: int) -> OcrRead:
        calls["ja"] += 1
        if calls["ja"] == 1:
            return OcrRead(text="ゲッコウガex", mean_confidence=91.0)
        if calls["ja"] == 2:
            return OcrRead(text="045/066", mean_confidence=88.0)
        return OcrRead(text="", mean_confidence=0.0)

    result = analyze_ocr(
        np.zeros((600, 420, 3), dtype=np.uint8),
        language_readers={"en": english_reader, "ja": japanese_reader},
    )

    assert result.selected_language == "ja"
    assert result.card_name_hint == "ゲッコウガex"
    assert result.collector_numbers == ["045/066"]
    assert result.identifier_hints == ["045"]
    assert {language_pass.catalog_language for language_pass in result.passes} == {"en", "ja"}
    assert calls == {"en": 3, "ja": 3}
