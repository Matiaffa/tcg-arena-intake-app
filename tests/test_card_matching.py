from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from tcg_arena_intake_app.cache import activate_catalogs
from tcg_arena_intake_app.models import (
    CardRecord,
    CatalogCache,
    CatalogValidationSummary,
    OcrAnalysis,
    OcrLanguagePass,
    OcrScriptEvidence,
    SeriesRecord,
    SetRecord,
)
from tcg_arena_intake_app.services.card_matching import match_ocr_to_catalog
from tcg_arena_intake_app.services.catalog_index import (
    CatalogIndexStore,
    build_catalog_index,
    normalize_identifier,
    normalize_name,
)


def _catalog(
    language: str,
    cards: list[tuple[str, str, str, str, str, int, str | None, bool]],
) -> CatalogCache:
    set_specs: dict[str, tuple[str, int]] = {}
    records: list[CardRecord] = []
    for card_id, local_id, name, set_id, set_name, official, image, complete in cards:
        set_specs[set_id] = (set_name, official)
        records.append(
            CardRecord(
                catalog_key=f"{language}:{card_id}",
                language=language,
                id=card_id,
                local_id=local_id,
                name=name,
                set_id=set_id,
                set_name=set_name,
                series_id="series",
                series_name="Series",
                image=image,
                metadata_complete=complete,
            )
        )

    sets = [
        SetRecord(
            catalog_key=f"{language}:{set_id}",
            language=language,
            id=set_id,
            name=set_name,
            series_id="series",
            series_name="Series",
            card_count_total=len([card for card in records if card.set_id == set_id]),
            card_count_official=official,
        )
        for set_id, (set_name, official) in set_specs.items()
    ]
    return CatalogCache(
        synced_at=datetime(2026, 8, 5, tzinfo=UTC),
        language=language,
        scope="all",
        source_base_url="https://api.tcgdex.net/v2",
        series=[
            SeriesRecord(
                catalog_key=f"{language}:series",
                language=language,
                id="series",
                name="Series",
                set_ids=[item.id for item in sets],
            )
        ],
        sets=sets,
        cards=records,
        validation=CatalogValidationSummary(),
    )


def _pass(
    language: str,
    *,
    name: str | None,
    numbers: list[str],
    identifiers: list[str],
    language_score: float = 1.0,
    raw_text: str = "",
) -> OcrLanguagePass:
    return OcrLanguagePass(
        catalog_language=language,
        tesseract_language="jpn" if language == "ja" else "eng",
        orientation_degrees=0,
        confidence=0.9,
        language_score=language_score,
        card_name_hint=name,
        collector_numbers=numbers,
        identifier_hints=identifiers,
        raw_text=raw_text,
        script_evidence=OcrScriptEvidence(
            latin_count=10 if language == "en" else 0,
            katakana_count=5 if language == "ja" else 0,
        ),
    )


def _analysis(*passes: OcrLanguagePass) -> OcrAnalysis:
    selected = passes[0]
    return OcrAnalysis(
        orientation_degrees=0,
        confidence=selected.confidence,
        selected_language=selected.catalog_language,
        language_confidence=selected.language_score,
        card_name_hint=selected.card_name_hint,
        collector_numbers=selected.collector_numbers,
        identifier_hints=selected.identifier_hints,
        raw_text=selected.raw_text,
        passes=list(passes),
    )


def test_mega_greninja_ranks_above_same_number_collisions() -> None:
    english = _catalog(
        "en",
        [
            (
                "me04-116",
                "116",
                "Mega Greninja ex",
                "me04",
                "Chaos Rising",
                86,
                "https://assets.tcgdex.net/en/me/me04/116",
                True,
            ),
            ("sv10.5b-116", "116", "Munna", "sv10.5b", "Black Bolt", 86, None, True),
            ("sv10.5w-116", "116", "Joltik", "sv10.5w", "White Flare", 86, None, True),
        ],
    )
    japanese = _catalog(
        "ja",
        [("SV11W-116", "116", "コロモリ", "SV11W", "ホワイトフレア", 86, None, True)],
    )
    index = build_catalog_index({"en": english, "ja": japanese}, fingerprint="fixture")
    ocr = _analysis(
        _pass(
            "en",
            name="Mega Greninja",
            numbers=["116/086"],
            identifiers=["116"],
        ),
        _pass(
            "ja",
            name=None,
            numbers=["116/086"],
            identifiers=["116"],
            language_score=0.05,
        ),
    )

    result = match_ocr_to_catalog(ocr, index)

    assert result.status == "reliable"
    assert result.candidates[0].catalog_key == "en:me04-116"
    assert result.candidates[0].reference_image_url == (
        "https://assets.tcgdex.net/en/me/me04/116/high.png"
    )
    assert result.candidates[0].evidence_score >= 0.82
    assert all(
        candidate.evidence_score < result.candidates[0].evidence_score
        for candidate in result.candidates[1:]
    )
    assert any(
        signal.code == "name_contradiction"
        for candidate in result.candidates[1:]
        for signal in candidate.signals
    )


def test_japanese_name_and_number_match_language_specific_record() -> None:
    japanese = _catalog(
        "ja",
        [
            (
                "SV5a-045",
                "045",
                "ゲッコウガex",
                "SV5a",
                "クリムゾンヘイズ",
                66,
                "https://assets.tcgdex.net/ja/SV/SV5a/045",
                True,
            )
        ],
    )
    index = build_catalog_index({"ja": japanese}, fingerprint="fixture")
    ocr = _analysis(
        _pass(
            "ja",
            name="ゲッコウガｅｘ",
            numbers=["045/066"],
            identifiers=["045"],
        )
    )

    result = match_ocr_to_catalog(ocr, index)

    assert result.status == "reliable"
    assert result.candidates[0].catalog_key == "ja:SV5a-045"
    assert result.candidates[0].name_similarity == 100.0


def test_alphanumeric_and_symbolic_local_identifiers_remain_matchable() -> None:
    english = _catalog(
        "en",
        [
            ("set-AR1", "AR1", "Arceus", "set", "Set", 99, None, True),
            ("exu-!", "!", "Unown", "exu", "Unown Collection", 28, None, True),
        ],
    )
    index = build_catalog_index({"en": english}, fingerprint="fixture")

    arceus = match_ocr_to_catalog(
        _analysis(_pass("en", name="Arceus", numbers=["AR1/099"], identifiers=["AR1"])),
        index,
    )
    unown = match_ocr_to_catalog(
        _analysis(_pass("en", name="Unown", numbers=[], identifiers=["!"])),
        index,
    )

    assert arceus.status == "reliable"
    assert arceus.candidates[0].catalog_key == "en:set-AR1"
    assert unown.status == "reliable"
    assert unown.candidates[0].catalog_key == "en:exu-!"
    assert normalize_identifier("%3F") == "?"
    assert normalize_name("Ｍｅｇａ　Ｇｒｅｎｉｎｊａ　ｅｘ") == "mega greninja ex"


def test_no_evidence_returns_no_match_without_filler_candidates() -> None:
    english = _catalog(
        "en",
        [("set-001", "001", "Pikachu", "set", "Set", 100, None, True)],
    )
    index = build_catalog_index({"en": english}, fingerprint="fixture")
    result = match_ocr_to_catalog(
        OcrAnalysis(orientation_degrees=0, confidence=0.0),
        index,
    )

    assert result.status == "no_match"
    assert result.candidates == []


def test_local_identifier_without_supporting_name_is_not_a_meaningful_candidate() -> None:
    english = _catalog(
        "en",
        [("set-720", "720", "Unrelated card", "set", "Set", 742, None, True)],
    )
    index = build_catalog_index({"en": english}, fingerprint="fixture")

    result = match_ocr_to_catalog(
        _analysis(_pass("en", name=None, numbers=[], identifiers=["720"])),
        index,
    )

    assert result.status == "no_match"
    assert result.candidates == []


def test_alternative_raw_title_hint_can_recover_partial_card_name() -> None:
    english = _catalog(
        "en",
        [
            ("set-001", "001", "Butterfree V", "set", "Set", 189, None, True),
            ("set-002", "002", "Beedrill V", "set", "Set", 189, None, True),
        ],
    )
    index = build_catalog_index({"en": english}, fingerprint="fixture")
    language_pass = _pass(
        "en",
        name=None,
        numbers=[],
        identifiers=[],
        raw_text="[Title]\nButterfreeV\n\n[Collector]\n",
    )

    result = match_ocr_to_catalog(_analysis(language_pass), index)

    assert result.status == "review"
    assert result.candidates[0].catalog_key == "en:set-001"
    assert result.candidates[0].name_similarity >= 90.0


def test_same_collector_ratio_uses_name_to_select_the_correct_set() -> None:
    english = _catalog(
        "en",
        [
            ("set-a-001", "001", "Beedrill V", "set-a", "Set A", 189, None, True),
            ("set-b-001", "001", "Butterfree V", "set-b", "Set B", 189, None, True),
        ],
    )
    index = build_catalog_index({"en": english}, fingerprint="fixture")

    result = match_ocr_to_catalog(
        _analysis(
            _pass(
                "en",
                name="Beedrill V",
                numbers=["001/189"],
                identifiers=["001"],
            )
        ),
        index,
    )

    assert result.candidates[0].catalog_key == "en:set-a-001"
    assert result.candidates[0].name_similarity == 100.0


def test_incomplete_metadata_candidate_never_becomes_reliable() -> None:
    english = _catalog(
        "en",
        [("orphan-001", "001", "Pikachu", "set", "Set", 100, None, False)],
    )
    index = build_catalog_index({"en": english}, fingerprint="fixture")
    result = match_ocr_to_catalog(
        _analysis(_pass("en", name="Pikachu", numbers=["001/100"], identifiers=["001"])),
        index,
    )

    assert result.status == "review"
    assert result.candidates[0].metadata_complete is False
    assert result.candidates[0].warnings


def test_catalog_index_store_reuses_and_rebuilds_manifest_index(tmp_path: Path) -> None:
    manifest_path = tmp_path / "catalog-manifest.json"
    first_catalog = _catalog(
        "en",
        [("set-001", "001", "Pikachu", "set", "Set", 100, None, True)],
    )
    activate_catalogs([first_catalog], manifest_path=manifest_path)
    store = CatalogIndexStore(manifest_path)

    first = store.get()
    assert store.get() is first

    second_catalog = _catalog(
        "en",
        [("set-002", "002", "Raichu", "set", "Set", 100, None, True)],
    ).model_copy(update={"synced_at": datetime(2026, 8, 6, tzinfo=UTC)})
    activate_catalogs([second_catalog], manifest_path=manifest_path)

    second = store.get()
    assert second is not first
    assert "en:set-002" in second.cards_by_key
