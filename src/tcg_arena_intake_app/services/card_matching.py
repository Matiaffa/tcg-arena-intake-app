from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz, process

from tcg_arena_intake_app.config import (
    MATCH_CANDIDATE_CUTOFF,
    MATCH_FUZZY_CANDIDATES_PER_LANGUAGE,
    MATCH_RELIABLE_LEAD,
    MATCH_RELIABLE_SCORE,
)
from tcg_arena_intake_app.models import (
    CardMatchCandidate,
    CardMatchingResult,
    MatchSignal,
    OcrAnalysis,
    OcrLanguagePass,
    OcrScriptEvidence,
)
from tcg_arena_intake_app.services.catalog_index import (
    CatalogIndex,
    IndexedCard,
    collector_ratio_key,
    normalize_identifier,
    normalize_name,
)
from tcg_arena_intake_app.services.ocr import extract_card_name_hints
from tcg_arena_intake_app.tcgdex import card_image_url


@dataclass(frozen=True)
class CandidateEvidence:
    indexed_card: IndexedCard
    language_pass: OcrLanguagePass
    ratio_match: bool
    local_match: bool
    name_similarity: float


def _name_hints_for_pass(language_pass: OcrLanguagePass) -> list[str]:
    hints: list[str] = []
    if language_pass.card_name_hint:
        hints.append(language_pass.card_name_hint)

    title_match = re.search(
        r"\[Title\]\n(.*?)(?:\n\n\[(?:Collector|Full card)\]|$)",
        language_pass.raw_text,
        flags=re.DOTALL,
    )
    if title_match:
        hints.extend(
            extract_card_name_hints(
                title_match.group(1),
                language=language_pass.catalog_language,
            )
        )

    unique: list[str] = []
    seen: set[str] = set()
    for hint in hints:
        key = normalize_name(hint)
        if key and key not in seen:
            seen.add(key)
            unique.append(hint)
    return unique


def _passes_for_matching(ocr: OcrAnalysis) -> list[OcrLanguagePass]:
    if ocr.passes:
        return ocr.passes

    return [
        OcrLanguagePass(
            catalog_language=ocr.selected_language or "en",
            tesseract_language="eng" if ocr.selected_language != "ja" else "jpn",
            orientation_degrees=ocr.orientation_degrees,
            confidence=ocr.confidence,
            language_score=ocr.language_confidence,
            card_name_hint=ocr.card_name_hint,
            collector_numbers=ocr.collector_numbers,
            identifier_hints=ocr.identifier_hints,
            raw_text=ocr.raw_text,
            script_evidence=OcrScriptEvidence(),
        )
    ]


def _candidate_keys_for_pass(
    language_pass: OcrLanguagePass,
    index: CatalogIndex,
) -> set[str]:
    language_index = index.languages.get(language_pass.catalog_language)
    if language_index is None:
        return set()

    keys: set[str] = set()

    for number in language_pass.collector_numbers:
        ratio_key = collector_ratio_key(number)
        if ratio_key is not None:
            keys.update(language_index.collector_ratios.get(ratio_key, ()))

    for identifier in language_pass.identifier_hints:
        identifier_key = normalize_identifier(identifier)
        if identifier_key:
            keys.update(language_index.local_ids.get(identifier_key, ()))

    for name_hint in _name_hints_for_pass(language_pass):
        normalized_hint = normalize_name(name_hint)
        fuzzy_results = process.extract(
            normalized_hint,
            language_index.normalized_names,
            scorer=fuzz.WRatio,
            limit=MATCH_FUZZY_CANDIDATES_PER_LANGUAGE,
            score_cutoff=42,
        )
        keys.update(result[2] for result in fuzzy_results)

    return keys


def _best_pass_for_card(
    card: IndexedCard,
    passes: list[OcrLanguagePass],
    index: CatalogIndex,
) -> CandidateEvidence | None:
    language_index = index.languages.get(card.card.language)
    if language_index is None:
        return None

    best: CandidateEvidence | None = None
    best_sort_key: tuple[float, float, float] | None = None

    for language_pass in passes:
        if language_pass.catalog_language != card.card.language:
            continue

        ratio_match = any(
            card.collector_key is not None
            and collector_ratio_key(number) == card.collector_key
            for number in language_pass.collector_numbers
        )
        local_match = any(
            normalize_identifier(identifier) == card.normalized_local_id
            for identifier in language_pass.identifier_hints
        )
        if not local_match:
            local_match = any(
                (ratio := collector_ratio_key(number)) is not None
                and ratio[0] == card.normalized_local_id
                for number in language_pass.collector_numbers
            )

        name_similarity = max(
            (
                float(fuzz.WRatio(normalize_name(hint), card.normalized_name))
                for hint in _name_hints_for_pass(language_pass)
                if normalize_name(hint) and card.normalized_name
            ),
            default=0.0,
        )

        evidence = CandidateEvidence(
            indexed_card=card,
            language_pass=language_pass,
            ratio_match=ratio_match,
            local_match=local_match,
            name_similarity=name_similarity,
        )
        sort_key = (
            float(ratio_match or local_match),
            name_similarity,
            language_pass.language_score,
        )
        if best is None or sort_key > (best_sort_key or (-1.0, -1.0, -1.0)):
            best = evidence
            best_sort_key = sort_key

    return best


def _score_candidate(
    evidence: CandidateEvidence,
    index: CatalogIndex,
    *,
    selected_language: str | None,
    language_confidence: float,
) -> CardMatchCandidate:
    card = evidence.indexed_card.card
    language_index = index.languages[card.language]
    signals: list[MatchSignal] = []
    warnings: list[str] = []
    score = 0.0
    identifier_matched = False

    if evidence.ratio_match:
        contribution = 0.62
        score += contribution
        identifier_matched = True
        signals.append(
            MatchSignal(
                code="collector_ratio_exact",
                label="Exact collector number and official set denominator",
                contribution=contribution,
            )
        )
    elif evidence.local_match:
        contribution = 0.36
        score += contribution
        identifier_matched = True
        signals.append(
            MatchSignal(
                code="local_id_exact",
                label="Exact normalized local card identifier",
                contribution=contribution,
            )
        )
        if len(language_index.local_ids.get(evidence.indexed_card.normalized_local_id, ())) == 1:
            contribution = 0.12
            score += contribution
            signals.append(
                MatchSignal(
                    code="local_id_unique",
                    label="Local identifier is unique in this language catalog",
                    contribution=contribution,
                )
            )

    if evidence.name_similarity > 0:
        contribution = round(0.30 * evidence.name_similarity / 100, 4)
        score += contribution
        signals.append(
            MatchSignal(
                code="name_similarity",
                label=f"Canonical name similarity {evidence.name_similarity:.0f}%",
                contribution=contribution,
            )
        )

    if evidence.language_pass.language_score > 0:
        contribution = round(0.06 * evidence.language_pass.language_score, 4)
        score += contribution
        signals.append(
            MatchSignal(
                code="language_evidence",
                label=(
                    f"OCR script evidence supports {card.language.upper()} "
                    f"({evidence.language_pass.language_score * 100:.0f}%)"
                ),
                contribution=contribution,
            )
        )

    if (
        selected_language is not None
        and language_confidence >= 0.70
        and card.language != selected_language
    ):
        contribution = -0.12
        score += contribution
        signals.append(
            MatchSignal(
                code="language_contradiction",
                label=(
                    f"Strong OCR script evidence favors {selected_language.upper()}, "
                    f"not {card.language.upper()}"
                ),
                contribution=contribution,
            )
        )

    if card.metadata_complete:
        contribution = 0.02
        score += contribution
        signals.append(
            MatchSignal(
                code="metadata_complete",
                label="Set relationship is complete in the active catalog",
                contribution=contribution,
            )
        )
    else:
        contribution = -0.12
        score += contribution
        warnings.append("TCGdex does not provide a complete set relationship for this record.")
        signals.append(
            MatchSignal(
                code="metadata_incomplete",
                label="Incomplete catalog relationship",
                contribution=contribution,
            )
        )

    if identifier_matched and evidence.language_pass.card_name_hint:
        if evidence.name_similarity < 35:
            contribution = -0.20
            score += contribution
            signals.append(
                MatchSignal(
                    code="name_contradiction",
                    label="OCR name strongly contradicts the canonical name",
                    contribution=contribution,
                )
            )
        elif evidence.name_similarity < 55:
            contribution = -0.10
            score += contribution
            signals.append(
                MatchSignal(
                    code="name_uncertain",
                    label="OCR name only weakly resembles the canonical name",
                    contribution=contribution,
                )
            )

    score = round(min(max(score, 0.0), 1.0), 4)

    return CardMatchCandidate(
        rank=1,
        catalog_key=card.catalog_key,
        language=card.language,
        card_id=card.id,
        local_id=card.local_id,
        name=card.name,
        set_id=card.set_id,
        set_name=card.set_name,
        series_id=card.series_id,
        series_name=card.series_name,
        collector_number=evidence.indexed_card.collector_number,
        reference_image_url=(card_image_url(card.image) if card.image else None),
        evidence_score=score,
        name_similarity=round(evidence.name_similarity, 1),
        identifier_matched=identifier_matched,
        metadata_complete=card.metadata_complete,
        signals=signals,
        warnings=warnings,
    )


def match_ocr_to_catalog(ocr: OcrAnalysis, index: CatalogIndex) -> CardMatchingResult:
    """Rank explainable card candidates without forcing a match."""
    passes = _passes_for_matching(ocr)
    candidate_keys: set[str] = set()
    for language_pass in passes:
        candidate_keys.update(_candidate_keys_for_pass(language_pass, index))

    cards_by_key = index.cards_by_key
    scored: list[CardMatchCandidate] = []
    for key in candidate_keys:
        indexed_card = cards_by_key.get(key)
        if indexed_card is None:
            continue
        evidence = _best_pass_for_card(indexed_card, passes, index)
        if evidence is None:
            continue
        candidate = _score_candidate(
            evidence,
            index,
            selected_language=ocr.selected_language,
            language_confidence=ocr.language_confidence,
        )
        meaningful_evidence = (
            evidence.ratio_match
            or evidence.name_similarity >= 65.0
            or (evidence.local_match and evidence.name_similarity >= 45.0)
        )
        if meaningful_evidence and candidate.evidence_score >= MATCH_CANDIDATE_CUTOFF:
            scored.append(candidate)

    selected_language = ocr.selected_language
    scored.sort(
        key=lambda candidate: (
            -candidate.evidence_score,
            -candidate.name_similarity,
            0 if candidate.language == selected_language else 1,
            candidate.catalog_key,
        )
    )
    candidates = [
        candidate.model_copy(update={"rank": rank})
        for rank, candidate in enumerate(scored[:3], start=1)
    ]

    if not candidates:
        return CardMatchingResult(
            status="no_match",
            candidates=[],
            warning=(
                "No catalog record reached the minimum evidence threshold. "
                "Try a sharper image or review the card manually."
            ),
            catalog_fingerprint=index.fingerprint,
        )

    top = candidates[0]
    second_score = candidates[1].evidence_score if len(candidates) > 1 else 0.0
    has_independent_name_signal = top.name_similarity >= 65.0
    reliable = (
        top.evidence_score >= MATCH_RELIABLE_SCORE
        and top.evidence_score - second_score >= MATCH_RELIABLE_LEAD
        and top.identifier_matched
        and has_independent_name_signal
        and top.metadata_complete
    )

    if reliable:
        status = "reliable"
        warning = None
    else:
        status = "review"
        warning = (
            "Meaningful candidates were found, but the evidence is ambiguous or relies "
            "too heavily on one signal. Review the card before continuing."
        )

    return CardMatchingResult(
        status=status,
        candidates=candidates,
        warning=warning,
        catalog_fingerprint=index.fingerprint,
    )
