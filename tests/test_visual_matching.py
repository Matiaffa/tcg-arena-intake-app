from __future__ import annotations

import struct
import threading
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from time import sleep

import cv2
import httpx
import numpy as np
import pytest

from tcg_arena_intake_app.config import MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS
from tcg_arena_intake_app.models import (
    CardDetection,
    CardMatchCandidate,
    CardMatchingResult,
)
from tcg_arena_intake_app.services.visual_matching import (
    REFERENCE_IMAGE_MAX_BYTES,
    VisualReferenceError,
    VisualReferenceMatcher,
    build_visual_descriptor,
    fetch_reference_image,
    visual_contribution,
    visual_similarity,
)

REFERENCE_URL = "https://assets.tcgdex.net/en/sv/set/025/high.png"
SECOND_REFERENCE_URL = "https://assets.tcgdex.net/en/sv/set/026/high.png"
THIRD_REFERENCE_URL = "https://assets.tcgdex.net/en/sv/set/027/high.png"
FOURTH_REFERENCE_URL = "https://assets.tcgdex.net/en/sv/set/028/high.png"


def _card(seed: int) -> np.ndarray:
    random = np.random.default_rng(seed)
    image = np.full((616, 440, 3), 232, dtype=np.uint8)
    cv2.rectangle(image, (7, 7), (432, 608), (15, 15, 15), 14)
    cv2.rectangle(
        image,
        (30, 92),
        (410, 410),
        (40 + seed * 35 % 190, 95 + seed * 20 % 140, 210 - seed * 25 % 160),
        -1,
    )
    cv2.putText(
        image,
        f"CARD {seed}",
        (45, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (5, 5, 5),
        3,
    )
    for _ in range(14):
        center = (
            int(random.integers(42, 398)),
            int(random.integers(110, 392)),
        )
        radius = int(random.integers(5, 24))
        color = tuple(int(value) for value in random.integers(0, 255, 3))
        cv2.circle(image, center, radius, color, -1)
    cv2.putText(
        image,
        f"{seed:03d}/165",
        (250, 582),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (20, 20, 20),
        2,
    )
    return image


def _candidate(
    *,
    rank: int,
    key: str,
    score: float,
    url: str | None,
) -> CardMatchCandidate:
    return CardMatchCandidate(
        rank=rank,
        catalog_key=key,
        language="en",
        card_id=key.split(":", 1)[1],
        local_id=f"{rank:03d}",
        name=f"Candidate {rank}",
        set_id="set",
        set_name="Set",
        series_id="series",
        series_name="Series",
        collector_number=f"{rank:03d}/165",
        reference_image_url=url,
        evidence_score=score,
        name_similarity=90.0 - rank,
        identifier_matched=True,
    )


def _matching(
    *,
    status: str = "review",
    first_score: float = 0.60,
    second_score: float = 0.56,
) -> CardMatchingResult:
    return CardMatchingResult(
        status=status,
        candidates=[
            _candidate(rank=1, key="en:set-001", score=first_score, url=REFERENCE_URL),
            _candidate(
                rank=2,
                key="en:set-002",
                score=second_score,
                url=SECOND_REFERENCE_URL,
            ),
        ],
        warning="Metadata review required." if status == "review" else None,
        catalog_fingerprint="fixture",
    )


def _detection(confidence: float = 0.91) -> CardDetection:
    return CardDetection(
        detected=True,
        confidence=confidence,
        rotation_degrees=0,
        method="perspective",
    )


def _encoded(image: np.ndarray, extension: str = ".png", quality: int = 95) -> bytes:
    parameters = [cv2.IMWRITE_JPEG_QUALITY, quality] if extension == ".jpg" else []
    success, encoded = cv2.imencode(extension, image, parameters)
    assert success
    return encoded.tobytes()


def _png_header(width: int, height: int) -> bytes:
    def chunk(chunk_type: bytes, data: bytes) -> bytes:
        checksum = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", checksum)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IEND", b"")


def test_visual_descriptor_is_deterministic() -> None:
    image = _card(1)

    assert build_visual_descriptor(image) == build_visual_descriptor(image.copy())


@pytest.mark.parametrize(
    "variant",
    [
        lambda image: cv2.resize(image, (220, 308), interpolation=cv2.INTER_AREA),
        lambda image: cv2.convertScaleAbs(image, alpha=1.0, beta=22),
        lambda image: cv2.imdecode(
            np.frombuffer(_encoded(image, ".jpg", quality=68), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        ),
    ],
)
def test_visual_similarity_survives_common_image_transformations(
    variant: Callable[[np.ndarray], np.ndarray],
) -> None:
    image = _card(1)
    transformed = variant(image)

    similarity = visual_similarity(
        build_visual_descriptor(image),
        build_visual_descriptor(transformed),
    )

    assert similarity >= 0.80


def test_unrelated_cards_do_not_receive_positive_visual_evidence() -> None:
    first = _card(1)
    second = np.zeros_like(first)
    cv2.line(second, (0, 0), (439, 615), (255, 255, 255), 40)
    cv2.line(second, (439, 0), (0, 615), (255, 255, 255), 40)

    similarity = visual_similarity(
        build_visual_descriptor(first),
        build_visual_descriptor(second),
    )

    assert similarity < 0.68


@pytest.mark.parametrize(
    ("similarity", "allow_negative", "expected"),
    [
        (0.80, True, 0.06),
        (0.7999, True, 0.03),
        (0.68, True, 0.03),
        (0.6799, True, 0.0),
        (0.48, True, 0.0),
        (0.4799, True, -0.06),
        (0.10, False, 0.0),
    ],
)
def test_visual_contribution_thresholds(
    similarity: float,
    allow_negative: bool,
    expected: float,
) -> None:
    assert visual_contribution(similarity, allow_negative=allow_negative) == expected


def test_visual_matching_reranks_only_existing_ambiguous_candidates() -> None:
    uploaded = _card(2)
    references = {REFERENCE_URL: _card(1), SECOND_REFERENCE_URL: uploaded.copy()}
    matcher = VisualReferenceMatcher(fetcher=references.__getitem__)

    result = matcher.enrich(uploaded, _detection(), _matching())

    assert [candidate.catalog_key for candidate in result.candidates] == [
        "en:set-002",
        "en:set-001",
    ]
    assert len(result.candidates) == 2
    assert result.status == "review"
    assert "changed the leading candidate" in (result.warning or "")
    assert any(
        signal.code == "visual_reference_similarity"
        for candidate in result.candidates
        for signal in candidate.signals
    )


def test_metadata_gap_protects_the_leading_candidate_from_visual_override() -> None:
    uploaded = _card(2)
    references = {REFERENCE_URL: np.zeros_like(uploaded), SECOND_REFERENCE_URL: uploaded.copy()}
    matcher = VisualReferenceMatcher(fetcher=references.__getitem__)

    result = matcher.enrich(
        uploaded,
        _detection(),
        _matching(first_score=0.65, second_score=0.56),
    )

    assert result.candidates[0].catalog_key == "en:set-001"
    assert result.candidates[1].evidence_score > result.candidates[0].evidence_score
    assert "metadata lead protected the original ranking" in (result.warning or "")


def test_visual_matching_fetches_at_most_three_offered_candidates() -> None:
    uploaded = _card(1)
    calls: list[str] = []

    def fetch(url: str) -> np.ndarray:
        calls.append(url)
        return uploaded.copy()

    matching = CardMatchingResult(
        status="review",
        candidates=[
            _candidate(rank=1, key="en:set-001", score=0.80, url=REFERENCE_URL),
            _candidate(rank=2, key="en:set-002", score=0.70, url=SECOND_REFERENCE_URL),
            _candidate(rank=3, key="en:set-003", score=0.60, url=THIRD_REFERENCE_URL),
            _candidate(rank=4, key="en:set-004", score=0.50, url=FOURTH_REFERENCE_URL),
        ],
    )

    result = VisualReferenceMatcher(fetcher=fetch).enrich(uploaded, _detection(), matching)

    assert calls == [REFERENCE_URL, SECOND_REFERENCE_URL, THIRD_REFERENCE_URL]
    assert len(result.candidates) == 4
    assert not any(
        signal.code == "visual_reference_similarity"
        for signal in result.candidates[3].signals
    )


def test_visual_matching_never_promotes_review_to_reliable() -> None:
    uploaded = _card(1)
    matcher = VisualReferenceMatcher(
        fetcher=lambda _url: uploaded.copy(),
    )

    result = matcher.enrich(uploaded, _detection(), _matching(status="review"))

    assert result.status == "review"


def test_reliable_result_downgrades_when_visual_evidence_contradicts_top_candidate() -> None:
    uploaded = _card(2)
    unrelated = np.zeros_like(uploaded)
    matcher = VisualReferenceMatcher(
        fetcher=lambda url: unrelated.copy() if url == REFERENCE_URL else uploaded.copy(),
    )

    result = matcher.enrich(
        uploaded,
        _detection(),
        _matching(status="reliable", first_score=0.90, second_score=0.70),
    )

    assert result.candidates[0].catalog_key == "en:set-001"
    assert result.status == "review"
    assert "contradicts" in (result.warning or "")


def test_low_confidence_crop_never_receives_negative_visual_evidence() -> None:
    uploaded = _card(2)
    unrelated = np.zeros_like(uploaded)
    matcher = VisualReferenceMatcher(fetcher=lambda _url: unrelated.copy())

    result = matcher.enrich(uploaded, _detection(0.59), _matching())

    visual_signals = [
        signal
        for candidate in result.candidates
        for signal in candidate.signals
        if signal.code == "visual_reference_similarity"
    ]
    assert visual_signals
    assert all(signal.contribution >= 0 for signal in visual_signals)


def test_missing_and_failed_references_preserve_metadata_order() -> None:
    matching = _matching().model_copy(
        update={
            "candidates": [
                _candidate(rank=1, key="en:set-001", score=0.60, url=None),
                _candidate(
                    rank=2,
                    key="en:set-002",
                    score=0.56,
                    url=SECOND_REFERENCE_URL,
                ),
            ]
        }
    )

    def fail(_url: str) -> np.ndarray:
        raise VisualReferenceError("network unavailable")

    result = VisualReferenceMatcher(fetcher=fail).enrich(_card(1), _detection(), matching)

    assert [candidate.catalog_key for candidate in result.candidates] == [
        "en:set-001",
        "en:set-002",
    ]
    assert "No TCGdex reference image" in result.candidates[0].warnings[0]
    assert "network unavailable" in result.candidates[1].warnings[0]


@pytest.mark.parametrize(
    "url",
    [
        "http://assets.tcgdex.net/en/card.png",
        "https://example.com/en/card.png",
        "https://user:pass@assets.tcgdex.net/en/card.png",
        "https://assets.tcgdex.net:444/en/card.png",
        "https://assets.tcgdex.net/en/card.png?download=1",
        "https://assets.tcgdex.net/en/card.png?",
        "https://assets.tcgdex.net/en/card.png#fragment",
        "https://assets.tcgdex.net/en/card.png#",
    ],
)
def test_reference_fetch_rejects_unapproved_urls_before_network(url: str) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise AssertionError("invalid URLs must be rejected before transport")

    with pytest.raises(VisualReferenceError):
        fetch_reference_image(url, transport=httpx.MockTransport(handler))

    assert calls == 0


def test_reference_fetch_accepts_bounded_png_response() -> None:
    payload = _encoded(_card(1))

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "image/png", "content-length": str(len(payload))},
            content=payload,
        )

    image = fetch_reference_image(REFERENCE_URL, transport=httpx.MockTransport(handler))

    assert image.shape == _card(1).shape


@pytest.mark.parametrize(
    ("status", "headers", "content", "message"),
    [
        (302, {"location": REFERENCE_URL}, b"", "redirect"),
        (200, {"content-type": "text/html"}, b"not an image", "unsupported image type"),
        (
            200,
            {
                "content-type": "image/png",
                "content-length": str(REFERENCE_IMAGE_MAX_BYTES + 1),
            },
            b"",
            "download limit",
        ),
        (
            200,
            {"content-type": "image/png"},
            _png_header(MAX_IMAGE_DIMENSION + 1, 2),
            "dimension limit",
        ),
        (
            200,
            {"content-type": "image/png"},
            _png_header(int(MAX_IMAGE_PIXELS**0.5) + 1, int(MAX_IMAGE_PIXELS**0.5) + 1),
            "pixel limit",
        ),
    ],
)
def test_reference_fetch_rejects_unsafe_responses(
    status: int,
    headers: dict[str, str],
    content: bytes,
    message: str,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, headers=headers, content=content)

    with pytest.raises(VisualReferenceError, match=message):
        fetch_reference_image(REFERENCE_URL, transport=httpx.MockTransport(handler))


def test_reference_fetch_rejects_streamed_body_over_limit_without_length() -> None:
    oversized = b"x" * (REFERENCE_IMAGE_MAX_BYTES + 1)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "image/png"},
            content=oversized,
        )

    with pytest.raises(VisualReferenceError, match="download limit"):
        fetch_reference_image(REFERENCE_URL, transport=httpx.MockTransport(handler))


def test_reference_fetch_rejects_mime_type_mismatch() -> None:
    payload = _encoded(_card(1), ".jpg")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "image/png"}, content=payload)

    with pytest.raises(VisualReferenceError, match="does not match"):
        fetch_reference_image(REFERENCE_URL, transport=httpx.MockTransport(handler))


def test_descriptor_cache_reuses_successful_reference() -> None:
    calls = 0
    reference = _card(1)

    def fetch(_url: str) -> np.ndarray:
        nonlocal calls
        calls += 1
        return reference.copy()

    matcher = VisualReferenceMatcher(fetcher=fetch)
    matching = CardMatchingResult(
        status="review",
        candidates=[_candidate(rank=1, key="en:set-001", score=0.60, url=REFERENCE_URL)],
    )

    matcher.enrich(reference, _detection(), matching)
    matcher.enrich(reference, _detection(), matching)

    assert calls == 1


def test_descriptor_cache_evicts_oldest_entry_when_bounded() -> None:
    calls: list[str] = []
    reference = _card(1)

    def fetch(url: str) -> np.ndarray:
        calls.append(url)
        return reference.copy()

    matcher = VisualReferenceMatcher(fetcher=fetch, cache_size=1)

    def one_candidate(url: str, key: str) -> CardMatchingResult:
        return CardMatchingResult(
            status="review",
            candidates=[_candidate(rank=1, key=key, score=0.60, url=url)],
        )

    matcher.enrich(reference, _detection(), one_candidate(REFERENCE_URL, "en:set-001"))
    matcher.enrich(reference, _detection(), one_candidate(SECOND_REFERENCE_URL, "en:set-002"))
    matcher.enrich(reference, _detection(), one_candidate(REFERENCE_URL, "en:set-001"))

    assert calls == [REFERENCE_URL, SECOND_REFERENCE_URL, REFERENCE_URL]


def test_descriptor_cache_coordinates_concurrent_reference_fetches() -> None:
    calls = 0
    calls_lock = threading.Lock()
    reference = _card(1)

    def fetch(_url: str) -> np.ndarray:
        nonlocal calls
        with calls_lock:
            calls += 1
        sleep(0.03)
        return reference.copy()

    matcher = VisualReferenceMatcher(fetcher=fetch)
    matching = CardMatchingResult(
        status="review",
        candidates=[_candidate(rank=1, key="en:set-001", score=0.60, url=REFERENCE_URL)],
    )

    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(
            executor.map(
                lambda _index: matcher.enrich(reference, _detection(), matching),
                range(6),
            )
        )

    assert calls == 1
    assert all(result.candidates[0].signals for result in results)


def test_failed_reference_is_cached_briefly() -> None:
    calls = 0

    def fetch(_url: str) -> np.ndarray:
        nonlocal calls
        calls += 1
        raise VisualReferenceError("unavailable")

    matcher = VisualReferenceMatcher(fetcher=fetch, failure_cache_seconds=60)
    matching = CardMatchingResult(
        status="review",
        candidates=[_candidate(rank=1, key="en:set-001", score=0.60, url=REFERENCE_URL)],
    )

    first = matcher.enrich(_card(1), _detection(), matching)
    second = matcher.enrich(_card(1), _detection(), matching)

    assert calls == 1
    assert first.candidates[0].warnings == second.candidates[0].warnings
