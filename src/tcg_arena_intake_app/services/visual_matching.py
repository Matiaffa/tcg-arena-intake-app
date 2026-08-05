from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from time import monotonic
from urllib.parse import urlsplit

import cv2
import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError

from tcg_arena_intake_app.config import (
    APP_VERSION,
    MATCH_RELIABLE_LEAD,
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_PIXELS,
)
from tcg_arena_intake_app.models import (
    CardDetection,
    CardMatchCandidate,
    CardMatchingResult,
    MatchSignal,
)

REFERENCE_IMAGE_HOST = "assets.tcgdex.net"
REFERENCE_IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
REFERENCE_IMAGE_MAX_BYTES = 8 * 1024 * 1024
REFERENCE_IMAGE_TIMEOUT_SECONDS = 3.0
REFERENCE_DESCRIPTOR_CACHE_SIZE = 256
REFERENCE_FAILURE_CACHE_SECONDS = 60.0
VISUAL_NEGATIVE_MIN_DETECTION_CONFIDENCE = 0.60
NORMALIZED_CARD_SIZE = (252, 352)

ReferenceImageFetcher = Callable[[str], np.ndarray]


class VisualReferenceError(RuntimeError):
    """Raised when a visual reference cannot be retrieved or decoded safely."""


@dataclass(frozen=True)
class VisualDescriptor:
    whole_hash: tuple[bool, ...]
    central_hash: tuple[bool, ...]
    hsv_histogram: tuple[float, ...]
    edge_hash: tuple[bool, ...]


@dataclass(frozen=True)
class _CachedDescriptor:
    descriptor: VisualDescriptor | None
    failure: str | None
    expires_at: float | None


def _validate_reference_url(url: str) -> str:
    if "?" in url or "#" in url:
        raise VisualReferenceError("The reference image URL contains unsupported components.")
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as error:
        raise VisualReferenceError("The reference image URL is invalid.") from error

    if parsed.scheme != "https" or parsed.hostname != REFERENCE_IMAGE_HOST:
        raise VisualReferenceError("The reference image URL is not an approved TCGdex asset.")
    if parsed.username is not None or parsed.password is not None:
        raise VisualReferenceError("The reference image URL cannot contain credentials.")
    if port not in (None, 443):
        raise VisualReferenceError("The reference image URL cannot use a nonstandard port.")
    if not parsed.path or parsed.query or parsed.fragment:
        raise VisualReferenceError("The reference image URL contains unsupported components.")
    return url


def _decode_reference_image(payload: bytes, *, content_type: str) -> np.ndarray:
    try:
        with Image.open(BytesIO(payload)) as opened:
            image_format = opened.format
            if image_format not in {"JPEG", "PNG", "WEBP"}:
                raise VisualReferenceError("The reference response is not a supported image.")
            width, height = opened.size
            if width < 2 or height < 2:
                raise VisualReferenceError("The reference image has invalid dimensions.")
            if max(width, height) > MAX_IMAGE_DIMENSION:
                raise VisualReferenceError("The reference image exceeds the dimension limit.")
            if width * height > MAX_IMAGE_PIXELS:
                raise VisualReferenceError("The reference image exceeds the pixel limit.")
            opened.load()
            rgb = np.asarray(opened.convert("RGB"))
    except VisualReferenceError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise VisualReferenceError("The reference response is not a readable image.") from error

    expected_content_type = {
        "JPEG": "image/jpeg",
        "PNG": "image/png",
        "WEBP": "image/webp",
    }[image_format]
    if content_type != expected_content_type:
        raise VisualReferenceError("The reference image type does not match its response header.")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def fetch_reference_image(
    url: str,
    *,
    transport: httpx.BaseTransport | None = None,
) -> np.ndarray:
    """Fetch one approved TCGdex image without redirects or unbounded buffering."""
    validated_url = _validate_reference_url(url)
    timeout = httpx.Timeout(REFERENCE_IMAGE_TIMEOUT_SECONDS)
    headers = {
        "Accept": ", ".join(sorted(REFERENCE_IMAGE_MIME_TYPES)),
        "User-Agent": f"tcg-arena-intake-app/{APP_VERSION}",
    }
    try:
        with (
            httpx.Client(
                timeout=timeout,
                follow_redirects=False,
                transport=transport,
                headers=headers,
            ) as client,
            client.stream("GET", validated_url) as response,
        ):
            if 300 <= response.status_code < 400:
                raise VisualReferenceError("The reference image response attempted a redirect.")
            response.raise_for_status()
            content_type = (
                response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            )
            if content_type not in REFERENCE_IMAGE_MIME_TYPES:
                raise VisualReferenceError(
                    "The reference response has an unsupported image type."
                )
            content_length = response.headers.get("content-length")
            if content_length:
                try:
                    declared_length = int(content_length)
                except ValueError as error:
                    raise VisualReferenceError(
                        "The reference response has an invalid content length."
                    ) from error
                if declared_length < 0:
                    raise VisualReferenceError(
                        "The reference response has an invalid content length."
                    )
                if declared_length > REFERENCE_IMAGE_MAX_BYTES:
                    raise VisualReferenceError(
                        "The reference image exceeds the download limit."
                    )

            payload = bytearray()
            for chunk in response.iter_bytes():
                payload.extend(chunk)
                if len(payload) > REFERENCE_IMAGE_MAX_BYTES:
                    raise VisualReferenceError(
                        "The reference image exceeds the download limit."
                    )
    except VisualReferenceError:
        raise
    except (httpx.HTTPStatusError, httpx.RequestError) as error:
        raise VisualReferenceError("The TCGdex reference image could not be retrieved.") from error

    return _decode_reference_image(bytes(payload), content_type=content_type)


def _normalize_card_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise VisualReferenceError("The visual comparison image is empty.")
    if image.ndim == 2:
        normalized_input = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        normalized_input = image
    elif image.ndim == 3 and image.shape[2] == 4:
        normalized_input = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        raise VisualReferenceError("The visual comparison image has an unsupported shape.")
    if normalized_input.dtype != np.uint8:
        normalized_input = np.clip(normalized_input, 0, 255).astype(np.uint8)
    return cv2.resize(normalized_input, NORMALIZED_CARD_SIZE, interpolation=cv2.INTER_AREA)


def _perceptual_hash(image: np.ndarray) -> tuple[bool, ...]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    coefficients = cv2.dct(np.float32(resized))[:8, :8].flatten()
    comparison = coefficients[1:]
    median = float(np.median(comparison))
    return tuple(bool(value > median) for value in comparison)


def _hsv_histogram(image: np.ndarray) -> tuple[float, ...]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
    flattened = histogram.flatten().astype(np.float64)
    norm = float(np.linalg.norm(flattened))
    if norm:
        flattened /= norm
    return tuple(float(value) for value in flattened)


def build_visual_descriptor(image: np.ndarray) -> VisualDescriptor:
    normalized = _normalize_card_image(image)
    height, width = normalized.shape[:2]
    central = normalized[
        round(height * 0.14) : round(height * 0.82),
        round(width * 0.08) : round(width * 0.92),
    ]
    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    edge_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return VisualDescriptor(
        whole_hash=_perceptual_hash(normalized),
        central_hash=_perceptual_hash(central),
        hsv_histogram=_hsv_histogram(normalized),
        edge_hash=_perceptual_hash(edge_bgr),
    )


def _hash_similarity(left: tuple[bool, ...], right: tuple[bool, ...]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    differences = sum(
        left_value != right_value
        for left_value, right_value in zip(left, right, strict=True)
    )
    return 1.0 - differences / len(left)


def visual_similarity(left: VisualDescriptor, right: VisualDescriptor) -> float:
    histogram_similarity = float(
        np.dot(
            np.asarray(left.hsv_histogram, dtype=np.float64),
            np.asarray(right.hsv_histogram, dtype=np.float64),
        )
    )
    similarity = (
        0.40 * _hash_similarity(left.whole_hash, right.whole_hash)
        + 0.35 * _hash_similarity(left.central_hash, right.central_hash)
        + 0.15 * min(max(histogram_similarity, 0.0), 1.0)
        + 0.10 * _hash_similarity(left.edge_hash, right.edge_hash)
    )
    return round(min(max(similarity, 0.0), 1.0), 4)


def visual_contribution(similarity: float, *, allow_negative: bool) -> float:
    if similarity >= 0.80:
        return 0.06
    if similarity >= 0.68:
        return 0.03
    if similarity >= 0.48 or not allow_negative:
        return 0.0
    return -0.06


class VisualReferenceMatcher:
    """Enrich an existing metadata shortlist with bounded visual evidence."""

    def __init__(
        self,
        *,
        fetcher: ReferenceImageFetcher = fetch_reference_image,
        cache_size: int = REFERENCE_DESCRIPTOR_CACHE_SIZE,
        failure_cache_seconds: float = REFERENCE_FAILURE_CACHE_SECONDS,
    ) -> None:
        self._fetcher = fetcher
        self._cache_size = max(1, cache_size)
        self._failure_cache_seconds = max(0.0, failure_cache_seconds)
        self._cache: OrderedDict[str, _CachedDescriptor] = OrderedDict()
        self._inflight: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def _read_cache(self, url: str) -> _CachedDescriptor | None:
        cached = self._cache.get(url)
        if cached is None:
            return None
        if cached.expires_at is not None and cached.expires_at <= monotonic():
            self._cache.pop(url, None)
            return None
        self._cache.move_to_end(url)
        return cached

    def _store_cache(self, url: str, cached: _CachedDescriptor) -> None:
        self._cache[url] = cached
        self._cache.move_to_end(url)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    def _reference_descriptor(self, url: str) -> VisualDescriptor:
        while True:
            with self._lock:
                cached = self._read_cache(url)
                if cached is not None and cached.descriptor is not None:
                    return cached.descriptor
                if cached is not None:
                    raise VisualReferenceError(cached.failure or "Visual reference unavailable.")
                event = self._inflight.get(url)
                if event is None:
                    event = threading.Event()
                    self._inflight[url] = event
                    owner = True
                else:
                    owner = False
            if owner:
                break
            event.wait()

        try:
            descriptor = build_visual_descriptor(self._fetcher(url))
        except VisualReferenceError as error:
            failure = str(error)
            cached = _CachedDescriptor(
                descriptor=None,
                failure=failure,
                expires_at=monotonic() + self._failure_cache_seconds,
            )
        except Exception:  # noqa: BLE001 - fetcher failures become candidate warnings.
            failure = "The visual reference could not be processed."
            cached = _CachedDescriptor(
                descriptor=None,
                failure=failure,
                expires_at=monotonic() + self._failure_cache_seconds,
            )
        else:
            cached = _CachedDescriptor(descriptor=descriptor, failure=None, expires_at=None)

        with self._lock:
            self._store_cache(url, cached)
            self._inflight.pop(url).set()

        if cached.descriptor is None:
            raise VisualReferenceError(cached.failure or "Visual reference unavailable.")
        return cached.descriptor

    @staticmethod
    def _warning(candidate: CardMatchCandidate, message: str) -> CardMatchCandidate:
        warnings = list(candidate.warnings)
        if message not in warnings:
            warnings.append(message)
        return candidate.model_copy(update={"warnings": warnings})

    def enrich(
        self,
        corrected_image: np.ndarray,
        detection: CardDetection,
        matching: CardMatchingResult,
    ) -> CardMatchingResult:
        if not matching.candidates:
            return matching

        try:
            uploaded_descriptor = build_visual_descriptor(corrected_image)
        except VisualReferenceError:
            return matching

        original_candidates = list(matching.candidates)
        compared_candidates: list[CardMatchCandidate] = []
        top_contribution: float | None = None
        for candidate in original_candidates[:3]:
            if candidate.reference_image_url is None:
                compared_candidates.append(
                    self._warning(
                        candidate,
                        "No TCGdex reference image is available for comparison.",
                    )
                )
                continue
            try:
                reference_descriptor = self._reference_descriptor(candidate.reference_image_url)
            except VisualReferenceError as error:
                compared_candidates.append(
                    self._warning(candidate, f"Visual reference unavailable: {error}")
                )
                continue

            similarity = visual_similarity(uploaded_descriptor, reference_descriptor)
            contribution = visual_contribution(
                similarity,
                allow_negative=detection.confidence
                >= VISUAL_NEGATIVE_MIN_DETECTION_CONFIDENCE,
            )
            if candidate.catalog_key == original_candidates[0].catalog_key:
                top_contribution = contribution
            signals = [
                *candidate.signals,
                MatchSignal(
                    code="visual_reference_similarity",
                    label=f"Visual reference similarity {similarity * 100:.0f}%",
                    contribution=contribution,
                ),
            ]
            evidence_score = round(
                min(max(candidate.evidence_score + contribution, 0.0), 1.0),
                4,
            )
            compared_candidates.append(
                candidate.model_copy(
                    update={"evidence_score": evidence_score, "signals": signals}
                )
            )

        original_lead = (
            original_candidates[0].evidence_score - original_candidates[1].evidence_score
            if len(original_candidates) > 1
            else original_candidates[0].evidence_score
        )
        visual_order = sorted(
            compared_candidates,
            key=lambda candidate: (
                -candidate.evidence_score,
                -candidate.name_similarity,
                candidate.rank,
                candidate.catalog_key,
            ),
        )
        can_rerank = len(compared_candidates) > 1 and original_lead <= MATCH_RELIABLE_LEAD
        if can_rerank:
            compared_candidates = visual_order

        enriched = [*compared_candidates, *original_candidates[3:]]
        reranked = [
            candidate.model_copy(update={"rank": rank})
            for rank, candidate in enumerate(enriched, start=1)
        ]
        changed_top = reranked[0].catalog_key != original_candidates[0].catalog_key
        protected_visual_disagreement = (
            not can_rerank
            and visual_order[0].catalog_key != original_candidates[0].catalog_key
        )
        contradiction = (
            top_contribution is not None and top_contribution < 0
        ) or protected_visual_disagreement

        status = matching.status
        warning = matching.warning
        if status == "reliable" and (changed_top or contradiction):
            status = "review"
            if changed_top:
                warning = (
                    "Visual-reference evidence changed the leading candidate. "
                    "Review the card before continuing."
                )
            elif protected_visual_disagreement:
                warning = (
                    "Visual-reference evidence favored another candidate, but the metadata lead "
                    "protected the original ranking. Review the card before continuing."
                )
            else:
                warning = (
                    "Visual-reference evidence contradicts the metadata-leading candidate. "
                    "Review the card before continuing."
                )
        elif status == "review" and changed_top:
            warning = (
                "Visual-reference evidence changed the leading candidate, but the result remains "
                "review-required."
            )
        elif status == "review" and protected_visual_disagreement:
            warning = (
                "Visual-reference evidence favored another candidate, but the metadata lead "
                "protected the original ranking. Review the candidates before continuing."
            )

        return matching.model_copy(
            update={"status": status, "warning": warning, "candidates": reranked}
        )
