from __future__ import annotations

import base64
import math
import time
from dataclasses import dataclass
from io import BytesIO
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from tcg_arena_intake_app.config import MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS
from tcg_arena_intake_app.models import CardDetection, ImagePreview, ScanResult
from tcg_arena_intake_app.services.ocr import OcrProcessingError, analyze_ocr

SUPPORTED_PIL_FORMATS = {
    "JPEG": "image/jpeg",
    "MPO": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}
CARD_ASPECT_RATIO = 63 / 88
DETECTION_MAX_DIMENSION = 1600
PREVIEW_MAX_DIMENSION = 1400
ALREADY_CROPPED_ASPECT_TOLERANCE = 0.075
ALREADY_CROPPED_MIN_DIMENSION = 240
DETECTION_CLOSE_KERNEL_SIZES = (5, 9, 15)
LANDSCAPE_ROTATION_RATIO = 1.12

DetectionMethod = Literal["perspective", "min_area_rect", "already_cropped", "fallback"]


class ImagePipelineError(ValueError):
    """Raised when an uploaded image cannot be processed safely."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class CorrectedCard:
    image: np.ndarray
    detected: bool
    confidence: float
    rotation_degrees: int
    method: DetectionMethod
    warning: str | None


@dataclass(frozen=True)
class ProcessedScan:
    """Private scan artifact that keeps normalized pixels out of API models."""

    result: ScanResult
    corrected_image: np.ndarray


def _decode_image(payload: bytes) -> tuple[np.ndarray, str]:
    try:
        with Image.open(BytesIO(payload)) as opened:
            image_format = opened.format
            if image_format not in SUPPORTED_PIL_FORMATS:
                raise ImagePipelineError(
                    "Unsupported image format. Upload a JPEG, PNG, or WebP image.",
                    status_code=415,
                )
            if image_format == "MPO":
                opened.seek(0)
            width, height = opened.size
            if width < 2 or height < 2:
                raise ImagePipelineError("The uploaded image has invalid dimensions.")
            if max(width, height) > MAX_IMAGE_DIMENSION:
                raise ImagePipelineError(
                    f"The uploaded image exceeds the {MAX_IMAGE_DIMENSION}px dimension limit.",
                    status_code=413,
                )
            if width * height > MAX_IMAGE_PIXELS:
                raise ImagePipelineError(
                    "The uploaded image has too many pixels to scan safely.",
                    status_code=413,
                )
            opened.load()
            oriented = ImageOps.exif_transpose(opened).convert("RGB")
            rgb = np.asarray(oriented)
    except ImagePipelineError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ImagePipelineError("The uploaded file is not a readable image.") from error

    if rgb.size == 0 or rgb.shape[0] < 2 or rgb.shape[1] < 2:
        raise ImagePipelineError("The uploaded image has invalid dimensions.")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), SUPPORTED_PIL_FORMATS[image_format]


def _order_points(points: np.ndarray) -> np.ndarray:
    points = points.astype(np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)
    return np.array(
        [
            points[np.argmin(sums)],
            points[np.argmin(differences)],
            points[np.argmax(sums)],
            points[np.argmax(differences)],
        ],
        dtype=np.float32,
    )


def _corner_quality(points: np.ndarray) -> float:
    ordered = _order_points(points)
    qualities: list[float] = []
    for index in range(4):
        previous = ordered[(index - 1) % 4] - ordered[index]
        following = ordered[(index + 1) % 4] - ordered[index]
        denominator = float(np.linalg.norm(previous) * np.linalg.norm(following))
        if denominator == 0:
            return 0.0
        cosine = abs(float(np.dot(previous, following)) / denominator)
        qualities.append(max(0.0, 1.0 - cosine))
    return sum(qualities) / len(qualities)


def _candidate_score(points: np.ndarray, contour_area: float, image_area: float) -> float:
    ordered = _order_points(points)
    top_width = np.linalg.norm(ordered[1] - ordered[0])
    bottom_width = np.linalg.norm(ordered[2] - ordered[3])
    left_height = np.linalg.norm(ordered[3] - ordered[0])
    right_height = np.linalg.norm(ordered[2] - ordered[1])
    width = max(top_width, bottom_width)
    height = max(left_height, right_height)
    if min(width, height) <= 1:
        return 0.0

    short_to_long = min(width, height) / max(width, height)
    aspect_score = max(0.0, 1.0 - abs(short_to_long - CARD_ASPECT_RATIO) / 0.28)
    coverage = contour_area / image_area
    coverage_score = min(max(coverage / 0.55, 0.0), 1.0)
    return coverage_score * 0.45 + aspect_score * 0.35 + _corner_quality(points) * 0.20


def _min_area_candidate(contour: np.ndarray, image_area: float) -> tuple[np.ndarray, float] | None:
    contour_area = float(cv2.contourArea(contour))
    rectangle = cv2.minAreaRect(contour)
    rectangle_width, rectangle_height = rectangle[1]
    rectangle_area = float(rectangle_width * rectangle_height)
    if rectangle_area <= 1:
        return None

    rectangularity = min(max(contour_area / rectangle_area, 0.0), 1.0)
    if rectangularity < 0.62:
        return None

    points = cv2.boxPoints(rectangle).astype(np.float32)
    score = _candidate_score(points, contour_area, image_area) * 0.82 + rectangularity * 0.18
    return points, score


def _warp_card(image: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, int]:
    top_left, top_right, bottom_right, bottom_left = _order_points(points)
    width = max(
        int(round(np.linalg.norm(bottom_right - bottom_left))),
        int(round(np.linalg.norm(top_right - top_left))),
    )
    height = max(
        int(round(np.linalg.norm(top_right - bottom_right))),
        int(round(np.linalg.norm(top_left - bottom_left))),
    )
    width = max(width, 2)
    height = max(height, 2)

    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(
        np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32),
        destination,
    )
    warped = cv2.warpPerspective(image, transform, (width, height))
    if warped.shape[1] > warped.shape[0]:
        return cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE), 90
    return warped, 0


def _portrait_fallback(image: np.ndarray) -> tuple[np.ndarray, int]:
    if image.shape[1] > image.shape[0] * LANDSCAPE_ROTATION_RATIO:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), 90
    return image.copy(), 0


def _rotate_bound(image: np.ndarray, angle: float) -> np.ndarray:
    height, width = image.shape[:2]
    center = (width / 2, height / 2)
    transform = cv2.getRotationMatrix2D(center, angle, 1.0)
    cosine = abs(transform[0, 0])
    sine = abs(transform[0, 1])
    output_width = max(2, int(height * sine + width * cosine))
    output_height = max(2, int(height * cosine + width * sine))
    transform[0, 2] += output_width / 2 - center[0]
    transform[1, 2] += output_height / 2 - center[1]
    return cv2.warpAffine(
        image,
        transform,
        (output_width, output_height),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def _deskew_partial_card(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Deskew a partial card only when long horizontal edges strongly agree."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    minimum_line_length = max(40, round(min(image.shape[:2]) * 0.25))
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        80,
        minLineLength=minimum_line_length,
        maxLineGap=30,
    )
    if lines is None:
        return image, 0.0

    line_segments = np.asarray(lines).reshape(-1, 4)

    angles: list[float] = []
    for x1, y1, x2, y2 in line_segments:
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        length = math.hypot(x2 - x1, y2 - y1)
        if -35 <= angle <= 35:
            angles.extend([angle] * max(1, round(length / 100)))

    if len(angles) < 5:
        return image, 0.0

    median_angle = float(np.median(angles))
    agreeing = [angle for angle in angles if abs(angle - median_angle) <= 4]
    if len(agreeing) < len(angles) * 0.5 or not 3 <= abs(median_angle) <= 30:
        return image, 0.0
    return _rotate_bound(image, median_angle), median_angle


def _crop_visible_card_content(image: np.ndarray) -> np.ndarray:
    """Trim obvious neutral canvas around a deskewed partial card."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    mask = np.where((saturation >= 28) | (value <= 190), 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image

    contour = max(contours, key=cv2.contourArea)
    image_area = float(image.shape[0] * image.shape[1])
    if cv2.contourArea(contour) < image_area * 0.12:
        return image

    x, y, width, height = cv2.boundingRect(contour)
    padding_x = round(width * 0.025)
    padding_y = round(height * 0.025)
    x0 = max(0, x - padding_x)
    y0 = max(0, y - padding_y)
    x1 = min(image.shape[1], x + width + padding_x)
    y1 = min(image.shape[0], y + height + padding_y)
    cropped = image[y0:y1, x0:x1]
    return cropped if cropped.size else image


def _already_cropped_score(image: np.ndarray) -> float:
    height, width = image.shape[:2]
    if min(height, width) < ALREADY_CROPPED_MIN_DIMENSION or width >= height:
        return 0.0

    ratio = width / height
    difference = abs(ratio - CARD_ASPECT_RATIO)
    if difference > ALREADY_CROPPED_ASPECT_TOLERANCE:
        return 0.0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 12.0:
        return 0.0

    edges = cv2.Canny(gray, 60, 160)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)
    if edge_density < 0.008:
        return 0.0

    aspect_score = 1.0 - difference / ALREADY_CROPPED_ASPECT_TOLERANCE
    detail_score = min(edge_density / 0.12, 1.0)
    return min(0.78 + aspect_score * 0.16 + detail_score * 0.06, 0.99)


def _find_card_candidate(
    image: np.ndarray,
) -> tuple[np.ndarray | None, float, DetectionMethod, float]:
    height, width = image.shape[:2]
    scale = min(1.0, DETECTION_MAX_DIMENSION / max(height, width))
    analysis = (
        cv2.resize(
            image,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else image.copy()
    )

    gray = cv2.cvtColor(analysis, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    median = float(np.median(blurred))
    lower = int(max(25, 0.60 * median))
    upper = int(min(255, max(lower + 40, 1.40 * median)))
    edges = cv2.Canny(blurred, lower, upper)
    image_area = float(analysis.shape[0] * analysis.shape[1])
    best_points: np.ndarray | None = None
    best_score = 0.0
    best_method: DetectionMethod = "fallback"

    for kernel_size in DETECTION_CLOSE_KERNEL_SIZES:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:50]:
            contour_area = float(cv2.contourArea(contour))
            if contour_area < image_area * 0.08:
                continue

            perimeter = cv2.arcLength(contour, True)
            approximation = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(approximation) == 4 and cv2.isContourConvex(approximation):
                points = approximation.reshape(4, 2).astype(np.float32)
                score = min(_candidate_score(points, contour_area, image_area) + 0.03, 1.0)
                if score > best_score:
                    best_points = points
                    best_score = score
                    best_method = "perspective"

            rectangle_candidate = _min_area_candidate(contour, image_area)
            if rectangle_candidate is None:
                continue
            rectangle_points, rectangle_score = rectangle_candidate
            if rectangle_score > best_score:
                best_points = rectangle_points
                best_score = rectangle_score
                best_method = "min_area_rect"

    return best_points, best_score, best_method, scale


def detect_and_correct_card(image: np.ndarray) -> CorrectedCard:
    """Detect, normalize, and perspective-correct a Pokémon card image."""
    portrait, initial_rotation = _portrait_fallback(image)
    already_cropped_score = _already_cropped_score(portrait)
    best_points, best_score, best_method, scale = _find_card_candidate(image)

    candidate_coverage = 0.0
    if best_points is not None:
        analysis_area = float(round(image.shape[0] * scale) * round(image.shape[1] * scale))
        candidate_coverage = float(cv2.contourArea(best_points)) / max(analysis_area, 1.0)

    if already_cropped_score > 0 and candidate_coverage >= 0.80:
        return CorrectedCard(
            image=portrait,
            detected=True,
            confidence=float(round(already_cropped_score, 4)),
            rotation_degrees=initial_rotation,
            method="already_cropped",
            warning=None,
        )

    if best_points is not None and best_score >= 0.45:
        original_points = best_points / scale
        corrected, rotation = _warp_card(image, original_points)
        warning = None
        if best_score < 0.62:
            warning = "The card border was detected with limited confidence; verify the crop."
        return CorrectedCard(
            image=corrected,
            detected=True,
            confidence=float(round(min(best_score, 1.0), 4)),
            rotation_degrees=rotation,
            method=best_method,
            warning=warning,
        )

    if already_cropped_score > 0:
        return CorrectedCard(
            image=portrait,
            detected=True,
            confidence=float(round(already_cropped_score, 4)),
            rotation_degrees=initial_rotation,
            method="already_cropped",
            warning=None,
        )

    fallback, deskew_angle = _deskew_partial_card(portrait)
    warning = "No reliable full card border was detected; the visible image is being used."
    if deskew_angle:
        fallback = _crop_visible_card_content(fallback)
        warning += " A strong partial border was used to reduce tilt."
    return CorrectedCard(
        image=fallback,
        detected=False,
        confidence=0.0,
        rotation_degrees=initial_rotation,
        method="fallback",
        warning=warning,
    )


def _preview(image: np.ndarray, *, quality: int) -> ImagePreview:
    height, width = image.shape[:2]
    scale = min(1.0, PREVIEW_MAX_DIMENSION / max(height, width))
    preview = (
        cv2.resize(
            image,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else image
    )
    success, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise ImagePipelineError("The processed image could not be encoded for preview.")
    data = base64.b64encode(encoded.tobytes()).decode("ascii")
    return ImagePreview(
        mime_type="image/jpeg",
        data_url=f"data:image/jpeg;base64,{data}",
        width=int(preview.shape[1]),
        height=int(preview.shape[0]),
    )


def process_card_image_with_pixels(
    payload: bytes,
    *,
    filename: str,
    declared_content_type: str | None = None,
) -> ProcessedScan:
    """Run the scan while retaining normalized pixels for private visual matching."""
    started = time.perf_counter()
    original, actual_content_type = _decode_image(payload)
    correction = detect_and_correct_card(original)

    try:
        ocr = analyze_ocr(correction.image)
    except OcrProcessingError as error:
        raise ImagePipelineError(str(error), status_code=500) from error

    corrected = correction.image
    if ocr.orientation_degrees == 180:
        corrected = cv2.rotate(corrected, cv2.ROTATE_180)

    result = ScanResult(
        filename=filename or "uploaded-card",
        content_type=actual_content_type,
        original=_preview(original, quality=88),
        corrected=_preview(corrected, quality=92),
        detection=CardDetection(
            detected=correction.detected,
            confidence=correction.confidence,
            rotation_degrees=(correction.rotation_degrees + ocr.orientation_degrees) % 360,
            method=correction.method,
            warning=correction.warning,
        ),
        ocr=ocr,
        processing_ms=max(0, round((time.perf_counter() - started) * 1000)),
    )
    return ProcessedScan(result=result, corrected_image=corrected)


def process_card_image(
    payload: bytes,
    *,
    filename: str,
    declared_content_type: str | None = None,
) -> ScanResult:
    """Compatibility wrapper returning the public scan model only."""
    return process_card_image_with_pixels(
        payload,
        filename=filename,
        declared_content_type=declared_content_type,
    ).result
