from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image

from tcg_arena_intake_app.config import MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS
from tcg_arena_intake_app.models import OcrAnalysis
from tcg_arena_intake_app.services.image_pipeline import (
    CARD_ASPECT_RATIO,
    CorrectedCard,
    ImagePipelineError,
    _decode_image,
    _deskew_partial_card,
    detect_and_correct_card,
    process_card_image,
    process_card_image_with_pixels,
)


def _skewed_card() -> np.ndarray:
    card = np.full((616, 440, 3), 238, dtype=np.uint8)
    cv2.rectangle(card, (7, 7), (432, 608), (15, 15, 15), 14)
    cv2.rectangle(card, (32, 92), (408, 420), (90, 155, 210), -1)
    canvas = np.full((820, 900, 3), 28, dtype=np.uint8)
    source = np.array([[0, 0], [439, 0], [439, 615], [0, 615]], dtype=np.float32)
    destination = np.array([[210, 80], [680, 145], [735, 730], [135, 690]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source, destination)
    warped = cv2.warpPerspective(card, transform, (canvas.shape[1], canvas.shape[0]))
    mask = cv2.warpPerspective(np.full(card.shape[:2], 255, dtype=np.uint8), transform, (900, 820))
    canvas[mask > 0] = warped[mask > 0]
    return canvas


def test_detects_and_corrects_skewed_card() -> None:
    result = detect_and_correct_card(_skewed_card())

    assert result.detected is True
    assert result.method in {"perspective", "min_area_rect"}
    assert result.confidence >= 0.45
    assert result.image.shape[0] > result.image.shape[1]
    ratio = result.image.shape[1] / result.image.shape[0]
    assert abs(ratio - CARD_ASPECT_RATIO) < 0.12


def test_recognizes_full_frame_rounded_card_as_already_cropped() -> None:
    image = np.full((880, 630, 3), 238, dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (619, 869), (18, 18, 18), 20)
    cv2.rectangle(image, (40, 110), (590, 720), (80, 160, 220), -1)
    cv2.putText(
        image,
        "Mega Greninja ex",
        (55, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (10, 10, 10),
        3,
    )

    result = detect_and_correct_card(image)

    assert result.detected is True
    assert result.method == "already_cropped"
    assert result.confidence >= 0.80
    assert result.image.shape == image.shape
    assert result.warning is None


def test_uses_min_area_rectangle_for_rounded_perspective_card() -> None:
    card_height, card_width = 616, 440
    card = np.full((card_height, card_width, 3), 238, dtype=np.uint8)
    mask = np.zeros((card_height, card_width), dtype=np.uint8)
    radius = 38

    cv2.rectangle(mask, (radius, 0), (card_width - radius - 1, card_height - 1), 255, -1)
    cv2.rectangle(mask, (0, radius), (card_width - 1, card_height - radius - 1), 255, -1)
    for center in (
        (radius, radius),
        (card_width - radius - 1, radius),
        (radius, card_height - radius - 1),
        (card_width - radius - 1, card_height - radius - 1),
    ):
        cv2.circle(mask, center, radius, 255, -1)

    cv2.rectangle(card, (30, 80), (410, 500), (80, 160, 220), -1)
    canvas = np.full((820, 900, 3), 28, dtype=np.uint8)
    source = np.array(
        [
            [0, 0],
            [card_width - 1, 0],
            [card_width - 1, card_height - 1],
            [0, card_height - 1],
        ],
        dtype=np.float32,
    )
    destination = np.array(
        [[210, 80], [680, 145], [735, 730], [135, 690]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, destination)
    warped_card = cv2.warpPerspective(card, transform, (900, 820))
    warped_mask = cv2.warpPerspective(mask, transform, (900, 820))
    canvas[warped_mask > 0] = warped_card[warped_mask > 0]

    result = detect_and_correct_card(canvas)

    assert result.detected is True
    assert result.method == "min_area_rect"
    assert result.confidence >= 0.45
    assert result.image.shape[0] > result.image.shape[1]


def test_fallback_is_safe_when_no_border_is_detected() -> None:
    image = np.full((500, 350, 3), 127, dtype=np.uint8)
    result = detect_and_correct_card(image)

    assert result.detected is False
    assert result.method == "fallback"
    assert result.confidence == 0.0
    assert result.image.shape == image.shape
    assert result.warning is not None


def test_fallback_normalizes_landscape_to_portrait() -> None:
    image = np.full((260, 460, 3), 127, dtype=np.uint8)
    result = detect_and_correct_card(image)

    assert result.detected is False
    assert result.rotation_degrees == 90
    assert result.image.shape[:2] == (460, 260)


def test_nearly_square_partial_image_is_not_rotated_just_two_pixels_wider() -> None:
    image = np.full((500, 502, 3), 127, dtype=np.uint8)
    result = detect_and_correct_card(image)

    assert result.detected is False
    assert result.rotation_degrees == 0
    assert result.image.shape[:2] == (500, 502)


def test_decode_respects_exif_orientation() -> None:
    image = Image.new("RGB", (320, 180), "white")
    exif = image.getexif()
    exif[274] = 6
    payload = BytesIO()
    image.save(payload, format="JPEG", exif=exif)

    decoded, content_type = _decode_image(payload.getvalue())

    assert content_type == "image/jpeg"
    assert decoded.shape[:2] == (320, 180)


def test_decode_accepts_jpeg_compatible_mpo_first_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = BytesIO()
    Image.new("RGB", (320, 440), "white").save(payload, format="JPEG")
    original_open = Image.open

    def open_as_mpo(*args: object, **kwargs: object) -> Image.Image:
        opened = original_open(*args, **kwargs)
        opened.format = "MPO"
        return opened

    monkeypatch.setattr(Image, "open", open_as_mpo)

    decoded, content_type = _decode_image(payload.getvalue())

    assert content_type == "image/jpeg"
    assert decoded.shape[:2] == (440, 320)


def test_decode_rejects_unsafe_dimensions_before_full_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fail_load(self: Image.Image) -> None:
        calls.append("load")
        raise AssertionError("load should not run for oversized headers")

    payload = BytesIO()
    Image.new("RGB", (MAX_IMAGE_DIMENSION + 1, 2), "white").save(payload, format="PNG")
    monkeypatch.setattr(Image.Image, "load", fail_load)

    with pytest.raises(ImagePipelineError) as error:
        _decode_image(payload.getvalue())

    assert error.value.status_code == 413
    assert calls == []


def test_decode_rejects_unsafe_pixel_count_before_full_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fail_load(self: Image.Image) -> None:
        calls.append("load")
        raise AssertionError("load should not run for oversized headers")

    side = int(MAX_IMAGE_PIXELS**0.5) + 1
    payload = BytesIO()
    Image.new("RGB", (side, side), "white").save(payload, format="PNG")
    monkeypatch.setattr(Image.Image, "load", fail_load)

    with pytest.raises(ImagePipelineError) as error:
        _decode_image(payload.getvalue())

    assert error.value.status_code == 413
    assert calls == []


@pytest.mark.parametrize("nested_shape", [False, True])
def test_partial_deskew_accepts_opencv_hough_line_shapes(
    monkeypatch: pytest.MonkeyPatch,
    nested_shape: bool,
) -> None:
    image = np.full((500, 350, 3), 127, dtype=np.uint8)
    line_segments = np.array(
        [
            [20, 80, 220, 115],
            [30, 130, 230, 165],
            [40, 180, 240, 215],
            [50, 230, 250, 265],
            [60, 280, 260, 315],
            [70, 330, 270, 365],
        ],
        dtype=np.int32,
    )
    hough_lines = (
        line_segments.reshape(-1, 1, 4)
        if nested_shape
        else line_segments
    )

    monkeypatch.setattr(
        cv2,
        "HoughLinesP",
        lambda *_args, **_kwargs: hough_lines,
    )

    corrected, angle = _deskew_partial_card(image)

    assert angle == pytest.approx(9.926, abs=0.01)
    assert corrected.shape != image.shape


def test_processed_scan_keeps_lossless_oriented_pixels_private(
    monkeypatch: pytest.MonkeyPatch,
    jpeg_card_bytes: bytes,
) -> None:
    corrected = np.arange(24 * 18 * 3, dtype=np.uint8).reshape(24, 18, 3)

    monkeypatch.setattr(
        "tcg_arena_intake_app.services.image_pipeline.detect_and_correct_card",
        lambda _image: CorrectedCard(
            image=corrected.copy(),
            detected=True,
            confidence=0.91,
            rotation_degrees=0,
            method="perspective",
            warning=None,
        ),
    )
    monkeypatch.setattr(
        "tcg_arena_intake_app.services.image_pipeline.analyze_ocr",
        lambda _image: OcrAnalysis(
            orientation_degrees=180,
            confidence=0.8,
            selected_language="en",
            language_confidence=1.0,
        ),
    )

    processed = process_card_image_with_pixels(
        jpeg_card_bytes,
        filename="card.jpg",
        declared_content_type="image/jpeg",
    )

    assert np.array_equal(processed.corrected_image, cv2.rotate(corrected, cv2.ROTATE_180))
    assert processed.result.corrected.width == 18
    assert processed.result.corrected.height == 24
    assert "corrected_image" not in processed.result.model_dump()


def test_public_image_pipeline_wrapper_returns_only_scan_model(
    monkeypatch: pytest.MonkeyPatch,
    jpeg_card_bytes: bytes,
) -> None:
    monkeypatch.setattr(
        "tcg_arena_intake_app.services.image_pipeline.analyze_ocr",
        lambda _image: OcrAnalysis(
            orientation_degrees=0,
            confidence=0.8,
            selected_language="en",
            language_confidence=1.0,
        ),
    )
    processed = process_card_image_with_pixels(
        jpeg_card_bytes,
        filename="card.jpg",
        declared_content_type="image/jpeg",
    )
    monkeypatch.setattr(
        "tcg_arena_intake_app.services.image_pipeline.process_card_image_with_pixels",
        lambda *_args, **_kwargs: processed,
    )

    result = process_card_image(
        jpeg_card_bytes,
        filename="card.jpg",
        declared_content_type="image/jpeg",
    )

    assert result is processed.result
