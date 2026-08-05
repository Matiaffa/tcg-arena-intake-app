from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_data() -> dict[str, Any]:
    return {
        name: json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("series", "serie", "set")
    }


@pytest.fixture
def jpeg_card_bytes() -> bytes:
    image = np.full((620, 440, 3), 245, dtype=np.uint8)
    cv2.rectangle(image, (12, 12), (427, 607), (20, 20, 20), 12)
    cv2.putText(image, "Pikachu ex", (45, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)
    cv2.putText(image, "025/165", (250, 570), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    return encoded.tobytes()
