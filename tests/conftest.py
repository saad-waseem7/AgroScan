from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image


def make_leaf(side: int = 256) -> np.ndarray:
    """A synthetic textured green leaf with brown spots on a grey background."""
    image = np.full((256, 256, 3), 150, np.uint8)
    cv2.ellipse(image, (128, 128), (105, 70), 30, 0, 360, (60, 140, 50), -1)
    for offset in range(-80, 81, 20):
        cv2.line(
            image, (128 + offset // 2, 128 + offset // 4), (128 + offset, 60), (110, 180, 90), 2
        )
    for centre in ((100, 120), (150, 150), (140, 100), (90, 150)):
        cv2.circle(image, centre, 9, (130, 90, 40), -1)
    return cv2.resize(image, (side, side), interpolation=cv2.INTER_CUBIC)


@pytest.fixture
def leaf() -> np.ndarray:
    return make_leaf()


@pytest.fixture
def leaf_file(tmp_path: Path) -> Path:
    path = tmp_path / "leaf.png"
    Image.fromarray(make_leaf()).save(path)
    return path
