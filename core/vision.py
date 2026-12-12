"""Image decoding, validation and preprocessing. Has no TensorFlow dependency."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image, ImageOps

RGBImage = npt.NDArray[np.uint8]

ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 50_000_000
MIN_SIDE = 32

# Side length of the dataset images the model was trained from.
SOURCE_SIDE = 256
MODEL_SIDE = 128

# Gate thresholds, in percent of pixels, measured with the long side capped at SOURCE_SIDE.
MIN_LEAF_COLOR_PERCENT = 10.0
MIN_EDGE_PERCENT = 1.0


class InvalidImageError(ValueError):
    """The upload cannot be analysed. The message is safe to show to users."""


@dataclass(frozen=True, slots=True)
class GateResult:
    accepted: bool
    leaf_color_percent: float
    edge_percent: float
    reason: str = ""


def load_image(path: str | Path) -> RGBImage:
    """Decode an upload into an upright RGB array, or raise InvalidImageError."""
    path = Path(path)
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise InvalidImageError("File is larger than 16 MB.")
        with Image.open(path, formats=ALLOWED_FORMATS) as image:
            # The header gives the size, so this runs before the pixels are decoded.
            _check_dimensions(*image.size)
            image.load()
            return _to_rgb(ImageOps.exif_transpose(image))
    except InvalidImageError:
        raise
    except Image.DecompressionBombError as exc:
        raise InvalidImageError("Image has too many pixels.") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        # Pillow raises each of these for unsupported, truncated or corrupt data.
        raise InvalidImageError(
            "Could not read the image. Upload an intact JPEG, PNG or WebP file."
        ) from exc


def _check_dimensions(width: int, height: int) -> None:
    if width * height > MAX_PIXELS:
        raise InvalidImageError("Image has too many pixels (limit: 50 megapixels).")
    if min(width, height) < MIN_SIDE:
        raise InvalidImageError(f"Image is too small (minimum {MIN_SIDE} px per side).")


def _to_rgb(image: Image.Image) -> RGBImage:
    if image.mode.startswith(("I", "F")):
        # Pillow clips rather than rescales these on conversion to RGB.
        raise InvalidImageError("16-bit and floating point images are not supported.")
    if image.has_transparency_data:
        # Plain conversion would expose whatever colour hides under transparent pixels.
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _shrink(image: RGBImage, width: int, height: int) -> RGBImage:
    if (width, height) == (image.shape[1], image.shape[0]):
        return image
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return np.asarray(resized, dtype=np.uint8)


def check_leaf(image: RGBImage) -> GateResult:
    """Heuristic filter for blank, flat or colourless images.

    It measures leaf-like colour and texture. It does not recognise leaves, so
    skin, food, animals and painted surfaces can pass.
    """
    height, width = image.shape[:2]
    # Edge density depends on resolution, so measure every image at a comparable scale.
    scale = min(1.0, SOURCE_SIDE / max(height, width))
    small = _shrink(image, max(1, round(width * scale)), max(1, round(height * scale)))

    # Hue 5 to 85 covers brown, yellow and green tissue.
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([5, 40, 20]), np.array([85, 255, 255]))
    color_percent = 100.0 * cv2.countNonZero(mask) / mask.size

    edges = cv2.Canny(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), 50, 150)
    edge_percent = 100.0 * cv2.countNonZero(edges) / edges.size

    reason = ""
    if color_percent < MIN_LEAF_COLOR_PERCENT:
        reason = "No leaf colours found. Upload a clear photo of a single crop leaf."
    elif edge_percent < MIN_EDGE_PERCENT:
        reason = "The image is too blurry or uniform. Upload a sharper leaf photo."
    return GateResult(not reason, color_percent, edge_percent, reason)


def to_model_input(image: RGBImage) -> npt.NDArray[np.float32]:
    """Return a (1, 128, 128, 3) batch of RGB values in the 0 to 255 range.

    Plain bilinear resizing matches the Keras `image_dataset_from_directory`
    default. Nearest-neighbour resizing costs this model about 12 points of
    accuracy (scripts/evaluate.py prints both figures). Larger photos are first area-averaged
    down to the training source size to avoid aliasing.
    """
    height, width = image.shape[:2]
    source = _shrink(image, min(width, SOURCE_SIDE), min(height, SOURCE_SIDE))
    resized = cv2.resize(
        source.astype(np.float32), (MODEL_SIDE, MODEL_SIDE), interpolation=cv2.INTER_LINEAR
    )
    return np.asarray(resized, dtype=np.float32)[np.newaxis]
