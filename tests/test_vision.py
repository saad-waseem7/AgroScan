from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import make_leaf
from PIL import Image

from core import vision
from core.vision import InvalidImageError, check_leaf, load_image, to_model_input


@pytest.mark.parametrize("suffix", ["jpg", "png", "webp"])
def test_loads_supported_formats(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"a.{suffix}"
    Image.fromarray(make_leaf()).save(path)
    image = load_image(path)
    assert image.shape == (256, 256, 3)
    assert image.dtype == np.uint8


@pytest.mark.parametrize("payload", [b"", b"not an image", b"<svg></svg>"])
def test_rejects_non_images(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "bad.jpg"
    path.write_bytes(payload)
    with pytest.raises(InvalidImageError, match="Could not read"):
        load_image(path)


@pytest.mark.parametrize("image_format", ["GIF", "BMP", "TIFF"])
def test_rejects_unsupported_formats(tmp_path: Path, image_format: str) -> None:
    path = tmp_path / "image.jpg"  # the content decides, not the file name
    Image.fromarray(make_leaf()).save(path, format=image_format)
    with pytest.raises(InvalidImageError):
        load_image(path)


@pytest.mark.parametrize("suffix", ["jpg", "png", "webp"])
def test_rejects_truncated_files(leaf_file: Path, suffix: str) -> None:
    path = leaf_file.with_name(f"cut.{suffix}")
    Image.open(leaf_file).save(path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(InvalidImageError):
        load_image(path)


def test_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InvalidImageError):
        load_image(tmp_path / "gone.png")


def test_file_size_limit(leaf_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    size = leaf_file.stat().st_size
    monkeypatch.setattr(vision, "MAX_FILE_BYTES", size)
    load_image(leaf_file)
    monkeypatch.setattr(vision, "MAX_FILE_BYTES", size - 1)
    with pytest.raises(InvalidImageError, match="larger"):
        load_image(leaf_file)


@pytest.mark.parametrize(("size", "ok"), [((32, 32), True), ((31, 200), False), ((200, 31), False)])
def test_minimum_size(tmp_path: Path, size: tuple[int, int], ok: bool) -> None:
    path = tmp_path / "s.png"
    Image.new("RGB", size, "green").save(path)
    if ok:
        load_image(path)
    else:
        with pytest.raises(InvalidImageError, match="too small"):
            load_image(path)


def test_pixel_limit(tmp_path: Path) -> None:
    path = tmp_path / "huge.png"
    Image.new("1", (8000, 6300)).save(path)  # 50.4 megapixels, tiny file
    with pytest.raises(InvalidImageError, match="too many pixels"):
        load_image(path)


def test_applies_exif_orientation(tmp_path: Path) -> None:
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 degrees to display
    Image.new("RGB", (100, 60)).save(path, exif=exif)
    assert load_image(path).shape[:2] == (100, 60)


def test_transparency_becomes_white(tmp_path: Path) -> None:
    path = tmp_path / "t.png"
    Image.new("RGBA", (64, 64), (255, 0, 0, 0)).save(path)
    assert (load_image(path) == 255).all()


@pytest.mark.parametrize("mode", ["L", "P", "1"])
def test_converts_other_modes_to_rgb(tmp_path: Path, mode: str) -> None:
    path = tmp_path / "m.png"
    Image.new(mode, (64, 64)).save(path)
    assert load_image(path).shape == (64, 64, 3)


def test_converts_cmyk_jpeg(tmp_path: Path) -> None:
    path = tmp_path / "c.jpg"
    Image.new("CMYK", (64, 64)).save(path)
    assert load_image(path).shape == (64, 64, 3)


def test_rejects_16_bit(tmp_path: Path) -> None:
    path = tmp_path / "deep.png"
    Image.fromarray(np.full((64, 64), 40000, np.uint16)).save(path)
    with pytest.raises(InvalidImageError, match="16-bit"):
        load_image(path)


@pytest.mark.parametrize("side", [64, 256, 1024, 3000])
def test_gate_accepts_leaf_at_any_resolution(side: int) -> None:
    result = check_leaf(make_leaf(side))
    assert result.accepted, result


@pytest.mark.parametrize("color", [(0, 0, 0), (255, 255, 255), (128, 128, 128), (30, 60, 220)])
def test_gate_rejects_colorless_or_blue(color: tuple[int, int, int]) -> None:
    result = check_leaf(np.full((256, 256, 3), color, np.uint8))
    assert not result.accepted
    assert "leaf colours" in result.reason


def test_gate_rejects_flat_green() -> None:
    result = check_leaf(np.full((256, 256, 3), (60, 140, 50), np.uint8))
    assert not result.accepted
    assert "blurry or uniform" in result.reason


def test_model_input_shape_and_range(leaf: np.ndarray) -> None:
    batch = to_model_input(leaf)
    assert batch.shape == (1, 128, 128, 3)
    assert batch.dtype == np.float32
    assert 1 < batch.max() <= 255  # not scaled to 0..1


@pytest.mark.parametrize("shape", [(256, 256), (200, 120), (64, 64)])
def test_model_input_matches_training_resize(shape: tuple[int, int]) -> None:
    tf = pytest.importorskip("tensorflow")
    image = np.random.default_rng(0).integers(0, 256, (*shape, 3), dtype=np.uint8)
    expected = tf.image.resize(image, (128, 128), method="bilinear").numpy()
    np.testing.assert_allclose(to_model_input(image)[0], expected, atol=1e-3)


def test_model_input_area_averages_large_images() -> None:
    image = np.random.default_rng(1).integers(0, 256, (1000, 1200, 3), dtype=np.uint8)
    source = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(to_model_input(image), to_model_input(source))
