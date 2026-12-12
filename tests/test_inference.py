from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.inference import (
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    MODEL_PATH,
    Classifier,
    ModelUnavailableError,
    Predictor,
    RejectedImageError,
    display_names,
    load_predictor,
)


def fake(*top: tuple[int, float]) -> Predictor:
    def predict(batch: np.ndarray) -> np.ndarray:
        output = np.zeros((1, len(CLASS_NAMES)), np.float32)
        selected = {index for index, _ in top}
        for index, score in top:
            output[0, index] = score
        remaining = 1.0 - float(output.sum())
        if remaining < -1e-6:
            raise ValueError("Test probabilities must sum to at most one.")
        unselected = [index for index in range(len(CLASS_NAMES)) if index not in selected]
        if unselected:
            output[0, unselected] = max(0.0, remaining) / len(unselected)
        return output

    return predict


def test_class_names_are_in_training_order() -> None:
    assert len(CLASS_NAMES) == len(set(CLASS_NAMES)) == 38
    assert list(CLASS_NAMES) == sorted(CLASS_NAMES)


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("Apple___Apple_scab", ("Apple", "Apple scab")),
        ("Corn_(maize)___Common_rust_", ("Corn (maize)", "Common rust")),
        ("Orange___Haunglongbing_(Citrus_greening)", ("Orange", "Huanglongbing (Citrus greening)")),
    ],
)
def test_display_names(key: str, expected: tuple[str, str]) -> None:
    assert display_names(key) == expected


def test_returns_ranked_candidates(leaf: np.ndarray) -> None:
    prediction = Classifier(lambda: fake((3, 0.2), (21, 0.75), (1, 0.05))).classify(leaf)
    assert [c.class_name for c in prediction.candidates] == [CLASS_NAMES[i] for i in (21, 3, 1)]
    assert prediction.best.plant == "Potato"
    assert not prediction.is_uncertain


@pytest.mark.parametrize(
    ("score", "uncertain"),
    [(CONFIDENCE_THRESHOLD, False), (CONFIDENCE_THRESHOLD - 0.01, True)],
)
def test_uncertainty_boundary(leaf: np.ndarray, score: float, uncertain: bool) -> None:
    # float32 rounds 0.70 down slightly, so use the next representable value up.
    value = float(np.nextafter(np.float32(score), np.float32(1)))
    assert Classifier(lambda: fake((0, value))).classify(leaf).is_uncertain is uncertain


def test_gate_runs_before_model_loading() -> None:
    def explode() -> Predictor:
        raise AssertionError("model must not load for a rejected image")

    with pytest.raises(RejectedImageError):
        Classifier(explode).classify(np.zeros((256, 256, 3), np.uint8))


@pytest.mark.parametrize(
    "output",
    [
        np.full((1, 38), np.nan),
        np.zeros((1, 10)),
        np.zeros((38,)),
        np.zeros((1, 38)),
        np.full((1, 38), 1.0),
        np.array([[-0.1] + [1.1 / 37] * 37], dtype=np.float32),
    ],
)
def test_invalid_model_output(leaf: np.ndarray, output: np.ndarray) -> None:
    with pytest.raises(ModelUnavailableError):
        Classifier(lambda: lambda batch: output).classify(leaf)


def test_model_loads_once(leaf: np.ndarray) -> None:
    calls: list[int] = []

    def loader() -> Predictor:
        calls.append(1)
        return fake((0, 1.0))

    classifier = Classifier(loader)
    classifier.classify(leaf)
    classifier.classify(leaf)
    assert len(calls) == 1


def test_missing_model(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailableError, match="missing"):
        load_predictor(tmp_path / "none.h5")


def test_lfs_pointer(tmp_path: Path) -> None:
    path = tmp_path / "m.h5"
    path.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
    with pytest.raises(ModelUnavailableError, match="git lfs pull"):
        load_predictor(path)


def test_corrupt_model(tmp_path: Path) -> None:
    pytest.importorskip("tensorflow")
    path = tmp_path / "m.h5"
    path.write_bytes(b"garbage" * 100)
    with pytest.raises(ModelUnavailableError, match="could not be loaded"):
        load_predictor(path)


def test_wrong_model_shape(tmp_path: Path) -> None:
    tf = pytest.importorskip("tensorflow")
    model = tf.keras.Sequential(
        [tf.keras.Input((8, 8, 3)), tf.keras.layers.Flatten(), tf.keras.layers.Dense(2)]
    )
    path = tmp_path / "m.h5"
    model.save(path)
    with pytest.raises(ModelUnavailableError, match="shape"):
        load_predictor(path)


@pytest.mark.model
def test_real_model_outputs_probabilities(leaf: np.ndarray) -> None:
    try:
        predict = load_predictor(MODEL_PATH)
    except ModelUnavailableError as exc:
        pytest.skip(str(exc))
    output = predict(np.repeat(leaf[None, :128, :128].astype(np.float32), 2, axis=0))
    assert output.shape == (2, 38)
    np.testing.assert_allclose(output.sum(axis=1), 1.0, atol=1e-5)
