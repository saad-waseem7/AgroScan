"""Model loading and disease classification."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from core.vision import MODEL_SIDE, RGBImage, check_leaf, to_model_input

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_model.h5"

# Below this top score the result is reported as uncertain and no treatment is shown.
CONFIDENCE_THRESHOLD = 0.70
TOP_K = 3

# Order is the alphabetical order of the training class folders. Do not reorder.
CLASS_NAMES: tuple[str, ...] = (
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
)

Predictor = Callable[[npt.NDArray[np.float32]], npt.NDArray[np.float32]]


class ModelUnavailableError(RuntimeError):
    """The model cannot be used. The message is safe to show to users."""


class RejectedImageError(ValueError):
    """The leaf filter refused the image. The message is safe to show to users."""


@dataclass(frozen=True, slots=True)
class Candidate:
    class_name: str
    plant: str
    condition: str
    score: float


@dataclass(frozen=True, slots=True)
class Prediction:
    candidates: tuple[Candidate, ...]

    @property
    def best(self) -> Candidate:
        return self.candidates[0]

    @property
    def is_uncertain(self) -> bool:
        return self.best.score < CONFIDENCE_THRESHOLD


def display_names(class_name: str) -> tuple[str, str]:
    """Turn a dataset folder name into readable plant and condition names."""
    plant, _, condition = class_name.partition("___")
    # The dataset misspells Huanglongbing. The key stays as is to match the data.
    condition = condition.replace("Haunglongbing", "Huanglongbing")
    return plant.replace("_", " ").strip(), condition.replace("_", " ").strip()


def load_predictor(path: Path = MODEL_PATH) -> Predictor:
    """Load the Keras model and verify that its shapes match this application."""
    if not path.is_file():
        raise ModelUnavailableError("Model file is missing. See the README setup steps.")
    with path.open("rb") as handle:
        if handle.read(40).startswith(b"version https://git-lfs"):
            raise ModelUnavailableError(
                "Model file is a Git LFS pointer. Run `git lfs pull` and restart."
            )
    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(path, compile=False)
    except Exception as exc:  # Keras raises many unrelated types for bad files.
        logger.exception("Could not load model from %s", path)
        raise ModelUnavailableError("Model could not be loaded. Check the server log.") from exc

    expected_in = (None, MODEL_SIDE, MODEL_SIDE, 3)
    expected_out = (None, len(CLASS_NAMES))
    if tuple(model.input_shape) != expected_in or tuple(model.output_shape) != expected_out:
        logger.error("Model shapes %s -> %s", model.input_shape, model.output_shape)
        raise ModelUnavailableError("Model shape does not match this application.")

    def predict(batch: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        return np.asarray(model(batch, training=False), dtype=np.float32)

    return predict


class Classifier:
    """Loads the model once, on first use, and classifies validated RGB images."""

    def __init__(self, loader: Callable[[], Predictor] = load_predictor) -> None:
        self._loader = loader
        self._predictor: Predictor | None = None
        self._lock = threading.Lock()

    def load(self) -> Predictor:
        with self._lock:
            if self._predictor is None:
                self._predictor = self._loader()
            return self._predictor

    def classify(self, image: RGBImage) -> Prediction:
        gate = check_leaf(image)
        if not gate.accepted:
            raise RejectedImageError(gate.reason)

        output = self.load()(to_model_input(image))
        valid_shape = output.shape == (1, len(CLASS_NAMES))
        valid_values = np.isfinite(output).all() and (output >= 0).all() and (output <= 1).all()
        normalized = valid_shape and np.allclose(output.sum(axis=1), 1.0, atol=1e-3)
        if not valid_shape or not valid_values or not normalized:
            logger.error("Invalid model probability output with shape %s", output.shape)
            raise ModelUnavailableError("The model returned an invalid result.")

        scores = output[0]
        order = np.argsort(scores)[::-1][:TOP_K]
        return Prediction(
            tuple(
                Candidate(CLASS_NAMES[i], *display_names(CLASS_NAMES[i]), float(scores[i]))
                for i in order
            )
        )
