from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gradio")

from gradio_client import Client, handle_file

import app
from core import chat
from core.inference import CLASS_NAMES, Classifier, ModelUnavailableError, Predictor


def scoring(score: float) -> Predictor:
    def predict(batch: np.ndarray) -> np.ndarray:
        output = np.full((1, len(CLASS_NAMES)), (1.0 - score) / (len(CLASS_NAMES) - 1), np.float32)
        output[0, CLASS_NAMES.index("Potato___Late_blight")] = score
        return output

    return predict


def test_confident_result(monkeypatch: pytest.MonkeyPatch, leaf_file: Path) -> None:
    monkeypatch.setattr(app, "classifier", Classifier(lambda: scoring(0.99)))
    plant, condition, score, bio, org, cul, status, diagnosis = app.handle_prediction(
        str(leaf_file)
    )
    assert (plant, condition, score) == ("Potato", "Late blight", "99.0%")
    assert all("<li>" in html for html in (bio, org, cul))
    assert app.SAFETY_NOTE in status
    assert diagnosis is not None and "Late blight" in diagnosis


def test_uncertain_result_withholds_treatment(
    monkeypatch: pytest.MonkeyPatch, leaf_file: Path
) -> None:
    monkeypatch.setattr(app, "classifier", Classifier(lambda: scoring(0.4)))
    outputs = app.handle_prediction(str(leaf_file))
    assert outputs[:2] == ("Uncertain", "Uncertain")
    assert all("<li>" not in html for html in outputs[3:6])
    assert "Closest matches" in outputs[6]
    assert outputs[7] is None


@pytest.mark.parametrize("path", [None, "", "/does/not/exist.png"])
def test_missing_image(path: str | None) -> None:
    outputs = app.handle_prediction(path)
    assert outputs[6].startswith("❌") and outputs[7] is None


def test_model_unavailable(monkeypatch: pytest.MonkeyPatch, leaf_file: Path) -> None:
    def loader() -> Predictor:
        raise ModelUnavailableError("Model file is missing.")

    monkeypatch.setattr(app, "classifier", Classifier(loader))
    assert "Model file is missing" in app.handle_prediction(str(leaf_file))[6]


def test_unexpected_error_is_not_leaked(monkeypatch: pytest.MonkeyPatch, leaf_file: Path) -> None:
    def loader() -> Predictor:
        raise RuntimeError("secret /internal/path")

    monkeypatch.setattr(app, "classifier", Classifier(loader))
    status = app.handle_prediction(str(leaf_file))[6]
    assert "Analysis failed" in status and "secret" not in status


def test_panel_escapes_html() -> None:
    rendered = app.panel("bio", "x", "T", ["<img src=x onerror=alert(1)>"], "")
    assert "<img" not in rendered and "&lt;img" in rendered


def test_chat_success_extends_history(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str | None] = []

    def ask(question: str, history: list[chat.Message], diagnosis: str | None) -> str:
        seen.append(diagnosis)
        return "answer"

    monkeypatch.setattr(chat, "ask", ask)
    shown, stored, box = app.handle_chat("q", None, "ctx")
    assert (
        shown
        == stored
        == [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "answer"},
        ]
    )
    assert box == "" and seen == ["ctx"]


def test_chat_error_is_not_stored(monkeypatch: pytest.MonkeyPatch) -> None:
    def ask(*args: object) -> str:
        raise chat.ChatError("down")

    monkeypatch.setattr(chat, "ask", ask)
    shown, stored, box = app.handle_chat("q", [], None)
    assert stored == [] and box == "q"
    assert shown[-1]["content"] == "⚠️ down"


def test_blank_chat_does_nothing() -> None:
    assert app.handle_chat("  ", [], None) == ([], [], "")


def test_ui_builds() -> None:
    assert app.build_app().fns


def test_clearing_and_removing_are_wired() -> None:
    config = app.build_app().get_config_file()
    triggers = [
        event for dep in config["dependencies"] for _, event in dep["targets"] if dep["cancels"]
    ]
    assert sorted(triggers) == ["change", "clear"]


@pytest.mark.parametrize(
    ("content", "expected"),
    [(b"not an image", "Could not read"), (b"", "Could not read")],
)
def test_bad_upload_reaches_our_validation(tmp_path: Path, content: bytes, expected: str) -> None:
    """Goes through the real server, including Gradio's preprocessing."""
    path = tmp_path / "bad.jpg"
    path.write_bytes(content)
    server = app.build_app()
    _, url, _ = server.launch(prevent_thread_lock=True, max_file_size="16mb")
    try:
        client = Client(url, verbose=False)
        result = client.predict(handle_file(str(path)), api_name="/handle_prediction")
    finally:
        server.close()
    assert expected in result[6]
