"""Gradio user interface for AgroScan."""

from __future__ import annotations

import html
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
load_dotenv()

import gradio as gr  # noqa: E402
from gradio.data_classes import ImageData  # noqa: E402

from core import chat  # noqa: E402
from core.inference import (  # noqa: E402
    CLASS_NAMES,
    Classifier,
    ModelUnavailableError,
    Prediction,
    RejectedImageError,
)
from core.treatments import load_treatments  # noqa: E402
from core.vision import InvalidImageError, load_image  # noqa: E402

logger = logging.getLogger(__name__)

CSS_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"

classifier = Classifier()
TREATMENTS = load_treatments(CLASS_NAMES)

# (css class, icon, title, Treatment attribute)
PANELS = (
    ("bio", "🧫", "Biological Treatments", "biological"),
    ("org", "🌾", "Organic Treatments", "organic"),
    ("cul", "🌱", "Cultural Practices", "cultural"),
)
SAFETY_NOTE = (
    "General guidance, not reviewed by an agronomist. Organic products (including "
    "copper and sulfur) can harm people, plants and pollinators. Follow the product "
    "label and local rules, and confirm the diagnosis before spraying."
)

# Outputs: plant, condition, score, three treatment panels, status, diagnosis state.
AnalysisOutputs = tuple[str, str, str, str, str, str, str, str | None]


def panel(css_class: str, icon: str, title: str, items: Sequence[str], placeholder: str) -> str:
    body = (
        '<ul class="treatment-list">'
        + "".join(f"<li>{html.escape(item)}</li>" for item in items)
        + "</ul>"
        if items
        else f'<p class="treatment-placeholder">{html.escape(placeholder)}</p>'
    )
    return f'<div class="treatment-panel {css_class}"><h4>{icon} {title}</h4>{body}</div>'


def empty_outputs(status: str = "", placeholder: str = "No data.") -> AnalysisOutputs:
    bio, org, cul = (panel(css, icon, title, (), placeholder) for css, icon, title, _ in PANELS)
    return "", "", "", bio, org, cul, status, None


def format_result(prediction: Prediction) -> AnalysisOutputs:
    best = prediction.best
    if prediction.is_uncertain:
        options = "; ".join(
            f"{c.plant}: {c.condition} ({c.score:.0%})" for c in prediction.candidates
        )
        outputs = empty_outputs(
            f"⚠️ Uncertain result. Closest matches: {options}. Retake the photo with one "
            "leaf on a plain background in even light.",
            "Withheld because the diagnosis is uncertain.",
        )
        return ("Uncertain", "Uncertain", f"{best.score:.1%}", *outputs[3:])

    treatment = TREATMENTS.get(best.class_name)
    bio, org, cul = (
        panel(
            css,
            icon,
            title,
            getattr(treatment, attribute) if treatment else (),
            "Recommendations are unavailable. Check the server log.",
        )
        for css, icon, title, attribute in PANELS
    )
    diagnosis = f"Plant: {best.plant}. Condition: {best.condition}. Model score: {best.score:.1%}."
    status = f"✅ Analysis complete. {SAFETY_NOTE}"
    return best.plant, best.condition, f"{best.score:.1%}", bio, org, cul, status, diagnosis


def handle_prediction(image_path: str | None) -> AnalysisOutputs:
    if not image_path:
        return empty_outputs("❌ No image uploaded.")
    try:
        return format_result(classifier.classify(load_image(image_path)))
    except (InvalidImageError, RejectedImageError, ModelUnavailableError) as exc:
        return empty_outputs(f"❌ {exc}")
    except Exception:
        logger.exception("Unexpected analysis failure")
        return empty_outputs("❌ Analysis failed. Check the server log.")


def handle_chat(
    question: str, history: list[chat.Message] | None, diagnosis: str | None
) -> tuple[list[chat.Message], list[chat.Message], str]:
    """Return (chatbot display, stored history, textbox value)."""
    history = history or []
    if not question.strip():
        return history, history, ""
    asked: chat.Message = {"role": "user", "content": question}
    try:
        reply = chat.ask(question, history, diagnosis)
    except chat.ChatError as exc:
        # Show the error without storing it, and keep the text so it can be resent.
        error: chat.Message = {"role": "assistant", "content": f"⚠️ {exc}"}
        return [*history, asked, error], history, question
    history = [*history, asked, {"role": "assistant", "content": reply}]
    return history, history, ""


def uploaded_path(payload: ImageData | None) -> str | None:
    """Image preprocessing that hands over the uploaded file without decoding it.

    Gradio's own version opens the file with Pillow first, so a corrupt upload
    would fail there and the user would only see a generic "Error" badge.
    """
    return None if payload is None else payload.path


def build_app() -> gr.Blocks:
    with gr.Blocks(title="🌱 Plant Disease Detector") as app:
        # Per browser session, so one user never sees another's diagnosis or chat.
        diagnosis_state = gr.State(None)
        history_state = gr.State([])

        gr.HTML("""
            <div class="header-section">
                <div style="font-size:3rem; margin-bottom:0.3rem;">🌿</div>
                <h1>Plant Disease Detector</h1>
                <p>Upload a photo of your plant leaf for an AI-assisted disease estimate
                   and sustainable, eco-friendly treatment suggestions.</p>
            </div>
        """)

        with gr.Tabs(elem_classes="tabs"):
            with gr.Tab("🔬 Analyze Plant"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=320):
                        gr.HTML('<p class="section-label">📸 Upload Leaf Image</p>')
                        image_input = gr.Image(
                            type="filepath",
                            elem_classes="upload-section",
                            height=360,
                            show_label=False,
                        )
                        # Replaced on this instance: subclassing a component makes
                        # Gradio write a generated .pyi file into the source tree.
                        image_input.preprocess = uploaded_path
                        predict_button = gr.Button(
                            "🔍 Analyze Plant",
                            variant="primary",
                            size="lg",
                            elem_classes="predict-button",
                        )
                        gr.HTML("""
                            <div class="upload-help">
                                <b>✨ Supported formats:</b> JPEG, PNG, WebP<br>
                                <b>📏 Max file size:</b> 16 MB<br>
                                <b>Best results:</b> one leaf, plain background, even light
                            </div>
                        """)

                    with gr.Column(scale=1, min_width=320):
                        gr.HTML('<p class="section-label">🎯 Detection Results</p>')
                        with gr.Group(elem_classes="result-card"):
                            plant_output = gr.Textbox(label="🌿 Plant Name", interactive=False)
                            disease_output = gr.Textbox(
                                label="🦠 Disease / Condition", interactive=False
                            )
                            score_output = gr.Textbox(
                                label="📊 Model Score (not a probability of being right)",
                                interactive=False,
                            )

                gr.HTML('<p class="section-label">💊 Treatment Recommendations</p>')
                initial = empty_outputs(placeholder="Run analysis to see recommendations.")
                with gr.Row():
                    panel_outputs = [gr.HTML(value=value) for value in initial[3:6]]
                status_output = gr.Textbox(
                    label="Status", interactive=False, elem_classes="status-box"
                )

                outputs = [
                    plant_output,
                    disease_output,
                    score_output,
                    *panel_outputs,
                    status_output,
                    diagnosis_state,
                ]
                analysis = predict_button.click(
                    handle_prediction, inputs=image_input, outputs=outputs, concurrency_limit=1
                )
                # A new or removed image must not keep, or later receive, old results.
                image_input.change(lambda: empty_outputs(), outputs=outputs, cancels=[analysis])

            with gr.Tab("🤖 Ask AI Assistant"):
                gr.HTML("""
                    <div class="tip-box">
                        <b>💡 Tip:</b> Analyze a plant first, then ask follow-up questions here.
                        Questions and the diagnosis text are sent to Groq. Images are not.
                    </div>
                """)
                chatbot = gr.Chatbot(
                    label="Plant Disease Assistant", height=400, elem_classes="chatbot-area"
                )
                with gr.Row(elem_classes="chat-input-row"):
                    chat_input = gr.Textbox(
                        placeholder="Ask about plant diseases, treatments, prevention",
                        show_label=False,
                        max_length=chat.MAX_QUESTION_CHARS,
                        scale=5,
                    )
                    send_button = gr.Button(
                        "Send 📤",
                        variant="primary",
                        scale=1,
                        min_width=90,
                        elem_classes="send-btn",
                    )
                gr.Examples(
                    examples=[
                        "What causes this disease and how does it spread?",
                        "Are there any chemical-free alternatives I can use at home?",
                        "How do I prevent this disease next season?",
                        "Is this disease contagious to other plants nearby?",
                    ],
                    inputs=chat_input,
                    label="💬 Quick Questions",
                )
                reply = gr.on(
                    [send_button.click, chat_input.submit],
                    handle_chat,
                    inputs=[chat_input, history_state, diagnosis_state],
                    outputs=[chatbot, history_state, chat_input],
                    concurrency_limit=4,
                )
                # The trash icon only empties the display. Drop the stored history too.
                chatbot.clear(lambda: [], outputs=history_state, cancels=[reply])

        gr.HTML("""
            <div class="app-footer">
                🌍 <b>Plant Disease Detector</b>: AI and sustainable agriculture<br>
                <small>Helping farmers and gardeners protect crops with eco-friendly solutions
                </small>
            </div>
        """)
    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        classifier.load()
    except ModelUnavailableError as exc:
        # The UI still starts and explains the problem on each analysis.
        logger.error("%s", exc)
    build_app().queue(max_size=32).launch(
        css=CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.is_file() else None,
        theme=gr.themes.Soft(primary_hue="green"),
        max_file_size="16mb",
    )


if __name__ == "__main__":
    main()
