"""Client for the Groq chat completions API."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import TypedDict

import requests

logger = logging.getLogger(__name__)

API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"
MAX_QUESTION_CHARS = 2000
MAX_HISTORY_MESSAGES = 10
TIMEOUT_SECONDS = 20

SYSTEM_PROMPT = (
    "You are an agricultural advisor who favours sustainable and organic methods. "
    "Be concise. Say when you are unsure. Organic products can still harm people, "
    "plants and pollinators, so tell users to follow the product label and local "
    "regulations. Any diagnosis in the context comes from an image classifier that "
    "can be wrong."
)


class Message(TypedDict):
    role: str
    content: str


class ChatError(RuntimeError):
    """The assistant could not answer. The message is safe to show to users."""


def ask(question: str, history: Sequence[Message] = (), diagnosis: str | None = None) -> str:
    """Send a question with recent history and return the assistant's reply."""
    question = question.strip()
    if not question:
        raise ChatError("Enter a question.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ChatError(f"Questions are limited to {MAX_QUESTION_CHARS} characters.")
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise ChatError("The assistant is not configured. Set GROQ_API_KEY and restart.")

    model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_MODEL
    system = SYSTEM_PROMPT
    if diagnosis:
        system += f"\nContext: {diagnosis}"
    payload: dict[str, object] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            *history[-MAX_HISTORY_MESSAGES:],
            {"role": "user", "content": question},
        ],
        "temperature": 0.4,
        "max_completion_tokens": 1500,
    }
    if model.startswith("openai/gpt-oss"):
        payload |= {"reasoning_effort": "low", "include_reasoning": False}

    try:
        response = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
            timeout=TIMEOUT_SECONDS,
        )
    except requests.Timeout as exc:
        raise ChatError("The assistant timed out. Try again.") from exc
    except requests.RequestException as exc:
        # Log the type only: exception text can include proxy credentials.
        logger.error("Groq request failed: %s", type(exc).__name__)
        raise ChatError("Could not reach the assistant. Check the network.") from exc

    if response.status_code != 200:
        logger.error("Groq returned HTTP %s: %.500s", response.status_code, response.text)
        reason = {
            401: "The API key was rejected.",
            429: "Rate limit reached. Wait a moment and try again.",
        }.get(response.status_code, "The assistant service returned an error.")
        raise ChatError(reason)

    try:
        reply = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        logger.error("Unexpected Groq response shape")
        raise ChatError("The assistant sent an unreadable response.") from exc
    if not isinstance(reply, str) or not reply.strip():
        raise ChatError("The assistant returned an empty answer. Try again.")
    return reply.strip()
