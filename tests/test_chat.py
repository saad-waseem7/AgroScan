from __future__ import annotations

from typing import Any

import pytest
import requests

from core import chat


class Response:
    def __init__(self, status: int = 200, body: Any = None, text: str = "") -> None:
        self.status_code, self._body, self.text = status, body, text

    def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def reply(content: Any) -> Response:
    return Response(body={"choices": [{"message": {"content": content}}]})


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)


def serve(monkeypatch: pytest.MonkeyPatch, result: Response | Exception) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def post(url: str, **kwargs: Any) -> Response:
        calls.append(kwargs)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(requests, "post", post)
    return calls


def test_success_and_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = serve(monkeypatch, reply("  Prune it.  "))
    history: list[chat.Message] = [{"role": "user", "content": str(i)} for i in range(30)]
    assert chat.ask("how?", history, "Plant: Potato.") == "Prune it."
    sent = calls[0]["json"]
    assert sent["model"] == chat.DEFAULT_MODEL
    assert sent["reasoning_effort"] == "low"
    assert sent["messages"][0]["role"] == "system"
    assert "Plant: Potato." in sent["messages"][0]["content"]
    assert len(sent["messages"]) == chat.MAX_HISTORY_MESSAGES + 2
    assert sent["messages"][-1] == {"role": "user", "content": "how?"}
    assert calls[0]["timeout"] == chat.TIMEOUT_SECONDS


def test_model_override_omits_reasoning_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", "other/model")
    calls = serve(monkeypatch, reply("ok"))
    chat.ask("q")
    assert "reasoning_effort" not in calls[0]["json"]


@pytest.mark.parametrize("key", ["", "  ", "your_groq_api_key_here"])
def test_missing_key(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv("GROQ_API_KEY", key)
    calls = serve(monkeypatch, reply("no"))
    with pytest.raises(chat.ChatError, match="not configured"):
        chat.ask("q")
    assert not calls


def test_question_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, reply("ok"))
    assert chat.ask("x" * chat.MAX_QUESTION_CHARS) == "ok"
    for bad in ("", "   ", "x" * (chat.MAX_QUESTION_CHARS + 1)):
        with pytest.raises(chat.ChatError):
            chat.ask(bad)


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (requests.Timeout(), "timed out"),
        (requests.ConnectionError("http://user:secret@proxy"), "Could not reach"),
        (Response(401, text="secret detail"), "key was rejected"),
        (Response(429), "Rate limit"),
        (Response(500, text="secret detail"), "returned an error"),
        (Response(body=ValueError("not json")), "unreadable"),
        (Response(body={}), "unreadable"),
        (Response(body={"choices": []}), "unreadable"),
        (reply(None), "empty"),
        (reply("   "), "empty"),
    ],
)
def test_failures_are_safe(
    monkeypatch: pytest.MonkeyPatch, result: Response | Exception, message: str
) -> None:
    serve(monkeypatch, result)
    with pytest.raises(chat.ChatError, match=message) as error:
        chat.ask("q")
    assert "secret" not in str(error.value)
