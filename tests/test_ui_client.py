"""Tests for the Streamlit UI HTTP client."""

from __future__ import annotations

import httpx
import pytest

from ui.api_client import AskApiError, ask_question, check_health


class _FakeResponse:
    def __init__(self, status_code: int, payload) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def test_check_health_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *args, **kwargs: _FakeResponse(200, {"status": "ok", "model": "gpt-4.1-mini"}),
    )
    assert check_health("http://localhost:8000")["model"] == "gpt-4.1-mini"


def test_ask_question_success(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        return _FakeResponse(
            200,
            {
                "answer": "FastAPI is great",
                "model": "gpt-4.1-mini",
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    result = ask_question(
        "http://localhost:8000",
        question="What is FastAPI?",
        system_prompt="Be brief",
        temperature=0.1,
        max_tokens=256,
    )
    assert result["answer"] == "FastAPI is great"
    assert captured["url"] == "http://localhost:8000/ask"
    assert captured["json"]["question"] == "What is FastAPI?"
    assert captured["json"]["system_prompt"] == "Be brief"


def test_ask_question_maps_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *args, **kwargs: _FakeResponse(
            503,
            {"error": "openai_not_configured", "message": "OPENAI_API_KEY is not configured."},
        ),
    )
    with pytest.raises(AskApiError) as exc_info:
        ask_question("http://localhost:8000", question="Hello")
    assert exc_info.value.status_code == 503
    assert "OPENAI_API_KEY" in exc_info.value.message


def test_ask_question_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args, **kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "post", boom)
    with pytest.raises(AskApiError) as exc_info:
        ask_question("http://localhost:8000", question="Hello")
    assert "Could not reach API" in exc_info.value.message
