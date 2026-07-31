"""Tests for the /ask endpoint and error handling."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from openai import AuthenticationError, RateLimitError

from app.config import Settings
from app.main import create_app
from app.openai_client import OpenAIClient, OpenAIServiceError
from app.schemas import AskRequest


def _settings(**overrides: Any) -> Settings:
    base = {
        "openai_api_key": "test-key",
        "openai_model": "gpt-4.1-mini",
        "openai_timeout_seconds": 10.0,
    }
    base.update(overrides)
    return Settings(**base)


def _fake_completion(
    *,
    content: str = "Hello from the model",
    model: str = "gpt-4.1-mini",
    finish_reason: str = "stop",
) -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
    )


@pytest.fixture
def client_with_mock_openai(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    settings = _settings()
    get_settings = MagicMock(return_value=settings)
    monkeypatch.setattr("app.main.get_settings", get_settings)
    monkeypatch.setattr("app.config.get_settings", get_settings)

    app = create_app(settings)
    with TestClient(app) as test_client:
        mock_create = AsyncMock(return_value=_fake_completion())
        test_client.app.state.openai_client._client = MagicMock()
        test_client.app.state.openai_client._client.chat.completions.create = mock_create
        test_client.app.state.openai_client._client.close = AsyncMock()
        yield test_client


def test_health(client_with_mock_openai: TestClient) -> None:
    response = client_with_mock_openai.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "gpt-4.1-mini"}


def test_ask_success(client_with_mock_openai: TestClient) -> None:
    response = client_with_mock_openai.post(
        "/ask",
        json={"question": "What is FastAPI?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Hello from the model"
    assert body["model"] == "gpt-4.1-mini"
    assert body["finish_reason"] == "stop"
    assert body["usage"]["total_tokens"] == 15


def test_ask_validation_rejects_empty_question(
    client_with_mock_openai: TestClient,
) -> None:
    response = client_with_mock_openai.post("/ask", json={"question": "   "})
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation_error"
    assert body["message"] == "Request validation failed."


def test_ask_validation_rejects_bad_temperature(
    client_with_mock_openai: TestClient,
) -> None:
    response = client_with_mock_openai.post(
        "/ask",
        json={"question": "hi", "temperature": 9},
    )
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_ask_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(openai_api_key="")
    monkeypatch.setattr("app.main.get_settings", MagicMock(return_value=settings))
    app = create_app(settings)
    with TestClient(app) as test_client:
        response = test_client.post("/ask", json={"question": "Hello"})
    assert response.status_code == 503
    body = response.json()
    assert body["error"] == "openai_not_configured"


@pytest.mark.asyncio
async def test_openai_client_maps_auth_error() -> None:
    settings = _settings()
    client = OpenAIClient(settings)
    mock_create = AsyncMock(
        side_effect=AuthenticationError(
            message="bad key",
            response=MagicMock(status_code=401, headers={}),
            body=None,
        )
    )
    client._client = MagicMock()
    client._client.chat.completions.create = mock_create

    with pytest.raises(OpenAIServiceError) as exc_info:
        await client.ask(AskRequest(question="hi"))

    assert exc_info.value.status_code == 401
    assert exc_info.value.code == "openai_auth_error"


@pytest.mark.asyncio
async def test_openai_client_maps_rate_limit() -> None:
    settings = _settings()
    client = OpenAIClient(settings)
    mock_create = AsyncMock(
        side_effect=RateLimitError(
            message="slow down",
            response=MagicMock(status_code=429, headers={}),
            body=None,
        )
    )
    client._client = MagicMock()
    client._client.chat.completions.create = mock_create

    with pytest.raises(OpenAIServiceError) as exc_info:
        await client.ask(AskRequest(question="hi"))

    assert exc_info.value.status_code == 429
    assert exc_info.value.code == "openai_rate_limit"


@pytest.mark.asyncio
async def test_openai_client_rejects_empty_completion() -> None:
    settings = _settings()
    client = OpenAIClient(settings)
    empty = SimpleNamespace(model="gpt-4.1-mini", choices=[], usage=None)
    client._client = MagicMock()
    client._client.chat.completions.create = AsyncMock(return_value=empty)

    with pytest.raises(OpenAIServiceError) as exc_info:
        await client.ask(AskRequest(question="hi"))

    assert exc_info.value.code == "openai_response_invalid"
    assert exc_info.value.status_code == 502
