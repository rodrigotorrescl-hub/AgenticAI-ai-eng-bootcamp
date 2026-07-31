"""HTTP client helpers used by the Streamlit UI to talk to the Ask API."""

from __future__ import annotations

from typing import Any

import httpx


class AskApiError(Exception):
    """Raised when the Ask API returns an error or is unreachable."""

    def __init__(self, message: str, *, status_code: int | None = None, detail: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.detail = detail


def check_health(base_url: str, *, timeout: float = 10.0) -> dict[str, Any]:
    """Call GET /health and return the JSON payload."""
    url = f"{base_url.rstrip('/')}/health"
    try:
        response = httpx.get(url, timeout=timeout)
    except httpx.RequestError as exc:
        raise AskApiError(f"Could not reach API at {url}: {exc}") from exc

    if response.status_code >= 400:
        raise AskApiError(
            "Health check failed.",
            status_code=response.status_code,
            detail=_extract_error(response),
        )
    return response.json()


def ask_question(
    base_url: str,
    *,
    question: str,
    system_prompt: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Call POST /ask and return the validated JSON payload."""
    url = f"{base_url.rstrip('/')}/ask"
    payload: dict[str, Any] = {
        "question": question,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if system_prompt and system_prompt.strip():
        payload["system_prompt"] = system_prompt.strip()

    try:
        response = httpx.post(url, json=payload, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise AskApiError(f"Request to {url} timed out.") from exc
    except httpx.RequestError as exc:
        raise AskApiError(f"Could not reach API at {url}: {exc}") from exc

    if response.status_code >= 400:
        error_body = _extract_error(response)
        message = error_body.get("message") if isinstance(error_body, dict) else None
        raise AskApiError(
            message or f"API request failed with status {response.status_code}.",
            status_code=response.status_code,
            detail=error_body,
        )

    data = response.json()
    if not isinstance(data, dict) or not data.get("answer"):
        raise AskApiError(
            "API returned an unexpected response payload.",
            status_code=response.status_code,
            detail=data,
        )
    return data


def _extract_error(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return response.text
