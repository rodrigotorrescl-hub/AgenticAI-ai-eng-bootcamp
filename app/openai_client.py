"""OpenAI client helpers for the /ask endpoint."""

from __future__ import annotations

import logging
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)

from app.config import Settings
from app.schemas import AskRequest, AskResponse, TokenUsage

logger = logging.getLogger(__name__)


class OpenAIServiceError(Exception):
    """Base error for OpenAI integration failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "openai_error",
        status_code: int = 502,
        detail: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.detail = detail


class OpenAINotConfiguredError(OpenAIServiceError):
    """Raised when OPENAI_API_KEY is missing."""

    def __init__(self) -> None:
        super().__init__(
            "OPENAI_API_KEY is not configured.",
            code="openai_not_configured",
            status_code=503,
        )


class OpenAIClient:
    """Thin async wrapper around the OpenAI Chat Completions API."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: AsyncOpenAI | None = None
        if settings.openai_api_key:
            self._client = AsyncOpenAI(
                api_key=settings.openai_api_key,
                timeout=settings.openai_timeout_seconds,
            )

    @property
    def model(self) -> str:
        return self._settings.openai_model

    async def ask(self, payload: AskRequest) -> AskResponse:
        if self._client is None:
            raise OpenAINotConfiguredError()

        messages: list[dict[str, str]] = []
        if payload.system_prompt:
            messages.append({"role": "system", "content": payload.system_prompt})
        messages.append({"role": "user", "content": payload.question})

        try:
            completion = await self._client.chat.completions.create(
                model=self._settings.openai_model,
                messages=messages,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
            )
        except AuthenticationError as exc:
            logger.warning("OpenAI authentication failed: %s", exc)
            raise OpenAIServiceError(
                "OpenAI authentication failed. Check OPENAI_API_KEY.",
                code="openai_auth_error",
                status_code=401,
                detail=str(exc),
            ) from exc
        except RateLimitError as exc:
            logger.warning("OpenAI rate limit hit: %s", exc)
            raise OpenAIServiceError(
                "OpenAI rate limit exceeded. Try again later.",
                code="openai_rate_limit",
                status_code=429,
                detail=str(exc),
            ) from exc
        except APITimeoutError as exc:
            logger.warning("OpenAI request timed out: %s", exc)
            raise OpenAIServiceError(
                "OpenAI request timed out.",
                code="openai_timeout",
                status_code=504,
                detail=str(exc),
            ) from exc
        except APIConnectionError as exc:
            logger.error("OpenAI connection error: %s", exc)
            raise OpenAIServiceError(
                "Could not connect to OpenAI.",
                code="openai_connection_error",
                status_code=502,
                detail=str(exc),
            ) from exc
        except BadRequestError as exc:
            logger.warning("OpenAI rejected the request: %s", exc)
            raise OpenAIServiceError(
                "OpenAI rejected the request.",
                code="openai_bad_request",
                status_code=400,
                detail=str(exc),
            ) from exc
        except APIStatusError as exc:
            logger.error("OpenAI API status error: %s", exc)
            raise OpenAIServiceError(
                "OpenAI returned an unexpected error.",
                code="openai_api_error",
                status_code=502,
                detail={"status_code": exc.status_code, "message": str(exc)},
            ) from exc
        except Exception as exc:  # noqa: BLE001 - surface unexpected SDK failures cleanly
            logger.exception("Unexpected OpenAI client failure")
            raise OpenAIServiceError(
                "Unexpected failure while calling OpenAI.",
                code="openai_unexpected_error",
                status_code=500,
                detail=str(exc),
            ) from exc

        return self._validate_completion(completion)

    def _validate_completion(self, completion: Any) -> AskResponse:
        """Validate and normalize an OpenAI chat completion into AskResponse."""
        try:
            choices = getattr(completion, "choices", None) or []
            if not choices:
                raise ValueError("OpenAI response contained no choices")

            choice = choices[0]
            message = getattr(choice, "message", None)
            content = getattr(message, "content", None) if message is not None else None
            if not isinstance(content, str) or not content.strip():
                raise ValueError("OpenAI response contained an empty answer")

            usage_raw = getattr(completion, "usage", None)
            usage = None
            if usage_raw is not None:
                usage = TokenUsage(
                    prompt_tokens=int(getattr(usage_raw, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(usage_raw, "completion_tokens", 0) or 0),
                    total_tokens=int(getattr(usage_raw, "total_tokens", 0) or 0),
                )

            model_name = getattr(completion, "model", None) or self._settings.openai_model
            finish_reason = getattr(choice, "finish_reason", None)

            return AskResponse.model_validate(
                {
                    "answer": content.strip(),
                    "model": model_name,
                    "finish_reason": finish_reason,
                    "usage": usage,
                }
            )
        except Exception as exc:
            logger.error("Failed to validate OpenAI response: %s", exc)
            raise OpenAIServiceError(
                "OpenAI response failed validation.",
                code="openai_response_invalid",
                status_code=502,
                detail=str(exc),
            ) from exc

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
