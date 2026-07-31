"""Request and response models with validation rules."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AskRequest(BaseModel):
    """Incoming question payload for POST /ask."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "What is FastAPI?",
                "system_prompt": "You are a concise technical assistant.",
                "temperature": 0.2,
                "max_tokens": 512,
            }
        }
    )

    question: str = Field(
        ...,
        min_length=1,
        max_length=8000,
        description="The user question to send to the model.",
    )
    system_prompt: str | None = Field(
        default=None,
        max_length=4000,
        description="Optional system instructions for the model.",
    )
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature passed to OpenAI.",
    )
    max_tokens: int = Field(
        default=1024,
        ge=1,
        le=4096,
        description="Maximum tokens for the model reply.",
    )

    @field_validator("question", "system_prompt")
    @classmethod
    def strip_and_reject_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty or whitespace only")
        return cleaned


class AskResponse(BaseModel):
    """Validated successful response from POST /ask."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "answer": "FastAPI is a modern Python web framework for building APIs.",
                "model": "gpt-4.1-mini",
                "finish_reason": "stop",
                "usage": {
                    "prompt_tokens": 24,
                    "completion_tokens": 18,
                    "total_tokens": 42,
                },
            }
        }
    )

    answer: str = Field(..., min_length=1, description="Model-generated answer.")
    model: str = Field(..., min_length=1, description="Model id that produced the answer.")
    finish_reason: str | None = Field(
        default=None,
        description="OpenAI finish reason for the chosen completion.",
    )
    usage: "TokenUsage | None" = Field(
        default=None,
        description="Token usage reported by OpenAI, when available.",
    )


class TokenUsage(BaseModel):
    """Token usage details from OpenAI."""

    prompt_tokens: int = Field(..., ge=0)
    completion_tokens: int = Field(..., ge=0)
    total_tokens: int = Field(..., ge=0)


class ErrorDetail(BaseModel):
    """Structured error body returned by the API."""

    error: str = Field(..., description="Machine-readable error code.")
    message: str = Field(..., description="Human-readable error description.")
    detail: str | list | dict | None = Field(
        default=None,
        description="Optional extra context (validation issues, upstream info).",
    )


class HealthResponse(BaseModel):
    """Simple health check payload."""

    status: Literal["ok"] = "ok"
    model: str


# Rebuild AskResponse so the forward ref to TokenUsage resolves.
AskResponse.model_rebuild()
