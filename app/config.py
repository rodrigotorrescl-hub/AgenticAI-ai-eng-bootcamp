"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the API and OpenAI client."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = Field(
        default="",
        description="OpenAI API key. Required to call /ask.",
    )
    openai_model: str = Field(
        default="gpt-4.1-mini",
        description=(
            "OpenAI chat model id. Default is gpt-4.1-mini "
            "(closest available mini model; there is no gpt-4.5-mini)."
        ),
    )
    openai_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        description="Timeout in seconds for OpenAI API calls.",
    )
    app_title: str = Field(default="Ask API")
    app_version: str = Field(default="1.0.0")

    @field_validator("openai_api_key")
    @classmethod
    def strip_api_key(cls, value: str) -> str:
        return value.strip()


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
