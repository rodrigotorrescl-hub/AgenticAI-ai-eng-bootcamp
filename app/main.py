"""FastAPI application exposing POST /ask with OpenAI integration."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.openai_client import OpenAIClient, OpenAIServiceError
from app.schemas import AskRequest, AskResponse, ErrorDetail, HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


def get_openai_client(request: Request) -> OpenAIClient:
    return request.app.state.openai_client


def _json_safe(value: Any) -> Any:
    """Recursively convert values so they can be JSON-serialized."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, BaseException):
        return str(value)
    return value


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    client = OpenAIClient(settings)
    app.state.settings = settings
    app.state.openai_client = client
    logger.info("Ask API started with model=%s", settings.openai_model)
    try:
        yield
    finally:
        await client.aclose()
        logger.info("Ask API shut down")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory used by uvicorn and tests."""
    resolved = settings or get_settings()

    app = FastAPI(
        title=resolved.app_title,
        version=resolved.app_version,
        description=(
            "Simple ask API powered by OpenAI. "
            "Default model is gpt-4.1-mini (no gpt-4.5-mini exists)."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        body = ErrorDetail(
            error="validation_error",
            message="Request validation failed.",
            detail=_json_safe(exc.errors()),
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.exception_handler(OpenAIServiceError)
    async def openai_service_handler(
        _request: Request,
        exc: OpenAIServiceError,
    ) -> JSONResponse:
        body = ErrorDetail(
            error=exc.code,
            message=exc.message,
            detail=exc.detail,
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled server error: %s", exc)
        body = ErrorDetail(
            error="internal_server_error",
            message="An unexpected server error occurred.",
            detail=None,
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    @app.get("/health", response_model=HealthResponse, tags=["health"])
    async def health(
        client: OpenAIClient = Depends(get_openai_client),
    ) -> HealthResponse:
        return HealthResponse(status="ok", model=client.model)

    @app.post(
        "/ask",
        response_model=AskResponse,
        responses={
            400: {"model": ErrorDetail},
            401: {"model": ErrorDetail},
            422: {"model": ErrorDetail},
            429: {"model": ErrorDetail},
            500: {"model": ErrorDetail},
            502: {"model": ErrorDetail},
            503: {"model": ErrorDetail},
            504: {"model": ErrorDetail},
        },
        tags=["ask"],
        summary="Ask the OpenAI model a question",
    )
    async def ask(
        payload: AskRequest,
        client: OpenAIClient = Depends(get_openai_client),
    ) -> AskResponse:
        """
        Send a question to OpenAI and return a validated answer.

        Request and response bodies are validated with Pydantic.
        OpenAI failures are mapped to structured HTTP errors.
        """
        response = await client.ask(payload)
        # Defensive re-validation before returning to the client.
        try:
            return AskResponse.model_validate(response.model_dump())
        except ValidationError as exc:
            raise OpenAIServiceError(
                "Response failed schema validation.",
                code="response_validation_error",
                status_code=502,
                detail=exc.errors(),
            ) from exc

    return app


app = create_app()
