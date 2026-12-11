"""FastAPI entry point and application factory for SALLAVI Python AI Worker."""

import hmac
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from sallavi_ai_worker import __version__
from sallavi_ai_worker.api.router import api_v1_router
from sallavi_ai_worker.config import WorkerSettings, get_settings
from sallavi_ai_worker.logging import configure_logging
from sallavi_ai_worker.schemas.common import ErrorDetail, ErrorResponse
from sallavi_ai_worker.services import (
    BgeM3EmbeddingService,
    BgeRerankerService,
    MemoryExtractionService,
)

logger = logging.getLogger("sallavi_ai_worker")


@dataclass(frozen=True)
class WorkerServices:
    """Container of lazy-initialized AI service backends."""

    embeddings: BgeM3EmbeddingService
    reranker: BgeRerankerService
    extraction: MemoryExtractionService


def verify_internal_service_token(request: Request) -> None:
    """Validates internal shared-secret header when configured for Rust <-> Python calls."""
    settings: WorkerSettings = request.app.state.settings
    expected = settings.internal_token
    if expected is None:
        return

    provided = request.headers.get("x-internal-service-token", "")
    if not hmac.compare_digest(provided, expected.get_secret_value()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid internal service credentials",
        )


def create_app(settings: WorkerSettings | None = None) -> FastAPI:
    """Constructs the FastAPI AI worker application with lazy model services."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    services = WorkerServices(
        embeddings=BgeM3EmbeddingService(
            model_name=resolved_settings.embedding_model,
            dimension=resolved_settings.dense_embedding_dimension,
            lazy_load=resolved_settings.lazy_load_models,
        ),
        reranker=BgeRerankerService(
            model_name=resolved_settings.reranker_model,
            lazy_load=resolved_settings.lazy_load_models,
        ),
        extraction=MemoryExtractionService(
            model_name=resolved_settings.extraction_model,
            lazy_load=resolved_settings.lazy_load_models,
        ),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "SALLAVI AI worker started (lazy_load_models=%s, embedding_model=%s)",
            resolved_settings.lazy_load_models,
            resolved_settings.embedding_model,
        )
        yield
        logger.info("SALLAVI AI worker shutting down")

    app = FastAPI(
        title="SALLAVI AI Worker",
        version=__version__,
        description="Internal AI/ML inference service for SALLAVI (lazy model lifecycle)",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.services = services

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.parsed_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "Accept",
            "X-Request-ID",
            "X-Internal-Service-Token",
        ],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def attach_request_id(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("x-request-id") or str(uuid4())
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        return response

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        payload = ErrorResponse(
            error=ErrorDetail(code=f"http_{exc.status_code}", message=str(exc.detail))
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception in AI worker: %s", type(exc).__name__)
        payload = ErrorResponse(
            error=ErrorDetail(code="internal_error", message="internal AI worker error")
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    app.include_router(api_v1_router)
    return app


app = create_app()
