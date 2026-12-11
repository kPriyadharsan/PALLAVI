"""FastAPI entry point and application factory for PALLAVI Python AI Worker."""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from pallavi_ai_worker import __version__
from pallavi_ai_worker.api.router import api_v1_router
from pallavi_ai_worker.config import WorkerSettings, get_settings
from pallavi_ai_worker.logging import configure_logging
from pallavi_ai_worker.schemas.common import ErrorDetail, ErrorResponse
from pallavi_ai_worker.security import verify_internal_service_token
from pallavi_ai_worker.services import (
    BgeM3EmbeddingService,
    BgeRerankerService,
    MemoryExtractionService,
    ModelResidencyCoordinator,
)

logger = logging.getLogger("pallavi_ai_worker")

__all__ = ["WorkerServices", "app", "create_app", "verify_internal_service_token"]


@dataclass(frozen=True)
class WorkerServices:
    """Container of lazy-initialized AI service backends."""

    embeddings: BgeM3EmbeddingService
    reranker: BgeRerankerService
    extraction: MemoryExtractionService


def create_app(
    settings: WorkerSettings | None = None,
    *,
    extraction_service: MemoryExtractionService | None = None,
    embedding_service: BgeM3EmbeddingService | None = None,
    rerank_service: BgeRerankerService | None = None,
) -> FastAPI:
    """Constructs the FastAPI AI worker application with lazy model services."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    residency = ModelResidencyCoordinator(policy=resolved_settings.model_residency_policy)
    services = WorkerServices(
        embeddings=embedding_service
        or BgeM3EmbeddingService.from_settings(resolved_settings, residency=residency),
        reranker=rerank_service
        or BgeRerankerService.from_settings(resolved_settings, residency=residency),
        extraction=extraction_service or MemoryExtractionService.from_settings(resolved_settings),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "PALLAVI AI worker started (lazy_load_models=%s, extraction_provider=%s)",
            resolved_settings.lazy_load_models,
            resolved_settings.extraction_provider or "unconfigured",
        )
        yield
        logger.info("PALLAVI AI worker shutting down")

    app = FastAPI(
        title="PALLAVI AI Worker",
        version=__version__,
        description="Internal AI/ML inference service for PALLAVI (lazy model lifecycle)",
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
