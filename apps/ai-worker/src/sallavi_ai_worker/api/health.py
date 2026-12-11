"""Health endpoints for the SALLAVI Python AI Worker."""

from datetime import UTC, datetime

from fastapi import APIRouter, Request

from sallavi_ai_worker import __version__
from sallavi_ai_worker.schemas.common import (
    LivenessResponse,
    ReadinessResponse,
    ServiceHealthState,
)

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live", response_model=LivenessResponse, summary="AI worker liveness check")
async def health_live() -> LivenessResponse:
    """Checks whether the FastAPI AI worker process is running."""
    return LivenessResponse(
        status=ServiceHealthState.OK,
        version=__version__,
        timestamp=datetime.now(UTC),
    )


@router.get("/ready", response_model=ReadinessResponse, summary="AI worker readiness check")
async def health_ready(request: Request) -> ReadinessResponse:
    """Reports worker readiness and lazy model initialization state."""
    settings = request.app.state.settings
    services = request.app.state.services

    return ReadinessResponse(
        status=ServiceHealthState.READY,
        version=__version__,
        lazy_load_models=settings.lazy_load_models,
        models={
            "embeddings": services.embeddings.state,
            "reranker": services.reranker.state,
            "extraction": services.extraction.state,
        },
        timestamp=datetime.now(UTC),
    )
