"""Common health and error Pydantic schemas."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class ServiceHealthState(StrEnum):
    """High-level service status."""

    OK = "ok"
    READY = "ready"
    DEGRADED = "degraded"


class ModelLoadState(StrEnum):
    """Lazy model lifecycle states."""

    LAZY_UNLOADED = "lazy_unloaded"
    LOADED = "loaded"
    ERROR = "error"


class LivenessResponse(BaseModel):
    """Response payload for GET /api/v1/health/live."""

    status: ServiceHealthState = ServiceHealthState.OK
    service: str = "pallavi-ai-worker"
    version: str
    timestamp: datetime


class ReadinessResponse(BaseModel):
    """Response payload for GET /api/v1/health/ready."""

    status: ServiceHealthState
    service: str = "pallavi-ai-worker"
    version: str
    lazy_load_models: bool
    models: dict[str, ModelLoadState] = Field(default_factory=dict)
    timestamp: datetime


class ErrorDetail(BaseModel):
    """Structured error detail object."""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """Top-level error response envelope."""

    error: ErrorDetail
