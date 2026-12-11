"""Authenticated internal embedding and embedding-health endpoints."""

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse

from pallavi_ai_worker.schemas.common import ErrorDetail, ErrorResponse
from pallavi_ai_worker.schemas.embeddings import (
    EmbedBatchRequest,
    EmbedBatchResponse,
    EmbeddingHealthResponse,
)
from pallavi_ai_worker.security import verify_internal_service_token
from pallavi_ai_worker.services.embeddings import (
    EmbeddingInferenceError,
    EmbeddingModelUnavailableError,
    EmbeddingNotConfiguredError,
    EmbeddingValidationError,
)

router = APIRouter(tags=["embeddings"], dependencies=[Depends(verify_internal_service_token)])


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    payload = ErrorResponse(error=ErrorDetail(code=code, message=message))
    return JSONResponse(status_code=status_code, content=payload.model_dump())


@router.get(
    "/embeddings/health",
    response_model=EmbeddingHealthResponse,
    summary="BGE-M3 embedding model configuration and availability",
)
async def embeddings_health(request: Request) -> EmbeddingHealthResponse:
    """Returns non-secret embedding configuration and readiness status."""
    embedding_service = request.app.state.services.embeddings
    return embedding_service.health()


@router.post(
    "/embeddings",
    response_model=EmbedBatchResponse,
    summary="Generate dense (1024-dim) and sparse representations using BAAI/bge-m3",
)
async def generate_embeddings(
    body: EmbedBatchRequest,
    request: Request,
) -> EmbedBatchResponse | JSONResponse:
    """Validates batch input and runs lazy BGE-M3 inference without persisting anything."""
    embedding_service = request.app.state.services.embeddings
    try:
        return await embedding_service.embed_batch(body)
    except EmbeddingNotConfiguredError as exc:
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE, "embedding_not_configured", str(exc)
        )
    except EmbeddingModelUnavailableError as exc:
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE, "embedding_model_unavailable", str(exc)
        )
    except EmbeddingValidationError as exc:
        return _error_response(status.HTTP_400_BAD_REQUEST, "validation_error", str(exc))
    except EmbeddingInferenceError as exc:
        return _error_response(status.HTTP_502_BAD_GATEWAY, "embedding_inference_error", str(exc))
