"""Authenticated internal reranking and reranker-health endpoints."""

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse

from pallavi_ai_worker.schemas.common import ErrorDetail, ErrorResponse
from pallavi_ai_worker.schemas.reranking import (
    RerankerHealthResponse,
    RerankRequest,
    RerankResponse,
)
from pallavi_ai_worker.security import verify_internal_service_token
from pallavi_ai_worker.services.reranking import (
    RerankerInferenceError,
    RerankerNotConfiguredError,
    RerankerUnavailableError,
    RerankerValidationError,
)

router = APIRouter(tags=["reranking"], dependencies=[Depends(verify_internal_service_token)])


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    payload = ErrorResponse(error=ErrorDetail(code=code, message=message))
    return JSONResponse(status_code=status_code, content=payload.model_dump())


@router.get(
    "/reranker/health",
    response_model=RerankerHealthResponse,
    summary="BGE Reranker configuration and availability",
)
async def reranker_health(request: Request) -> RerankerHealthResponse:
    """Returns non-secret reranker configuration and availability status."""
    reranker_service = request.app.state.services.reranker
    return reranker_service.health()


@router.post(
    "/rerank",
    response_model=RerankResponse,
    summary="Score and reorder candidate memories using BAAI/bge-reranker-v2-m3",
)
async def rerank_candidates(
    body: RerankRequest,
    request: Request,
) -> RerankResponse | JSONResponse:
    """Validates candidates and runs lazy cross-encoder scoring without touching storage."""
    reranker_service = request.app.state.services.reranker
    try:
        return await reranker_service.rerank(body)
    except RerankerNotConfiguredError as exc:
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE, "reranker_not_configured", str(exc)
        )
    except RerankerUnavailableError as exc:
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE, "reranker_unavailable", str(exc)
        )
    except RerankerValidationError as exc:
        return _error_response(status.HTTP_400_BAD_REQUEST, "validation_error", str(exc))
    except RerankerInferenceError as exc:
        return _error_response(status.HTTP_502_BAD_GATEWAY, "reranker_inference_error", str(exc))
