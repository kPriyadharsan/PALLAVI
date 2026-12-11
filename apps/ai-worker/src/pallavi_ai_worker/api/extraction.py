"""Internal extraction and extraction-health endpoints for the PALLAVI Python AI Worker."""

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse

from pallavi_ai_worker.schemas.common import ErrorDetail, ErrorResponse
from pallavi_ai_worker.schemas.extraction import (
    ExtractionHealthResponse,
    ExtractMemoriesRequest,
    ExtractMemoriesResponse,
)
from pallavi_ai_worker.security import verify_internal_service_token
from pallavi_ai_worker.services.documents import UnsupportedDocumentError
from pallavi_ai_worker.services.extraction import (
    ExtractionNotConfiguredError,
    ExtractionProviderError,
    ExtractionTimeoutError,
    InvalidExtractionResponseError,
)
from pallavi_ai_worker.services.prompts import PromptLoadError

router = APIRouter(tags=["extraction"], dependencies=[Depends(verify_internal_service_token)])


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    payload = ErrorResponse(error=ErrorDetail(code=code, message=message))
    return JSONResponse(status_code=status_code, content=payload.model_dump())


@router.get(
    "/extraction/health",
    response_model=ExtractionHealthResponse,
    summary="Extraction engine configuration and availability",
)
async def extraction_health(request: Request) -> ExtractionHealthResponse:
    """Returns non-secret extraction configuration and readiness status."""
    extraction_service = request.app.state.services.extraction
    return await extraction_service.health()


@router.post(
    "/extract",
    response_model=ExtractMemoriesResponse,
    summary="Extract structured memory candidates from raw text or document",
)
async def extract_memories(
    body: ExtractMemoriesRequest,
    request: Request,
) -> ExtractMemoriesResponse | JSONResponse:
    """Validates input, invokes configured AI extraction provider, and returns candidates."""
    extraction_service = request.app.state.services.extraction
    try:
        return await extraction_service.extract(body)
    except ExtractionNotConfiguredError as exc:
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE, "extraction_not_configured", str(exc)
        )
    except PromptLoadError as exc:
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE, "prompt_configuration_error", str(exc)
        )
    except UnsupportedDocumentError as exc:
        return _error_response(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "unsupported_document", str(exc)
        )
    except ExtractionTimeoutError as exc:
        return _error_response(status.HTTP_504_GATEWAY_TIMEOUT, "extraction_timeout", str(exc))
    except InvalidExtractionResponseError as exc:
        return _error_response(
            status.HTTP_502_BAD_GATEWAY, "invalid_extraction_response", str(exc)
        )
    except ExtractionProviderError as exc:
        return _error_response(
            status.HTTP_502_BAD_GATEWAY, "extraction_provider_error", str(exc)
        )
