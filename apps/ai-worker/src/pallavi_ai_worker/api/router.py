"""Versioned FastAPI router registration for the AI worker."""

from fastapi import APIRouter

from pallavi_ai_worker.api.embeddings import router as embeddings_router
from pallavi_ai_worker.api.extraction import router as extraction_router
from pallavi_ai_worker.api.health import router as health_router
from pallavi_ai_worker.api.reranking import router as reranking_router

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health_router)
api_v1_router.include_router(extraction_router)
api_v1_router.include_router(embeddings_router)
api_v1_router.include_router(reranking_router)
