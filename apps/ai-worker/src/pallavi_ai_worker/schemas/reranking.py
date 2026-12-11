"""Pydantic contracts for cross-encoder relevance reranking (BAAI/bge-reranker-v2-m3)."""

import math
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class RerankCandidateItem(BaseModel):
    """Candidate memory text submitted by Rust for cross-encoder reranking."""

    id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=100_000)

    @field_validator("id", "text")
    @classmethod
    def require_non_blank(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("field cannot be blank")
        return trimmed


class RerankRequest(BaseModel):
    """Reranking query and candidate batch."""

    query: str = Field(min_length=1, max_length=10_000)
    candidates: list[RerankCandidateItem] = Field(min_length=1, max_length=256)
    top_n: int = Field(default=10, ge=1, le=256)

    @field_validator("query")
    @classmethod
    def require_non_blank_query(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("query cannot be blank")
        return trimmed

    @model_validator(mode="after")
    def require_unique_candidate_ids(self) -> "RerankRequest":
        seen: set[str] = set()
        for item in self.candidates:
            if item.id in seen:
                raise ValueError(f"duplicate candidate id '{item.id}' in rerank request")
            seen.add(item.id)
        return self


class RerankScoredItem(BaseModel):
    """Candidate ID paired with validated finite cross-encoder relevance score."""

    id: str
    score: float

    @field_validator("score")
    @classmethod
    def validate_finite_score(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("rerank score must be finite")
        return float(value)


class RerankResponse(BaseModel):
    """Ordered reranked results plus model and scoring metadata."""

    model: str
    model_revision: str | None = None
    results: list[RerankScoredItem]
    metadata: dict[str, Any] = Field(default_factory=dict)


class RerankerHealthResponse(BaseModel):
    """Non-secret configuration and model availability status for BGE Reranker."""

    configured: bool
    available: bool
    status: str
    provider: str | None = None
    model: str
    model_revision: str | None = None
    device: str
    model_path: str | None = None
    residency_policy: str
    detail: str
