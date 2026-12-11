"""Pydantic contracts for future cross-encoder relevance reranking (BGE Reranker)."""

from pydantic import BaseModel, Field, field_validator


class RerankCandidateItem(BaseModel):
    """Candidate memory or chunk text submitted for reranking."""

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


class RerankScoredItem(BaseModel):
    """Candidate ID paired with cross-encoder relevance score."""

    id: str
    score: float


class RerankResponse(BaseModel):
    """Ordered reranked results."""

    model: str
    results: list[RerankScoredItem]
