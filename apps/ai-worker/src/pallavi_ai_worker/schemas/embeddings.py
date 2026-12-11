"""Pydantic contracts for dense + sparse embedding generation (BAAI/bge-m3)."""

import math
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class EmbeddingInputItem(BaseModel):
    """Single text unit queued for embedding."""

    id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=100_000)

    @field_validator("id", "text")
    @classmethod
    def require_non_blank(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("field cannot be blank")
        return trimmed


class EmbedBatchRequest(BaseModel):
    """Batch request sent from the Rust core API to the Python AI worker."""

    inputs: list[EmbeddingInputItem] = Field(min_length=1, max_length=256)
    return_dense: bool = True
    return_sparse: bool = True

    @model_validator(mode="after")
    def require_at_least_one_representation(self) -> "EmbedBatchRequest":
        if not self.return_dense and not self.return_sparse:
            raise ValueError("at least one of return_dense or return_sparse must be true")
        return self


class SparseVectorPayload(BaseModel):
    """Sparse lexical weight representation."""

    indices: list[int] = Field(default_factory=list)
    values: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_aligned_lengths_and_finiteness(self) -> "SparseVectorPayload":
        if len(self.indices) != len(self.values):
            raise ValueError("sparse indices and values must have equal length")
        if any(idx < 0 for idx in self.indices):
            raise ValueError("sparse vector indices must be non-negative")
        if any(not math.isfinite(val) for val in self.values):
            raise ValueError("sparse vector values must be finite numbers")
        return self


class DenseSparseEmbeddingItem(BaseModel):
    """Embedding output matching a single input identifier."""

    id: str
    dense: list[float] = Field(default_factory=list)
    sparse: SparseVectorPayload | None = None

    @field_validator("dense")
    @classmethod
    def validate_finite_dense(cls, values: list[float]) -> list[float]:
        if any(not math.isfinite(v) for v in values):
            raise ValueError("dense vector values must be finite numbers")
        return values


class EmbedBatchResponse(BaseModel):
    """Batch embedding response contract."""

    model: str
    dimension: int = Field(ge=1)
    embeddings: list[DenseSparseEmbeddingItem]
    representation: dict[str, Any] = Field(default_factory=dict)


class EmbeddingHealthResponse(BaseModel):
    """Non-secret status report for the BGE-M3 embedding service."""

    configured: bool
    available: bool
    status: str
    provider: str | None = None
    model: str
    device: str
    dimension: int = Field(ge=1)
    model_path: str | None = None
    detail: str
