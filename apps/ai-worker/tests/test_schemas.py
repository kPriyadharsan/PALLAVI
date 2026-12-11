"""Tests for Pydantic request/response contracts and settings validation."""

import pytest
from pydantic import ValidationError

from pallavi_ai_worker.config import WorkerSettings
from pallavi_ai_worker.schemas import (
    EmbedBatchRequest,
    EmbedBatchResponse,
    ExtractedMemoryCandidate,
    ExtractMemoriesRequest,
    ExtractMemoriesResponse,
    RerankRequest,
    SparseVectorPayload,
)


def test_embed_batch_request_validates_inputs() -> None:
    req = EmbedBatchRequest(
        inputs=[{"id": "mem-1", "text": "  PALLAVI uses Qdrant for vectors.  "}]
    )
    assert req.inputs[0].text == "PALLAVI uses Qdrant for vectors."
    assert req.return_dense is True
    assert req.return_sparse is True

    with pytest.raises(ValidationError):
        EmbedBatchRequest(inputs=[{"id": "mem-1", "text": "   "}])

    with pytest.raises(ValidationError):
        EmbedBatchRequest(
            inputs=[{"id": "mem-1", "text": "valid"}],
            return_dense=False,
            return_sparse=False,
        )


def test_sparse_vector_requires_equal_lengths() -> None:
    payload = SparseVectorPayload(indices=[1, 42], values=[0.5, 0.9])
    assert len(payload.indices) == 2

    with pytest.raises(ValidationError):
        SparseVectorPayload(indices=[1, 2], values=[0.5])


def test_embed_response_contract_supports_1024_dim_dense_and_sparse() -> None:
    resp = EmbedBatchResponse(
        model="BAAI/bge-m3",
        dimension=1024,
        embeddings=[
            {
                "id": "mem-1",
                "dense": [0.0] * 1024,
                "sparse": {"indices": [10, 20], "values": [0.4, 0.6]},
            }
        ],
    )
    assert resp.dimension == 1024
    assert len(resp.embeddings[0].dense) == 1024


def test_extraction_and_reranking_contracts_enforce_bounds() -> None:
    ext = ExtractMemoriesRequest(
        source_kind="manual",
        source_ref="conv-001",
        content="User prefers PostgreSQL as authoritative memory store.",
    )
    assert ext.source_kind == "manual"

    with pytest.raises(ValidationError):
        ExtractMemoriesRequest(source_kind="manual", source_ref="c1")

    with pytest.raises(ValidationError):
        ExtractMemoriesRequest(
            source_kind="manual",
            source_ref="c1",
            content="hello",
            document={"filename": "a.txt", "mime_type": "text/plain", "content_base64": "YQ=="},
        )

    candidate = ExtractedMemoryCandidate(
        memory_type="preference",
        content="User prefers PostgreSQL.",
        importance=0.9,
        confidence=0.95,
        entities=["PostgreSQL", "postgresql"],
        tags=["Database", "database"],
    )
    assert candidate.importance == 0.9
    assert candidate.entities == ["PostgreSQL"]
    assert candidate.tags == ["Database"]

    response = ExtractMemoriesResponse(
        provider="mock",
        model="mock-v1",
        prompt_version="v1",
        candidates=[candidate],
    )
    assert response.prompt_version == "v1"

    with pytest.raises(ValidationError):
        ExtractedMemoryCandidate(
            memory_type="preference",
            content="Invalid score",
            importance=1.5,
            confidence=0.9,
        )

    rerank = RerankRequest(
        query="authoritative store",
        candidates=[{"id": "1", "text": "PostgreSQL stores authoritative memories."}],
        top_n=5,
    )
    assert rerank.top_n == 5


def test_worker_settings_reject_wildcard_cors() -> None:
    with pytest.raises(ValidationError):
        WorkerSettings(AI_WORKER_CORS_ALLOWED_ORIGINS="*")
