"""Tests confirming lazy model initialization and zero eager weight downloads."""

import asyncio

import pytest

from sallavi_ai_worker.schemas import (
    EmbedBatchRequest,
    ExtractMemoriesRequest,
    ModelLoadState,
    RerankRequest,
)
from sallavi_ai_worker.services import (
    BgeM3EmbeddingService,
    BgeRerankerService,
    MemoryExtractionService,
    ModelNotInitializedError,
)


def test_services_start_unloaded() -> None:
    embed_svc = BgeM3EmbeddingService()
    rerank_svc = BgeRerankerService()
    extract_svc = MemoryExtractionService()

    assert embed_svc.state == ModelLoadState.LAZY_UNLOADED
    assert embed_svc.dimension == 1024
    assert rerank_svc.state == ModelLoadState.LAZY_UNLOADED
    assert extract_svc.state == ModelLoadState.LAZY_UNLOADED


def test_services_raise_not_initialized_without_downloading_models() -> None:
    embed_svc = BgeM3EmbeddingService()
    rerank_svc = BgeRerankerService()
    extract_svc = MemoryExtractionService()

    with pytest.raises(ModelNotInitializedError):
        asyncio.run(
            embed_svc.embed_batch(
                EmbedBatchRequest(inputs=[{"id": "1", "text": "hello"}])
            )
        )

    with pytest.raises(ModelNotInitializedError):
        asyncio.run(
            rerank_svc.rerank(
                RerankRequest(query="hello", candidates=[{"id": "1", "text": "world"}])
            )
        )

    with pytest.raises(ModelNotInitializedError):
        asyncio.run(
            extract_svc.extract(
                ExtractMemoriesRequest(
                    source_kind="conversation",
                    source_ref="c1",
                    content="hello",
                )
            )
        )
