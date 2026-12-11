"""Embedding service module reserved for BAAI/bge-m3 dense + sparse inference."""

from pallavi_ai_worker.schemas.embeddings import EmbedBatchRequest, EmbedBatchResponse
from pallavi_ai_worker.services.base import LazyModelService, ModelNotInitializedError


class BgeM3EmbeddingService(LazyModelService):
    """Lazy-initialized BGE-M3 embedding service contract.

    Milestone 01 establishes configuration, schema contracts, and lazy lifecycle
    hooks without downloading weights or allocating GPU memory.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        dimension: int = 1024,
        lazy_load: bool = True,
    ) -> None:
        super().__init__(model_name=model_name, lazy_load=lazy_load)
        self.dimension = dimension

    def load(self) -> None:
        raise ModelNotInitializedError(
            f"Embedding model '{self.model_name}' integration is scheduled for Milestone 02+"
        )

    async def embed_batch(self, request: EmbedBatchRequest) -> EmbedBatchResponse:
        """Generates dense and sparse embeddings (implemented in Milestone 02+)."""
        _ = request
        self.load()
        raise AssertionError("unreachable")
