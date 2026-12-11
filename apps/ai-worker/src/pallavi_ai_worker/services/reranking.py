"""Reranking service module reserved for BGE cross-encoder relevance ranking."""

from pallavi_ai_worker.schemas.reranking import RerankRequest, RerankResponse
from pallavi_ai_worker.services.base import LazyModelService, ModelNotInitializedError


class BgeRerankerService(LazyModelService):
    """Lazy-initialized BGE Reranker service contract."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        lazy_load: bool = True,
    ) -> None:
        super().__init__(model_name=model_name, lazy_load=lazy_load)

    def load(self) -> None:
        raise ModelNotInitializedError(
            f"Reranker model '{self.model_name}' integration is scheduled for Milestone 02+"
        )

    async def rerank(self, request: RerankRequest) -> RerankResponse:
        """Scores candidate documents against a query (implemented in Milestone 02+)."""
        _ = request
        self.load()
        raise AssertionError("unreachable")
