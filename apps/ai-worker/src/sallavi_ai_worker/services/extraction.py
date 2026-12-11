"""Memory extraction service module reserved for LLM-driven memory structuring."""

from sallavi_ai_worker.schemas.extraction import (
    ExtractMemoriesRequest,
    ExtractMemoriesResponse,
)
from sallavi_ai_worker.services.base import LazyModelService, ModelNotInitializedError


class MemoryExtractionService(LazyModelService):
    """Lazy-initialized memory extraction service contract."""

    def __init__(self, model_name: str = "unconfigured", lazy_load: bool = True) -> None:
        super().__init__(model_name=model_name, lazy_load=lazy_load)

    def load(self) -> None:
        raise ModelNotInitializedError(
            "LLM memory extraction provider is scheduled for a future milestone"
        )

    async def extract(self, request: ExtractMemoriesRequest) -> ExtractMemoriesResponse:
        """Extracts structured memory candidates (implemented in a future milestone)."""
        _ = request
        self.load()
        raise AssertionError("unreachable")
