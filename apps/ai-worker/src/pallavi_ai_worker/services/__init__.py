"""Lazy model service interfaces for PALLAVI AI Worker."""

from pallavi_ai_worker.services.base import LazyModelService, ModelNotInitializedError
from pallavi_ai_worker.services.documents import DocumentTextExtractor, UnsupportedDocumentError
from pallavi_ai_worker.services.embeddings import (
    BgeM3EmbeddingService,
    EmbeddingBackend,
    EmbeddingInferenceError,
    EmbeddingModelUnavailableError,
    EmbeddingNotConfiguredError,
    EmbeddingValidationError,
    MockEmbeddingBackend,
)
from pallavi_ai_worker.services.extraction import (
    ExtractionNotConfiguredError,
    ExtractionProvider,
    ExtractionProviderError,
    ExtractionTimeoutError,
    InvalidExtractionResponseError,
    MemoryExtractionService,
    MockExtractionProvider,
    OpenAICompatibleExtractionProvider,
)
from pallavi_ai_worker.services.prompts import PromptLoader, PromptLoadError
from pallavi_ai_worker.services.reranking import (
    BgeRerankerService,
    MockRerankerBackend,
    RerankerBackend,
    RerankerInferenceError,
    RerankerNotConfiguredError,
    RerankerUnavailableError,
    RerankerValidationError,
)
from pallavi_ai_worker.services.residency import ModelResidencyCoordinator

__all__ = [
    "BgeM3EmbeddingService",
    "BgeRerankerService",
    "MockRerankerBackend",
    "ModelResidencyCoordinator",
    "RerankerBackend",
    "RerankerInferenceError",
    "RerankerNotConfiguredError",
    "RerankerUnavailableError",
    "RerankerValidationError",
    "DocumentTextExtractor",
    "EmbeddingBackend",
    "EmbeddingInferenceError",
    "EmbeddingModelUnavailableError",
    "EmbeddingNotConfiguredError",
    "EmbeddingValidationError",
    "MockEmbeddingBackend",
    "ExtractionNotConfiguredError",
    "ExtractionProvider",
    "ExtractionProviderError",
    "ExtractionTimeoutError",
    "InvalidExtractionResponseError",
    "LazyModelService",
    "MemoryExtractionService",
    "MockExtractionProvider",
    "ModelNotInitializedError",
    "OpenAICompatibleExtractionProvider",
    "PromptLoadError",
    "PromptLoader",
    "UnsupportedDocumentError",
]
