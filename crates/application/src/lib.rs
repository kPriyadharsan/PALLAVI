//! Application layer for SALLAVI.
//!
//! Defines repository traits, vector storage ports, embedding/extraction contracts,
//! transactional outbox interfaces, and application-level use cases.

pub mod error;
pub mod ports;
pub mod use_cases;

pub use error::ApplicationError;
pub use ports::{
    DenseSparseEmbedding, DependencyCheckResult, DependencyHealthState, DependencyProbe,
    EmbeddingBatchResult, EmbeddingInput, EmbeddingProvider, ExtractionCandidateDto,
    ExtractionDocumentPayload, ExtractionHealth, ExtractionProvider, ExtractionRequest,
    ExtractionResponse, IdempotencyBeginOutcome, IdempotencyCompletion, IdempotencyLease,
    IdempotencyStore, ListMemoriesQuery, MemoryPage, MemoryRepository, MemorySourceRepository,
    OutboxRecoveryReport, OutboxRepository, RerankCandidate, RerankProvider, RerankResult,
    SparseVectorData, TransactionalMemoryStore, VectorCollectionSpec, VectorDistanceMetric,
    VectorSearchHit, VectorSearchQuery, VectorStore, VectorUpsertPoint,
};
pub use use_cases::{
    CheckReadinessUseCase, CreateManualMemoryInput, CreateManualMemoryUseCase, CreatedMemoryResult,
    DeleteMemoryUseCase, EnsureVectorCollectionUseCase, GetIngestionHealthUseCase,
    GetMemoryUseCase, IngestDocumentInput, IngestMemoryInput, IngestMemoryUseCase, IngestionResult,
    ListMemoriesUseCase, ReadinessReport, RegisterMemoryInput, RegisterMemoryUseCase,
};
