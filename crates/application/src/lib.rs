//! Application layer for PALLAVI.
//!
//! Defines repository traits, vector storage ports, embedding/extraction contracts,
//! transactional outbox interfaces, and application-level use cases.

pub mod error;
pub mod indexing;
pub mod ports;
pub mod retrieval;
pub mod use_cases;

pub use error::ApplicationError;
pub use indexing::{
    GetIndexingHealthUseCase, IndexingHealthReport, OutboxBatchReport, ProcessOutboxBatchUseCase,
    ReindexMemoriesUseCase, ReindexMode, ReindexReport, build_memory_vector_point,
};
pub use ports::{
    DenseSparseEmbedding, DependencyCheckResult, DependencyHealthState, DependencyProbe,
    EmbeddingBatchResult, EmbeddingHealth, EmbeddingInput, EmbeddingProvider,
    ExtractionCandidateDto, ExtractionDocumentPayload, ExtractionHealth, ExtractionProvider,
    ExtractionRequest, ExtractionResponse, IdempotencyBeginOutcome, IdempotencyCompletion,
    IdempotencyLease, IdempotencyStore, ListMemoriesQuery, MemoryPage, MemoryRepository,
    MemorySourceRepository, OutboxRecoveryReport, OutboxRepository, OutboxStats, RerankCandidate,
    RerankProvider, RerankResult, SparseVectorData, TransactionalMemoryStore, VectorCollectionSpec,
    VectorCollectionStatus, VectorDistanceMetric, VectorFilter, VectorSearchHit, VectorSearchQuery,
    VectorStore, VectorUpsertPoint,
};
pub use retrieval::{
    FusedRankCandidate, RankedMemoryHit, SearchMemoriesInput, SearchMemoriesResult,
    SearchMemoriesUseCase, fuse_reciprocal_rank,
};
pub use use_cases::{
    CheckReadinessUseCase, CreateManualMemoryInput, CreateManualMemoryUseCase, CreatedMemoryResult,
    DeleteMemoryUseCase, EnsureVectorCollectionUseCase, GetIngestionHealthUseCase,
    GetMemoryUseCase, IngestDocumentInput, IngestMemoryInput, IngestMemoryUseCase, IngestionResult,
    ListMemoriesUseCase, ReadinessReport, RegisterMemoryInput, RegisterMemoryUseCase,
};
