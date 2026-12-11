//! Application layer for SALLAVI.
//!
//! Defines repository traits, vector storage ports, embedding/AI service contracts,
//! and application-level use cases independent of PostgreSQL, Qdrant, or HTTP frameworks.

pub mod error;
pub mod ports;
pub mod use_cases;

pub use error::ApplicationError;
pub use ports::{
    DenseSparseEmbedding, DependencyCheckResult, DependencyHealthState, DependencyProbe,
    EmbeddingBatchResult, EmbeddingInput, EmbeddingProvider, MemoryRepository,
    MemorySourceRepository, RerankCandidate, RerankProvider, RerankResult, SparseVectorData,
    VectorCollectionSpec, VectorDistanceMetric, VectorSearchHit, VectorSearchQuery, VectorStore,
    VectorUpsertPoint,
};
pub use use_cases::{
    CheckReadinessUseCase, EnsureVectorCollectionUseCase, GetMemoryUseCase, ReadinessReport,
    RegisterMemoryInput, RegisterMemoryUseCase,
};
