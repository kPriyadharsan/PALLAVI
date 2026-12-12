//! Application layer for PALLAVI.
//!
//! Defines repository traits, vector storage ports, embedding/extraction contracts,
//! transactional outbox interfaces, and application-level use cases.

pub mod analysis;
pub mod context;
pub mod error;
pub mod indexing;
pub mod ports;
pub mod retrieval;
pub mod reviews;
pub mod security;
pub mod use_cases;

pub use analysis::{
    AnalyzeMemoryInput, AnalyzeMemoryResult, AnalyzeMemoryUseCase,
    DEFAULT_ANALYSIS_CANDIDATE_LIMIT, MAX_ANALYSIS_CANDIDATE_LIMIT,
};

pub use context::{
    AssembleContextInput, AssembleContextResult, AssembleContextUseCase,
    ConservativeEstimatedTokenCounter, ContextAssemblyPolicy, DuplicateOverlapSuggestion,
    ExcludedContextCandidate, PriorityScoreBreakdown, SelectedContextMemory, TokenCountMethod,
    TokenCounter, WhitespaceExactTokenCounter, build_token_counter, compute_memory_priority,
};

pub use error::ApplicationError;
pub use indexing::{
    GetIndexingHealthUseCase, IndexingHealthReport, OutboxBatchReport, ProcessOutboxBatchUseCase,
    ReindexMemoriesUseCase, ReindexMode, ReindexReport, build_memory_vector_point,
};
pub use ports::{
    DeferredVersionIdempotency, DenseSparseEmbedding, DependencyCheckResult, DependencyHealthState,
    DependencyProbe, EmbeddingBatchResult, EmbeddingHealth, EmbeddingInput, EmbeddingProvider,
    ExtractionCandidateDto, ExtractionDocumentPayload, ExtractionHealth, ExtractionProvider,
    ExtractionRequest, ExtractionResponse, HistoricalSearchQuery, IdempotencyBeginOutcome,
    IdempotencyCompletion, IdempotencyLease, IdempotencyStore, ListMemoriesQuery,
    MemoryArchiveTransition, MemoryPage, MemoryRepository, MemorySourceRepository,
    MemoryVersionTransition, OutboxRecoveryReport, OutboxRepository, OutboxStats, RerankCandidate,
    RerankHealth, RerankOutput, RerankProvider, RerankResult, SparseVectorData,
    TransactionalMemoryStore, VectorCollectionSpec, VectorCollectionStatus, VectorDistanceMetric,
    VectorFilter, VectorSearchHit, VectorSearchQuery, VectorStore, VectorUpsertPoint,
};
pub use retrieval::{
    FusedRankCandidate, RankedMemoryHit, SearchMemoriesInput, SearchMemoriesResult,
    SearchMemoriesUseCase, fuse_reciprocal_rank,
};
pub use reviews::{
    ArchiveDuplicateOutcomeFormatter, ArchiveDuplicateRelationshipCommand,
    ArchiveDuplicateRelationshipOutcome, CreateDuplicateRelationshipCommand,
    CreateMemoryReviewCommand, CreateMemoryReviewDisposition, CreateMemoryReviewOutcome,
    CreateReviewForPairInput, DeferredArchiveDuplicateIdempotency, DeferredRelationshipIdempotency,
    DeferredReviewIdempotency, ListReviewsQuery, MemoryRelationshipsSummary, MemoryReviewDetail,
    MemoryReviewPage, MemoryReviewStore, PreparedReviewVersionInput,
    RelationshipIdempotencyFormatter, RescanReviewsInput, RescanReviewsReport,
    RescanReviewsUseCase, ResolveMemoryReviewCommand, ResolveMemoryReviewOutcome,
    ReviewIdempotencyFormatter, ReviewManagementUseCase, ReviewVersionResolutionSpec,
};
pub use security::{
    ApprovalConsumptionSpec, BootstrapOwnerCommand, BootstrapOwnerOutcome,
    CreateApprovalRequestCommand, CreateCredentialCommand, CreatePrincipalCommand,
    NewSecurityAuditEvent, ProtectedMemoryExecutor, ProtectedVersionCommand,
    RevokeCredentialCommand, RotateCredentialCommand, SecurityGovernanceUseCase,
    SecurityRepository, TokenLookupResult, UpdatePrincipalCapabilitiesCommand,
};
pub use use_cases::{
    ArchiveMemoryResult, ArchiveMemoryUseCase, CheckReadinessUseCase, CreateManualMemoryInput,
    CreateManualMemoryUseCase, CreateMemoryVersionInput, CreateMemoryVersionResult,
    CreateMemoryVersionUseCase, CreatedMemoryResult, DeleteMemoryUseCase,
    EnsureVectorCollectionUseCase, GetIngestionHealthUseCase, GetMemoryHistoryUseCase,
    GetMemoryUseCase, IngestDocumentInput, IngestMemoryInput, IngestMemoryUseCase, IngestionResult,
    ListMemoriesUseCase, MemoryHistoryResult, ReadinessReport, RegisterMemoryInput,
    RegisterMemoryUseCase, prepare_memory_version_inputs,
};
