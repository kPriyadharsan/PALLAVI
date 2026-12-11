use std::collections::HashMap;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use pallavi_domain::{
    MemoryId, MemoryLifecycleStatus, MemoryRecord, MemorySource, MemorySourceId, MemoryType,
    NewVersionInput, OutboxEvent, OutboxEventId, OutboxStatus, SourceKind,
    validate_collection_name,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::ApplicationError;

/// Health status of an external infrastructure dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DependencyHealthState {
    Up,
    Down,
}

/// Sanitized dependency probe result returned to health use cases.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencyCheckResult {
    pub name: String,
    pub state: DependencyHealthState,
    pub latency_ms: u64,
    pub detail: String,
}

/// Probe contract implemented by infrastructure health checks (e.g., PostgreSQL, Qdrant).
#[async_trait]
pub trait DependencyProbe: Send + Sync {
    /// Logical identifier of the dependency (e.g., `"postgres"`, `"qdrant"`).
    fn name(&self) -> &'static str;

    /// Checks live connectivity within the adapter's configured timeout.
    async fn check_health(&self) -> DependencyCheckResult;
}

/// Query parameters for paginated authoritative memory retrieval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ListMemoriesQuery {
    pub memory_type: Option<MemoryType>,
    pub lifecycle_status: Option<MemoryLifecycleStatus>,
    pub include_historical: bool,
    pub limit: u32,
    pub offset: u32,
}

/// Optional PostgreSQL query for explicit historical / point-in-time retrieval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoricalSearchQuery {
    pub query: String,
    pub memory_type: Option<MemoryType>,
    pub source: Option<String>,
    pub tags: Vec<String>,
    pub as_of: Option<DateTime<Utc>>,
    pub limit: u32,
}

/// Paginated slice of authoritative [`MemoryRecord`]s.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryPage {
    pub items: Vec<MemoryRecord>,
    pub total: u64,
    pub limit: u32,
    pub offset: u32,
}

/// Authoritative persistence contract for [`MemoryRecord`] entities.
#[async_trait]
pub trait MemoryRepository: Send + Sync {
    async fn insert(&self, memory: &MemoryRecord) -> Result<(), ApplicationError>;

    async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError>;

    /// Batch-fetches authoritative memory records by ID (missing/deleted IDs are omitted).
    async fn find_by_ids(&self, ids: &[MemoryId]) -> Result<Vec<MemoryRecord>, ApplicationError> {
        let mut results = Vec::with_capacity(ids.len());
        for &id in ids {
            if let Some(mem) = self.find_by_id(id).await? {
                results.push(mem);
            }
        }
        Ok(results)
    }

    async fn list_recent(
        &self,
        memory_type: Option<MemoryType>,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<MemoryRecord>, ApplicationError>;

    async fn list_page(&self, query: ListMemoriesQuery) -> Result<MemoryPage, ApplicationError>;

    /// Fetches all preserved versions sharing the lineage of `id`, ordered oldest-to-newest.
    async fn find_history_by_memory_id(
        &self,
        id: MemoryId,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
        Ok(self.find_by_id(id).await?.into_iter().collect())
    }

    /// Queries non-active or point-in-time historical records directly from PostgreSQL.
    async fn search_historical(
        &self,
        _query: &HistoricalSearchQuery,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
        Ok(Vec::new())
    }

    async fn delete(&self, id: MemoryId) -> Result<bool, ApplicationError>;
}

/// Authoritative persistence contract for [`MemorySource`] entities.
#[async_trait]
pub trait MemorySourceRepository: Send + Sync {
    async fn insert(&self, source: &MemorySource) -> Result<(), ApplicationError>;

    async fn find_by_id(
        &self,
        id: MemorySourceId,
    ) -> Result<Option<MemorySource>, ApplicationError>;
}

/// Outcome summary from recovering expired outbox processing leases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OutboxRecoveryReport {
    pub recovered_for_retry: u64,
    pub moved_to_dead_letter: u64,
}

/// Queue depth counters across all transactional outbox states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OutboxStats {
    pub pending: u64,
    pub processing: u64,
    pub processed: u64,
    pub failed: u64,
    pub dead_letter: u64,
}

/// Durable transactional outbox contract bridging memory mutations to downstream workers.
#[async_trait]
pub trait OutboxRepository: Send + Sync {
    async fn create_event(&self, event: &OutboxEvent) -> Result<(), ApplicationError>;

    /// Reaps expired `'processing'` leases: transitions final attempts (`attempts >= max_attempts`)
    /// to `dead_letter` and returns remaining eligible events to `failed` for retry.
    async fn recover_expired_leases(&self) -> Result<OutboxRecoveryReport, ApplicationError>;

    /// Atomically claims up to `limit` due events for `worker_id` after recovering expired leases.
    async fn claim_pending(
        &self,
        worker_id: &str,
        lease_duration: Duration,
        limit: u32,
    ) -> Result<Vec<OutboxEvent>, ApplicationError>;

    /// Marks an actively leased event processed and clears lease ownership.
    async fn mark_processed(
        &self,
        event_id: OutboxEventId,
        worker_id: &str,
    ) -> Result<bool, ApplicationError>;

    /// Records a worker failure for an actively leased event, clears lease ownership,
    /// and transitions to `failed` or `dead_letter`.
    async fn record_failure(
        &self,
        event_id: OutboxEventId,
        worker_id: &str,
        error: &str,
        retry_at: DateTime<Utc>,
    ) -> Result<OutboxStatus, ApplicationError>;

    /// Returns aggregate counts of outbox events grouped by status.
    async fn stats(&self) -> Result<OutboxStats, ApplicationError> {
        Ok(OutboxStats::default())
    }

    /// Requeues `failed` and `dead_letter` events back to `pending` for manual recovery.
    async fn requeue_failed_and_dead_letter(&self, limit: u32) -> Result<u64, ApplicationError> {
        let _ = limit;
        Ok(0)
    }
}

/// Fenced lease token proving ownership of an in-flight idempotent HTTP request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdempotencyLease {
    pub endpoint: String,
    pub key: String,
    pub owner_id: String,
    pub fencing_token: i64,
}

/// Payload persisted atomically alongside memories and outbox events inside one DB transaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdempotencyCompletion {
    pub lease: IdempotencyLease,
    pub status_code: u16,
    pub response_body: Value,
}

/// Outcome of beginning an idempotent HTTP request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdempotencyBeginOutcome {
    Acquired(IdempotencyLease),
    Completed {
        status_code: u16,
        response_body: Value,
    },
}

/// Request-level idempotency store preventing duplicate writes on retries or concurrent duplicates.
#[async_trait]
pub trait IdempotencyStore: Send + Sync {
    async fn begin_request(
        &self,
        endpoint: &str,
        key: &str,
        request_hash: &str,
        owner_id: &str,
        lease_duration: Duration,
    ) -> Result<IdempotencyBeginOutcome, ApplicationError>;

    async fn fail_request(&self, lease: &IdempotencyLease) -> Result<(), ApplicationError>;
}

/// Outcome of atomically superseding a memory with a newer version.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryVersionTransition {
    pub superseded_memory: MemoryRecord,
    pub new_version: MemoryRecord,
    pub outbox_event_ids: Vec<OutboxEventId>,
}

/// Outcome of explicitly archiving a memory record.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryArchiveTransition {
    pub archived_memory: MemoryRecord,
    pub outbox_event_id: Option<OutboxEventId>,
    pub already_archived: bool,
}

/// Closure that serializes a completed version transition into a cached HTTP JSON payload.
pub type VersionIdempotencyFormatter =
    Box<dyn FnOnce(&MemoryVersionTransition) -> Result<Value, ApplicationError> + Send>;

/// Deferred idempotency completion built once the transactional version transition succeeds.
pub struct DeferredVersionIdempotency {
    pub lease: IdempotencyLease,
    pub status_code: u16,
    pub format_body: VersionIdempotencyFormatter,
}

/// Atomic unit-of-work contract ensuring sources, memories, outbox events, and idempotency commit together.
#[async_trait]
pub trait TransactionalMemoryStore: Send + Sync {
    async fn save_manual_memory(
        &self,
        source: Option<&MemorySource>,
        memory: &MemoryRecord,
        event: &OutboxEvent,
        idempotency: Option<&IdempotencyCompletion>,
    ) -> Result<(), ApplicationError>;

    async fn save_ingested_batch(
        &self,
        source: &MemorySource,
        memories: &[MemoryRecord],
        events: &[OutboxEvent],
        idempotency: Option<&IdempotencyCompletion>,
    ) -> Result<(), ApplicationError>;

    async fn create_memory_version(
        &self,
        target_memory_id: MemoryId,
        new_source: Option<&MemorySource>,
        version_input: &NewVersionInput,
        idempotency: Option<DeferredVersionIdempotency>,
    ) -> Result<MemoryVersionTransition, ApplicationError> {
        let _ = (target_memory_id, new_source, version_input, idempotency);
        Err(ApplicationError::Configuration(
            "memory versioning is not implemented for this store".to_owned(),
        ))
    }

    async fn archive_memory_with_event(
        &self,
        memory_id: MemoryId,
    ) -> Result<Option<MemoryArchiveTransition>, ApplicationError> {
        let _ = memory_id;
        Err(ApplicationError::Configuration(
            "memory archiving is not implemented for this store".to_owned(),
        ))
    }

    async fn delete_memory_with_event(
        &self,
        memory_id: MemoryId,
        event: &OutboxEvent,
    ) -> Result<bool, ApplicationError>;
}

/// Encoded document payload forwarded from Rust to Python text/memory extraction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractionDocumentPayload {
    pub filename: String,
    pub mime_type: String,
    pub content_base64: String,
}

/// Request sent to the AI memory extraction provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractionRequest {
    pub source_kind: SourceKind,
    pub source_ref: String,
    pub source_title: Option<String>,
    pub content: Option<String>,
    pub document: Option<ExtractionDocumentPayload>,
    pub metadata: Value,
}

/// Structured memory candidate returned by the AI extraction provider before Rust validation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractionCandidateDto {
    pub content: String,
    pub memory_type: String,
    pub importance: f32,
    pub confidence: f32,
    #[serde(default)]
    pub entities: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Response returned by an AI extraction provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractionResponse {
    pub provider: String,
    pub model: String,
    pub prompt_version: String,
    #[serde(default)]
    pub extracted_text_hash: Option<String>,
    #[serde(default)]
    pub candidates: Vec<ExtractionCandidateDto>,
}

/// Non-secret availability report for the extraction engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractionHealth {
    pub configured: bool,
    pub available: bool,
    pub status: String,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub prompt_version: Option<String>,
    pub detail: String,
}

/// Provider-independent contract for intelligent memory extraction.
#[async_trait]
pub trait ExtractionProvider: Send + Sync {
    async fn extract(
        &self,
        request: ExtractionRequest,
    ) -> Result<ExtractionResponse, ApplicationError>;

    async fn health(&self) -> ExtractionHealth;
}

/// Similarity metric used by a vector collection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorDistanceMetric {
    Cosine,
    Dot,
    Euclid,
}

/// Declarative specification for initializing a hybrid dense + sparse vector collection.
///
/// Defaults align with `BAAI/bge-m3` (`1024` dense dimensions + separate sparse vector space).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorCollectionSpec {
    pub collection_name: String,
    pub dense_vector_name: String,
    pub dense_dimension: u64,
    pub distance: VectorDistanceMetric,
    pub sparse_vector_name: String,
    pub on_disk_payload: bool,
    pub sparse_use_idf: bool,
}

impl VectorCollectionSpec {
    /// Validates collection naming and dimensional invariants.
    pub fn validate(&self) -> Result<(), ApplicationError> {
        validate_collection_name(&self.collection_name)?;
        if self.dense_vector_name.trim().is_empty() {
            return Err(ApplicationError::Configuration(
                "dense_vector_name cannot be empty".to_owned(),
            ));
        }
        if self.sparse_vector_name.trim().is_empty() {
            return Err(ApplicationError::Configuration(
                "sparse_vector_name cannot be empty".to_owned(),
            ));
        }
        if self.dense_vector_name == self.sparse_vector_name {
            return Err(ApplicationError::Configuration(
                "dense_vector_name and sparse_vector_name must be distinct".to_owned(),
            ));
        }
        if self.dense_dimension == 0 {
            return Err(ApplicationError::Configuration(
                "dense_dimension must be greater than zero".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Sparse vector representation (`indices` and aligned `values`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseVectorData {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

/// Vector record payload stored in the vector index alongside authoritative Postgres IDs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorUpsertPoint {
    pub memory_id: MemoryId,
    pub dense_vector: Vec<f32>,
    pub sparse_vector: Option<SparseVectorData>,
    pub payload: HashMap<String, Value>,
}

/// Optional metadata filter supported by Qdrant payload fields derived from [`MemoryRecord`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorFilter {
    pub memory_type: Option<MemoryType>,
    pub source: Option<String>,
    pub tags: Vec<String>,
}

/// Non-destructive inspection report for a vector collection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorCollectionStatus {
    pub collection_name: String,
    pub exists: bool,
    pub points_count: Option<u64>,
    pub detail: String,
}

/// Hybrid or dense vector similarity query parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorSearchQuery {
    pub collection_name: String,
    pub dense_vector: Vec<f32>,
    pub sparse_vector: Option<SparseVectorData>,
    pub limit: u64,
    pub score_threshold: Option<f32>,
    #[serde(default)]
    pub filter: Option<VectorFilter>,
}

/// Vector similarity result mapped back to an authoritative [`MemoryId`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorSearchHit {
    pub memory_id: MemoryId,
    pub score: f32,
}

/// Vector index contract decoupling RAG retrieval from Qdrant client internals.
#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Ensures a collection matching `spec` exists (creating it if missing).
    async fn ensure_collection(
        &self,
        spec: &VectorCollectionSpec,
    ) -> Result<bool, ApplicationError>;

    /// Upserts one or more memory vectors into `collection_name`.
    async fn upsert_points(
        &self,
        collection_name: &str,
        points: Vec<VectorUpsertPoint>,
    ) -> Result<(), ApplicationError>;

    /// Searches for nearest vectors in `query.collection_name`.
    async fn search(
        &self,
        query: VectorSearchQuery,
    ) -> Result<Vec<VectorSearchHit>, ApplicationError>;

    /// Searches the named dense vector space with optional metadata filtering.
    async fn search_dense(
        &self,
        collection_name: &str,
        dense_vector: Vec<f32>,
        limit: u64,
        filter: Option<&VectorFilter>,
        score_threshold: Option<f32>,
    ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
        self.search(VectorSearchQuery {
            collection_name: collection_name.to_owned(),
            dense_vector,
            sparse_vector: None,
            limit,
            score_threshold,
            filter: filter.cloned(),
        })
        .await
    }

    /// Searches the named sparse lexical vector space with optional metadata filtering.
    async fn search_sparse(
        &self,
        collection_name: &str,
        sparse_vector: SparseVectorData,
        limit: u64,
        filter: Option<&VectorFilter>,
        score_threshold: Option<f32>,
    ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
        let _ = (
            collection_name,
            sparse_vector,
            limit,
            filter,
            score_threshold,
        );
        Ok(Vec::new())
    }

    /// Inspects whether `collection_name` exists and reports indexed point count.
    async fn collection_status(
        &self,
        collection_name: &str,
    ) -> Result<VectorCollectionStatus, ApplicationError> {
        Ok(VectorCollectionStatus {
            collection_name: collection_name.to_owned(),
            exists: false,
            points_count: None,
            detail: "status probe not implemented".to_owned(),
        })
    }

    /// Lists all memory IDs currently indexed in `collection_name` for drift detection.
    async fn list_point_ids(
        &self,
        collection_name: &str,
    ) -> Result<Vec<MemoryId>, ApplicationError> {
        let _ = collection_name;
        Ok(Vec::new())
    }

    /// Deletes a point associated with `memory_id` from `collection_name`.
    async fn delete_by_memory_id(
        &self,
        collection_name: &str,
        memory_id: MemoryId,
    ) -> Result<(), ApplicationError>;
}

/// Input item for dense + sparse embedding generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingInput {
    pub id: String,
    pub text: String,
}

/// Paired dense + sparse embedding generated for a single text unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DenseSparseEmbedding {
    pub id: String,
    pub dense: Vec<f32>,
    pub sparse: Option<SparseVectorData>,
}

/// Batch embedding response contract from the AI worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingBatchResult {
    pub model: String,
    pub dimension: usize,
    pub embeddings: Vec<DenseSparseEmbedding>,
}

/// Non-secret availability report for the embedding engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingHealth {
    pub configured: bool,
    pub available: bool,
    pub status: String,
    pub provider: Option<String>,
    pub model: String,
    pub device: String,
    pub dimension: usize,
    pub model_path: Option<String>,
    pub detail: String,
}

/// Contract for embedding providers (implemented by the Python AI worker adapter in Milestone 03+).
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    async fn embed_batch(
        &self,
        inputs: Vec<EmbeddingInput>,
    ) -> Result<EmbeddingBatchResult, ApplicationError>;

    async fn health(&self) -> EmbeddingHealth;
}

/// Candidate passage passed into reranking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankCandidate {
    pub id: String,
    pub text: String,
}

/// Scored reranking result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankResult {
    pub id: String,
    pub score: f32,
}

/// Full reranking response including model provenance metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankOutput {
    pub model: String,
    #[serde(default)]
    pub model_revision: Option<String>,
    pub results: Vec<RerankResult>,
    #[serde(default)]
    pub metadata: Value,
}

/// Non-secret availability report for the optional cross-encoder reranker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankHealth {
    pub configured: bool,
    pub available: bool,
    pub status: String,
    pub provider: Option<String>,
    pub model: String,
    pub model_revision: Option<String>,
    pub device: String,
    pub model_path: Option<String>,
    pub residency_policy: String,
    pub detail: String,
}

/// Contract for semantic reranking providers (implemented via Python AI worker in Milestone 04+).
#[async_trait]
pub trait RerankProvider: Send + Sync {
    async fn rerank(
        &self,
        query: &str,
        candidates: Vec<RerankCandidate>,
        top_n: usize,
    ) -> Result<Vec<RerankResult>, ApplicationError>;

    /// Executes reranking and returns model provenance metadata alongside scored candidates.
    async fn rerank_with_metadata(
        &self,
        query: &str,
        candidates: Vec<RerankCandidate>,
        top_n: usize,
    ) -> Result<RerankOutput, ApplicationError> {
        let results = self.rerank(query, candidates, top_n).await?;
        Ok(RerankOutput {
            model: "unknown".to_owned(),
            model_revision: None,
            results,
            metadata: Value::Null,
        })
    }

    /// Probes non-secret reranker configuration and availability.
    async fn health(&self) -> RerankHealth {
        RerankHealth {
            configured: false,
            available: false,
            status: "unconfigured".to_owned(),
            provider: None,
            model: "BAAI/bge-reranker-v2-m3".to_owned(),
            model_revision: None,
            device: "unknown".to_owned(),
            model_path: None,
            residency_policy: "single".to_owned(),
            detail: "reranker provider not configured".to_owned(),
        }
    }
}
