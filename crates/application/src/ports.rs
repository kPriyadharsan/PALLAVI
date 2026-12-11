use std::collections::HashMap;

use async_trait::async_trait;
use sallavi_domain::{
    MemoryId, MemoryRecord, MemorySource, MemorySourceId, MemoryType, validate_collection_name,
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

/// Authoritative persistence contract for [`MemoryRecord`] entities.
#[async_trait]
pub trait MemoryRepository: Send + Sync {
    async fn insert(&self, memory: &MemoryRecord) -> Result<(), ApplicationError>;

    async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError>;

    async fn list_recent(
        &self,
        memory_type: Option<MemoryType>,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<MemoryRecord>, ApplicationError>;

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

/// Hybrid or dense vector similarity query parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorSearchQuery {
    pub collection_name: String,
    pub dense_vector: Vec<f32>,
    pub sparse_vector: Option<SparseVectorData>,
    pub limit: u64,
    pub score_threshold: Option<f32>,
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

/// Contract for embedding providers (implemented by the Python AI worker adapter in Milestone 02+).
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    async fn embed_batch(
        &self,
        inputs: Vec<EmbeddingInput>,
    ) -> Result<EmbeddingBatchResult, ApplicationError>;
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

/// Contract for semantic reranking providers (implemented in Milestone 02+).
#[async_trait]
pub trait RerankProvider: Send + Sync {
    async fn rerank(
        &self,
        query: &str,
        candidates: Vec<RerankCandidate>,
        top_n: usize,
    ) -> Result<Vec<RerankResult>, ApplicationError>;
}
