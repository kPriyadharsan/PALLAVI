use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use chrono::{Duration as ChronoDuration, Utc};
use pallavi_domain::{MemoryId, MemoryRecord, OutboxEvent, OutboxEventType};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::ApplicationError;
use crate::ports::{
    EmbeddingHealth, EmbeddingInput, EmbeddingProvider, ListMemoriesQuery, MemoryRepository,
    OutboxRepository, OutboxStats, RerankHealth, RerankProvider, VectorCollectionSpec,
    VectorCollectionStatus, VectorStore, VectorUpsertPoint,
};
use crate::retrieval::validate_query_embedding;

/// Summary returned by [`ProcessOutboxBatchUseCase::process_once`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OutboxBatchReport {
    pub claimed: usize,
    pub indexed: usize,
    pub deleted: usize,
    pub skipped_deleted: usize,
    pub failed: usize,
}

/// Strategy for rebuilding or catching up Qdrant vector storage from PostgreSQL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReindexMode {
    MissingOnly,
    Full,
}

/// Result returned by [`ReindexMemoriesUseCase::execute`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReindexReport {
    pub collection: String,
    pub mode: ReindexMode,
    pub scanned_memories: usize,
    pub missing_found: usize,
    pub indexed: usize,
    pub failed: usize,
    pub requeued_outbox_events: u64,
}

/// Combined health snapshot for embeddings, optional reranker, Qdrant index, and outbox processing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct IndexingHealthReport {
    pub operational: bool,
    pub status: String,
    pub detail: String,
    pub context_assembly_operational: bool,
    pub rrf_fallback_active: bool,
    pub embeddings: EmbeddingHealth,
    pub reranker: Option<RerankHealth>,
    pub vector_index: VectorCollectionStatus,
    pub outbox: OutboxStats,
    pub outbox_degraded: bool,
}

/// Builds a Qdrant point payload strictly from authoritative [`MemoryRecord`] fields.
///
/// Raw `content` is intentionally omitted so PostgreSQL remains the sole source of truth.
pub fn build_memory_vector_point(
    memory: &MemoryRecord,
    dense_vector: Vec<f32>,
    sparse_vector: Option<crate::ports::SparseVectorData>,
) -> VectorUpsertPoint {
    let mut payload: HashMap<String, Value> = HashMap::new();
    payload.insert(
        "memory_id".to_owned(),
        Value::String(memory.id.as_uuid().to_string()),
    );
    payload.insert(
        "memory_type".to_owned(),
        Value::String(memory.memory_type.as_str().to_owned()),
    );
    payload.insert("source".to_owned(), Value::String(memory.source.clone()));
    if let Some(source_id) = memory.source_id {
        payload.insert(
            "source_id".to_owned(),
            Value::String(source_id.as_uuid().to_string()),
        );
    }
    if let Some(raw_tags) = memory.metadata.get("tags").and_then(Value::as_array) {
        let tags: Vec<Value> = raw_tags
            .iter()
            .filter_map(Value::as_str)
            .map(|t| Value::String(t.trim().to_ascii_lowercase()))
            .filter(|v| v.as_str().is_some_and(|s| !s.is_empty()))
            .collect();
        if !tags.is_empty() {
            payload.insert("tags".to_owned(), Value::Array(tags));
        }
    }
    payload.insert(
        "lifecycle_status".to_owned(),
        Value::String(memory.lifecycle_status.as_str().to_owned()),
    );
    payload.insert(
        "lineage_id".to_owned(),
        Value::String(memory.lineage_id.as_uuid().to_string()),
    );
    payload.insert(
        "version".to_owned(),
        Value::Number(serde_json::Number::from(memory.version)),
    );
    payload.insert(
        "recorded_at".to_owned(),
        Value::String(memory.recorded_at.to_rfc3339()),
    );
    if let Some(valid_from) = memory.valid_from {
        payload.insert(
            "valid_from".to_owned(),
            Value::String(valid_from.to_rfc3339()),
        );
    }
    if let Some(valid_until) = memory.valid_until {
        payload.insert(
            "valid_until".to_owned(),
            Value::String(valid_until.to_rfc3339()),
        );
    }
    payload.insert(
        "created_at".to_owned(),
        Value::String(memory.created_at.to_rfc3339()),
    );
    payload.insert(
        "updated_at".to_owned(),
        Value::String(memory.updated_at.to_rfc3339()),
    );

    VectorUpsertPoint {
        memory_id: memory.id,
        dense_vector,
        sparse_vector,
        payload,
    }
}

fn extract_memory_id_from_event(event: &OutboxEvent) -> Result<MemoryId, ApplicationError> {
    if let Some(raw_id) = event.payload.get("memory_id").and_then(Value::as_str) {
        let parsed = uuid::Uuid::parse_str(raw_id).map_err(|err| {
            ApplicationError::Persistence(format!("invalid outbox payload memory_id: {err}"))
        })?;
        return Ok(MemoryId::from_uuid(parsed));
    }
    Ok(MemoryId::from_uuid(event.aggregate_id))
}

fn retry_backoff(attempts: i32) -> ChronoDuration {
    let shift = u32::try_from(attempts.saturating_sub(1).clamp(0, 8)).unwrap_or(0);
    let secs = (2_i64 << shift).min(300);
    ChronoDuration::seconds(secs)
}

/// Processes pending transactional outbox events to keep Qdrant synchronized with PostgreSQL.
pub struct ProcessOutboxBatchUseCase {
    outbox_repo: Arc<dyn OutboxRepository>,
    memory_repo: Arc<dyn MemoryRepository>,
    embeddings: Arc<dyn EmbeddingProvider>,
    vector_store: Arc<dyn VectorStore>,
    collection_spec: VectorCollectionSpec,
    worker_id: String,
    lease_duration: Duration,
    batch_size: u32,
}

impl ProcessOutboxBatchUseCase {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        outbox_repo: Arc<dyn OutboxRepository>,
        memory_repo: Arc<dyn MemoryRepository>,
        embeddings: Arc<dyn EmbeddingProvider>,
        vector_store: Arc<dyn VectorStore>,
        collection_spec: VectorCollectionSpec,
        worker_id: impl Into<String>,
        lease_duration: Duration,
        batch_size: u32,
    ) -> Self {
        Self {
            outbox_repo,
            memory_repo,
            embeddings,
            vector_store,
            collection_spec,
            worker_id: worker_id.into(),
            lease_duration,
            batch_size: batch_size.clamp(1, 200),
        }
    }

    pub async fn process_once(&self) -> Result<OutboxBatchReport, ApplicationError> {
        let events = self
            .outbox_repo
            .claim_pending(&self.worker_id, self.lease_duration, self.batch_size)
            .await?;

        let mut report = OutboxBatchReport {
            claimed: events.len(),
            ..Default::default()
        };

        for event in events {
            match self.process_single_event(&event).await {
                Ok(EventOutcome::Indexed) => {
                    let _ = self
                        .outbox_repo
                        .mark_processed(event.id, &self.worker_id)
                        .await?;
                    report.indexed += 1;
                }
                Ok(EventOutcome::Deleted) => {
                    let _ = self
                        .outbox_repo
                        .mark_processed(event.id, &self.worker_id)
                        .await?;
                    report.deleted += 1;
                }
                Ok(EventOutcome::SkippedDeleted) => {
                    let _ = self
                        .outbox_repo
                        .mark_processed(event.id, &self.worker_id)
                        .await?;
                    report.skipped_deleted += 1;
                }
                Err(err) => {
                    let retry_at = Utc::now() + retry_backoff(event.attempts);
                    let _ = self
                        .outbox_repo
                        .record_failure(event.id, &self.worker_id, &err.to_string(), retry_at)
                        .await;
                    report.failed += 1;
                }
            }
        }

        Ok(report)
    }

    async fn process_single_event(
        &self,
        event: &OutboxEvent,
    ) -> Result<EventOutcome, ApplicationError> {
        let memory_id = extract_memory_id_from_event(event)?;
        match event.event_type {
            OutboxEventType::MemoryCreated => {
                let Some(memory) = self.memory_repo.find_by_id(memory_id).await? else {
                    // Delayed creation event for an already-deleted memory: do not resurrect in Qdrant.
                    return Ok(EventOutcome::SkippedDeleted);
                };
                if !memory.is_active() {
                    // Delayed creation event for an already-superseded/archived version: ensure Qdrant has no active point.
                    let status = self
                        .vector_store
                        .collection_status(&self.collection_spec.collection_name)
                        .await?;
                    if status.exists {
                        self.vector_store
                            .delete_by_memory_id(&self.collection_spec.collection_name, memory_id)
                            .await?;
                    }
                    return Ok(EventOutcome::SkippedDeleted);
                }

                self.vector_store
                    .ensure_collection(&self.collection_spec)
                    .await?;

                let batch = self
                    .embeddings
                    .embed_batch(vec![EmbeddingInput {
                        id: memory.id.as_uuid().to_string(),
                        text: memory.content.as_str().to_owned(),
                    }])
                    .await?;

                let emb = batch.embeddings.into_iter().next().ok_or_else(|| {
                    ApplicationError::ExternalService(
                        "embedding provider returned empty batch".to_owned(),
                    )
                })?;
                let expected_dim =
                    usize::try_from(self.collection_spec.dense_dimension).unwrap_or(1024);
                validate_query_embedding(&emb.dense, emb.sparse.as_ref(), expected_dim)?;

                let point = build_memory_vector_point(&memory, emb.dense, emb.sparse);
                self.vector_store
                    .upsert_points(&self.collection_spec.collection_name, vec![point])
                    .await?;
                Ok(EventOutcome::Indexed)
            }
            OutboxEventType::MemorySuperseded
            | OutboxEventType::MemoryArchived
            | OutboxEventType::MemoryDeleted => {
                let status = self
                    .vector_store
                    .collection_status(&self.collection_spec.collection_name)
                    .await?;
                if status.exists {
                    self.vector_store
                        .delete_by_memory_id(&self.collection_spec.collection_name, memory_id)
                        .await?;
                }
                Ok(EventOutcome::Deleted)
            }
        }
    }
}

enum EventOutcome {
    Indexed,
    Deleted,
    SkippedDeleted,
}

/// Safe, resumable reindexing from authoritative PostgreSQL memories into Qdrant.
pub struct ReindexMemoriesUseCase {
    memory_repo: Arc<dyn MemoryRepository>,
    outbox_repo: Arc<dyn OutboxRepository>,
    embeddings: Arc<dyn EmbeddingProvider>,
    vector_store: Arc<dyn VectorStore>,
    collection_spec: VectorCollectionSpec,
    batch_size: u32,
    embedding_batch_size: u32,
}

impl ReindexMemoriesUseCase {
    pub fn new(
        memory_repo: Arc<dyn MemoryRepository>,
        outbox_repo: Arc<dyn OutboxRepository>,
        embeddings: Arc<dyn EmbeddingProvider>,
        vector_store: Arc<dyn VectorStore>,
        collection_spec: VectorCollectionSpec,
        batch_size: u32,
    ) -> Self {
        let clamped = batch_size.clamp(1, 100);
        Self {
            memory_repo,
            outbox_repo,
            embeddings,
            vector_store,
            collection_spec,
            batch_size: clamped,
            embedding_batch_size: clamped,
        }
    }

    /// Overrides the maximum batch size sent per AI-worker `/api/v1/embeddings` call.
    #[must_use]
    pub fn with_embedding_batch_size(mut self, embedding_batch_size: u32) -> Self {
        self.embedding_batch_size = embedding_batch_size.clamp(1, 256);
        self
    }

    pub async fn execute(
        &self,
        mode: ReindexMode,
        reprocess_failed_outbox: bool,
    ) -> Result<ReindexReport, ApplicationError> {
        self.vector_store
            .ensure_collection(&self.collection_spec)
            .await?;

        let requeued_outbox_events = if reprocess_failed_outbox {
            self.outbox_repo.requeue_failed_and_dead_letter(500).await?
        } else {
            0
        };

        let existing_ids: HashSet<MemoryId> = if mode == ReindexMode::MissingOnly {
            self.vector_store
                .list_point_ids(&self.collection_spec.collection_name)
                .await?
                .into_iter()
                .collect()
        } else {
            HashSet::new()
        };

        let mut report = ReindexReport {
            collection: self.collection_spec.collection_name.clone(),
            mode,
            scanned_memories: 0,
            missing_found: 0,
            indexed: 0,
            failed: 0,
            requeued_outbox_events,
        };

        let mut offset = 0_u32;
        let expected_dim = usize::try_from(self.collection_spec.dense_dimension).unwrap_or(1024);

        loop {
            let page = self
                .memory_repo
                .list_page(ListMemoriesQuery {
                    memory_type: None,
                    lifecycle_status: Some(pallavi_domain::MemoryLifecycleStatus::Active),
                    include_historical: false,
                    limit: self.batch_size,
                    offset,
                })
                .await?;
            if page.items.is_empty() {
                break;
            }
            report.scanned_memories += page.items.len();

            let targets: Vec<MemoryRecord> = match mode {
                ReindexMode::MissingOnly => page
                    .items
                    .into_iter()
                    .filter(|m| !existing_ids.contains(&m.id))
                    .collect(),
                ReindexMode::Full => page.items,
            };
            report.missing_found += targets.len();

            if !targets.is_empty() {
                let chunk_limit = usize::try_from(self.embedding_batch_size)
                    .unwrap_or(1)
                    .max(1);
                for chunk in targets.chunks(chunk_limit) {
                    let inputs: Vec<EmbeddingInput> = chunk
                        .iter()
                        .map(|m| EmbeddingInput {
                            id: m.id.as_uuid().to_string(),
                            text: m.content.as_str().to_owned(),
                        })
                        .collect();

                    match self.embeddings.embed_batch(inputs).await {
                        Ok(batch) if batch.embeddings.len() == chunk.len() => {
                            let mut points = Vec::with_capacity(chunk.len());
                            for (mem, emb) in chunk.iter().zip(batch.embeddings) {
                                validate_query_embedding(
                                    &emb.dense,
                                    emb.sparse.as_ref(),
                                    expected_dim,
                                )?;
                                points.push(build_memory_vector_point(mem, emb.dense, emb.sparse));
                            }
                            self.vector_store
                                .upsert_points(&self.collection_spec.collection_name, points)
                                .await?;
                            report.indexed += chunk.len();
                        }
                        Ok(_) => {
                            return Err(ApplicationError::ExternalService(
                                "embedding batch length mismatch during reindex".to_owned(),
                            ));
                        }
                        Err(err) => {
                            report.failed += chunk.len();
                            return Err(err);
                        }
                    }
                }
            }

            offset = offset.saturating_add(self.batch_size);
        }

        Ok(report)
    }
}

/// Aggregates honest embedding, optional reranker, Qdrant collection, and outbox processing health.
pub struct GetIndexingHealthUseCase {
    embeddings: Arc<dyn EmbeddingProvider>,
    reranker: Option<Arc<dyn RerankProvider>>,
    vector_store: Arc<dyn VectorStore>,
    outbox_repo: Arc<dyn OutboxRepository>,
    collection_name: String,
}

impl GetIndexingHealthUseCase {
    pub fn new(
        embeddings: Arc<dyn EmbeddingProvider>,
        vector_store: Arc<dyn VectorStore>,
        outbox_repo: Arc<dyn OutboxRepository>,
        collection_name: impl Into<String>,
    ) -> Self {
        Self {
            embeddings,
            reranker: None,
            vector_store,
            outbox_repo,
            collection_name: collection_name.into(),
        }
    }

    /// Attaches optional reranker health probe without coupling embedding availability to reranker status.
    #[must_use]
    pub fn with_reranker(mut self, reranker: Arc<dyn RerankProvider>) -> Self {
        self.reranker = Some(reranker);
        self
    }

    pub async fn execute(&self) -> IndexingHealthReport {
        let embeddings = self.embeddings.health().await;
        let reranker = match &self.reranker {
            Some(probe) => Some(probe.health().await),
            None => None,
        };
        let rrf_fallback_active = reranker.as_ref().is_none_or(|r| !r.available);
        let vector_index = match self
            .vector_store
            .collection_status(&self.collection_name)
            .await
        {
            Ok(status) => status,
            Err(err) => VectorCollectionStatus {
                collection_name: self.collection_name.clone(),
                exists: false,
                points_count: None,
                detail: format!("unavailable: {err}"),
            },
        };
        let outbox = self.outbox_repo.stats().await.unwrap_or_default();
        let outbox_degraded = outbox.failed > 0 || outbox.dead_letter > 0;

        let qdrant_ok = !vector_index.detail.starts_with("unavailable:");
        let context_assembly_operational = embeddings.available && qdrant_ok;
        let (operational, status, detail) = if !embeddings.available {
            (false, embeddings.status.clone(), embeddings.detail.clone())
        } else if !qdrant_ok {
            (
                false,
                "qdrant_unavailable".to_owned(),
                vector_index.detail.clone(),
            )
        } else if !vector_index.exists {
            (
                true,
                "collection_not_initialized".to_owned(),
                "Qdrant ready; collection will be created on first index or reindex".to_owned(),
            )
        } else if outbox_degraded {
            (
                true,
                "outbox_degraded".to_owned(),
                "indexing operational but failed or dead-letter outbox events exist".to_owned(),
            )
        } else {
            (
                true,
                "operational".to_owned(),
                "embedding worker, Qdrant index, and outbox are operational".to_owned(),
            )
        };

        IndexingHealthReport {
            operational,
            status,
            detail,
            context_assembly_operational,
            rrf_fallback_active,
            embeddings,
            reranker,
            vector_index,
            outbox,
            outbox_degraded,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;
    use pallavi_domain::{MemoryType, NewMemoryRecord, OutboxEventId, OutboxStatus};
    use serde_json::json;

    use super::*;
    use crate::ports::{
        DenseSparseEmbedding, EmbeddingBatchResult, MemoryPage, OutboxRecoveryReport,
        SparseVectorData, VectorDistanceMetric, VectorSearchHit, VectorSearchQuery,
    };

    #[derive(Default)]
    struct MockIndexingInfra {
        memories: Mutex<HashMap<MemoryId, MemoryRecord>>,
        events: Mutex<Vec<OutboxEvent>>,
        qdrant_points: Mutex<HashMap<MemoryId, VectorUpsertPoint>>,
        fail_embed: Mutex<bool>,
        embed_batch_sizes: Mutex<Vec<usize>>,
    }

    #[async_trait]
    impl OutboxRepository for MockIndexingInfra {
        async fn create_event(&self, event: &OutboxEvent) -> Result<(), ApplicationError> {
            self.events.lock().unwrap().push(event.clone());
            Ok(())
        }

        async fn recover_expired_leases(&self) -> Result<OutboxRecoveryReport, ApplicationError> {
            Ok(OutboxRecoveryReport::default())
        }

        async fn claim_pending(
            &self,
            worker_id: &str,
            _lease_duration: Duration,
            limit: u32,
        ) -> Result<Vec<OutboxEvent>, ApplicationError> {
            let mut guard = self.events.lock().unwrap();
            let mut claimed = Vec::new();
            for ev in guard.iter_mut() {
                if claimed.len() >= limit as usize {
                    break;
                }
                if ev.status == OutboxStatus::Pending && ev.attempts < ev.max_attempts {
                    ev.status = OutboxStatus::Processing;
                    ev.attempts += 1;
                    ev.locked_by = Some(worker_id.to_owned());
                    claimed.push(ev.clone());
                }
            }
            Ok(claimed)
        }

        async fn mark_processed(
            &self,
            event_id: OutboxEventId,
            _worker_id: &str,
        ) -> Result<bool, ApplicationError> {
            let mut guard = self.events.lock().unwrap();
            if let Some(ev) = guard.iter_mut().find(|e| e.id == event_id) {
                ev.status = OutboxStatus::Processed;
                return Ok(true);
            }
            Ok(false)
        }

        async fn record_failure(
            &self,
            event_id: OutboxEventId,
            _worker_id: &str,
            error: &str,
            _retry_at: chrono::DateTime<Utc>,
        ) -> Result<OutboxStatus, ApplicationError> {
            let mut guard = self.events.lock().unwrap();
            if let Some(ev) = guard.iter_mut().find(|e| e.id == event_id) {
                ev.last_error = Some(error.to_owned());
                ev.status = if ev.attempts >= ev.max_attempts {
                    OutboxStatus::DeadLetter
                } else {
                    OutboxStatus::Failed
                };
                return Ok(ev.status);
            }
            Ok(OutboxStatus::Failed)
        }
    }

    #[async_trait]
    impl MemoryRepository for MockIndexingInfra {
        async fn insert(&self, memory: &MemoryRecord) -> Result<(), ApplicationError> {
            self.memories
                .lock()
                .unwrap()
                .insert(memory.id, memory.clone());
            Ok(())
        }

        async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError> {
            Ok(self.memories.lock().unwrap().get(&id).cloned())
        }

        async fn list_recent(
            &self,
            _memory_type: Option<MemoryType>,
            _limit: u32,
            _offset: u32,
        ) -> Result<Vec<MemoryRecord>, ApplicationError> {
            Ok(Vec::new())
        }

        async fn list_page(
            &self,
            query: ListMemoriesQuery,
        ) -> Result<MemoryPage, ApplicationError> {
            let items: Vec<MemoryRecord> = self
                .memories
                .lock()
                .unwrap()
                .values()
                .skip(query.offset as usize)
                .take(query.limit as usize)
                .cloned()
                .collect();
            Ok(MemoryPage {
                total: items.len() as u64,
                items,
                limit: query.limit,
                offset: query.offset,
            })
        }

        async fn delete(&self, id: MemoryId) -> Result<bool, ApplicationError> {
            Ok(self.memories.lock().unwrap().remove(&id).is_some())
        }
    }

    #[async_trait]
    impl EmbeddingProvider for MockIndexingInfra {
        async fn embed_batch(
            &self,
            inputs: Vec<EmbeddingInput>,
        ) -> Result<EmbeddingBatchResult, ApplicationError> {
            self.embed_batch_sizes.lock().unwrap().push(inputs.len());
            if *self.fail_embed.lock().unwrap() {
                return Err(ApplicationError::ExternalService(
                    "embedding unavailable".to_owned(),
                ));
            }
            Ok(EmbeddingBatchResult {
                model: "BAAI/bge-m3".to_owned(),
                dimension: 4,
                embeddings: inputs
                    .into_iter()
                    .map(|i| DenseSparseEmbedding {
                        id: i.id,
                        dense: vec![0.5, 0.5, 0.5, 0.5],
                        sparse: Some(SparseVectorData {
                            indices: vec![7],
                            values: vec![1.0],
                        }),
                    })
                    .collect(),
            })
        }

        async fn health(&self) -> EmbeddingHealth {
            EmbeddingHealth {
                configured: true,
                available: true,
                status: "ready".to_owned(),
                provider: Some("mock".to_owned()),
                model: "BAAI/bge-m3".to_owned(),
                device: "cpu".to_owned(),
                dimension: 4,
                model_path: None,
                detail: "ok".to_owned(),
            }
        }
    }

    #[async_trait]
    impl VectorStore for MockIndexingInfra {
        async fn ensure_collection(
            &self,
            _spec: &VectorCollectionSpec,
        ) -> Result<bool, ApplicationError> {
            Ok(false)
        }

        async fn upsert_points(
            &self,
            _collection_name: &str,
            points: Vec<VectorUpsertPoint>,
        ) -> Result<(), ApplicationError> {
            let mut guard = self.qdrant_points.lock().unwrap();
            for point in points {
                guard.insert(point.memory_id, point);
            }
            Ok(())
        }

        async fn search(
            &self,
            _query: VectorSearchQuery,
        ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
            Ok(Vec::new())
        }

        async fn collection_status(
            &self,
            collection_name: &str,
        ) -> Result<VectorCollectionStatus, ApplicationError> {
            Ok(VectorCollectionStatus {
                collection_name: collection_name.to_owned(),
                exists: true,
                points_count: Some(self.qdrant_points.lock().unwrap().len() as u64),
                detail: "ok".to_owned(),
            })
        }

        async fn list_point_ids(
            &self,
            _collection_name: &str,
        ) -> Result<Vec<MemoryId>, ApplicationError> {
            Ok(self.qdrant_points.lock().unwrap().keys().copied().collect())
        }

        async fn delete_by_memory_id(
            &self,
            _collection_name: &str,
            memory_id: MemoryId,
        ) -> Result<(), ApplicationError> {
            self.qdrant_points.lock().unwrap().remove(&memory_id);
            Ok(())
        }
    }

    #[tokio::test]
    async fn outbox_processor_indexes_skips_deleted_and_records_retries() {
        let infra = Arc::new(MockIndexingInfra::default());
        let mem = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "PALLAVI indexes via transactional outbox.".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.9,
            confidence: 1.0,
            metadata: json!({"tags": ["Rust", "Outbox"]}),
        })
        .unwrap();
        let deleted_mem = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "Already deleted before indexing.".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.5,
            confidence: 1.0,
            metadata: json!({}),
        })
        .unwrap();

        infra.insert(&mem).await.unwrap();
        infra
            .create_event(&OutboxEvent::memory_created(&mem))
            .await
            .unwrap();
        infra
            .create_event(&OutboxEvent::memory_created(&deleted_mem))
            .await
            .unwrap();

        let processor = ProcessOutboxBatchUseCase::new(
            infra.clone(),
            infra.clone(),
            infra.clone(),
            infra.clone(),
            VectorCollectionSpec {
                collection_name: "pallavi_memories".to_owned(),
                dense_vector_name: "dense".to_owned(),
                dense_dimension: 4,
                distance: VectorDistanceMetric::Cosine,
                sparse_vector_name: "sparse".to_owned(),
                on_disk_payload: true,
                sparse_use_idf: false,
            },
            "worker-test",
            Duration::from_secs(30),
            10,
        );

        let report = processor.process_once().await.unwrap();
        assert_eq!(report.indexed, 1);
        assert_eq!(report.skipped_deleted, 1);
        assert_eq!(report.failed, 0);

        let point = infra
            .qdrant_points
            .lock()
            .unwrap()
            .get(&mem.id)
            .cloned()
            .unwrap();
        assert!(!point.payload.contains_key("content"));
        assert_eq!(point.payload["tags"], json!(["rust", "outbox"]));

        // Now test retry failure recording when embedding fails
        *infra.fail_embed.lock().unwrap() = true;
        infra
            .create_event(&OutboxEvent::memory_created(&mem))
            .await
            .unwrap();
        let fail_report = processor.process_once().await.unwrap();
        assert_eq!(fail_report.failed, 1);
        assert_eq!(
            infra.events.lock().unwrap().last().unwrap().status,
            OutboxStatus::Failed
        );
    }

    #[tokio::test]
    async fn reindex_chunks_embedding_calls_by_configured_embedding_batch_size() {
        let infra = Arc::new(MockIndexingInfra::default());
        for idx in 0..3 {
            let mem = MemoryRecord::new(NewMemoryRecord {
                memory_type: MemoryType::Fact,
                content: format!("Reindex chunking memory #{idx}"),
                source: "manual".to_owned(),
                source_id: None,
                importance: 0.8,
                confidence: 1.0,
                metadata: json!({}),
            })
            .unwrap();
            infra.insert(&mem).await.unwrap();
        }

        let reindex = ReindexMemoriesUseCase::new(
            infra.clone(),
            infra.clone(),
            infra.clone(),
            infra.clone(),
            VectorCollectionSpec {
                collection_name: "pallavi_memories".to_owned(),
                dense_vector_name: "dense".to_owned(),
                dense_dimension: 4,
                distance: VectorDistanceMetric::Cosine,
                sparse_vector_name: "sparse".to_owned(),
                on_disk_payload: true,
                sparse_use_idf: false,
            },
            10,
        )
        .with_embedding_batch_size(1);

        let report = reindex
            .execute(ReindexMode::MissingOnly, false)
            .await
            .unwrap();
        assert_eq!(report.scanned_memories, 3);
        assert_eq!(report.missing_found, 3);
        assert_eq!(report.indexed, 3);
        assert_eq!(*infra.embed_batch_sizes.lock().unwrap(), vec![1, 1, 1]);
    }
}
