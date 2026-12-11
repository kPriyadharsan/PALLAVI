use std::str::FromStr;
use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use chrono::{DateTime, Utc};
use sallavi_domain::{
    DomainError, MemoryCandidate, MemoryId, MemoryRecord, MemorySource, MemorySourceId, MemoryType,
    NewMemoryCandidate, NewMemoryRecord, NewMemorySource, OutboxEvent, OutboxEventId, SourceKind,
    ValidatedDocument, deduplicate_candidates, sha256_hex,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::error::ApplicationError;
use crate::ports::{
    DependencyCheckResult, DependencyHealthState, DependencyProbe, ExtractionDocumentPayload,
    ExtractionHealth, ExtractionProvider, ExtractionRequest, IdempotencyCompletion,
    IdempotencyLease, ListMemoriesQuery, MemoryPage, MemoryRepository, TransactionalMemoryStore,
    VectorCollectionSpec, VectorStore,
};

const MAX_LIST_LIMIT: u32 = 100;
const DEFAULT_LIST_LIMIT: u32 = 20;

/// Aggregated readiness state across all required runtime dependencies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadinessReport {
    pub ready: bool,
    pub checked_at: DateTime<Utc>,
    pub dependencies: Vec<DependencyCheckResult>,
}

/// Checks readiness across injected infrastructure probes without exposing adapter internals.
pub struct CheckReadinessUseCase {
    probes: Vec<Arc<dyn DependencyProbe>>,
}

impl CheckReadinessUseCase {
    pub fn new(probes: Vec<Arc<dyn DependencyProbe>>) -> Self {
        Self { probes }
    }

    pub async fn execute(&self) -> ReadinessReport {
        let mut results = Vec::with_capacity(self.probes.len());
        for probe in &self.probes {
            results.push(probe.check_health().await);
        }

        let ready = !results.is_empty()
            && results
                .iter()
                .all(|dep| dep.state == DependencyHealthState::Up);

        ReadinessReport {
            ready,
            checked_at: Utc::now(),
            dependencies: results,
        }
    }
}

/// Initializes and validates the configured hybrid vector collection.
pub struct EnsureVectorCollectionUseCase {
    vector_store: Arc<dyn VectorStore>,
}

impl EnsureVectorCollectionUseCase {
    pub fn new(vector_store: Arc<dyn VectorStore>) -> Self {
        Self { vector_store }
    }

    /// Returns `true` if the collection was newly created, `false` if it already existed.
    pub async fn execute(&self, spec: &VectorCollectionSpec) -> Result<bool, ApplicationError> {
        spec.validate()?;
        self.vector_store.ensure_collection(spec).await
    }
}

/// Command object for persisting a validated memory record in the authoritative store.
#[derive(Debug, Clone)]
pub struct RegisterMemoryInput {
    pub memory_type: MemoryType,
    pub content: String,
    pub source: String,
    pub source_id: Option<MemorySourceId>,
    pub importance: f32,
    pub confidence: f32,
    pub metadata: Value,
}

/// Validates and persists a new [`MemoryRecord`] via [`MemoryRepository`].
pub struct RegisterMemoryUseCase {
    repository: Arc<dyn MemoryRepository>,
}

impl RegisterMemoryUseCase {
    pub fn new(repository: Arc<dyn MemoryRepository>) -> Self {
        Self { repository }
    }

    pub async fn execute(
        &self,
        input: RegisterMemoryInput,
    ) -> Result<MemoryRecord, ApplicationError> {
        let record = MemoryRecord::new(NewMemoryRecord {
            memory_type: input.memory_type,
            content: input.content,
            source: input.source,
            source_id: input.source_id,
            importance: input.importance,
            confidence: input.confidence,
            metadata: input.metadata,
        })?;

        self.repository.insert(&record).await?;
        Ok(record)
    }
}

/// Input command for manual memory creation (`POST /api/v1/memories`) without AI extraction.
#[derive(Debug, Clone)]
pub struct CreateManualMemoryInput {
    pub memory_type: MemoryType,
    pub content: String,
    pub source_type: SourceKind,
    pub source_title: Option<String>,
    pub external_ref: Option<String>,
    pub importance: Option<f32>,
    pub confidence: Option<f32>,
    pub metadata: Value,
}

/// Output of atomic manual memory creation including durable outbox event ID.
#[derive(Debug, Clone)]
pub struct CreatedMemoryResult {
    pub source: MemorySource,
    pub memory: MemoryRecord,
    pub outbox_event_id: OutboxEventId,
}

/// Validates and atomically persists a manual memory, its source, and a `memory.created` event.
pub struct CreateManualMemoryUseCase {
    store: Arc<dyn TransactionalMemoryStore>,
}

impl CreateManualMemoryUseCase {
    pub fn new(store: Arc<dyn TransactionalMemoryStore>) -> Self {
        Self { store }
    }

    pub async fn execute(
        &self,
        input: CreateManualMemoryInput,
    ) -> Result<CreatedMemoryResult, ApplicationError> {
        self.execute_with_idempotency(input, None, 201, |_| Ok(Value::Null))
            .await
    }

    pub async fn execute_with_idempotency<F>(
        &self,
        input: CreateManualMemoryInput,
        lease: Option<IdempotencyLease>,
        status_code: u16,
        format_cached_body: F,
    ) -> Result<CreatedMemoryResult, ApplicationError>
    where
        F: FnOnce(&CreatedMemoryResult) -> Result<Value, ApplicationError>,
    {
        let ingested_at = Utc::now();
        let trimmed_content = input.content.trim();
        let content_hash = sha256_hex(trimmed_content.as_bytes());

        let mut source_meta = Map::new();
        source_meta.insert(
            "source_type".to_owned(),
            Value::String(input.source_type.as_str().to_owned()),
        );
        source_meta.insert(
            "content_hash_sha256".to_owned(),
            Value::String(content_hash.clone()),
        );
        source_meta.insert("ingested_at".to_owned(), json!(ingested_at));
        source_meta.insert(
            "ingestion_mode".to_owned(),
            Value::String("manual".to_owned()),
        );

        let source = MemorySource::new(NewMemorySource {
            kind: input.source_type,
            uri: None,
            title: input.source_title,
            external_ref: input.external_ref,
            metadata: Value::Object(source_meta),
        })?;

        let mut memory_meta = match input.metadata {
            Value::Null => Map::new(),
            Value::Object(map) => map,
            _ => {
                return Err(ApplicationError::from(DomainError::Validation(
                    "metadata must be a JSON object".to_owned(),
                )));
            }
        };
        memory_meta.insert(
            "provenance".to_owned(),
            json!({
                "source_type": source.kind.as_str(),
                "source_title": source.title,
                "external_ref": source.external_ref,
                "content_hash_sha256": content_hash,
                "ingestion_mode": "manual",
                "ingested_at": ingested_at,
            }),
        );

        let memory = MemoryRecord::new(NewMemoryRecord {
            memory_type: input.memory_type,
            content: input.content,
            source: source.kind.as_str().to_owned(),
            source_id: Some(source.id),
            importance: input.importance.unwrap_or(0.5),
            confidence: input.confidence.unwrap_or(1.0),
            metadata: Value::Object(memory_meta),
        })?;

        let event = OutboxEvent::memory_created(&memory);
        let outbox_event_id = event.id;
        let result = CreatedMemoryResult {
            source,
            memory,
            outbox_event_id,
        };

        let idempotency = match lease {
            Some(lease) => Some(IdempotencyCompletion {
                lease,
                status_code,
                response_body: format_cached_body(&result)?,
            }),
            None => None,
        };

        self.store
            .save_manual_memory(
                Some(&result.source),
                &result.memory,
                &event,
                idempotency.as_ref(),
            )
            .await?;

        Ok(result)
    }
}

/// Optional document payload submitted for intelligent memory ingestion.
#[derive(Debug, Clone)]
pub struct IngestDocumentInput {
    pub filename: String,
    pub content_type: Option<String>,
    pub raw_bytes: Vec<u8>,
}

/// Input command for intelligent memory ingestion (`POST /api/v1/memories/ingest`).
#[derive(Debug, Clone)]
pub struct IngestMemoryInput {
    pub content: Option<String>,
    pub document: Option<IngestDocumentInput>,
    pub source_type: SourceKind,
    pub source_title: Option<String>,
    pub external_ref: Option<String>,
    pub metadata: Value,
}

/// Atomic outcome of an intelligent memory ingestion run.
#[derive(Debug, Clone)]
pub struct IngestionResult {
    pub source: MemorySource,
    pub memories: Vec<MemoryRecord>,
    pub outbox_event_ids: Vec<OutboxEventId>,
    pub duplicates_removed: usize,
    pub extraction_provider: String,
    pub extraction_model: String,
    pub prompt_version: String,
}

/// Orchestrates intelligent extraction, Rust domain validation, batch deduplication,
/// and atomic persistence of source + memories + outbox events.
pub struct IngestMemoryUseCase {
    extractor: Arc<dyn ExtractionProvider>,
    store: Arc<dyn TransactionalMemoryStore>,
    max_document_bytes: usize,
}

impl IngestMemoryUseCase {
    pub fn new(
        extractor: Arc<dyn ExtractionProvider>,
        store: Arc<dyn TransactionalMemoryStore>,
        max_document_bytes: usize,
    ) -> Self {
        Self {
            extractor,
            store,
            max_document_bytes,
        }
    }

    pub async fn execute(
        &self,
        input: IngestMemoryInput,
    ) -> Result<IngestionResult, ApplicationError> {
        self.execute_with_idempotency(input, None, 201, |_| Ok(Value::Null))
            .await
    }

    pub async fn execute_with_idempotency<F>(
        &self,
        input: IngestMemoryInput,
        lease: Option<IdempotencyLease>,
        status_code: u16,
        format_cached_body: F,
    ) -> Result<IngestionResult, ApplicationError>
    where
        F: FnOnce(&IngestionResult) -> Result<Value, ApplicationError>,
    {
        let ingested_at = Utc::now();
        let prepared = self.prepare_ingestion_source(input, ingested_at)?;
        let extraction = self.extractor.extract(prepared.extraction_request).await?;

        let deduped = validate_and_deduplicate_candidates(extraction.candidates)?;
        let effective_hash = extraction
            .extracted_text_hash
            .clone()
            .unwrap_or(prepared.content_hash);

        let mut source = prepared.source;
        annotate_source_with_extraction(
            &mut source,
            &extraction.provider,
            &extraction.model,
            &extraction.prompt_version,
            deduped.candidates.len(),
        );

        let (memories, events) = build_ingested_batch(
            &source,
            deduped.candidates,
            &effective_hash,
            &extraction.provider,
            &extraction.model,
            &extraction.prompt_version,
            ingested_at,
        )?;

        let outbox_event_ids = events.iter().map(|e| e.id).collect();
        let result = IngestionResult {
            source,
            memories,
            outbox_event_ids,
            duplicates_removed: deduped.duplicates_removed,
            extraction_provider: extraction.provider,
            extraction_model: extraction.model,
            prompt_version: extraction.prompt_version,
        };

        let idempotency = match lease {
            Some(lease) => Some(IdempotencyCompletion {
                lease,
                status_code,
                response_body: format_cached_body(&result)?,
            }),
            None => None,
        };

        self.store
            .save_ingested_batch(
                &result.source,
                &result.memories,
                &events,
                idempotency.as_ref(),
            )
            .await?;

        Ok(result)
    }

    fn prepare_ingestion_source(
        &self,
        input: IngestMemoryInput,
        ingested_at: DateTime<Utc>,
    ) -> Result<PreparedIngestionSource, ApplicationError> {
        let (raw_content, validated_doc, content_hash) = match (input.content, input.document) {
            (Some(_), Some(_)) => {
                return Err(ApplicationError::from(DomainError::Validation(
                    "provide either 'content' or 'document', not both".to_owned(),
                )));
            }
            (None, None) => {
                return Err(ApplicationError::from(DomainError::Validation(
                    "either 'content' or 'document' must be provided".to_owned(),
                )));
            }
            (Some(text), None) => {
                let trimmed = text.trim().to_owned();
                if trimmed.is_empty() {
                    return Err(ApplicationError::from(DomainError::Validation(
                        "content cannot be empty".to_owned(),
                    )));
                }
                if trimmed.len() > self.max_document_bytes {
                    return Err(ApplicationError::from(DomainError::Validation(format!(
                        "content exceeds maximum permitted size of {} bytes",
                        self.max_document_bytes
                    ))));
                }
                let hash = sha256_hex(trimmed.as_bytes());
                (Some(trimmed), None, hash)
            }
            (None, Some(doc)) => {
                let validated = ValidatedDocument::from_bytes(
                    &doc.filename,
                    doc.content_type.as_deref(),
                    doc.raw_bytes,
                    self.max_document_bytes,
                )?;
                let hash = validated.content_hash_sha256.clone();
                (None, Some(validated), hash)
            }
        };

        let mut source_metadata = match input.metadata {
            Value::Null => Map::new(),
            Value::Object(map) => map,
            _ => {
                return Err(ApplicationError::from(DomainError::Validation(
                    "metadata must be a JSON object".to_owned(),
                )));
            }
        };
        source_metadata.insert(
            "source_type".to_owned(),
            Value::String(input.source_type.as_str().to_owned()),
        );
        source_metadata.insert(
            "content_hash_sha256".to_owned(),
            Value::String(content_hash.clone()),
        );
        source_metadata.insert("ingested_at".to_owned(), json!(ingested_at));
        if let Some(doc) = &validated_doc {
            source_metadata.insert("filename".to_owned(), Value::String(doc.filename.clone()));
            source_metadata.insert(
                "mime_type".to_owned(),
                Value::String(doc.media_type.mime_type().to_owned()),
            );
        }

        let source_title = input
            .source_title
            .or_else(|| validated_doc.as_ref().map(|d| d.filename.clone()));

        let source = MemorySource::new(NewMemorySource {
            kind: input.source_type,
            uri: validated_doc
                .as_ref()
                .map(|d| format!("upload://{}", d.filename)),
            title: source_title,
            external_ref: input.external_ref,
            metadata: Value::Object(source_metadata),
        })?;

        let extraction_request = ExtractionRequest {
            source_kind: source.kind,
            source_ref: source.id.to_string(),
            source_title: source.title.clone(),
            content: raw_content,
            document: validated_doc.as_ref().map(|doc| ExtractionDocumentPayload {
                filename: doc.filename.clone(),
                mime_type: doc.media_type.mime_type().to_owned(),
                content_base64: BASE64_STANDARD.encode(&doc.raw_bytes),
            }),
            metadata: json!({
                "external_ref": source.external_ref,
                "content_hash_sha256": content_hash,
            }),
        };

        Ok(PreparedIngestionSource {
            source,
            content_hash,
            extraction_request,
        })
    }
}

struct PreparedIngestionSource {
    source: MemorySource,
    content_hash: String,
    extraction_request: ExtractionRequest,
}

fn validate_and_deduplicate_candidates(
    raw_candidates: Vec<crate::ports::ExtractionCandidateDto>,
) -> Result<sallavi_domain::DeduplicatedBatch, ApplicationError> {
    let mut validated = Vec::with_capacity(raw_candidates.len());
    for raw in raw_candidates {
        let memory_type = MemoryType::from_str(&raw.memory_type)?;
        let candidate = MemoryCandidate::new(NewMemoryCandidate {
            content: raw.content,
            memory_type,
            importance: raw.importance,
            confidence: raw.confidence,
            entities: raw.entities,
            tags: raw.tags,
        })?;
        validated.push(candidate);
    }
    Ok(deduplicate_candidates(validated))
}

fn annotate_source_with_extraction(
    source: &mut MemorySource,
    provider: &str,
    model: &str,
    prompt_version: &str,
    extracted_count: usize,
) {
    if let Value::Object(ref mut map) = source.metadata {
        map.insert(
            "extraction_provider".to_owned(),
            Value::String(provider.to_owned()),
        );
        map.insert(
            "extraction_model".to_owned(),
            Value::String(model.to_owned()),
        );
        map.insert(
            "prompt_version".to_owned(),
            Value::String(prompt_version.to_owned()),
        );
        map.insert("extracted_count".to_owned(), json!(extracted_count));
    }
}

fn build_ingested_batch(
    source: &MemorySource,
    candidates: Vec<MemoryCandidate>,
    content_hash: &str,
    provider: &str,
    model: &str,
    prompt_version: &str,
    ingested_at: DateTime<Utc>,
) -> Result<(Vec<MemoryRecord>, Vec<OutboxEvent>), ApplicationError> {
    let mut memories = Vec::with_capacity(candidates.len());
    let mut events = Vec::with_capacity(candidates.len());

    for candidate in candidates {
        let provenance = json!({
            "provenance": {
                "source_type": source.kind.as_str(),
                "source_title": source.title,
                "external_ref": source.external_ref,
                "content_hash_sha256": content_hash,
                "extraction_provider": provider,
                "extraction_model": model,
                "prompt_version": prompt_version,
                "ingested_at": ingested_at,
            }
        });
        let record =
            candidate.into_memory_record(source.kind.as_str(), Some(source.id), provenance)?;
        events.push(OutboxEvent::memory_created(&record));
        memories.push(record);
    }

    Ok((memories, events))
}

/// Retrieves an authoritative [`MemoryRecord`] by its identifier.
pub struct GetMemoryUseCase {
    repository: Arc<dyn MemoryRepository>,
}

impl GetMemoryUseCase {
    pub fn new(repository: Arc<dyn MemoryRepository>) -> Self {
        Self { repository }
    }

    pub async fn execute(&self, id: MemoryId) -> Result<MemoryRecord, ApplicationError> {
        self.repository.find_by_id(id).await?.ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "memory",
                id: id.to_string(),
            })
        })
    }
}

/// Lists authoritative memories newest-first with pagination and optional type filter.
pub struct ListMemoriesUseCase {
    repository: Arc<dyn MemoryRepository>,
}

impl ListMemoriesUseCase {
    pub fn new(repository: Arc<dyn MemoryRepository>) -> Self {
        Self { repository }
    }

    pub async fn execute(
        &self,
        memory_type: Option<MemoryType>,
        limit: Option<u32>,
        offset: Option<u32>,
    ) -> Result<MemoryPage, ApplicationError> {
        let resolved_limit = limit.unwrap_or(DEFAULT_LIST_LIMIT);
        if resolved_limit == 0 || resolved_limit > MAX_LIST_LIMIT {
            return Err(ApplicationError::from(DomainError::Validation(format!(
                "limit must be between 1 and {MAX_LIST_LIMIT}"
            ))));
        }

        self.repository
            .list_page(ListMemoriesQuery {
                memory_type,
                limit: resolved_limit,
                offset: offset.unwrap_or(0),
            })
            .await
    }
}

/// Atomically deletes a memory record and emits a `memory.deleted` outbox event.
pub struct DeleteMemoryUseCase {
    repository: Arc<dyn MemoryRepository>,
    store: Arc<dyn TransactionalMemoryStore>,
}

impl DeleteMemoryUseCase {
    pub fn new(
        repository: Arc<dyn MemoryRepository>,
        store: Arc<dyn TransactionalMemoryStore>,
    ) -> Self {
        Self { repository, store }
    }

    pub async fn execute(&self, id: MemoryId) -> Result<OutboxEventId, ApplicationError> {
        let existing = self.repository.find_by_id(id).await?.ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "memory",
                id: id.to_string(),
            })
        })?;

        let event = OutboxEvent::memory_deleted(existing.id, existing.source_id);
        let event_id = event.id;
        let deleted = self.store.delete_memory_with_event(id, &event).await?;
        if !deleted {
            return Err(ApplicationError::from(DomainError::NotFound {
                entity: "memory",
                id: id.to_string(),
            }));
        }

        Ok(event_id)
    }
}

/// Reports extraction engine configuration and readiness status without leaking secrets.
pub struct GetIngestionHealthUseCase {
    extractor: Arc<dyn ExtractionProvider>,
}

impl GetIngestionHealthUseCase {
    pub fn new(extractor: Arc<dyn ExtractionProvider>) -> Self {
        Self { extractor }
    }

    pub async fn execute(&self) -> ExtractionHealth {
        self.extractor.health().await
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    };

    use async_trait::async_trait;
    use sallavi_domain::{DEFAULT_MAX_DOCUMENT_BYTES, OutboxEventType};
    use serde_json::json;

    use super::*;
    use crate::ports::{
        ExtractionCandidateDto, ExtractionResponse, VectorDistanceMetric, VectorSearchHit,
        VectorSearchQuery, VectorUpsertPoint,
    };

    struct StubProbe {
        name: &'static str,
        state: DependencyHealthState,
    }

    #[async_trait]
    impl DependencyProbe for StubProbe {
        fn name(&self) -> &'static str {
            self.name
        }

        async fn check_health(&self) -> DependencyCheckResult {
            DependencyCheckResult {
                name: self.name.to_owned(),
                state: self.state,
                latency_ms: 1,
                detail: if self.state == DependencyHealthState::Up {
                    "ok".to_owned()
                } else {
                    "unreachable".to_owned()
                },
            }
        }
    }

    #[derive(Default)]
    struct InMemoryStore {
        sources: Mutex<HashMap<MemorySourceId, MemorySource>>,
        records: Mutex<HashMap<MemoryId, MemoryRecord>>,
        outbox: Mutex<Vec<OutboxEvent>>,
        fail_transactions: AtomicBool,
    }

    #[async_trait]
    impl MemoryRepository for InMemoryStore {
        async fn insert(&self, memory: &MemoryRecord) -> Result<(), ApplicationError> {
            let mut guard = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock poisoned".to_owned()))?;
            guard.insert(memory.id, memory.clone());
            Ok(())
        }

        async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError> {
            let guard = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock poisoned".to_owned()))?;
            Ok(guard.get(&id).cloned())
        }

        async fn list_recent(
            &self,
            memory_type: Option<MemoryType>,
            limit: u32,
            offset: u32,
        ) -> Result<Vec<MemoryRecord>, ApplicationError> {
            let page = self
                .list_page(ListMemoriesQuery {
                    memory_type,
                    limit,
                    offset,
                })
                .await?;
            Ok(page.items)
        }

        async fn list_page(
            &self,
            query: ListMemoriesQuery,
        ) -> Result<MemoryPage, ApplicationError> {
            let guard = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock poisoned".to_owned()))?;
            let mut filtered: Vec<MemoryRecord> = guard
                .values()
                .filter(|r| query.memory_type.is_none_or(|t| r.memory_type == t))
                .cloned()
                .collect();
            filtered.sort_by_key(|a| std::cmp::Reverse(a.created_at));
            let total = filtered.len() as u64;
            let items = filtered
                .into_iter()
                .skip(query.offset as usize)
                .take(query.limit as usize)
                .collect();
            Ok(MemoryPage {
                items,
                total,
                limit: query.limit,
                offset: query.offset,
            })
        }

        async fn delete(&self, id: MemoryId) -> Result<bool, ApplicationError> {
            let mut guard = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock poisoned".to_owned()))?;
            Ok(guard.remove(&id).is_some())
        }
    }

    #[async_trait]
    impl TransactionalMemoryStore for InMemoryStore {
        async fn save_manual_memory(
            &self,
            source: Option<&MemorySource>,
            memory: &MemoryRecord,
            event: &OutboxEvent,
            _idempotency: Option<&IdempotencyCompletion>,
        ) -> Result<(), ApplicationError> {
            if self.fail_transactions.load(Ordering::SeqCst) {
                return Err(ApplicationError::Persistence(
                    "simulated tx rollback".to_owned(),
                ));
            }
            if let Some(src) = source {
                self.sources
                    .lock()
                    .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?
                    .insert(src.id, src.clone());
            }
            self.records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?
                .insert(memory.id, memory.clone());
            self.outbox
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?
                .push(event.clone());
            Ok(())
        }

        async fn save_ingested_batch(
            &self,
            source: &MemorySource,
            memories: &[MemoryRecord],
            events: &[OutboxEvent],
            _idempotency: Option<&IdempotencyCompletion>,
        ) -> Result<(), ApplicationError> {
            if self.fail_transactions.load(Ordering::SeqCst) {
                return Err(ApplicationError::Persistence(
                    "simulated tx rollback".to_owned(),
                ));
            }
            self.sources
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?
                .insert(source.id, source.clone());
            let mut recs = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?;
            for mem in memories {
                recs.insert(mem.id, mem.clone());
            }
            let mut box_events = self
                .outbox
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?;
            box_events.extend(events.iter().cloned());
            Ok(())
        }

        async fn delete_memory_with_event(
            &self,
            memory_id: MemoryId,
            event: &OutboxEvent,
        ) -> Result<bool, ApplicationError> {
            if self.fail_transactions.load(Ordering::SeqCst) {
                return Err(ApplicationError::Persistence(
                    "simulated tx rollback".to_owned(),
                ));
            }
            let removed = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?
                .remove(&memory_id)
                .is_some();
            if removed {
                self.outbox
                    .lock()
                    .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?
                    .push(event.clone());
            }
            Ok(removed)
        }
    }

    struct StubExtractor {
        mode: StubExtractorMode,
    }

    enum StubExtractorMode {
        Deterministic,
        InvalidCandidate,
        Unavailable,
    }

    #[async_trait]
    impl ExtractionProvider for StubExtractor {
        async fn extract(
            &self,
            _request: ExtractionRequest,
        ) -> Result<ExtractionResponse, ApplicationError> {
            match self.mode {
                StubExtractorMode::Unavailable => Err(ApplicationError::ExternalService(
                    "provider unavailable".to_owned(),
                )),
                StubExtractorMode::InvalidCandidate => Ok(ExtractionResponse {
                    provider: "mock".to_owned(),
                    model: "mock-v1".to_owned(),
                    prompt_version: "v1".to_owned(),
                    extracted_text_hash: None,
                    candidates: vec![ExtractionCandidateDto {
                        content: "Invalid confidence score".to_owned(),
                        memory_type: "fact".to_owned(),
                        importance: 0.8,
                        confidence: 1.5,
                        entities: vec![],
                        tags: vec![],
                    }],
                }),
                StubExtractorMode::Deterministic => Ok(ExtractionResponse {
                    provider: "mock".to_owned(),
                    model: "mock-v1".to_owned(),
                    prompt_version: "v1".to_owned(),
                    extracted_text_hash: None,
                    candidates: vec![
                        ExtractionCandidateDto {
                            content: "User is learning Rust for SALLAVI.".to_owned(),
                            memory_type: "preference".to_owned(),
                            importance: 0.9,
                            confidence: 0.95,
                            entities: vec!["Rust".to_owned(), "SALLAVI".to_owned()],
                            tags: vec!["programming".to_owned()],
                        },
                        ExtractionCandidateDto {
                            content: "user is learning rust for sallavi.".to_owned(),
                            memory_type: "preference".to_owned(),
                            importance: 0.8,
                            confidence: 0.85,
                            entities: vec![],
                            tags: vec![],
                        },
                        ExtractionCandidateDto {
                            content: "PostgreSQL is SALLAVI's authoritative memory store."
                                .to_owned(),
                            memory_type: "fact".to_owned(),
                            importance: 0.92,
                            confidence: 0.98,
                            entities: vec!["PostgreSQL".to_owned()],
                            tags: vec!["database".to_owned()],
                        },
                    ],
                }),
            }
        }

        async fn health(&self) -> ExtractionHealth {
            let available = !matches!(self.mode, StubExtractorMode::Unavailable);
            ExtractionHealth {
                configured: true,
                available,
                status: if available {
                    "reachable"
                } else {
                    "unreachable"
                }
                .to_owned(),
                provider: Some("mock".to_owned()),
                model: Some("mock-v1".to_owned()),
                prompt_version: Some("v1".to_owned()),
                detail: "ok".to_owned(),
            }
        }
    }

    #[derive(Default)]
    struct InMemoryVectorStore {
        collections: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl VectorStore for InMemoryVectorStore {
        async fn ensure_collection(
            &self,
            spec: &VectorCollectionSpec,
        ) -> Result<bool, ApplicationError> {
            let mut guard = self
                .collections
                .lock()
                .map_err(|_| ApplicationError::VectorStore("lock poisoned".to_owned()))?;
            if guard.contains(&spec.collection_name) {
                return Ok(false);
            }
            guard.push(spec.collection_name.clone());
            Ok(true)
        }

        async fn upsert_points(
            &self,
            _collection_name: &str,
            _points: Vec<VectorUpsertPoint>,
        ) -> Result<(), ApplicationError> {
            Ok(())
        }

        async fn search(
            &self,
            _query: VectorSearchQuery,
        ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
            Ok(Vec::new())
        }

        async fn delete_by_memory_id(
            &self,
            _collection_name: &str,
            _memory_id: MemoryId,
        ) -> Result<(), ApplicationError> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn readiness_is_false_when_any_dependency_is_down() {
        let use_case = CheckReadinessUseCase::new(vec![
            Arc::new(StubProbe {
                name: "postgres",
                state: DependencyHealthState::Up,
            }),
            Arc::new(StubProbe {
                name: "qdrant",
                state: DependencyHealthState::Down,
            }),
        ]);

        let report = use_case.execute().await;
        assert!(!report.ready);
        assert_eq!(report.dependencies.len(), 2);
    }

    #[tokio::test]
    async fn registers_and_fetches_memory_through_repository_port() {
        let repo = Arc::new(InMemoryStore::default());
        let register = RegisterMemoryUseCase::new(repo.clone());
        let get = GetMemoryUseCase::new(repo);

        let created = register
            .execute(RegisterMemoryInput {
                memory_type: MemoryType::Fact,
                content: "SALLAVI uses PostgreSQL as authoritative store.".to_owned(),
                source: "architecture_spec".to_owned(),
                source_id: None,
                importance: 0.9,
                confidence: 1.0,
                metadata: json!({"milestone": 1}),
            })
            .await
            .unwrap();

        let fetched = get.execute(created.id).await.unwrap();
        assert_eq!(fetched.id, created.id);
        assert_eq!(fetched.content, created.content);
    }

    #[tokio::test]
    async fn ensures_vector_collection_is_idempotent() {
        let store = Arc::new(InMemoryVectorStore::default());
        let use_case = EnsureVectorCollectionUseCase::new(store);
        let spec = VectorCollectionSpec {
            collection_name: "sallavi_memories".to_owned(),
            dense_vector_name: "dense".to_owned(),
            dense_dimension: 1024,
            distance: VectorDistanceMetric::Cosine,
            sparse_vector_name: "sparse".to_owned(),
            on_disk_payload: true,
            sparse_use_idf: false,
        };

        assert!(use_case.execute(&spec).await.unwrap());
        assert!(!use_case.execute(&spec).await.unwrap());
    }

    #[tokio::test]
    async fn ingests_deduplicates_and_creates_outbox_events() {
        let store = Arc::new(InMemoryStore::default());
        let extractor = Arc::new(StubExtractor {
            mode: StubExtractorMode::Deterministic,
        });
        let use_case =
            IngestMemoryUseCase::new(extractor, store.clone(), DEFAULT_MAX_DOCUMENT_BYTES);

        let result = use_case
            .execute(IngestMemoryInput {
                content: Some(
                    "I am learning Rust for SALLAVI and storing data in PostgreSQL.".to_owned(),
                ),
                document: None,
                source_type: SourceKind::Manual,
                source_title: Some("Learning goals".to_owned()),
                external_ref: Some("note-1".to_owned()),
                metadata: json!({}),
            })
            .await
            .unwrap();

        assert_eq!(result.duplicates_removed, 1);
        assert_eq!(result.memories.len(), 2);
        assert_eq!(result.outbox_event_ids.len(), 2);
        assert!(
            result
                .memories
                .iter()
                .all(|m| m.source_id == Some(result.source.id))
        );
        assert_eq!(store.sources.lock().unwrap().len(), 1);
        assert_eq!(store.records.lock().unwrap().len(), 2);
        let events = store.outbox.lock().unwrap();
        assert_eq!(events.len(), 2);
        assert!(
            events
                .iter()
                .all(|e| e.event_type == OutboxEventType::MemoryCreated)
        );
    }

    #[tokio::test]
    async fn provider_failure_leaves_zero_persisted_records() {
        let store = Arc::new(InMemoryStore::default());
        let extractor = Arc::new(StubExtractor {
            mode: StubExtractorMode::Unavailable,
        });
        let use_case =
            IngestMemoryUseCase::new(extractor, store.clone(), DEFAULT_MAX_DOCUMENT_BYTES);

        let err = use_case
            .execute(IngestMemoryInput {
                content: Some("Test content".to_owned()),
                document: None,
                source_type: SourceKind::Manual,
                source_title: None,
                external_ref: None,
                metadata: Value::Null,
            })
            .await
            .unwrap_err();

        assert!(matches!(err, ApplicationError::ExternalService(_)));
        assert!(store.sources.lock().unwrap().is_empty());
        assert!(store.records.lock().unwrap().is_empty());
        assert!(store.outbox.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn invalid_candidate_from_provider_causes_zero_persistence() {
        let store = Arc::new(InMemoryStore::default());
        let extractor = Arc::new(StubExtractor {
            mode: StubExtractorMode::InvalidCandidate,
        });
        let use_case =
            IngestMemoryUseCase::new(extractor, store.clone(), DEFAULT_MAX_DOCUMENT_BYTES);

        let err = use_case
            .execute(IngestMemoryInput {
                content: Some("Test content".to_owned()),
                document: None,
                source_type: SourceKind::Conversation,
                source_title: None,
                external_ref: None,
                metadata: Value::Null,
            })
            .await
            .unwrap_err();

        assert!(matches!(
            err,
            ApplicationError::Domain(DomainError::Validation(_))
        ));
        assert!(store.records.lock().unwrap().is_empty());
        assert!(store.outbox.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn transaction_failure_does_not_persist_partial_batch() {
        let store = Arc::new(InMemoryStore::default());
        store.fail_transactions.store(true, Ordering::SeqCst);
        let extractor = Arc::new(StubExtractor {
            mode: StubExtractorMode::Deterministic,
        });
        let use_case =
            IngestMemoryUseCase::new(extractor, store.clone(), DEFAULT_MAX_DOCUMENT_BYTES);

        let err = use_case
            .execute(IngestMemoryInput {
                content: Some("Test content".to_owned()),
                document: None,
                source_type: SourceKind::Manual,
                source_title: None,
                external_ref: None,
                metadata: Value::Null,
            })
            .await
            .unwrap_err();

        assert!(matches!(err, ApplicationError::Persistence(_)));
        assert!(store.records.lock().unwrap().is_empty());
        assert!(store.outbox.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn manual_create_and_delete_emit_created_and_deleted_outbox_events() {
        let store = Arc::new(InMemoryStore::default());
        let creator = CreateManualMemoryUseCase::new(store.clone());
        let deleter = DeleteMemoryUseCase::new(store.clone(), store.clone());

        let created = creator
            .execute(CreateManualMemoryInput {
                memory_type: MemoryType::Preference,
                content: "Always keep PostgreSQL authoritative.".to_owned(),
                source_type: SourceKind::Manual,
                source_title: Some("Design rule".to_owned()),
                external_ref: None,
                importance: Some(0.95),
                confidence: Some(1.0),
                metadata: json!({"tags": ["architecture"]}),
            })
            .await
            .unwrap();

        assert_eq!(store.records.lock().unwrap().len(), 1);
        let delete_event_id = deleter.execute(created.memory.id).await.unwrap();
        assert!(store.records.lock().unwrap().is_empty());

        let outbox = store.outbox.lock().unwrap();
        assert_eq!(outbox.len(), 2);
        assert_eq!(outbox[0].event_type, OutboxEventType::MemoryCreated);
        assert_eq!(outbox[1].event_type, OutboxEventType::MemoryDeleted);
        assert_eq!(outbox[1].id, delete_event_id);
    }

    #[tokio::test]
    async fn enforces_configured_content_size_boundary_without_override() {
        let store = Arc::new(InMemoryStore::default());
        let extractor = Arc::new(StubExtractor {
            mode: StubExtractorMode::Deterministic,
        });
        let use_case = IngestMemoryUseCase::new(extractor, store.clone(), 64);

        let ok_res = use_case
            .execute(IngestMemoryInput {
                content: Some("a".repeat(64)),
                document: None,
                source_type: SourceKind::Manual,
                source_title: None,
                external_ref: None,
                metadata: Value::Null,
            })
            .await;
        assert!(ok_res.is_ok());

        let err = use_case
            .execute(IngestMemoryInput {
                content: Some("a".repeat(65)),
                document: None,
                source_type: SourceKind::Manual,
                source_title: None,
                external_ref: None,
                metadata: Value::Null,
            })
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            ApplicationError::Domain(DomainError::Validation(_))
        ));
    }
}
