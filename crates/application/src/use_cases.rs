use std::str::FromStr;
use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use chrono::{DateTime, Utc};
use pallavi_domain::{
    DomainError, MemoryCandidate, MemoryId, MemoryLifecycleStatus, MemoryRecord, MemorySource,
    MemorySourceId, MemoryType, NewMemoryCandidate, NewMemoryRecord, NewMemorySource,
    NewVersionInput, OutboxEvent, OutboxEventId, SourceKind, ValidatedDocument,
    deduplicate_candidates, sha256_hex,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::error::ApplicationError;
use crate::ports::{
    DeferredVersionIdempotency, DependencyCheckResult, DependencyHealthState, DependencyProbe,
    ExtractionDocumentPayload, ExtractionHealth, ExtractionProvider, ExtractionRequest,
    IdempotencyCompletion, IdempotencyLease, ListMemoriesQuery, MemoryPage, MemoryRepository,
    TransactionalMemoryStore, VectorCollectionSpec, VectorStore,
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
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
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
        })?
        .with_valid_time(input.valid_from, input.valid_until)?;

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
) -> Result<pallavi_domain::DeduplicatedBatch, ApplicationError> {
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
        self.execute_filtered(memory_type, None, false, limit, offset)
            .await
    }

    pub async fn execute_filtered(
        &self,
        memory_type: Option<MemoryType>,
        lifecycle_status: Option<MemoryLifecycleStatus>,
        include_historical: bool,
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
                lifecycle_status,
                include_historical,
                limit: resolved_limit,
                offset: offset.unwrap_or(0),
            })
            .await
    }
}

/// Input command for creating a new version superseding an existing memory (`POST /api/v1/memories/{id}/versions`).
#[derive(Debug, Clone)]
pub struct CreateMemoryVersionInput {
    pub target_memory_id: MemoryId,
    pub memory_type: Option<MemoryType>,
    pub content: String,
    pub source_type: SourceKind,
    pub source_title: Option<String>,
    pub external_ref: Option<String>,
    pub importance: Option<f32>,
    pub confidence: Option<f32>,
    pub metadata: Value,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
    pub old_valid_until: Option<DateTime<Utc>>,
    pub supersession_reason: Option<String>,
}

/// Result returned after atomically superseding an existing memory with a new active version.
#[derive(Debug, Clone)]
pub struct CreateMemoryVersionResult {
    pub source: MemorySource,
    pub superseded_memory: MemoryRecord,
    pub new_version: MemoryRecord,
    pub outbox_event_ids: Vec<OutboxEventId>,
}

/// Atomically supersedes an existing active memory and writes a new version plus outbox events.
pub struct CreateMemoryVersionUseCase {
    store: Arc<dyn TransactionalMemoryStore>,
}

impl CreateMemoryVersionUseCase {
    pub fn new(store: Arc<dyn TransactionalMemoryStore>) -> Self {
        Self { store }
    }

    pub async fn execute(
        &self,
        input: CreateMemoryVersionInput,
    ) -> Result<CreateMemoryVersionResult, ApplicationError> {
        self.execute_with_idempotency(input, None, 201, |_| Ok(Value::Null))
            .await
    }

    pub async fn execute_with_idempotency<F>(
        &self,
        input: CreateMemoryVersionInput,
        lease: Option<IdempotencyLease>,
        status_code: u16,
        format_cached_body: F,
    ) -> Result<CreateMemoryVersionResult, ApplicationError>
    where
        F: FnOnce(&CreateMemoryVersionResult) -> Result<Value, ApplicationError> + Send + 'static,
    {
        let target_memory_id = input.target_memory_id;
        let (source, version_input) = prepare_memory_version_inputs(input)?;

        let source_for_idempotency = source.clone();
        let idempotency = lease.map(|lease| DeferredVersionIdempotency {
            lease,
            status_code,
            format_body: Box::new(move |transition| {
                let res = CreateMemoryVersionResult {
                    source: source_for_idempotency,
                    superseded_memory: transition.superseded_memory.clone(),
                    new_version: transition.new_version.clone(),
                    outbox_event_ids: transition.outbox_event_ids.clone(),
                };
                format_cached_body(&res)
            }),
        });

        let transition = self
            .store
            .create_memory_version(target_memory_id, Some(&source), &version_input, idempotency)
            .await?;

        Ok(CreateMemoryVersionResult {
            source,
            superseded_memory: transition.superseded_memory,
            new_version: transition.new_version,
            outbox_event_ids: transition.outbox_event_ids,
        })
    }
}

/// Validates and builds the provenance `MemorySource` and `NewVersionInput` for version creation.
pub fn prepare_memory_version_inputs(
    input: CreateMemoryVersionInput,
) -> Result<(MemorySource, NewVersionInput), ApplicationError> {
    let recorded_at = Utc::now();
    let trimmed = input.content.trim();
    let content_hash = sha256_hex(trimmed.as_bytes());

    let mut source_meta = Map::new();
    source_meta.insert(
        "source_type".to_owned(),
        Value::String(input.source_type.as_str().to_owned()),
    );
    source_meta.insert(
        "content_hash_sha256".to_owned(),
        Value::String(content_hash.clone()),
    );
    source_meta.insert("ingested_at".to_owned(), json!(recorded_at));
    source_meta.insert(
        "ingestion_mode".to_owned(),
        Value::String("version_update".to_owned()),
    );
    source_meta.insert(
        "supersedes_memory_id".to_owned(),
        Value::String(input.target_memory_id.as_uuid().to_string()),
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
            "ingestion_mode": "version_update",
            "supersedes_memory_id": input.target_memory_id.as_uuid(),
            "recorded_at": recorded_at,
        }),
    );

    let version_input = NewVersionInput {
        memory_type: input.memory_type,
        content: input.content,
        source: source.kind.as_str().to_owned(),
        source_id: Some(source.id),
        importance: input.importance,
        confidence: input.confidence,
        metadata: Value::Object(memory_meta),
        valid_from: input.valid_from,
        valid_until: input.valid_until,
        old_valid_until: input.old_valid_until,
        supersession_reason: input.supersession_reason,
    };
    Ok((source, version_input))
}

/// Complete ordered version lineage for any memory ID in PostgreSQL.
#[derive(Debug, Clone)]
pub struct MemoryHistoryResult {
    pub requested_memory_id: MemoryId,
    pub lineage_id: MemoryId,
    pub current_active_memory: Option<MemoryRecord>,
    pub versions: Vec<MemoryRecord>,
}

/// Retrieves full chronological version history for a memory lineage from PostgreSQL.
pub struct GetMemoryHistoryUseCase {
    repository: Arc<dyn MemoryRepository>,
}

impl GetMemoryHistoryUseCase {
    pub fn new(repository: Arc<dyn MemoryRepository>) -> Self {
        Self { repository }
    }

    pub async fn execute(&self, id: MemoryId) -> Result<MemoryHistoryResult, ApplicationError> {
        let versions = self.repository.find_history_by_memory_id(id).await?;
        let first = versions.first().ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "memory",
                id: id.to_string(),
            })
        })?;
        let lineage_id = first.lineage_id;
        let current_active_memory = versions.iter().rev().find(|v| v.is_active()).cloned();

        Ok(MemoryHistoryResult {
            requested_memory_id: id,
            lineage_id,
            current_active_memory,
            versions,
        })
    }
}

/// Result returned after explicitly archiving a memory without deleting historical records.
#[derive(Debug, Clone)]
pub struct ArchiveMemoryResult {
    pub memory: MemoryRecord,
    pub outbox_event_id: Option<OutboxEventId>,
    pub already_archived: bool,
}

/// Transitions an active memory to `archived` and writes a `memory.archived` outbox event atomically.
pub struct ArchiveMemoryUseCase {
    store: Arc<dyn TransactionalMemoryStore>,
}

impl ArchiveMemoryUseCase {
    pub fn new(store: Arc<dyn TransactionalMemoryStore>) -> Self {
        Self { store }
    }

    pub async fn execute(&self, id: MemoryId) -> Result<ArchiveMemoryResult, ApplicationError> {
        let transition = self
            .store
            .archive_memory_with_event(id)
            .await?
            .ok_or_else(|| {
                ApplicationError::from(DomainError::NotFound {
                    entity: "memory",
                    id: id.to_string(),
                })
            })?;

        Ok(ArchiveMemoryResult {
            memory: transition.archived_memory,
            outbox_event_id: transition.outbox_event_id,
            already_archived: transition.already_archived,
        })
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
    use crate::ports::{HistoricalSearchQuery, MemoryArchiveTransition, MemoryVersionTransition};
    use std::collections::HashMap;
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    };

    use async_trait::async_trait;
    use pallavi_domain::{DEFAULT_MAX_DOCUMENT_BYTES, OutboxEventType};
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
                    lifecycle_status: None,
                    include_historical: false,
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
                .filter(|r| {
                    if let Some(status) = query.lifecycle_status {
                        r.lifecycle_status == status
                    } else if query.include_historical {
                        true
                    } else {
                        r.is_active()
                    }
                })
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

        async fn find_history_by_memory_id(
            &self,
            id: MemoryId,
        ) -> Result<Vec<MemoryRecord>, ApplicationError> {
            let guard = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock poisoned".to_owned()))?;
            let Some(target) = guard.get(&id) else {
                return Ok(Vec::new());
            };
            let lineage_id = target.lineage_id;
            let mut versions: Vec<MemoryRecord> = guard
                .values()
                .filter(|r| r.lineage_id == lineage_id)
                .cloned()
                .collect();
            versions.sort_by_key(|v| (v.version, v.recorded_at));
            Ok(versions)
        }

        async fn search_historical(
            &self,
            query: &HistoricalSearchQuery,
        ) -> Result<Vec<MemoryRecord>, ApplicationError> {
            let guard = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock poisoned".to_owned()))?;
            let q_lower = query.query.to_ascii_lowercase();
            let mut items: Vec<MemoryRecord> = guard
                .values()
                .filter(|r| query.memory_type.is_none_or(|t| r.memory_type == t))
                .filter(|r| query.source.as_deref().is_none_or(|s| r.source == s))
                .filter(|r| query.as_of.is_none_or(|at| r.is_valid_at(at)))
                .filter(|r| {
                    q_lower
                        .split_whitespace()
                        .any(|tok| r.content.as_str().to_ascii_lowercase().contains(tok))
                })
                .cloned()
                .collect();
            items.sort_by_key(|r| std::cmp::Reverse(r.recorded_at));
            items.truncate(query.limit as usize);
            Ok(items)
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

        async fn create_memory_version(
            &self,
            target_memory_id: MemoryId,
            new_source: Option<&MemorySource>,
            version_input: &NewVersionInput,
            _idempotency: Option<DeferredVersionIdempotency>,
        ) -> Result<MemoryVersionTransition, ApplicationError> {
            if self.fail_transactions.load(Ordering::SeqCst) {
                return Err(ApplicationError::Persistence(
                    "simulated tx rollback".to_owned(),
                ));
            }
            let mut recs = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?;
            let mut old = recs.get(&target_memory_id).cloned().ok_or_else(|| {
                ApplicationError::from(DomainError::NotFound {
                    entity: "memory",
                    id: target_memory_id.to_string(),
                })
            })?;
            if !old.is_active() {
                return Err(ApplicationError::from(DomainError::Conflict(format!(
                    "memory {} is already '{}'",
                    old.id,
                    old.lifecycle_status.as_str()
                ))));
            }
            let new_ver = old.supersede_with_new_version(version_input.clone())?;
            if let Some(src) = new_source {
                self.sources
                    .lock()
                    .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?
                    .insert(src.id, src.clone());
            }
            let sup_ev = OutboxEvent::memory_superseded(
                old.id,
                old.source_id,
                new_ver.id,
                old.supersession_reason.as_deref(),
            );
            let cr_ev = OutboxEvent::memory_created(&new_ver);
            recs.insert(old.id, old.clone());
            recs.insert(new_ver.id, new_ver.clone());
            self.outbox
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?
                .extend([sup_ev.clone(), cr_ev.clone()]);
            Ok(MemoryVersionTransition {
                superseded_memory: old,
                new_version: new_ver,
                outbox_event_ids: vec![sup_ev.id, cr_ev.id],
            })
        }

        async fn archive_memory_with_event(
            &self,
            memory_id: MemoryId,
        ) -> Result<Option<MemoryArchiveTransition>, ApplicationError> {
            if self.fail_transactions.load(Ordering::SeqCst) {
                return Err(ApplicationError::Persistence(
                    "simulated tx rollback".to_owned(),
                ));
            }
            let mut recs = self
                .records
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?;
            let Some(mut rec) = recs.get(&memory_id).cloned() else {
                return Ok(None);
            };
            if rec.lifecycle_status == MemoryLifecycleStatus::Archived {
                return Ok(Some(MemoryArchiveTransition {
                    archived_memory: rec,
                    outbox_event_id: None,
                    already_archived: true,
                }));
            }
            if rec.lifecycle_status == MemoryLifecycleStatus::Superseded {
                return Err(ApplicationError::from(DomainError::Conflict(
                    "cannot archive an already superseded memory".to_owned(),
                )));
            }
            rec.archive()?;
            let ev = OutboxEvent::memory_archived(rec.id, rec.source_id);
            recs.insert(rec.id, rec.clone());
            self.outbox
                .lock()
                .map_err(|_| ApplicationError::Persistence("lock".to_owned()))?
                .push(ev.clone());
            Ok(Some(MemoryArchiveTransition {
                archived_memory: rec,
                outbox_event_id: Some(ev.id),
                already_archived: false,
            }))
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
                            content: "User is learning Rust for PALLAVI.".to_owned(),
                            memory_type: "preference".to_owned(),
                            importance: 0.9,
                            confidence: 0.95,
                            entities: vec!["Rust".to_owned(), "PALLAVI".to_owned()],
                            tags: vec!["programming".to_owned()],
                        },
                        ExtractionCandidateDto {
                            content: "user is learning rust for pallavi.".to_owned(),
                            memory_type: "preference".to_owned(),
                            importance: 0.8,
                            confidence: 0.85,
                            entities: vec![],
                            tags: vec![],
                        },
                        ExtractionCandidateDto {
                            content: "PostgreSQL is PALLAVI's authoritative memory store."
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
                content: "PALLAVI uses PostgreSQL as authoritative store.".to_owned(),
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
            collection_name: "pallavi_memories".to_owned(),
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
                    "I am learning Rust for PALLAVI and storing data in PostgreSQL.".to_owned(),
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
                valid_from: None,
                valid_until: None,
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

    #[tokio::test]
    async fn versioning_and_archiving_emit_lifecycle_outbox_events() {
        let store = Arc::new(InMemoryStore::default());
        let creator = CreateManualMemoryUseCase::new(store.clone());
        let versioner = CreateMemoryVersionUseCase::new(store.clone());
        let history = GetMemoryHistoryUseCase::new(store.clone());
        let archiver = ArchiveMemoryUseCase::new(store.clone());

        let created = creator
            .execute(CreateManualMemoryInput {
                memory_type: MemoryType::Preference,
                content: "I prefer Python for backend development.".to_owned(),
                source_type: SourceKind::Manual,
                source_title: Some("Initial preference".to_owned()),
                external_ref: None,
                importance: Some(0.8),
                confidence: Some(0.9),
                metadata: json!({}),
                valid_from: None,
                valid_until: None,
            })
            .await
            .unwrap();

        let v2_res = versioner
            .execute(CreateMemoryVersionInput {
                target_memory_id: created.memory.id,
                memory_type: None,
                content: "I now prefer Rust for backend development.".to_owned(),
                source_type: SourceKind::Manual,
                source_title: Some("Updated preference".to_owned()),
                external_ref: None,
                importance: Some(0.95),
                confidence: Some(1.0),
                metadata: json!({"tags": ["rust"]}),
                valid_from: None,
                valid_until: None,
                old_valid_until: None,
                supersession_reason: Some("Shifted to Rust".to_owned()),
            })
            .await
            .unwrap();

        assert_eq!(
            v2_res.superseded_memory.lifecycle_status,
            MemoryLifecycleStatus::Superseded
        );
        assert_eq!(v2_res.new_version.version, 2);
        assert_eq!(
            v2_res.new_version.supersedes_memory_id,
            Some(created.memory.id)
        );
        assert_eq!(v2_res.outbox_event_ids.len(), 2);

        let hist = history.execute(created.memory.id).await.unwrap();
        assert_eq!(hist.versions.len(), 2);
        assert_eq!(
            hist.current_active_memory.as_ref().map(|m| m.id),
            Some(v2_res.new_version.id)
        );

        let archive_res = archiver.execute(v2_res.new_version.id).await.unwrap();
        assert_eq!(
            archive_res.memory.lifecycle_status,
            MemoryLifecycleStatus::Archived
        );
        assert!(!archive_res.already_archived);

        let list_active = ListMemoriesUseCase::new(store.clone())
            .execute(None, Some(20), Some(0))
            .await
            .unwrap();
        assert_eq!(list_active.total, 0);

        let list_all = ListMemoriesUseCase::new(store)
            .execute_filtered(None, None, true, Some(20), Some(0))
            .await
            .unwrap();
        assert_eq!(list_all.total, 2);
    }
}
