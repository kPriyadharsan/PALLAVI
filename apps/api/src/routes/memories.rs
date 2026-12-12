use std::str::FromStr;
use std::time::Duration;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use chrono::{DateTime, Utc};
use pallavi_application::{
    ApplicationError, ArchiveMemoryResult, CreateManualMemoryInput, CreateMemoryVersionInput,
    CreateMemoryVersionResult, CreatedMemoryResult, IdempotencyBeginOutcome, IdempotencyLease,
    IngestDocumentInput, IngestMemoryInput, IngestionResult, prepare_memory_version_inputs,
};
use pallavi_domain::{
    ApprovalRequestId, AuthenticatedPrincipal, DomainError, MemoryId, MemoryLifecycleStatus,
    MemoryRecord, MemoryType, OutboxEvent, PolicyAction, SourceKind, max_base64_chars_for_bytes,
    sha256_hex,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use utoipa::{IntoParams, ToSchema};
use uuid::Uuid;

use crate::auth::{
    approval_payload_for_id, approval_payload_for_version, enforce_policy, extract_approval_id,
    resolve_caller_if_enabled,
};
use crate::error::{ApiError, ErrorResponse};
use crate::state::{AppState, MemoryServices};

const IDEMPOTENCY_KEY_HEADER: &str = "idempotency-key";
const IDEMPOTENCY_LEASE_SECS: u64 = 60;

/// Serialized authoritative memory record returned by PALLAVI HTTP endpoints.
#[derive(Debug, Serialize, ToSchema)]
pub struct MemoryDto {
    pub id: Uuid,
    pub memory_type: String,
    pub content: String,
    pub source: String,
    pub source_id: Option<Uuid>,
    pub importance: f32,
    pub confidence: f32,
    pub metadata: Value,
    pub lifecycle_status: String,
    pub lineage_id: Uuid,
    pub version: i32,
    pub supersedes_memory_id: Option<Uuid>,
    pub superseded_by_memory_id: Option<Uuid>,
    pub recorded_at: DateTime<Utc>,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
    pub superseded_at: Option<DateTime<Utc>>,
    pub archived_at: Option<DateTime<Utc>>,
    pub supersession_reason: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl From<&MemoryRecord> for MemoryDto {
    fn from(record: &MemoryRecord) -> Self {
        Self {
            id: record.id.as_uuid(),
            memory_type: record.memory_type.as_str().to_owned(),
            content: record.content.as_str().to_owned(),
            source: record.source.clone(),
            source_id: record.source_id.map(|id| id.as_uuid()),
            importance: record.importance.value(),
            confidence: record.confidence.value(),
            metadata: record.metadata.clone(),
            lifecycle_status: record.lifecycle_status.as_str().to_owned(),
            lineage_id: record.lineage_id.as_uuid(),
            version: record.version,
            supersedes_memory_id: record.supersedes_memory_id.map(|id| id.as_uuid()),
            superseded_by_memory_id: record.superseded_by_memory_id.map(|id| id.as_uuid()),
            recorded_at: record.recorded_at,
            valid_from: record.valid_from,
            valid_until: record.valid_until,
            superseded_at: record.superseded_at,
            archived_at: record.archived_at,
            supersession_reason: record.supersession_reason.clone(),
            created_at: record.created_at,
            updated_at: record.updated_at,
        }
    }
}

impl From<MemoryRecord> for MemoryDto {
    fn from(record: MemoryRecord) -> Self {
        Self::from(&record)
    }
}

impl From<&CreatedMemoryResult> for CreateMemoryHttpResponse {
    fn from(result: &CreatedMemoryResult) -> Self {
        Self {
            memory: MemoryDto::from(&result.memory),
            source_id: result.source.id.as_uuid(),
            outbox_event_id: result.outbox_event_id.as_uuid(),
        }
    }
}

impl From<&CreateMemoryVersionResult> for CreateMemoryVersionHttpResponse {
    fn from(result: &CreateMemoryVersionResult) -> Self {
        Self {
            superseded_memory: MemoryDto::from(&result.superseded_memory),
            new_version: MemoryDto::from(&result.new_version),
            source_id: result.source.id.as_uuid(),
            outbox_event_ids: result
                .outbox_event_ids
                .iter()
                .map(pallavi_domain::OutboxEventId::as_uuid)
                .collect(),
        }
    }
}

impl From<&IngestionResult> for IngestMemoriesHttpResponse {
    fn from(result: &IngestionResult) -> Self {
        Self {
            source_id: result.source.id.as_uuid(),
            source_type: result.source.kind.as_str().to_owned(),
            source_title: result.source.title.clone(),
            extraction_provider: result.extraction_provider.clone(),
            extraction_model: result.extraction_model.clone(),
            prompt_version: result.prompt_version.clone(),
            duplicates_removed: result.duplicates_removed,
            memories: result.memories.iter().map(MemoryDto::from).collect(),
            outbox_event_ids: result
                .outbox_event_ids
                .iter()
                .map(pallavi_domain::OutboxEventId::as_uuid)
                .collect(),
        }
    }
}

/// Request payload for `POST /api/v1/memories` (manual creation without AI extraction).
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct CreateMemoryHttpRequest {
    #[schema(example = "preference")]
    pub memory_type: String,
    #[schema(example = "User prefers Rust Edition 2024 for PALLAVI core services.")]
    pub content: String,
    #[schema(example = "manual")]
    pub source_type: Option<String>,
    #[schema(example = "Architecture decision")]
    pub source_title: Option<String>,
    pub external_ref: Option<String>,
    #[schema(example = 0.85)]
    pub importance: Option<f32>,
    #[schema(example = 1.0)]
    pub confidence: Option<f32>,
    pub metadata: Option<Value>,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
}

/// Request payload for `POST /api/v1/memories/{id}/versions`.
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct CreateMemoryVersionHttpRequest {
    pub memory_type: Option<String>,
    #[schema(example = "I now prefer Rust for backend development.")]
    pub content: String,
    #[schema(example = "manual")]
    pub source_type: Option<String>,
    #[schema(example = "Updated backend preference")]
    pub source_title: Option<String>,
    pub external_ref: Option<String>,
    pub importance: Option<f32>,
    pub confidence: Option<f32>,
    pub metadata: Option<Value>,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
    pub old_valid_until: Option<DateTime<Utc>>,
    pub supersession_reason: Option<String>,
}

/// Response returned after atomically superseding a memory with a newer active version.
#[derive(Debug, Serialize, ToSchema)]
pub struct CreateMemoryVersionHttpResponse {
    pub superseded_memory: MemoryDto,
    pub new_version: MemoryDto,
    pub source_id: Uuid,
    pub outbox_event_ids: Vec<Uuid>,
}

/// Response returned by `GET /api/v1/memories/{id}/history`.
#[derive(Debug, Serialize, ToSchema)]
pub struct MemoryHistoryHttpResponse {
    pub requested_memory_id: Uuid,
    pub lineage_id: Uuid,
    pub total_versions: usize,
    pub current_active_memory: Option<MemoryDto>,
    pub versions: Vec<MemoryDto>,
}

/// Response returned by `POST /api/v1/memories/{id}/archive`.
#[derive(Debug, Serialize, ToSchema)]
pub struct ArchiveMemoryHttpResponse {
    pub memory: MemoryDto,
    pub archived: bool,
    pub already_archived: bool,
    pub outbox_event_id: Option<Uuid>,
}

/// Response returned after atomic manual memory creation.
#[derive(Debug, Serialize, ToSchema)]
pub struct CreateMemoryHttpResponse {
    pub memory: MemoryDto,
    pub source_id: Uuid,
    pub outbox_event_id: Uuid,
}

/// Optional document input payload for `POST /api/v1/memories/ingest`.
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct IngestDocumentHttpRequest {
    #[schema(example = "notes.md")]
    pub filename: String,
    #[schema(example = "text/markdown")]
    pub content_type: Option<String>,
    /// UTF-8 text content for plain text or markdown documents.
    pub content_text: Option<String>,
    /// Base64-encoded bytes (required for binary formats such as text-based PDFs).
    pub content_base64: Option<String>,
}

/// Request payload for `POST /api/v1/memories/ingest` (intelligent AI extraction pipeline).
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct IngestMemoriesHttpRequest {
    #[schema(example = "I am learning Rust and want to use it as a major technology in PALLAVI.")]
    pub content: Option<String>,
    pub document: Option<IngestDocumentHttpRequest>,
    #[schema(example = "manual")]
    pub source_type: Option<String>,
    #[schema(example = "Rust learning goals")]
    pub source_title: Option<String>,
    pub external_ref: Option<String>,
    pub metadata: Option<Value>,
}

/// Response returned after atomic intelligent memory ingestion.
#[derive(Debug, Serialize, ToSchema)]
pub struct IngestMemoriesHttpResponse {
    pub source_id: Uuid,
    pub source_type: String,
    pub source_title: Option<String>,
    pub extraction_provider: String,
    pub extraction_model: String,
    pub prompt_version: String,
    pub duplicates_removed: usize,
    pub memories: Vec<MemoryDto>,
    pub outbox_event_ids: Vec<Uuid>,
}

/// Query parameters for `GET /api/v1/memories`.
#[derive(Debug, Deserialize, IntoParams)]
pub struct ListMemoriesParams {
    pub memory_type: Option<String>,
    pub lifecycle_status: Option<String>,
    pub include_historical: Option<bool>,
    pub limit: Option<u32>,
    pub offset: Option<u32>,
}

/// Paginated list response for `GET /api/v1/memories`.
#[derive(Debug, Serialize, ToSchema)]
pub struct MemoryListHttpResponse {
    pub items: Vec<MemoryDto>,
    pub total: u64,
    pub limit: u32,
    pub offset: u32,
}

/// Response returned after atomic memory deletion and `memory.deleted` outbox creation.
#[derive(Debug, Serialize, ToSchema)]
pub struct DeleteMemoryHttpResponse {
    pub id: Uuid,
    pub deleted: bool,
    pub outbox_event_id: Uuid,
}

/// Response returned by `GET /api/v1/ingestion/health`.
#[derive(Debug, Serialize, ToSchema)]
pub struct IngestionHealthHttpResponse {
    pub configured: bool,
    pub available: bool,
    pub status: String,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub prompt_version: Option<String>,
    pub detail: String,
}

fn require_memory_services(state: &AppState) -> Result<&MemoryServices, ApiError> {
    state
        .memory_services
        .as_ref()
        .ok_or_else(ApiError::internal)
}

pub(crate) fn parse_uuid_param(raw: &str) -> Result<Uuid, ApiError> {
    Uuid::parse_str(raw.trim()).map_err(|_| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_uuid",
            format!("'{raw}' is not a valid UUID"),
        )
    })
}

fn extract_idempotency_key(headers: &HeaderMap) -> Result<Option<String>, ApiError> {
    let Some(header_val) = headers.get(IDEMPOTENCY_KEY_HEADER) else {
        return Ok(None);
    };
    let raw = header_val.to_str().map_err(|_| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_idempotency_key",
            "Idempotency-Key header must be valid UTF-8",
        )
    })?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 255 || trimmed.chars().any(char::is_control) {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_idempotency_key",
            "Idempotency-Key must be 1..=255 printable characters",
        ));
    }
    Ok(Some(trimmed.to_owned()))
}

pub(crate) fn hash_request_payload<T: Serialize>(payload: &T) -> Result<String, ApiError> {
    let serialized = serde_json::to_vec(payload).map_err(|_| ApiError::internal())?;
    Ok(sha256_hex(&serialized))
}

fn decode_ingest_document(
    doc: IngestDocumentHttpRequest,
    max_document_bytes: usize,
) -> Result<IngestDocumentInput, ApiError> {
    let raw_bytes = match (doc.content_text, doc.content_base64) {
        (Some(_), Some(_)) => {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "validation_error",
                "document must specify either 'content_text' or 'content_base64', not both",
            ));
        }
        (None, None) => {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "validation_error",
                "document requires either 'content_text' or 'content_base64'",
            ));
        }
        (Some(text), None) => text.into_bytes(),
        (None, Some(b64)) => {
            let trimmed_b64 = b64.trim();
            let max_b64 = max_base64_chars_for_bytes(max_document_bytes);
            if trimmed_b64.len() > max_b64 {
                return Err(ApiError::new(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "payload_too_large",
                    format!("document exceeds maximum size of {max_document_bytes} bytes"),
                ));
            }
            BASE64_STANDARD.decode(trimmed_b64).map_err(|_| {
                ApiError::new(
                    StatusCode::BAD_REQUEST,
                    "validation_error",
                    "document content_base64 is not valid base64",
                )
            })?
        }
    };
    Ok(IngestDocumentInput {
        filename: doc.filename,
        content_type: doc.content_type,
        raw_bytes,
    })
}

pub(crate) fn serialize_exact_json<T: Serialize>(payload: &T) -> Result<Value, ApplicationError> {
    let text = serde_json::to_string(payload)
        .map_err(|_| ApplicationError::Configuration("failed serializing response".to_owned()))?;
    serde_json::from_str(&text)
        .map_err(|_| ApplicationError::Configuration("failed parsing cached response".to_owned()))
}

pub(crate) async fn acquire_idempotency_for_store(
    idem_store: Option<&std::sync::Arc<dyn pallavi_application::IdempotencyStore>>,
    headers: &HeaderMap,
    endpoint: &str,
    request_hash: &str,
) -> Result<Result<Option<IdempotencyLease>, Response>, ApiError> {
    let Some(key) = extract_idempotency_key(headers)? else {
        return Ok(Ok(None));
    };
    let Some(idem_store) = idem_store else {
        return Ok(Ok(None));
    };

    let owner_id = Uuid::new_v4().to_string();
    match idem_store
        .begin_request(
            endpoint,
            &key,
            request_hash,
            &owner_id,
            Duration::from_secs(IDEMPOTENCY_LEASE_SECS),
        )
        .await?
    {
        IdempotencyBeginOutcome::Acquired(lease) => Ok(Ok(Some(lease))),
        IdempotencyBeginOutcome::Completed {
            status_code,
            response_body,
        } => {
            let status = StatusCode::from_u16(status_code).unwrap_or(StatusCode::CREATED);
            Ok(Err((status, Json(response_body)).into_response()))
        }
    }
}

async fn acquire_idempotency_or_replay(
    services: &MemoryServices,
    headers: &HeaderMap,
    endpoint: &str,
    request_hash: &str,
) -> Result<Result<Option<IdempotencyLease>, Response>, ApiError> {
    acquire_idempotency_for_store(
        services.idempotency.as_ref(),
        headers,
        endpoint,
        request_hash,
    )
    .await
}

/// Creates a memory manually without requiring an AI extraction provider.
#[utoipa::path(
    post,
    path = "/api/v1/memories",
    tag = "memories",
    params(
        ("Idempotency-Key" = Option<String>, Header, description = "Optional request-level idempotency key")
    ),
    request_body = CreateMemoryHttpRequest,
    responses(
        (status = 201, description = "Memory persisted with source and outbox event", body = CreateMemoryHttpResponse),
        (status = 400, description = "Invalid memory input", body = ErrorResponse),
        (status = 409, description = "Idempotency-Key conflict", body = ErrorResponse),
        (status = 503, description = "Database unavailable", body = ErrorResponse)
    )
)]
pub async fn create_memory(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<CreateMemoryHttpRequest>,
) -> Result<Response, ApiError> {
    let services = require_memory_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::MemoryCreate,
        None,
        "memory",
        None,
    )
    .await?;
    let request_hash = hash_request_payload(&body)?;
    let lease = match acquire_idempotency_or_replay(
        services,
        &headers,
        "POST /api/v1/memories",
        &request_hash,
    )
    .await?
    {
        Ok(lease) => lease,
        Err(cached_response) => return Ok(cached_response),
    };

    let execution = async {
        let memory_type = MemoryType::from_str(&body.memory_type).map_err(|err| {
            ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
        })?;
        let source_type = match body.source_type {
            Some(raw) => SourceKind::from_str(&raw).map_err(|err| {
                ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
            })?,
            None => SourceKind::Manual,
        };

        let result = services
            .create_manual
            .execute_with_idempotency(
                CreateManualMemoryInput {
                    memory_type,
                    content: body.content,
                    source_type,
                    source_title: body.source_title,
                    external_ref: body.external_ref,
                    importance: body.importance,
                    confidence: body.confidence,
                    metadata: body.metadata.unwrap_or(Value::Null),
                    valid_from: body.valid_from,
                    valid_until: body.valid_until,
                },
                lease.clone(),
                StatusCode::CREATED.as_u16(),
                |res| serialize_exact_json(&CreateMemoryHttpResponse::from(res)),
            )
            .await?;

        Ok::<CreateMemoryHttpResponse, ApiError>(CreateMemoryHttpResponse::from(&result))
    }
    .await;

    match execution {
        Ok(payload) => Ok((StatusCode::CREATED, Json(payload)).into_response()),
        Err(err) => {
            if let (Some(lease), Some(idem_store)) = (&lease, &services.idempotency) {
                let _ = idem_store.fail_request(lease).await;
            }
            Err(err)
        }
    }
}

/// Runs the intelligent memory ingestion pipeline (extraction -> validation -> atomic save).
#[utoipa::path(
    post,
    path = "/api/v1/memories/ingest",
    tag = "memories",
    params(
        ("Idempotency-Key" = Option<String>, Header, description = "Optional request-level idempotency key")
    ),
    request_body = IngestMemoriesHttpRequest,
    responses(
        (status = 201, description = "Extracted memories validated and persisted atomically", body = IngestMemoriesHttpResponse),
        (status = 400, description = "Invalid ingestion request or candidate", body = ErrorResponse),
        (status = 409, description = "Idempotency-Key conflict", body = ErrorResponse),
        (status = 413, description = "Payload exceeds configured size limit", body = ErrorResponse),
        (status = 415, description = "Unsupported document media type", body = ErrorResponse),
        (status = 502, description = "Extraction provider failure or invalid JSON", body = ErrorResponse),
        (status = 503, description = "Extraction unconfigured or database unavailable", body = ErrorResponse),
        (status = 504, description = "Extraction request timed out", body = ErrorResponse)
    )
)]
pub async fn ingest_memories(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<IngestMemoriesHttpRequest>,
) -> Result<Response, ApiError> {
    let services = require_memory_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::MemoryIngest,
        None,
        "memory",
        None,
    )
    .await?;
    let request_hash = hash_request_payload(&body)?;
    let lease = match acquire_idempotency_or_replay(
        services,
        &headers,
        "POST /api/v1/memories/ingest",
        &request_hash,
    )
    .await?
    {
        Ok(lease) => lease,
        Err(cached_response) => return Ok(cached_response),
    };

    let execution = async {
        let default_source = if body.document.is_some() {
            SourceKind::Document
        } else {
            SourceKind::Manual
        };
        let source_type = match body.source_type {
            Some(raw) => SourceKind::from_str(&raw).map_err(|err| {
                ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
            })?,
            None => default_source,
        };

        let document = body
            .document
            .map(|doc| decode_ingest_document(doc, services.max_document_bytes))
            .transpose()?;

        let result = services
            .ingest
            .execute_with_idempotency(
                IngestMemoryInput {
                    content: body.content,
                    document,
                    source_type,
                    source_title: body.source_title,
                    external_ref: body.external_ref,
                    metadata: body.metadata.unwrap_or(Value::Null),
                },
                lease.clone(),
                StatusCode::CREATED.as_u16(),
                |res| serialize_exact_json(&IngestMemoriesHttpResponse::from(res)),
            )
            .await?;

        Ok::<IngestMemoriesHttpResponse, ApiError>(IngestMemoriesHttpResponse::from(&result))
    }
    .await;

    match execution {
        Ok(payload) => Ok((StatusCode::CREATED, Json(payload)).into_response()),
        Err(err) => {
            if let (Some(lease), Some(idem_store)) = (&lease, &services.idempotency) {
                let _ = idem_store.fail_request(lease).await;
            }
            Err(err)
        }
    }
}

/// Retrieves a single authoritative memory record by UUID.
#[utoipa::path(
    get,
    path = "/api/v1/memories/{id}",
    tag = "memories",
    params(
        ("id" = Uuid, Path, description = "Memory record UUID")
    ),
    responses(
        (status = 200, description = "Memory found", body = MemoryDto),
        (status = 400, description = "Invalid UUID", body = ErrorResponse),
        (status = 404, description = "Memory not found", body = ErrorResponse)
    )
)]
pub async fn get_memory(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<MemoryDto>), ApiError> {
    let services = require_memory_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let uuid = parse_uuid_param(&raw_id)?;
    let id_str = uuid.to_string();
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::MemoryRead,
        None,
        "memory",
        Some(&id_str),
    )
    .await?;
    let record = services.get.execute(MemoryId::from_uuid(uuid)).await?;
    Ok((StatusCode::OK, Json(MemoryDto::from(record))))
}

/// Creates a new memory version superseding an existing active memory atomically.
#[utoipa::path(
    post,
    path = "/api/v1/memories/{id}/versions",
    tag = "memories",
    params(
        ("id" = Uuid, Path, description = "Target active memory UUID to supersede"),
        ("Idempotency-Key" = Option<String>, Header, description = "Optional request-level idempotency key")
    ),
    request_body = CreateMemoryVersionHttpRequest,
    responses(
        (status = 201, description = "Old memory superseded and new active version created", body = CreateMemoryVersionHttpResponse),
        (status = 400, description = "Invalid UUID or version input", body = ErrorResponse),
        (status = 404, description = "Target memory not found", body = ErrorResponse),
        (status = 409, description = "Memory already superseded/archived or Idempotency-Key conflict", body = ErrorResponse)
    )
)]
pub async fn create_memory_version(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<CreateMemoryVersionHttpRequest>,
) -> Result<Response, ApiError> {
    let services = require_memory_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let approval_id = extract_approval_id(&headers)?;
    let target_uuid = parse_uuid_param(&raw_id)?;
    let id_str = target_uuid.to_string();
    let requires_approval = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::MemoryVersion,
        approval_id,
        "memory",
        Some(&id_str),
    )
    .await?;

    let endpoint_key = format!("POST /api/v1/memories/{target_uuid}/versions");
    let request_hash = hash_request_payload(&body)?;
    let lease =
        match acquire_idempotency_or_replay(services, &headers, &endpoint_key, &request_hash)
            .await?
        {
            Ok(lease) => lease,
            Err(cached_response) => return Ok(cached_response),
        };

    let execution = execute_create_version(
        &state,
        services,
        caller.as_ref(),
        requires_approval,
        approval_id,
        target_uuid,
        body,
        lease.clone(),
    )
    .await;
    match execution {
        Ok(payload) => Ok((StatusCode::CREATED, Json(payload)).into_response()),
        Err(err) => {
            if let (Some(lease), Some(idem_store)) = (&lease, &services.idempotency) {
                let _ = idem_store.fail_request(lease).await;
            }
            Err(err)
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_create_version(
    state: &AppState,
    services: &MemoryServices,
    caller: Option<&AuthenticatedPrincipal>,
    requires_approval: bool,
    approval_id: Option<ApprovalRequestId>,
    target_uuid: Uuid,
    body: CreateMemoryVersionHttpRequest,
    lease: Option<IdempotencyLease>,
) -> Result<CreateMemoryVersionHttpResponse, ApiError> {
    let raw_mem_type = body.memory_type.clone();
    let memory_type = match body.memory_type {
        Some(raw) if !raw.trim().is_empty() => Some(MemoryType::from_str(&raw).map_err(|err| {
            ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
        })?),
        _ => None,
    };
    let source_type = match body.source_type {
        Some(raw) => SourceKind::from_str(&raw).map_err(|err| {
            ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
        })?,
        None => SourceKind::Manual,
    };
    let payload_for_hash =
        approval_payload_for_version(target_uuid, &body.content, raw_mem_type.as_deref());
    let input = CreateMemoryVersionInput {
        target_memory_id: MemoryId::from_uuid(target_uuid),
        memory_type,
        content: body.content,
        source_type,
        source_title: body.source_title,
        external_ref: body.external_ref,
        importance: body.importance,
        confidence: body.confidence,
        metadata: body.metadata.unwrap_or(Value::Null),
        valid_from: body.valid_from,
        valid_until: body.valid_until,
        old_valid_until: body.old_valid_until,
        supersession_reason: body.supersession_reason,
    };

    if requires_approval {
        let sec = state
            .security_services
            .as_ref()
            .ok_or_else(ApiError::internal)?;
        let caller = caller.ok_or_else(|| {
            ApiError::new(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "authenticated principal required",
            )
        })?;
        let aid = approval_id.ok_or_else(|| {
            ApiError::new(
                StatusCode::PRECONDITION_REQUIRED,
                "approval_required",
                "X-Approval-Id header is required",
            )
        })?;
        let (source, version_input) = prepare_memory_version_inputs(input)?;
        let source_clone = source.clone();
        let deferred = lease.map(|lease| pallavi_application::DeferredVersionIdempotency {
            lease,
            status_code: StatusCode::CREATED.as_u16(),
            format_body: Box::new(move |transition| {
                let res = CreateMemoryVersionResult {
                    source: source_clone,
                    superseded_memory: transition.superseded_memory.clone(),
                    new_version: transition.new_version.clone(),
                    outbox_event_ids: transition.outbox_event_ids.clone(),
                };
                serialize_exact_json(&CreateMemoryVersionHttpResponse::from(&res))
            }),
        });
        let transition = sec
            .use_case
            .create_memory_version_protected(
                caller,
                pallavi_application::ProtectedVersionCommand {
                    target_memory_id: MemoryId::from_uuid(target_uuid),
                    new_source: Some(&source),
                    version_input: &version_input,
                    idempotency: deferred,
                    approval_id: aid,
                    payload_for_hash: &payload_for_hash,
                },
            )
            .await?;
        return Ok(CreateMemoryVersionHttpResponse::from(
            &CreateMemoryVersionResult {
                source,
                superseded_memory: transition.superseded_memory,
                new_version: transition.new_version,
                outbox_event_ids: transition.outbox_event_ids,
            },
        ));
    }

    let result = services
        .create_version
        .execute_with_idempotency(input, lease, StatusCode::CREATED.as_u16(), |res| {
            serialize_exact_json(&CreateMemoryVersionHttpResponse::from(res))
        })
        .await?;

    Ok(CreateMemoryVersionHttpResponse::from(&result))
}

/// Retrieves full chronological version lineage for any memory ID.
#[utoipa::path(
    get,
    path = "/api/v1/memories/{id}/history",
    tag = "memories",
    params(
        ("id" = Uuid, Path, description = "Any memory version UUID in the lineage")
    ),
    responses(
        (status = 200, description = "Full chronological version history", body = MemoryHistoryHttpResponse),
        (status = 400, description = "Invalid UUID", body = ErrorResponse),
        (status = 404, description = "Memory not found", body = ErrorResponse)
    )
)]
pub async fn get_memory_history(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<MemoryHistoryHttpResponse>), ApiError> {
    let services = require_memory_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let uuid = parse_uuid_param(&raw_id)?;
    let id_str = uuid.to_string();
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::MemoryRead,
        None,
        "memory",
        Some(&id_str),
    )
    .await?;
    let history = services
        .get_history
        .execute(MemoryId::from_uuid(uuid))
        .await?;
    let versions: Vec<MemoryDto> = history.versions.iter().map(MemoryDto::from).collect();
    Ok((
        StatusCode::OK,
        Json(MemoryHistoryHttpResponse {
            requested_memory_id: history.requested_memory_id.as_uuid(),
            lineage_id: history.lineage_id.as_uuid(),
            total_versions: versions.len(),
            current_active_memory: history.current_active_memory.as_ref().map(MemoryDto::from),
            versions,
        }),
    ))
}

/// Explicitly archives an active memory, preserving history in PostgreSQL while removing it from active search.
#[utoipa::path(
    post,
    path = "/api/v1/memories/{id}/archive",
    tag = "memories",
    params(
        ("id" = Uuid, Path, description = "Memory record UUID to archive")
    ),
    responses(
        (status = 200, description = "Memory archived and outbox event recorded", body = ArchiveMemoryHttpResponse),
        (status = 400, description = "Invalid UUID", body = ErrorResponse),
        (status = 404, description = "Memory not found", body = ErrorResponse),
        (status = 409, description = "Cannot archive an already superseded memory version", body = ErrorResponse)
    )
)]
pub async fn archive_memory(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<ArchiveMemoryHttpResponse>), ApiError> {
    let services = require_memory_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let approval_id = extract_approval_id(&headers)?;
    let uuid = parse_uuid_param(&raw_id)?;
    let mid = MemoryId::from_uuid(uuid);
    let id_str = uuid.to_string();
    let requires_approval = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::MemoryArchive,
        approval_id,
        "memory",
        Some(&id_str),
    )
    .await?;

    let res = if requires_approval {
        let sec = state
            .security_services
            .as_ref()
            .ok_or_else(ApiError::internal)?;
        let caller = caller.as_ref().ok_or_else(ApiError::internal)?;
        let aid = approval_id.ok_or_else(|| {
            ApiError::new(
                StatusCode::PRECONDITION_REQUIRED,
                "approval_required",
                "X-Approval-Id header is required",
            )
        })?;
        let transition = sec
            .use_case
            .archive_memory_protected(caller, mid, aid)
            .await?
            .ok_or_else(|| {
                ApplicationError::from(DomainError::NotFound {
                    entity: "memory",
                    id: mid.to_string(),
                })
            })?;
        ArchiveMemoryResult {
            memory: transition.archived_memory,
            outbox_event_id: transition.outbox_event_id,
            already_archived: transition.already_archived,
        }
    } else {
        services.archive.execute(mid).await?
    };

    Ok((
        StatusCode::OK,
        Json(ArchiveMemoryHttpResponse {
            memory: MemoryDto::from(&res.memory),
            archived: true,
            already_archived: res.already_archived,
            outbox_event_id: res.outbox_event_id.map(|id| id.as_uuid()),
        }),
    ))
}

/// Lists authoritative memory records newest-first with optional filtering and pagination.
#[utoipa::path(
    get,
    path = "/api/v1/memories",
    tag = "memories",
    params(ListMemoriesParams),
    responses(
        (status = 200, description = "Paginated memories list", body = MemoryListHttpResponse),
        (status = 400, description = "Invalid filter or pagination parameters", body = ErrorResponse)
    )
)]
pub async fn list_memories(
    State(state): State<AppState>,
    Query(params): Query<ListMemoriesParams>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<MemoryListHttpResponse>), ApiError> {
    let services = require_memory_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::MemoryList,
        None,
        "memory",
        None,
    )
    .await?;
    let memory_type = match params.memory_type {
        Some(raw) if !raw.trim().is_empty() => Some(MemoryType::from_str(&raw).map_err(|err| {
            ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
        })?),
        _ => None,
    };

    let lifecycle_status = match params.lifecycle_status {
        Some(raw) if !raw.trim().is_empty() => {
            Some(MemoryLifecycleStatus::from_str(&raw).map_err(|err| {
                ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
            })?)
        }
        _ => None,
    };

    let page = services
        .list
        .execute_filtered(
            memory_type,
            lifecycle_status,
            params.include_historical.unwrap_or(false),
            params.limit,
            params.offset,
        )
        .await?;

    Ok((
        StatusCode::OK,
        Json(MemoryListHttpResponse {
            items: page.items.into_iter().map(MemoryDto::from).collect(),
            total: page.total,
            limit: page.limit,
            offset: page.offset,
        }),
    ))
}

/// Atomically deletes a memory record and writes a `memory.deleted` outbox event.
#[utoipa::path(
    delete,
    path = "/api/v1/memories/{id}",
    tag = "memories",
    params(
        ("id" = Uuid, Path, description = "Memory record UUID")
    ),
    responses(
        (status = 200, description = "Memory deleted and outbox event recorded", body = DeleteMemoryHttpResponse),
        (status = 400, description = "Invalid UUID", body = ErrorResponse),
        (status = 404, description = "Memory not found", body = ErrorResponse)
    )
)]
pub async fn delete_memory(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<DeleteMemoryHttpResponse>), ApiError> {
    let services = require_memory_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let approval_id = extract_approval_id(&headers)?;
    let uuid = parse_uuid_param(&raw_id)?;
    let mid = MemoryId::from_uuid(uuid);
    let id_str = uuid.to_string();
    let requires_approval = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::MemoryDelete,
        approval_id,
        "memory",
        Some(&id_str),
    )
    .await?;

    let event_id = if requires_approval {
        let sec = state
            .security_services
            .as_ref()
            .ok_or_else(ApiError::internal)?;
        let caller = caller.as_ref().ok_or_else(ApiError::internal)?;
        let aid = approval_id.ok_or_else(|| {
            ApiError::new(
                StatusCode::PRECONDITION_REQUIRED,
                "approval_required",
                "X-Approval-Id header is required",
            )
        })?;
        let event = OutboxEvent::memory_deleted(mid, None);
        let deleted = sec
            .use_case
            .delete_memory_protected(caller, mid, aid, &event)
            .await?;
        if !deleted {
            return Err(ApiError::not_found(format!("memory '{mid}' was not found")));
        }
        event.id
    } else {
        services.delete.execute(mid).await?
    };

    let _ = approval_payload_for_id("memory_id", uuid);

    Ok((
        StatusCode::OK,
        Json(DeleteMemoryHttpResponse {
            id: uuid,
            deleted: true,
            outbox_event_id: event_id.as_uuid(),
        }),
    ))
}

/// Reports extraction configuration and availability without exposing credentials.
#[utoipa::path(
    get,
    path = "/api/v1/ingestion/health",
    tag = "ingestion",
    responses(
        (status = 200, description = "Extraction service status", body = IngestionHealthHttpResponse)
    )
)]
pub async fn ingestion_health(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<IngestionHealthHttpResponse>), ApiError> {
    let services = require_memory_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::IndexingRead,
        None,
        "ingestion_health",
        None,
    )
    .await?;
    let report = services.ingestion_health.execute().await;
    Ok((
        StatusCode::OK,
        Json(IngestionHealthHttpResponse {
            configured: report.configured,
            available: report.available,
            status: report.status,
            provider: report.provider,
            model: report.model,
            prompt_version: report.prompt_version,
            detail: report.detail,
        }),
    ))
}
