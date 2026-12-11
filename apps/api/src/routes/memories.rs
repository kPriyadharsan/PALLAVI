use std::str::FromStr;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use chrono::{DateTime, Utc};
use sallavi_application::{
    CreateManualMemoryInput, IdempotencyBeginOutcome, IngestDocumentInput, IngestMemoryInput,
};
use sallavi_domain::{
    MemoryId, MemoryRecord, MemoryType, SourceKind, max_base64_chars_for_bytes, sha256_hex,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use utoipa::{IntoParams, ToSchema};
use uuid::Uuid;

use crate::error::{ApiError, ErrorResponse};
use crate::state::{AppState, MemoryServices};

const IDEMPOTENCY_KEY_HEADER: &str = "idempotency-key";

/// Serialized authoritative memory record returned by SALLAVI HTTP endpoints.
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
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl From<MemoryRecord> for MemoryDto {
    fn from(record: MemoryRecord) -> Self {
        Self {
            id: record.id.as_uuid(),
            memory_type: record.memory_type.as_str().to_owned(),
            content: record.content.as_str().to_owned(),
            source: record.source,
            source_id: record.source_id.map(|id| id.as_uuid()),
            importance: record.importance.value(),
            confidence: record.confidence.value(),
            metadata: record.metadata,
            created_at: record.created_at,
            updated_at: record.updated_at,
        }
    }
}

/// Request payload for `POST /api/v1/memories` (manual creation without AI extraction).
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct CreateMemoryHttpRequest {
    #[schema(example = "preference")]
    pub memory_type: String,
    #[schema(example = "User prefers Rust Edition 2024 for SALLAVI core services.")]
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
    #[schema(example = "I am learning Rust and want to use it as a major technology in SALLAVI.")]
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

fn parse_uuid_param(raw: &str) -> Result<Uuid, ApiError> {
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

fn hash_request_payload<T: Serialize>(payload: &T) -> Result<String, ApiError> {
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
    let idempotency_key = extract_idempotency_key(&headers)?;
    let request_hash = hash_request_payload(&body)?;

    if let (Some(key), Some(idem_store)) = (&idempotency_key, &services.idempotency)
        && let IdempotencyBeginOutcome::Completed {
            status_code,
            response_body,
        } = idem_store
            .begin_request("POST /api/v1/memories", key, &request_hash)
            .await?
    {
        let status = StatusCode::from_u16(status_code).unwrap_or(StatusCode::CREATED);
        return Ok((status, Json(response_body)).into_response());
    }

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
            .execute(CreateManualMemoryInput {
                memory_type,
                content: body.content,
                source_type,
                source_title: body.source_title,
                external_ref: body.external_ref,
                importance: body.importance,
                confidence: body.confidence,
                metadata: body.metadata.unwrap_or(Value::Null),
            })
            .await?;

        Ok::<CreateMemoryHttpResponse, ApiError>(CreateMemoryHttpResponse {
            memory: MemoryDto::from(result.memory),
            source_id: result.source.id.as_uuid(),
            outbox_event_id: result.outbox_event_id.as_uuid(),
        })
    }
    .await;

    match execution {
        Ok(payload) => {
            if let (Some(key), Some(idem_store)) = (&idempotency_key, &services.idempotency) {
                let json_text =
                    serde_json::to_string(&payload).map_err(|_| ApiError::internal())?;
                let json_val: Value =
                    serde_json::from_str(&json_text).map_err(|_| ApiError::internal())?;
                idem_store
                    .complete_request(
                        "POST /api/v1/memories",
                        key,
                        StatusCode::CREATED.as_u16(),
                        &json_val,
                    )
                    .await?;
            }
            Ok((StatusCode::CREATED, Json(payload)).into_response())
        }
        Err(err) => {
            if let (Some(key), Some(idem_store)) = (&idempotency_key, &services.idempotency) {
                let _ = idem_store.fail_request("POST /api/v1/memories", key).await;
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
    let idempotency_key = extract_idempotency_key(&headers)?;
    let request_hash = hash_request_payload(&body)?;

    if let (Some(key), Some(idem_store)) = (&idempotency_key, &services.idempotency)
        && let IdempotencyBeginOutcome::Completed {
            status_code,
            response_body,
        } = idem_store
            .begin_request("POST /api/v1/memories/ingest", key, &request_hash)
            .await?
    {
        let status = StatusCode::from_u16(status_code).unwrap_or(StatusCode::CREATED);
        return Ok((status, Json(response_body)).into_response());
    }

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
            .execute(IngestMemoryInput {
                content: body.content,
                document,
                source_type,
                source_title: body.source_title,
                external_ref: body.external_ref,
                metadata: body.metadata.unwrap_or(Value::Null),
            })
            .await?;

        Ok::<IngestMemoriesHttpResponse, ApiError>(IngestMemoriesHttpResponse {
            source_id: result.source.id.as_uuid(),
            source_type: result.source.kind.as_str().to_owned(),
            source_title: result.source.title,
            extraction_provider: result.extraction_provider,
            extraction_model: result.extraction_model,
            prompt_version: result.prompt_version,
            duplicates_removed: result.duplicates_removed,
            memories: result.memories.into_iter().map(MemoryDto::from).collect(),
            outbox_event_ids: result
                .outbox_event_ids
                .into_iter()
                .map(|id| id.as_uuid())
                .collect(),
        })
    }
    .await;

    match execution {
        Ok(payload) => {
            if let (Some(key), Some(idem_store)) = (&idempotency_key, &services.idempotency) {
                let json_text =
                    serde_json::to_string(&payload).map_err(|_| ApiError::internal())?;
                let json_val: Value =
                    serde_json::from_str(&json_text).map_err(|_| ApiError::internal())?;
                idem_store
                    .complete_request(
                        "POST /api/v1/memories/ingest",
                        key,
                        StatusCode::CREATED.as_u16(),
                        &json_val,
                    )
                    .await?;
            }
            Ok((StatusCode::CREATED, Json(payload)).into_response())
        }
        Err(err) => {
            if let (Some(key), Some(idem_store)) = (&idempotency_key, &services.idempotency) {
                let _ = idem_store
                    .fail_request("POST /api/v1/memories/ingest", key)
                    .await;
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
) -> Result<(StatusCode, Json<MemoryDto>), ApiError> {
    let services = require_memory_services(&state)?;
    let uuid = parse_uuid_param(&raw_id)?;
    let record = services.get.execute(MemoryId::from_uuid(uuid)).await?;
    Ok((StatusCode::OK, Json(MemoryDto::from(record))))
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
) -> Result<(StatusCode, Json<MemoryListHttpResponse>), ApiError> {
    let services = require_memory_services(&state)?;
    let memory_type = match params.memory_type {
        Some(raw) if !raw.trim().is_empty() => Some(MemoryType::from_str(&raw).map_err(|err| {
            ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
        })?),
        _ => None,
    };

    let page = services
        .list
        .execute(memory_type, params.limit, params.offset)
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
) -> Result<(StatusCode, Json<DeleteMemoryHttpResponse>), ApiError> {
    let services = require_memory_services(&state)?;
    let uuid = parse_uuid_param(&raw_id)?;
    let event_id = services.delete.execute(MemoryId::from_uuid(uuid)).await?;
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
) -> Result<(StatusCode, Json<IngestionHealthHttpResponse>), ApiError> {
    let services = require_memory_services(&state)?;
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
