use std::str::FromStr;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use pallavi_application::{ReindexMode, SearchMemoriesInput};
use pallavi_domain::MemoryType;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

use crate::error::{ApiError, ErrorResponse};
use crate::routes::memories::MemoryDto;
use crate::state::{AppState, SemanticServices};

/// Request payload for `POST /api/v1/memories/search`.
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct SearchMemoriesHttpRequest {
    #[schema(example = "What technologies am I using for my personal AI memory system?")]
    pub query: String,
    #[schema(example = 10)]
    pub limit: Option<u32>,
    #[schema(example = "preference")]
    pub memory_type: Option<String>,
    #[schema(example = "manual")]
    pub source: Option<String>,
    pub tags: Option<Vec<String>>,
}

/// Ranked memory hit returned by hybrid semantic search.
#[derive(Debug, Serialize, ToSchema)]
pub struct SearchHitHttpDto {
    pub rank: usize,
    pub rrf_score: f64,
    pub dense_rank: Option<usize>,
    pub dense_score: Option<f32>,
    pub sparse_rank: Option<usize>,
    pub sparse_score: Option<f32>,
    pub memory: MemoryDto,
}

/// Response payload returned by `POST /api/v1/memories/search`.
#[derive(Debug, Serialize, ToSchema)]
pub struct SearchMemoriesHttpResponse {
    pub query: String,
    pub retrieval_method: String,
    pub collection: String,
    pub latency_ms: u64,
    pub total_candidates: usize,
    pub results: Vec<SearchHitHttpDto>,
}

/// Request payload for `POST /api/v1/memories/reindex`.
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct ReindexMemoriesHttpRequest {
    #[schema(example = "missing_only")]
    pub mode: Option<String>,
    #[schema(example = true)]
    pub reprocess_failed_outbox: Option<bool>,
}

/// Summary returned after explicit PostgreSQL -> Qdrant reindexing.
#[derive(Debug, Serialize, ToSchema)]
pub struct ReindexMemoriesHttpResponse {
    pub collection: String,
    pub mode: String,
    pub scanned_memories: usize,
    pub missing_found: usize,
    pub indexed: usize,
    pub failed: usize,
    pub requeued_outbox_events: u64,
}

/// Non-secret embedding worker status snapshot.
#[derive(Debug, Serialize, ToSchema)]
pub struct EmbeddingHealthDto {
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

/// Qdrant collection inspection summary.
#[derive(Debug, Serialize, ToSchema)]
pub struct VectorIndexStatusDto {
    pub collection_name: String,
    pub exists: bool,
    pub points_count: Option<u64>,
    pub detail: String,
}

/// Transactional outbox queue depth counters.
#[derive(Debug, Serialize, ToSchema)]
pub struct OutboxStatsDto {
    pub pending: u64,
    pub processing: u64,
    pub processed: u64,
    pub failed: u64,
    pub dead_letter: u64,
}

/// Combined health report for embeddings, Qdrant index, and outbox processing.
#[derive(Debug, Serialize, ToSchema)]
pub struct IndexingHealthHttpResponse {
    pub operational: bool,
    pub status: String,
    pub detail: String,
    pub embeddings: EmbeddingHealthDto,
    pub vector_index: VectorIndexStatusDto,
    pub outbox: OutboxStatsDto,
    pub outbox_degraded: bool,
}

fn require_semantic_services(state: &AppState) -> Result<&SemanticServices, ApiError> {
    state.semantic_services.as_ref().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "semantic_services_unavailable",
            "semantic search and indexing services are not configured",
        )
    })
}

/// Performs hybrid semantic retrieval (BGE-M3 dense + sparse, Qdrant, RRF, PostgreSQL hydration).
#[utoipa::path(
    post,
    path = "/api/v1/memories/search",
    tag = "memories",
    request_body = SearchMemoriesHttpRequest,
    responses(
        (status = 200, description = "Ranked semantic search results", body = SearchMemoriesHttpResponse),
        (status = 400, description = "Invalid search query or filter", body = ErrorResponse),
        (status = 502, description = "Embedding worker error", body = ErrorResponse),
        (status = 503, description = "Vector store or database unavailable", body = ErrorResponse)
    )
)]
pub async fn search_memories(
    State(state): State<AppState>,
    Json(body): Json<SearchMemoriesHttpRequest>,
) -> Result<(StatusCode, Json<SearchMemoriesHttpResponse>), ApiError> {
    let services = require_semantic_services(&state)?;

    let memory_type = match body.memory_type {
        Some(raw) if !raw.trim().is_empty() => Some(MemoryType::from_str(&raw).map_err(|err| {
            ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
        })?),
        _ => None,
    };

    let result = services
        .search
        .execute(SearchMemoriesInput {
            query: body.query,
            limit: body.limit.unwrap_or(10),
            memory_type,
            source: body.source,
            tags: body.tags.unwrap_or_default(),
        })
        .await?;

    let results = result
        .results
        .into_iter()
        .map(|hit| SearchHitHttpDto {
            rank: hit.rank,
            rrf_score: hit.rrf_score,
            dense_rank: hit.dense_rank,
            dense_score: hit.dense_score,
            sparse_rank: hit.sparse_rank,
            sparse_score: hit.sparse_score,
            memory: MemoryDto::from(&hit.memory),
        })
        .collect();

    Ok((
        StatusCode::OK,
        Json(SearchMemoriesHttpResponse {
            query: result.query,
            retrieval_method: result.retrieval_method,
            collection: result.collection,
            latency_ms: result.latency_ms,
            total_candidates: result.total_candidates,
            results,
        }),
    ))
}

/// Rebuilds or catches up Qdrant vectors from authoritative PostgreSQL memory records.
#[utoipa::path(
    post,
    path = "/api/v1/memories/reindex",
    tag = "indexing",
    request_body = ReindexMemoriesHttpRequest,
    responses(
        (status = 200, description = "Reindex run completed", body = ReindexMemoriesHttpResponse),
        (status = 400, description = "Invalid reindex mode", body = ErrorResponse),
        (status = 502, description = "Embedding worker unavailable or failed", body = ErrorResponse),
        (status = 503, description = "Vector store or database unavailable", body = ErrorResponse)
    )
)]
pub async fn reindex_memories(
    State(state): State<AppState>,
    Json(body): Json<ReindexMemoriesHttpRequest>,
) -> Result<(StatusCode, Json<ReindexMemoriesHttpResponse>), ApiError> {
    let services = require_semantic_services(&state)?;

    let mode = match body
        .mode
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None | Some("missing_only") => ReindexMode::MissingOnly,
        Some("full") => ReindexMode::Full,
        Some(other) => {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "validation_error",
                format!("unsupported reindex mode '{other}'; expected 'missing_only' or 'full'"),
            ));
        }
    };

    let report = services
        .reindex
        .execute(mode, body.reprocess_failed_outbox.unwrap_or(true))
        .await?;

    let mode_label = match report.mode {
        ReindexMode::MissingOnly => "missing_only",
        ReindexMode::Full => "full",
    };

    Ok((
        StatusCode::OK,
        Json(ReindexMemoriesHttpResponse {
            collection: report.collection,
            mode: mode_label.to_owned(),
            scanned_memories: report.scanned_memories,
            missing_found: report.missing_found,
            indexed: report.indexed,
            failed: report.failed,
            requeued_outbox_events: report.requeued_outbox_events,
        }),
    ))
}

/// Reports embedding model readiness, Qdrant collection state, and outbox processing health.
#[utoipa::path(
    get,
    path = "/api/v1/indexing/health",
    tag = "indexing",
    responses(
        (status = 200, description = "Semantic indexing and embedding health", body = IndexingHealthHttpResponse)
    )
)]
pub async fn indexing_health(
    State(state): State<AppState>,
) -> Result<(StatusCode, Json<IndexingHealthHttpResponse>), ApiError> {
    let services = require_semantic_services(&state)?;
    let report = services.indexing_health.execute().await;

    Ok((
        StatusCode::OK,
        Json(IndexingHealthHttpResponse {
            operational: report.operational,
            status: report.status,
            detail: report.detail,
            embeddings: EmbeddingHealthDto {
                configured: report.embeddings.configured,
                available: report.embeddings.available,
                status: report.embeddings.status,
                provider: report.embeddings.provider,
                model: report.embeddings.model,
                device: report.embeddings.device,
                dimension: report.embeddings.dimension,
                model_path: report.embeddings.model_path,
                detail: report.embeddings.detail,
            },
            vector_index: VectorIndexStatusDto {
                collection_name: report.vector_index.collection_name,
                exists: report.vector_index.exists,
                points_count: report.vector_index.points_count,
                detail: report.vector_index.detail,
            },
            outbox: OutboxStatsDto {
                pending: report.outbox.pending,
                processing: report.outbox.processing,
                processed: report.outbox.processed,
                failed: report.outbox.failed,
                dead_letter: report.outbox.dead_letter,
            },
            outbox_degraded: report.outbox_degraded,
        }),
    ))
}
