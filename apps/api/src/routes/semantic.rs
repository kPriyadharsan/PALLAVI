use std::str::FromStr;

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use chrono::{DateTime, Utc};
use pallavi_application::{
    AnalyzeMemoryInput, AssembleContextInput, ReindexMode, SearchMemoriesInput, TokenCountMethod,
};
use pallavi_domain::{MemoryType, PolicyAction, ReviewActor};
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use uuid::Uuid;

use crate::auth::{enforce_policy, resolve_caller_if_enabled, resolve_review_actor};
use crate::error::{ApiError, ErrorResponse};
use crate::routes::memories::MemoryDto;
use crate::routes::reviews::MemoryReviewDto;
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
    #[schema(example = true)]
    pub enable_reranking: Option<bool>,
    pub include_historical: Option<bool>,
    pub as_of: Option<DateTime<Utc>>,
}

/// Ranked memory hit returned by hybrid semantic search.
#[derive(Debug, Serialize, ToSchema)]
pub struct SearchHitHttpDto {
    pub rank: usize,
    pub rrf_rank: usize,
    pub rrf_score: f64,
    pub rerank_score: Option<f32>,
    pub dense_rank: Option<usize>,
    pub dense_score: Option<f32>,
    pub sparse_rank: Option<usize>,
    pub sparse_score: Option<f32>,
    pub historical: bool,
    pub memory: MemoryDto,
}

/// Response payload returned by `POST /api/v1/memories/search`.
#[derive(Debug, Serialize, ToSchema)]
pub struct SearchMemoriesHttpResponse {
    pub query: String,
    pub retrieval_method: String,
    pub ranking_source: String,
    pub fallback_reason: Option<String>,
    pub rerank_model: Option<String>,
    pub rerank_model_revision: Option<String>,
    pub collection: String,
    pub latency_ms: u64,
    pub total_candidates: usize,
    pub results: Vec<SearchHitHttpDto>,
}

/// Request payload for `POST /api/v1/memories/context`.
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct AssembleContextHttpRequest {
    #[schema(example = "Which technologies are used in my personal AI project?")]
    pub query: String,
    #[schema(example = 10)]
    pub max_memories: Option<u32>,
    #[schema(example = 2500)]
    pub token_budget: Option<usize>,
    #[schema(example = "fact")]
    pub memory_type: Option<String>,
    #[schema(example = "manual")]
    pub source: Option<String>,
    pub tags: Option<Vec<String>>,
    #[schema(example = true)]
    pub enable_reranking: Option<bool>,
    pub include_historical: Option<bool>,
    pub as_of: Option<DateTime<Utc>>,
}

/// Selected memory with full relevance, importance, recency, and provenance metadata.
#[derive(Debug, Serialize, ToSchema)]
pub struct SelectedContextMemoryHttpDto {
    pub rrf_rank: usize,
    pub rrf_score: f64,
    pub rerank_score: Option<f32>,
    pub relevance_score: f64,
    pub importance_score: f64,
    pub recency_score: f64,
    pub confidence_score: f64,
    pub priority_score: f64,
    pub tokens_used: usize,
    pub historical: bool,
    pub memory: MemoryDto,
}

/// Candidate retrieved by semantic search but excluded from assembled context.
#[derive(Debug, Serialize, ToSchema)]
pub struct ExcludedContextCandidateHttpDto {
    pub memory_id: String,
    pub priority_score: f64,
    pub relevance_score: f64,
    pub tokens_needed: usize,
    pub reason: String,
}

/// Non-destructive overlap notice surfaced as metadata without altering stored memories.
#[derive(Debug, Serialize, ToSchema)]
pub struct DuplicateOverlapSuggestionHttpDto {
    pub memory_id: String,
    pub overlaps_with_memory_id: String,
    pub similarity: f64,
    pub reason: String,
}

/// Token-budget-aware assembled context returned by `POST /api/v1/memories/context`.
#[derive(Debug, Serialize, ToSchema)]
pub struct AssembleContextHttpResponse {
    pub query: String,
    pub assembled_context: String,
    pub selected_memories: Vec<SelectedContextMemoryHttpDto>,
    pub selected_memory_ids: Vec<String>,
    pub excluded_candidates: Vec<ExcludedContextCandidateHttpDto>,
    pub overlap_suggestions: Vec<DuplicateOverlapSuggestionHttpDto>,
    pub token_count: usize,
    pub token_count_method: String,
    pub tokenizer_name: String,
    pub configured_token_budget: usize,
    pub reserved_system_tokens: usize,
    pub reserved_query_tokens: usize,
    pub available_memory_budget: usize,
    pub remaining_token_budget: usize,
    pub retrieval_method: String,
    pub ranking_source: String,
    pub fallback_reason: Option<String>,
    pub rerank_model: Option<String>,
    pub rerank_model_revision: Option<String>,
    pub scoring_formula: String,
    pub latency_ms: u64,
}

/// Request payload for `POST /api/v1/memories/analyze`.
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct AnalyzeMemoryHttpRequest {
    #[schema(example = "00000000-0000-0000-0000-000000000001")]
    pub memory_id: Uuid,
    #[schema(example = 10)]
    pub candidate_limit: Option<u32>,
    #[schema(example = true)]
    pub include_historical: Option<bool>,
    #[schema(example = false)]
    pub enable_reranking: Option<bool>,
    #[schema(example = false)]
    pub persist_reviews: Option<bool>,
    pub reviewer_label: Option<String>,
}

/// Retrieval scores associated with an analyzed candidate memory.
#[derive(Debug, Serialize, ToSchema)]
pub struct PairRetrievalSignalsHttpDto {
    pub rrf_score: Option<f64>,
    pub dense_score: Option<f32>,
    pub sparse_score: Option<f32>,
    pub rerank_score: Option<f32>,
    pub retrieved_via_historical_store: bool,
}

/// Auditable evidence entry supporting a duplicate or potential-conflict classification.
#[derive(Debug, Serialize, ToSchema)]
pub struct AnalysisEvidenceHttpDto {
    pub kind: String,
    pub summary: String,
    pub score: Option<f64>,
    pub details: serde_json::Value,
}

/// Comparison result between the target memory and a single retrieved candidate.
#[derive(Debug, Serialize, ToSchema)]
pub struct MemoryPairAnalysisHttpDto {
    pub candidate_memory_id: Uuid,
    pub candidate_lifecycle_status: String,
    pub candidate_lineage_id: Uuid,
    pub candidate_version: i32,
    pub candidate_memory_type: String,
    pub candidate_source: String,
    pub candidate_recorded_at: DateTime<Utc>,
    pub candidate_valid_from: Option<DateTime<Utc>>,
    pub candidate_valid_until: Option<DateTime<Utc>>,
    pub candidate_content_preview: String,
    pub classification: String,
    pub confidence: String,
    pub reason: String,
    pub temporal_relationship: String,
    pub recommended_action: String,
    pub retrieval_signals: PairRetrievalSignalsHttpDto,
    pub lexical_similarity: f64,
    pub shared_entities: Vec<String>,
    pub shared_tags: Vec<String>,
    pub evidence: Vec<AnalysisEvidenceHttpDto>,
}

/// Aggregated classification counts returned by `POST /api/v1/memories/analyze`.
#[derive(Debug, Serialize, ToSchema)]
pub struct AnalysisClassificationSummaryHttpDto {
    pub exact_duplicates: usize,
    pub semantic_duplicates: usize,
    pub potential_duplicates: usize,
    pub potential_conflicts: usize,
    pub historical_changes: usize,
    pub related_information: usize,
    pub insufficient_evidence: usize,
    pub unrelated: usize,
}

/// Summary of one review record created or deduplicated during `analyze` persistence.
#[derive(Debug, Serialize, ToSchema)]
pub struct PersistedReviewSummaryHttpDto {
    pub disposition: String,
    pub persisted: bool,
    pub review: MemoryReviewDto,
}

/// Duplicate, conflict, and temporal comparison response (with optional persisted review references).
#[derive(Debug, Serialize, ToSchema)]
pub struct AnalyzeMemoryHttpResponse {
    pub memory_id: Uuid,
    pub target_lifecycle_status: String,
    pub target_lineage_id: Uuid,
    pub target_version: i32,
    pub target_memory_type: String,
    pub include_historical: bool,
    pub candidate_limit: u32,
    pub retrieval_method: String,
    pub ranking_source: String,
    pub fallback_reason: Option<String>,
    pub rerank_model: Option<String>,
    pub rerank_model_revision: Option<String>,
    pub collection: String,
    pub latency_ms: u64,
    pub total_candidates_evaluated: usize,
    pub review_only: bool,
    pub summary: AnalysisClassificationSummaryHttpDto,
    pub analysis: Vec<MemoryPairAnalysisHttpDto>,
    pub persisted_reviews: Vec<PersistedReviewSummaryHttpDto>,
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

/// Non-secret optional cross-encoder reranker worker status snapshot.
#[derive(Debug, Serialize, ToSchema)]
pub struct RerankHealthDto {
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

/// Combined health report for embeddings, reranker, Qdrant index, and outbox processing.
#[derive(Debug, Serialize, ToSchema)]
#[allow(clippy::struct_excessive_bools)]
pub struct IndexingHealthHttpResponse {
    pub operational: bool,
    pub status: String,
    pub detail: String,
    pub context_assembly_operational: bool,
    pub rrf_fallback_active: bool,
    pub embeddings: EmbeddingHealthDto,
    pub reranker: Option<RerankHealthDto>,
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
    headers: HeaderMap,
    Json(body): Json<SearchMemoriesHttpRequest>,
) -> Result<(StatusCode, Json<SearchMemoriesHttpResponse>), ApiError> {
    let services = require_semantic_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::MemorySearch,
        None,
        "memory_search",
        None,
    )
    .await?;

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
            enable_reranking: body.enable_reranking,
            include_historical: body.include_historical.unwrap_or(false),
            as_of: body.as_of,
        })
        .await?;

    let results = result
        .results
        .into_iter()
        .map(|hit| SearchHitHttpDto {
            rank: hit.rank,
            rrf_rank: hit.rrf_rank,
            rrf_score: hit.rrf_score,
            rerank_score: hit.rerank_score,
            dense_rank: hit.dense_rank,
            dense_score: hit.dense_score,
            sparse_rank: hit.sparse_rank,
            sparse_score: hit.sparse_score,
            historical: hit.historical,
            memory: MemoryDto::from(&hit.memory),
        })
        .collect();

    Ok((
        StatusCode::OK,
        Json(SearchMemoriesHttpResponse {
            query: result.query,
            retrieval_method: result.retrieval_method,
            ranking_source: result.ranking_source,
            fallback_reason: result.fallback_reason,
            rerank_model: result.rerank_model,
            rerank_model_revision: result.rerank_model_revision,
            collection: result.collection,
            latency_ms: result.latency_ms,
            total_candidates: result.total_candidates,
            results,
        }),
    ))
}

/// Assembles prioritized, provenance-preserving, token-budgeted memory context.
#[utoipa::path(
    post,
    path = "/api/v1/memories/context",
    tag = "memories",
    request_body = AssembleContextHttpRequest,
    responses(
        (status = 200, description = "Token-budget-aware assembled memory context", body = AssembleContextHttpResponse),
        (status = 400, description = "Invalid context query, budget, or filter", body = ErrorResponse),
        (status = 502, description = "Embedding worker error", body = ErrorResponse),
        (status = 503, description = "Vector store or database unavailable", body = ErrorResponse)
    )
)]
pub async fn assemble_context(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<AssembleContextHttpRequest>,
) -> Result<(StatusCode, Json<AssembleContextHttpResponse>), ApiError> {
    let services = require_semantic_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::ContextAssemble,
        None,
        "context",
        None,
    )
    .await?;

    let memory_type = match body.memory_type {
        Some(raw) if !raw.trim().is_empty() => Some(MemoryType::from_str(&raw).map_err(|err| {
            ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
        })?),
        _ => None,
    };

    let result = services
        .context
        .execute(AssembleContextInput {
            query: body.query,
            max_memories: body.max_memories,
            token_budget: body.token_budget,
            memory_type,
            source: body.source,
            tags: body.tags.unwrap_or_default(),
            enable_reranking: body.enable_reranking,
            include_historical: body.include_historical.unwrap_or(false),
            as_of: body.as_of,
        })
        .await?;

    Ok((StatusCode::OK, Json(build_context_response(result))))
}

fn build_context_response(
    result: pallavi_application::AssembleContextResult,
) -> AssembleContextHttpResponse {
    let selected_memory_ids: Vec<String> = result
        .selected_memories
        .iter()
        .map(|s| s.memory.id.as_uuid().to_string())
        .collect();
    let selected_memories = result
        .selected_memories
        .into_iter()
        .map(|s| SelectedContextMemoryHttpDto {
            rrf_rank: s.rrf_rank,
            rrf_score: s.rrf_score,
            rerank_score: s.rerank_score,
            relevance_score: s.breakdown.relevance_score,
            importance_score: s.breakdown.importance_score,
            recency_score: s.breakdown.recency_score,
            confidence_score: s.breakdown.confidence_score,
            priority_score: s.breakdown.priority_score,
            tokens_used: s.tokens_used,
            historical: s.memory.is_historical(),
            memory: MemoryDto::from(&s.memory),
        })
        .collect();
    let excluded_candidates = result
        .excluded_candidates
        .into_iter()
        .map(|e| ExcludedContextCandidateHttpDto {
            memory_id: e.memory_id.as_uuid().to_string(),
            priority_score: e.priority_score,
            relevance_score: e.relevance_score,
            tokens_needed: e.tokens_needed,
            reason: e.reason,
        })
        .collect();
    let overlap_suggestions = result
        .overlap_suggestions
        .into_iter()
        .map(|o| DuplicateOverlapSuggestionHttpDto {
            memory_id: o.memory_id.as_uuid().to_string(),
            overlaps_with_memory_id: o.overlaps_with_memory_id.as_uuid().to_string(),
            similarity: o.similarity,
            reason: o.reason,
        })
        .collect();
    let token_count_method = match result.token_count_method {
        TokenCountMethod::Exact => "exact",
        TokenCountMethod::Estimated => "estimated",
    };

    AssembleContextHttpResponse {
        query: result.query,
        assembled_context: result.assembled_context,
        selected_memories,
        selected_memory_ids,
        excluded_candidates,
        overlap_suggestions,
        token_count: result.token_count,
        token_count_method: token_count_method.to_owned(),
        tokenizer_name: result.tokenizer_name,
        configured_token_budget: result.configured_token_budget,
        reserved_system_tokens: result.reserved_system_tokens,
        reserved_query_tokens: result.reserved_query_tokens,
        available_memory_budget: result.available_memory_budget,
        remaining_token_budget: result.remaining_token_budget,
        retrieval_method: result.retrieval_method,
        ranking_source: result.ranking_source,
        fallback_reason: result.fallback_reason,
        rerank_model: result.rerank_model,
        rerank_model_revision: result.rerank_model_revision,
        scoring_formula: result.scoring_formula,
        latency_ms: result.latency_ms,
    }
}

/// Non-destructive duplicate, overlap, and potential-conflict analysis for a stored memory.
#[utoipa::path(
    post,
    path = "/api/v1/memories/analyze",
    tag = "memories",
    request_body = AnalyzeMemoryHttpRequest,
    responses(
        (status = 200, description = "Read-only duplicate and conflict analysis completed", body = AnalyzeMemoryHttpResponse),
        (status = 400, description = "Invalid analysis request", body = ErrorResponse),
        (status = 404, description = "Target memory not found", body = ErrorResponse),
        (status = 502, description = "Embedding worker unavailable or failed", body = ErrorResponse),
        (status = 503, description = "Semantic retrieval dependencies unavailable", body = ErrorResponse)
    )
)]
pub async fn analyze_memory(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<AnalyzeMemoryHttpRequest>,
) -> Result<(StatusCode, Json<AnalyzeMemoryHttpResponse>), ApiError> {
    let services = require_semantic_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let mid_str = body.memory_id.to_string();
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::MemoryAnalyze,
        None,
        "memory",
        Some(&mid_str),
    )
    .await?;
    let persist_reviews = body.persist_reviews.unwrap_or(false);
    let actor = if persist_reviews {
        let _ = enforce_policy(
            &state,
            caller.as_ref(),
            PolicyAction::ReviewRescan,
            None,
            "review",
            Some(&mid_str),
        )
        .await?;
        Some(resolve_review_actor(
            caller.as_ref(),
            body.reviewer_label.as_deref(),
        )?)
    } else {
        None
    };

    let result = services
        .analyze
        .execute(AnalyzeMemoryInput {
            memory_id: pallavi_domain::MemoryId::from_uuid(body.memory_id),
            candidate_limit: body.candidate_limit.unwrap_or(10),
            include_historical: body.include_historical.unwrap_or(false),
            enable_reranking: body.enable_reranking.unwrap_or(false),
        })
        .await?;

    let persisted_reviews = persist_analysis_reviews_if_requested(&state, actor, &result).await?;
    let analysis = map_pair_analyses(result.analysis);

    Ok((
        StatusCode::OK,
        Json(AnalyzeMemoryHttpResponse {
            memory_id: result.memory_id.as_uuid(),
            target_lifecycle_status: result.target_lifecycle_status.as_str().to_owned(),
            target_lineage_id: result.target_lineage_id.as_uuid(),
            target_version: result.target_version,
            target_memory_type: result.target_memory_type.as_str().to_owned(),
            include_historical: result.include_historical,
            candidate_limit: result.candidate_limit,
            retrieval_method: result.retrieval_method,
            ranking_source: result.ranking_source,
            fallback_reason: result.fallback_reason,
            rerank_model: result.rerank_model,
            rerank_model_revision: result.rerank_model_revision,
            collection: result.collection,
            latency_ms: result.latency_ms,
            total_candidates_evaluated: result.total_candidates_evaluated,
            review_only: true,
            summary: AnalysisClassificationSummaryHttpDto {
                exact_duplicates: result.summary.exact_duplicates,
                semantic_duplicates: result.summary.semantic_duplicates,
                potential_duplicates: result.summary.potential_duplicates,
                potential_conflicts: result.summary.potential_conflicts,
                historical_changes: result.summary.historical_changes,
                related_information: result.summary.related_information,
                insufficient_evidence: result.summary.insufficient_evidence,
                unrelated: result.summary.unrelated,
            },
            analysis,
            persisted_reviews,
        }),
    ))
}

async fn persist_analysis_reviews_if_requested(
    state: &AppState,
    actor: Option<ReviewActor>,
    result: &pallavi_application::AnalyzeMemoryResult,
) -> Result<Vec<PersistedReviewSummaryHttpDto>, ApiError> {
    let Some(actor) = actor else {
        return Ok(Vec::new());
    };
    let review_services = state
        .review_services
        .as_ref()
        .ok_or_else(ApiError::internal)?;
    let outcomes = review_services
        .manager
        .persist_analysis_pairs(result.memory_id, &result.analysis, actor)
        .await?;
    Ok(outcomes
        .into_iter()
        .map(|o| {
            let (disposition, persisted) = match o.disposition {
                pallavi_application::CreateMemoryReviewDisposition::Created => ("created", true),
                pallavi_application::CreateMemoryReviewDisposition::ExistingPending => {
                    ("existing_pending", false)
                }
                pallavi_application::CreateMemoryReviewDisposition::SuppressedByDismissal => {
                    ("suppressed_by_dismissal", false)
                }
            };
            PersistedReviewSummaryHttpDto {
                disposition: disposition.to_owned(),
                persisted,
                review: MemoryReviewDto::from(&o.review),
            }
        })
        .collect())
}

fn map_pair_analyses(
    items: Vec<pallavi_domain::MemoryPairAnalysis>,
) -> Vec<MemoryPairAnalysisHttpDto> {
    items
        .into_iter()
        .map(|item| MemoryPairAnalysisHttpDto {
            candidate_memory_id: item.candidate_memory_id.as_uuid(),
            candidate_lifecycle_status: item.candidate_lifecycle_status.as_str().to_owned(),
            candidate_lineage_id: item.candidate_lineage_id.as_uuid(),
            candidate_version: item.candidate_version,
            candidate_memory_type: item.candidate_memory_type.as_str().to_owned(),
            candidate_source: item.candidate_source,
            candidate_recorded_at: item.candidate_recorded_at,
            candidate_valid_from: item.candidate_valid_from,
            candidate_valid_until: item.candidate_valid_until,
            candidate_content_preview: item.candidate_content_preview,
            classification: item.classification.as_str().to_owned(),
            confidence: item.confidence.as_str().to_owned(),
            reason: item.reason,
            temporal_relationship: item.temporal_relationship.as_str().to_owned(),
            recommended_action: item.recommended_action.as_str().to_owned(),
            retrieval_signals: PairRetrievalSignalsHttpDto {
                rrf_score: item.retrieval_signals.rrf_score,
                dense_score: item.retrieval_signals.dense_score,
                sparse_score: item.retrieval_signals.sparse_score,
                rerank_score: item.retrieval_signals.rerank_score,
                retrieved_via_historical_store: item
                    .retrieval_signals
                    .retrieved_via_historical_store,
            },
            lexical_similarity: item.lexical_similarity,
            shared_entities: item.shared_entities,
            shared_tags: item.shared_tags,
            evidence: item
                .evidence
                .into_iter()
                .map(|ev| AnalysisEvidenceHttpDto {
                    kind: ev.kind.as_str().to_owned(),
                    summary: ev.summary,
                    score: ev.score,
                    details: ev.details,
                })
                .collect(),
        })
        .collect()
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
    headers: HeaderMap,
    Json(body): Json<ReindexMemoriesHttpRequest>,
) -> Result<(StatusCode, Json<ReindexMemoriesHttpResponse>), ApiError> {
    let services = require_semantic_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::IndexingReindex,
        None,
        "indexing",
        None,
    )
    .await?;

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
    headers: HeaderMap,
) -> Result<(StatusCode, Json<IndexingHealthHttpResponse>), ApiError> {
    let services = require_semantic_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::IndexingRead,
        None,
        "indexing",
        None,
    )
    .await?;
    let report = services.indexing_health.execute().await;

    Ok((
        StatusCode::OK,
        Json(IndexingHealthHttpResponse {
            operational: report.operational,
            status: report.status,
            detail: report.detail,
            context_assembly_operational: report.context_assembly_operational,
            rrf_fallback_active: report.rrf_fallback_active,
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
            reranker: report.reranker.map(|r| RerankHealthDto {
                configured: r.configured,
                available: r.available,
                status: r.status,
                provider: r.provider,
                model: r.model,
                model_revision: r.model_revision,
                device: r.device,
                model_path: r.model_path,
                residency_policy: r.residency_policy,
                detail: r.detail,
            }),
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
