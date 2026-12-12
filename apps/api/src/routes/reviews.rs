use std::str::FromStr;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use chrono::{DateTime, Utc};
use pallavi_application::{
    ArchiveDuplicateRelationshipCommand, ArchiveDuplicateRelationshipOutcome,
    CreateDuplicateRelationshipCommand, CreateMemoryReviewDisposition, CreateReviewForPairInput,
    DeferredArchiveDuplicateIdempotency, DeferredRelationshipIdempotency,
    DeferredReviewIdempotency, ListReviewsQuery, RescanReviewsInput, ResolveMemoryReviewCommand,
    ResolveMemoryReviewOutcome, ReviewVersionResolutionSpec,
};
use pallavi_domain::{
    ApprovalRequestId, AuthenticatedPrincipal, MemoryComparisonClassification, MemoryId,
    MemoryRelationship, MemoryRelationshipId, MemoryReview, MemoryReviewDecision, MemoryReviewId,
    MemoryReviewStatus, MemoryType, OutboxEventId, PolicyAction, ReviewDecisionEvent, SourceKind,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use utoipa::{IntoParams, ToSchema};
use uuid::Uuid;

use crate::auth::{
    approval_payload_for_id, approval_payload_for_review_resolve, enforce_policy,
    extract_approval_id, resolve_caller_if_enabled, resolve_review_actor,
};
use crate::error::{ApiError, ErrorResponse};
use crate::routes::memories::{
    MemoryDto, acquire_idempotency_for_store, hash_request_payload, parse_uuid_param,
    serialize_exact_json,
};
use crate::routes::semantic::AnalysisEvidenceHttpDto;
use crate::state::{AppState, ReviewServices};

const LOCAL_ACTOR_TRUST_NOTE: &str = "Local-development unauthenticated reviewer identity; client authentication and agent authorization policies are not active.";
const AUTHENTICATED_ACTOR_TRUST_NOTE: &str =
    "Authenticated principal resolved server-side and authorized by PolicyEngine.";

/// Serialized persistent memory review suggestion record.
#[derive(Debug, Serialize, ToSchema)]
pub struct MemoryReviewDto {
    pub id: Uuid,
    pub pair_low_memory_id: Option<Uuid>,
    pub pair_high_memory_id: Option<Uuid>,
    pub target_memory_id: Option<Uuid>,
    pub candidate_memory_id: Option<Uuid>,
    pub target_version: i32,
    pub candidate_version: i32,
    pub target_fingerprint: String,
    pub candidate_fingerprint: String,
    pub classification: String,
    pub confidence: String,
    pub temporal_relationship: String,
    pub recommended_action: String,
    pub analysis_reason: String,
    pub evidence: Vec<AnalysisEvidenceHttpDto>,
    pub status: String,
    pub decision: Option<String>,
    pub decision_reason: Option<String>,
    pub actor_id: Option<String>,
    pub actor_kind: Option<String>,
    pub decided_at: Option<DateTime<Utc>>,
    pub resulting_relationship_id: Option<Uuid>,
    pub resulting_version_memory_id: Option<Uuid>,
    pub archived_memory_id: Option<Uuid>,
    pub version: i32,
    pub stale_reason: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl From<&MemoryReview> for MemoryReviewDto {
    fn from(r: &MemoryReview) -> Self {
        Self {
            id: r.id.as_uuid(),
            pair_low_memory_id: r.pair_low_memory_id.map(|id| id.as_uuid()),
            pair_high_memory_id: r.pair_high_memory_id.map(|id| id.as_uuid()),
            target_memory_id: r.target_memory_id.map(|id| id.as_uuid()),
            candidate_memory_id: r.candidate_memory_id.map(|id| id.as_uuid()),
            target_version: r.target_version,
            candidate_version: r.candidate_version,
            target_fingerprint: r.target_fingerprint.clone(),
            candidate_fingerprint: r.candidate_fingerprint.clone(),
            classification: r.classification.as_str().to_owned(),
            confidence: r.confidence.as_str().to_owned(),
            temporal_relationship: r.temporal_relationship.as_str().to_owned(),
            recommended_action: r.recommended_action.as_str().to_owned(),
            analysis_reason: r.analysis_reason.clone(),
            evidence: r
                .evidence
                .iter()
                .map(|ev| AnalysisEvidenceHttpDto {
                    kind: ev.kind.as_str().to_owned(),
                    summary: ev.summary.clone(),
                    score: ev.score,
                    details: ev.details.clone(),
                })
                .collect(),
            status: r.status.as_str().to_owned(),
            decision: r.decision.map(|d| d.as_str().to_owned()),
            decision_reason: r.decision_reason.clone(),
            actor_id: r.actor_id.clone(),
            actor_kind: r.actor_kind.map(|k| k.as_str().to_owned()),
            decided_at: r.decided_at,
            resulting_relationship_id: r.resulting_relationship_id.map(|id| id.as_uuid()),
            resulting_version_memory_id: r.resulting_version_memory_id.map(|id| id.as_uuid()),
            archived_memory_id: r.archived_memory_id.map(|id| id.as_uuid()),
            version: r.version,
            stale_reason: r.stale_reason.clone(),
            created_at: r.created_at,
            updated_at: r.updated_at,
        }
    }
}

/// Append-only audit trail entry recording review transitions.
#[derive(Debug, Serialize, ToSchema)]
pub struct ReviewDecisionEventDto {
    pub id: Uuid,
    pub review_id: Uuid,
    pub event_kind: String,
    pub previous_status: Option<String>,
    pub new_status: String,
    pub decision: Option<String>,
    pub reason: Option<String>,
    pub actor_id: String,
    pub actor_kind: String,
    pub target_fingerprint: String,
    pub candidate_fingerprint: String,
    pub metadata: Value,
    pub created_at: DateTime<Utc>,
}

impl From<&ReviewDecisionEvent> for ReviewDecisionEventDto {
    fn from(ev: &ReviewDecisionEvent) -> Self {
        Self {
            id: ev.id,
            review_id: ev.review_id.as_uuid(),
            event_kind: ev.event_kind.as_str().to_owned(),
            previous_status: ev.previous_status.map(|s| s.as_str().to_owned()),
            new_status: ev.new_status.as_str().to_owned(),
            decision: ev.decision.map(|d| d.as_str().to_owned()),
            reason: ev.reason.clone(),
            actor_id: ev.actor_id.clone(),
            actor_kind: ev.actor_kind.as_str().to_owned(),
            target_fingerprint: ev.target_fingerprint.clone(),
            candidate_fingerprint: ev.candidate_fingerprint.clone(),
            metadata: ev.metadata.clone(),
            created_at: ev.created_at,
        }
    }
}

/// Durable duplicate relationship distinct from M05.1 temporal supersession chains.
#[derive(Debug, Serialize, ToSchema)]
pub struct MemoryRelationshipDto {
    pub id: Uuid,
    pub canonical_memory_id: Uuid,
    pub duplicate_memory_id: Uuid,
    pub relationship_type: String,
    pub source_review_id: Option<Uuid>,
    pub decision: String,
    pub explanation: Option<String>,
    pub actor_id: String,
    pub actor_kind: String,
    pub confirmed_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

impl From<&MemoryRelationship> for MemoryRelationshipDto {
    fn from(rel: &MemoryRelationship) -> Self {
        Self {
            id: rel.id.as_uuid(),
            canonical_memory_id: rel.canonical_memory_id.as_uuid(),
            duplicate_memory_id: rel.duplicate_memory_id.as_uuid(),
            relationship_type: rel.relationship_type.as_str().to_owned(),
            source_review_id: rel.source_review_id.map(|id| id.as_uuid()),
            decision: rel.decision.as_str().to_owned(),
            explanation: rel.explanation.clone(),
            actor_id: rel.actor_id.clone(),
            actor_kind: rel.actor_kind.as_str().to_owned(),
            confirmed_at: rel.confirmed_at,
            created_at: rel.created_at,
        }
    }
}

/// Request payload for `POST /api/v1/memories/reviews`.
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct CreateReviewHttpRequest {
    pub target_memory_id: Uuid,
    pub candidate_memory_id: Uuid,
    pub reviewer_label: Option<String>,
    pub force_reopen: Option<bool>,
}

/// Response returned after recording or deduplicating a persistent memory review suggestion.
#[derive(Debug, Serialize, ToSchema)]
pub struct CreateReviewHttpResponse {
    pub disposition: String,
    pub persisted: bool,
    pub review: MemoryReviewDto,
}

/// Query parameters for `GET /api/v1/memories/reviews`.
#[derive(Debug, Deserialize, IntoParams)]
pub struct ListReviewsParams {
    pub status: Option<String>,
    pub memory_id: Option<Uuid>,
    pub classification: Option<String>,
    pub limit: Option<u32>,
    pub offset: Option<u32>,
}

/// Paginated list response returned by `GET /api/v1/memories/reviews`.
#[derive(Debug, Serialize, ToSchema)]
pub struct ReviewListHttpResponse {
    pub items: Vec<MemoryReviewDto>,
    pub total: u64,
    pub limit: u32,
    pub offset: u32,
}

/// Detailed review inspection including live staleness status and append-only audit log.
#[derive(Debug, Serialize, ToSchema)]
pub struct MemoryReviewDetailHttpResponse {
    pub review: MemoryReviewDto,
    pub currently_stale: bool,
    pub current_target_fingerprint: Option<String>,
    pub current_candidate_fingerprint: Option<String>,
    pub actor_trust_note: &'static str,
    pub decision_history: Vec<ReviewDecisionEventDto>,
}

/// New temporal memory version parameters supplied when `decision = "create_new_version"`.
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct ResolveReviewVersionHttpSpec {
    pub supersede_memory_id: Option<Uuid>,
    pub memory_type: Option<String>,
    pub content: String,
    pub source_type: Option<String>,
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

/// Explicit resolution decision request for `POST /api/v1/memories/reviews/{review_id}/resolve`.
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct ResolveReviewHttpRequest {
    #[schema(example = "confirmed_duplicate")]
    pub decision: String,
    pub reviewer_label: Option<String>,
    pub reason: Option<String>,
    pub expected_version: Option<i32>,
    pub canonical_memory_id: Option<Uuid>,
    pub archive_memory_id: Option<Uuid>,
    pub version_update: Option<ResolveReviewVersionHttpSpec>,
}

/// Atomic resolution response returned by `POST /api/v1/memories/reviews/{review_id}/resolve`.
#[derive(Debug, Serialize, ToSchema)]
pub struct ResolveReviewHttpResponse {
    pub review: MemoryReviewDto,
    pub relationship: Option<MemoryRelationshipDto>,
    pub superseded_memory: Option<MemoryDto>,
    pub new_version_memory: Option<MemoryDto>,
    pub archived_memory: Option<MemoryDto>,
    pub outbox_event_ids: Vec<Uuid>,
    pub actor_trust_note: &'static str,
    pub decision_history: Vec<ReviewDecisionEventDto>,
}

impl From<&ResolveMemoryReviewOutcome> for ResolveReviewHttpResponse {
    fn from(out: &ResolveMemoryReviewOutcome) -> Self {
        Self {
            review: MemoryReviewDto::from(&out.review),
            relationship: out.relationship.as_ref().map(MemoryRelationshipDto::from),
            superseded_memory: out.superseded_memory.as_ref().map(MemoryDto::from),
            new_version_memory: out.new_version_memory.as_ref().map(MemoryDto::from),
            archived_memory: out.archived_memory.as_ref().map(MemoryDto::from),
            outbox_event_ids: out
                .outbox_event_ids
                .iter()
                .map(OutboxEventId::as_uuid)
                .collect(),
            actor_trust_note: LOCAL_ACTOR_TRUST_NOTE,
            decision_history: out
                .decision_history
                .iter()
                .map(ReviewDecisionEventDto::from)
                .collect(),
        }
    }
}

/// Request payload for `POST /api/v1/memories/reviews/rescan`.
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct RescanReviewsHttpRequest {
    pub memory_id: Option<Uuid>,
    pub max_reviews: Option<u32>,
    pub candidate_limit: Option<u32>,
    pub reviewer_label: Option<String>,
}

/// Summary returned by bounded stale/changed review rescan.
#[derive(Debug, Serialize, ToSchema)]
pub struct RescanReviewsHttpResponse {
    pub scanned_memory_ids: Vec<Uuid>,
    pub reviews_created: usize,
    pub reviews_existing: usize,
    pub reviews_suppressed: usize,
}

/// Request payload for `POST /api/v1/memories/duplicates` (confirms duplicate without archiving).
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct CreateDuplicateRelationshipHttpRequest {
    pub canonical_memory_id: Uuid,
    pub duplicate_memory_id: Uuid,
    pub source_review_id: Option<Uuid>,
    pub explanation: Option<String>,
    pub reviewer_label: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct CreateDuplicateRelationshipHttpResponse {
    pub relationship: MemoryRelationshipDto,
    pub archived_automatically: bool,
    pub actor_trust_note: &'static str,
}

/// Optional body for `POST /api/v1/memories/duplicates/{relationship_id}/archive`.
#[derive(Debug, Deserialize, Serialize, ToSchema, Default)]
pub struct ArchiveDuplicateRelationshipHttpRequest {
    pub reviewer_label: Option<String>,
    pub reason: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ArchiveDuplicateRelationshipHttpResponse {
    pub relationship: MemoryRelationshipDto,
    pub canonical_memory: MemoryDto,
    pub archived_memory: MemoryDto,
    pub already_archived: bool,
    pub outbox_event_id: Option<Uuid>,
    pub updated_review: Option<MemoryReviewDto>,
}

impl From<&ArchiveDuplicateRelationshipOutcome> for ArchiveDuplicateRelationshipHttpResponse {
    fn from(out: &ArchiveDuplicateRelationshipOutcome) -> Self {
        Self {
            relationship: MemoryRelationshipDto::from(&out.relationship),
            canonical_memory: MemoryDto::from(&out.canonical_memory),
            archived_memory: MemoryDto::from(&out.archived_memory),
            already_archived: out.already_archived,
            outbox_event_id: out.outbox_event_id.as_ref().map(OutboxEventId::as_uuid),
            updated_review: out.updated_review.as_ref().map(MemoryReviewDto::from),
        }
    }
}

/// Confirmed duplicate links and reviews associated with a memory (`GET /api/v1/memories/{id}/relationships`).
#[derive(Debug, Serialize, ToSchema)]
pub struct MemoryRelationshipsHttpResponse {
    pub memory_id: Uuid,
    pub duplicate_relationships: Vec<MemoryRelationshipDto>,
    pub reviews: Vec<MemoryReviewDto>,
}

fn require_review_services(state: &AppState) -> Result<&ReviewServices, ApiError> {
    state
        .review_services
        .as_ref()
        .ok_or_else(ApiError::internal)
}

/// Persists or deduplicates a detected pair review suggestion without mutating original memories.
#[utoipa::path(
    post,
    path = "/api/v1/memories/reviews",
    tag = "reviews",
    request_body = CreateReviewHttpRequest,
    responses(
        (status = 201, description = "Review suggestion persisted", body = CreateReviewHttpResponse),
        (status = 200, description = "Existing pending or unchanged dismissed review returned", body = CreateReviewHttpResponse),
        (status = 400, description = "Invalid pair request", body = ErrorResponse),
        (status = 404, description = "Target or candidate memory not found", body = ErrorResponse)
    )
)]
pub async fn create_memory_review(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<CreateReviewHttpRequest>,
) -> Result<(StatusCode, Json<CreateReviewHttpResponse>), ApiError> {
    let services = require_review_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::ReviewRescan,
        None,
        "review",
        None,
    )
    .await?;
    let actor = resolve_review_actor(caller.as_ref(), body.reviewer_label.as_deref())?;
    let outcome = services
        .manager
        .create_for_pair(CreateReviewForPairInput {
            target_memory_id: MemoryId::from_uuid(body.target_memory_id),
            candidate_memory_id: MemoryId::from_uuid(body.candidate_memory_id),
            actor,
            force_reopen: body.force_reopen.unwrap_or(false),
        })
        .await?;

    let (status, disposition, persisted) = match outcome.disposition {
        CreateMemoryReviewDisposition::Created => (StatusCode::CREATED, "created", true),
        CreateMemoryReviewDisposition::ExistingPending => {
            (StatusCode::OK, "existing_pending", false)
        }
        CreateMemoryReviewDisposition::SuppressedByDismissal => {
            (StatusCode::OK, "suppressed_by_dismissal", false)
        }
    };

    Ok((
        status,
        Json(CreateReviewHttpResponse {
            disposition: disposition.to_owned(),
            persisted,
            review: MemoryReviewDto::from(&outcome.review),
        }),
    ))
}

/// Lists persistent memory reviews with optional status, memory ID, or classification filters.
#[utoipa::path(
    get,
    path = "/api/v1/memories/reviews",
    tag = "reviews",
    params(ListReviewsParams),
    responses(
        (status = 200, description = "Paginated memory reviews list", body = ReviewListHttpResponse),
        (status = 400, description = "Invalid filter parameters", body = ErrorResponse)
    )
)]
pub async fn list_memory_reviews(
    State(state): State<AppState>,
    Query(params): Query<ListReviewsParams>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<ReviewListHttpResponse>), ApiError> {
    let services = require_review_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::ReviewRead,
        None,
        "review",
        None,
    )
    .await?;
    let status = params
        .status
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(MemoryReviewStatus::from_str)
        .transpose()
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, "validation_error", e.to_string()))?;
    let classification = params
        .classification
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(MemoryComparisonClassification::from_str)
        .transpose()
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, "validation_error", e.to_string()))?;

    let page = services
        .manager
        .list_reviews(ListReviewsQuery {
            status,
            memory_id: params.memory_id.map(MemoryId::from_uuid),
            classification,
            limit: params.limit.unwrap_or(20),
            offset: params.offset.unwrap_or(0),
        })
        .await?;

    Ok((
        StatusCode::OK,
        Json(ReviewListHttpResponse {
            items: page.items.iter().map(MemoryReviewDto::from).collect(),
            total: page.total,
            limit: page.limit,
            offset: page.offset,
        }),
    ))
}

/// Fetches a single persistent review along with its append-only audit log and live staleness state.
#[utoipa::path(
    get,
    path = "/api/v1/memories/reviews/{review_id}",
    tag = "reviews",
    params(("review_id" = Uuid, Path, description = "Review UUID")),
    responses(
        (status = 200, description = "Review details and audit history", body = MemoryReviewDetailHttpResponse),
        (status = 400, description = "Invalid UUID", body = ErrorResponse),
        (status = 404, description = "Review not found", body = ErrorResponse)
    )
)]
pub async fn get_memory_review(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<MemoryReviewDetailHttpResponse>), ApiError> {
    let services = require_review_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let review_uuid = parse_uuid_param(&raw_id)?;
    let rid_str = review_uuid.to_string();
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::ReviewRead,
        None,
        "review",
        Some(&rid_str),
    )
    .await?;
    let detail = services
        .manager
        .get_review(MemoryReviewId::from_uuid(review_uuid))
        .await?;
    let actor_trust_note = if caller.is_some() {
        AUTHENTICATED_ACTOR_TRUST_NOTE
    } else {
        LOCAL_ACTOR_TRUST_NOTE
    };

    Ok((
        StatusCode::OK,
        Json(MemoryReviewDetailHttpResponse {
            review: MemoryReviewDto::from(&detail.review),
            currently_stale: detail.currently_stale,
            current_target_fingerprint: detail.current_target_fingerprint,
            current_candidate_fingerprint: detail.current_candidate_fingerprint,
            actor_trust_note,
            decision_history: detail
                .decision_history
                .iter()
                .map(ReviewDecisionEventDto::from)
                .collect(),
        }),
    ))
}

/// Atomically resolves an eligible review decision and appends an audit history record.
#[utoipa::path(
    post,
    path = "/api/v1/memories/reviews/{review_id}/resolve",
    tag = "reviews",
    params(
        ("review_id" = Uuid, Path, description = "Review UUID"),
        ("Idempotency-Key" = Option<String>, Header, description = "Optional request-level idempotency key")
    ),
    request_body = ResolveReviewHttpRequest,
    responses(
        (status = 200, description = "Review resolved atomically", body = ResolveReviewHttpResponse),
        (status = 400, description = "Invalid decision or missing required fields", body = ErrorResponse),
        (status = 404, description = "Review or referenced memory not found", body = ErrorResponse),
        (status = 409, description = "Stale review, version mismatch, or conflicting transition", body = ErrorResponse)
    )
)]
pub async fn resolve_memory_review(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<ResolveReviewHttpRequest>,
) -> Result<Response, ApiError> {
    let services = require_review_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let approval_id = extract_approval_id(&headers)?;
    let review_uuid = parse_uuid_param(&raw_id)?;
    let decision = MemoryReviewDecision::from_str(&body.decision)
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, "validation_error", e.to_string()))?;
    let rid_str = review_uuid.to_string();
    let requires_approval = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::ReviewResolve(decision),
        approval_id,
        "review",
        Some(&rid_str),
    )
    .await?;

    let endpoint_key = format!("POST /api/v1/memories/reviews/{review_uuid}/resolve");
    let request_hash = hash_request_payload(&body)?;
    let lease = match acquire_idempotency_for_store(
        services.idempotency.as_ref(),
        &headers,
        &endpoint_key,
        &request_hash,
    )
    .await?
    {
        Ok(lease) => lease,
        Err(cached_response) => return Ok(cached_response),
    };

    let execution = execute_resolve_review(
        &state,
        services,
        caller.as_ref(),
        requires_approval,
        approval_id,
        review_uuid,
        decision,
        body,
        lease.clone(),
    )
    .await;
    match execution {
        Ok(payload) => Ok((StatusCode::OK, Json(payload)).into_response()),
        Err(err) => {
            if let (Some(lease), Some(idem_store)) = (&lease, &services.idempotency) {
                let _ = idem_store.fail_request(lease).await;
            }
            Err(err)
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_resolve_review(
    state: &AppState,
    services: &ReviewServices,
    caller: Option<&AuthenticatedPrincipal>,
    requires_approval: bool,
    approval_id: Option<ApprovalRequestId>,
    review_uuid: Uuid,
    decision: MemoryReviewDecision,
    body: ResolveReviewHttpRequest,
    lease: Option<pallavi_application::IdempotencyLease>,
) -> Result<ResolveReviewHttpResponse, ApiError> {
    let actor = resolve_review_actor(caller, body.reviewer_label.as_deref())?;
    let version_update = body
        .version_update
        .map(parse_version_resolution_spec)
        .transpose()?;
    let payload_for_hash = approval_payload_for_review_resolve(
        review_uuid,
        decision.as_str(),
        body.canonical_memory_id,
        body.archive_memory_id,
    );

    let idempotency = lease.map(|lease| DeferredReviewIdempotency {
        lease,
        status_code: StatusCode::OK.as_u16(),
        format_body: Box::new(|out| serialize_exact_json(&ResolveReviewHttpResponse::from(out))),
    });
    let cmd = ResolveMemoryReviewCommand {
        review_id: MemoryReviewId::from_uuid(review_uuid),
        decision,
        actor,
        reason: body.reason,
        expected_version: body.expected_version,
        canonical_memory_id: body.canonical_memory_id.map(MemoryId::from_uuid),
        archive_memory_id: body.archive_memory_id.map(MemoryId::from_uuid),
        version_update,
    };

    let outcome = if requires_approval {
        let sec = state
            .security_services
            .as_ref()
            .ok_or_else(ApiError::internal)?;
        let caller = caller.ok_or_else(ApiError::internal)?;
        let aid = approval_id.ok_or_else(|| {
            ApiError::new(
                StatusCode::PRECONDITION_REQUIRED,
                "approval_required",
                "X-Approval-Id header is required",
            )
        })?;
        let prepared = services.manager.prepare_resolution_version(&cmd).await?;
        sec.use_case
            .resolve_review_protected(caller, cmd, prepared, idempotency, aid, &payload_for_hash)
            .await?
    } else {
        services.manager.resolve_review(cmd, idempotency).await?
    };

    Ok(ResolveReviewHttpResponse::from(&outcome))
}

fn parse_version_resolution_spec(
    spec: ResolveReviewVersionHttpSpec,
) -> Result<ReviewVersionResolutionSpec, ApiError> {
    let memory_type = match spec.memory_type {
        Some(raw) if !raw.trim().is_empty() => Some(MemoryType::from_str(&raw).map_err(|e| {
            ApiError::new(StatusCode::BAD_REQUEST, "validation_error", e.to_string())
        })?),
        _ => None,
    };
    let source_type = match spec.source_type {
        Some(raw) => SourceKind::from_str(&raw).map_err(|e| {
            ApiError::new(StatusCode::BAD_REQUEST, "validation_error", e.to_string())
        })?,
        None => SourceKind::Manual,
    };
    Ok(ReviewVersionResolutionSpec {
        supersede_memory_id: spec.supersede_memory_id.map(MemoryId::from_uuid),
        memory_type,
        content: spec.content,
        source_type,
        source_title: spec.source_title,
        external_ref: spec.external_ref,
        importance: spec.importance,
        confidence: spec.confidence,
        metadata: spec.metadata.unwrap_or(Value::Null),
        valid_from: spec.valid_from,
        valid_until: spec.valid_until,
        old_valid_until: spec.old_valid_until,
        supersession_reason: spec.supersession_reason,
    })
}

/// Bounded rescan of stale or changed memories using existing M03 BGE-M3 retrieval without scanning all rows.
#[utoipa::path(
    post,
    path = "/api/v1/memories/reviews/rescan",
    tag = "reviews",
    request_body = RescanReviewsHttpRequest,
    responses(
        (status = 200, description = "Bounded review rescan completed", body = RescanReviewsHttpResponse),
        (status = 502, description = "Embedding worker unavailable", body = ErrorResponse)
    )
)]
pub async fn rescan_stale_reviews(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<RescanReviewsHttpRequest>,
) -> Result<(StatusCode, Json<RescanReviewsHttpResponse>), ApiError> {
    let services = require_review_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::ReviewRescan,
        None,
        "review",
        None,
    )
    .await?;
    let actor = resolve_review_actor(caller.as_ref(), body.reviewer_label.as_deref())?;
    let report = services
        .rescan
        .execute(RescanReviewsInput {
            memory_id: body.memory_id.map(MemoryId::from_uuid),
            max_reviews: body.max_reviews.unwrap_or(5),
            candidate_limit: body.candidate_limit.unwrap_or(5),
            actor,
        })
        .await?;

    Ok((
        StatusCode::OK,
        Json(RescanReviewsHttpResponse {
            scanned_memory_ids: report
                .scanned_memory_ids
                .into_iter()
                .map(|m| m.as_uuid())
                .collect(),
            reviews_created: report.reviews_created,
            reviews_existing: report.reviews_existing,
            reviews_suppressed: report.reviews_suppressed,
        }),
    ))
}

/// Creates a durable duplicate relationship without automatically archiving or deleting either memory.
#[utoipa::path(
    post,
    path = "/api/v1/memories/duplicates",
    tag = "reviews",
    params(
        ("Idempotency-Key" = Option<String>, Header, description = "Optional request-level idempotency key")
    ),
    request_body = CreateDuplicateRelationshipHttpRequest,
    responses(
        (status = 201, description = "Duplicate relationship recorded; both memories remain preserved", body = CreateDuplicateRelationshipHttpResponse),
        (status = 400, description = "Invalid canonical/duplicate pair", body = ErrorResponse),
        (status = 404, description = "Memory or source review not found", body = ErrorResponse),
        (status = 409, description = "Cycle, existing link, or inactive memory conflict", body = ErrorResponse)
    )
)]
pub async fn create_duplicate_relationship(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<CreateDuplicateRelationshipHttpRequest>,
) -> Result<Response, ApiError> {
    let services = require_review_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let approval_id = extract_approval_id(&headers)?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::ReviewResolve(MemoryReviewDecision::ConfirmedDuplicate),
        approval_id,
        "relationship",
        None,
    )
    .await?;
    let request_hash = hash_request_payload(&body)?;
    let lease = match acquire_idempotency_for_store(
        services.idempotency.as_ref(),
        &headers,
        "POST /api/v1/memories/duplicates",
        &request_hash,
    )
    .await?
    {
        Ok(lease) => lease,
        Err(cached_response) => return Ok(cached_response),
    };

    let execution = execute_create_duplicate(services, caller.as_ref(), body, lease.clone()).await;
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

async fn execute_create_duplicate(
    services: &ReviewServices,
    caller: Option<&AuthenticatedPrincipal>,
    body: CreateDuplicateRelationshipHttpRequest,
    lease: Option<pallavi_application::IdempotencyLease>,
) -> Result<CreateDuplicateRelationshipHttpResponse, ApiError> {
    let actor = resolve_review_actor(caller, body.reviewer_label.as_deref())?;
    let trust_note = if caller.is_some() {
        AUTHENTICATED_ACTOR_TRUST_NOTE
    } else {
        LOCAL_ACTOR_TRUST_NOTE
    };
    let idempotency = lease.map(|lease| DeferredRelationshipIdempotency {
        lease,
        status_code: StatusCode::CREATED.as_u16(),
        format_body: Box::new(move |rel| {
            serialize_exact_json(&CreateDuplicateRelationshipHttpResponse {
                relationship: MemoryRelationshipDto::from(rel),
                archived_automatically: false,
                actor_trust_note: trust_note,
            })
        }),
    });

    let rel = services
        .manager
        .create_duplicate_relationship(
            CreateDuplicateRelationshipCommand {
                canonical_memory_id: MemoryId::from_uuid(body.canonical_memory_id),
                duplicate_memory_id: MemoryId::from_uuid(body.duplicate_memory_id),
                source_review_id: body.source_review_id.map(MemoryReviewId::from_uuid),
                explanation: body.explanation,
                actor,
            },
            idempotency,
        )
        .await?;

    Ok(CreateDuplicateRelationshipHttpResponse {
        relationship: MemoryRelationshipDto::from(&rel),
        archived_automatically: false,
        actor_trust_note: trust_note,
    })
}

/// Explicitly archives a confirmed redundant duplicate memory while preserving history and canonical memory.
#[utoipa::path(
    post,
    path = "/api/v1/memories/duplicates/{relationship_id}/archive",
    tag = "reviews",
    params(
        ("relationship_id" = Uuid, Path, description = "Confirmed duplicate relationship UUID"),
        ("Idempotency-Key" = Option<String>, Header, description = "Optional request-level idempotency key")
    ),
    request_body = ArchiveDuplicateRelationshipHttpRequest,
    responses(
        (status = 200, description = "Redundant duplicate memory explicitly archived", body = ArchiveDuplicateRelationshipHttpResponse),
        (status = 400, description = "Invalid UUID", body = ErrorResponse),
        (status = 404, description = "Relationship not found", body = ErrorResponse),
        (status = 409, description = "Canonical survivor inactive or invalid archival state", body = ErrorResponse)
    )
)]
pub async fn archive_duplicate_relationship(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
    body: Option<Json<ArchiveDuplicateRelationshipHttpRequest>>,
) -> Result<Response, ApiError> {
    let services = require_review_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let approval_id = extract_approval_id(&headers)?;
    let rel_uuid = parse_uuid_param(&raw_id)?;
    let rel_str = rel_uuid.to_string();
    let requires_approval = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::DuplicateArchive,
        approval_id,
        "relationship",
        Some(&rel_str),
    )
    .await?;

    let payload = body.map(|j| j.0).unwrap_or_default();
    let endpoint_key = format!("POST /api/v1/memories/duplicates/{rel_uuid}/archive");
    let request_hash = hash_request_payload(&payload)?;
    let lease = match acquire_idempotency_for_store(
        services.idempotency.as_ref(),
        &headers,
        &endpoint_key,
        &request_hash,
    )
    .await?
    {
        Ok(lease) => lease,
        Err(cached_response) => return Ok(cached_response),
    };

    let execution = execute_archive_duplicate(
        &state,
        services,
        caller.as_ref(),
        requires_approval,
        approval_id,
        rel_uuid,
        payload,
        lease.clone(),
    )
    .await;
    match execution {
        Ok(resp) => Ok((StatusCode::OK, Json(resp)).into_response()),
        Err(err) => {
            if let (Some(lease), Some(idem_store)) = (&lease, &services.idempotency) {
                let _ = idem_store.fail_request(lease).await;
            }
            Err(err)
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_archive_duplicate(
    state: &AppState,
    services: &ReviewServices,
    caller: Option<&AuthenticatedPrincipal>,
    requires_approval: bool,
    approval_id: Option<ApprovalRequestId>,
    rel_uuid: Uuid,
    body: ArchiveDuplicateRelationshipHttpRequest,
    lease: Option<pallavi_application::IdempotencyLease>,
) -> Result<ArchiveDuplicateRelationshipHttpResponse, ApiError> {
    let actor = resolve_review_actor(caller, body.reviewer_label.as_deref())?;
    let payload_for_hash = approval_payload_for_id("relationship_id", rel_uuid);
    let idempotency = lease.map(|lease| DeferredArchiveDuplicateIdempotency {
        lease,
        status_code: StatusCode::OK.as_u16(),
        format_body: Box::new(|out| {
            serialize_exact_json(&ArchiveDuplicateRelationshipHttpResponse::from(out))
        }),
    });
    let cmd = ArchiveDuplicateRelationshipCommand {
        relationship_id: MemoryRelationshipId::from_uuid(rel_uuid),
        actor,
        reason: body.reason,
    };

    let outcome = if requires_approval {
        let sec = state
            .security_services
            .as_ref()
            .ok_or_else(ApiError::internal)?;
        let caller = caller.ok_or_else(ApiError::internal)?;
        let aid = approval_id.ok_or_else(|| {
            ApiError::new(
                StatusCode::PRECONDITION_REQUIRED,
                "approval_required",
                "X-Approval-Id header is required",
            )
        })?;
        sec.use_case
            .archive_duplicate_protected(caller, cmd, idempotency, aid, &payload_for_hash)
            .await?
    } else {
        services
            .manager
            .archive_duplicate_relationship(cmd, idempotency)
            .await?
    };

    Ok(ArchiveDuplicateRelationshipHttpResponse::from(&outcome))
}

/// Lists durable duplicate relationships and historical review suggestions involving a memory ID.
#[utoipa::path(
    get,
    path = "/api/v1/memories/{id}/relationships",
    tag = "reviews",
    params(("id" = Uuid, Path, description = "Memory UUID")),
    responses(
        (status = 200, description = "Confirmed duplicate links and reviews involving this memory", body = MemoryRelationshipsHttpResponse),
        (status = 400, description = "Invalid UUID", body = ErrorResponse),
        (status = 404, description = "Memory not found", body = ErrorResponse)
    )
)]
pub async fn list_memory_relationships(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<MemoryRelationshipsHttpResponse>), ApiError> {
    let services = require_review_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let mem_uuid = parse_uuid_param(&raw_id)?;
    let mid_str = mem_uuid.to_string();
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::ReviewRead,
        None,
        "memory",
        Some(&mid_str),
    )
    .await?;
    let summary = services
        .manager
        .list_relationships(MemoryId::from_uuid(mem_uuid))
        .await?;

    Ok((
        StatusCode::OK,
        Json(MemoryRelationshipsHttpResponse {
            memory_id: summary.memory_id.as_uuid(),
            duplicate_relationships: summary
                .duplicate_relationships
                .iter()
                .map(MemoryRelationshipDto::from)
                .collect(),
            reviews: summary.reviews.iter().map(MemoryReviewDto::from).collect(),
        }),
    ))
}
