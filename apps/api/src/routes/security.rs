use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;
use std::time::Duration;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use chrono::{DateTime, Utc};
use pallavi_application::{CreateApprovalRequestCommand, CreatePrincipalCommand};
use pallavi_domain::{
    ApiCredential, ApprovalRequest, ApprovalRequestId, ApprovalStatus, AuthenticatedPrincipal,
    Capability, CredentialId, MemoryId, MemoryRelationshipId, MemoryReviewId, Principal,
    PrincipalId, PrincipalType, RoleTemplate, SecurityAuditEvent, compute_memory_fingerprint,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use utoipa::{IntoParams, ToSchema};
use uuid::Uuid;

use crate::auth::{extract_approval_id, require_authenticated_caller};
use crate::error::{ApiError, ErrorResponse};
use crate::state::AppState;

/// Authenticated caller identity summary returned by `GET /api/v1/security/me`.
#[derive(Debug, Serialize, ToSchema)]
pub struct CallerIdentityHttpResponse {
    pub principal_id: Uuid,
    pub external_key: String,
    pub display_name: String,
    pub principal_type: String,
    pub role_template: String,
    pub credential_id: Option<Uuid>,
    pub effective_capabilities: Vec<String>,
}

impl From<AuthenticatedPrincipal> for CallerIdentityHttpResponse {
    fn from(p: AuthenticatedPrincipal) -> Self {
        Self {
            principal_id: p.principal_id.0,
            external_key: p.external_key,
            display_name: p.display_name,
            principal_type: p.principal_type.as_str().to_owned(),
            role_template: p.role_template.as_str().to_owned(),
            credential_id: p.credential_id.map(|c| c.0),
            effective_capabilities: p
                .effective_capabilities
                .into_iter()
                .map(|c| c.as_str().to_owned())
                .collect(),
        }
    }
}

/// Serialized principal metadata.
#[derive(Debug, Serialize, ToSchema)]
pub struct PrincipalDto {
    pub id: Uuid,
    pub external_key: String,
    pub display_name: String,
    pub principal_type: String,
    pub role_template: String,
    pub status: String,
    pub owner_principal_id: Option<Uuid>,
    pub is_bootstrap_owner: bool,
    pub capabilities: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl From<Principal> for PrincipalDto {
    fn from(p: Principal) -> Self {
        Self {
            id: p.id.0,
            external_key: p.external_key,
            display_name: p.display_name,
            principal_type: p.principal_type.as_str().to_owned(),
            role_template: p.role_template.as_str().to_owned(),
            status: p.status.as_str().to_owned(),
            owner_principal_id: p.owner_principal_id.map(|id| id.0),
            is_bootstrap_owner: p.is_bootstrap_owner,
            capabilities: p
                .capabilities
                .into_iter()
                .map(|c| c.as_str().to_owned())
                .collect(),
            created_at: p.created_at,
            updated_at: p.updated_at,
        }
    }
}

/// Serialized API credential metadata (never includes token hash or plaintext secret).
#[derive(Debug, Serialize, ToSchema)]
pub struct CredentialDto {
    pub id: Uuid,
    pub principal_id: Uuid,
    pub label: String,
    pub token_prefix: String,
    pub assigned_scopes: Option<Vec<String>>,
    pub status: String,
    pub expires_at: Option<DateTime<Utc>>,
    pub last_used_at: Option<DateTime<Utc>>,
    pub revoked_at: Option<DateTime<Utc>>,
    pub revoked_reason: Option<String>,
    pub rotated_to_credential_id: Option<Uuid>,
    pub created_at: DateTime<Utc>,
}

impl From<ApiCredential> for CredentialDto {
    fn from(c: ApiCredential) -> Self {
        Self {
            id: c.id.0,
            principal_id: c.principal_id.0,
            label: c.label,
            token_prefix: c.token_prefix,
            assigned_scopes: c
                .assigned_scopes
                .map(|s| s.into_iter().map(|cap| cap.as_str().to_owned()).collect()),
            status: c.status.as_str().to_owned(),
            expires_at: c.expires_at,
            last_used_at: c.last_used_at,
            revoked_at: c.revoked_at,
            revoked_reason: c.revoked_reason,
            rotated_to_credential_id: c.rotated_to_credential_id.map(|id| id.0),
            created_at: c.created_at,
        }
    }
}

/// One-time credential creation or rotation response containing the plaintext bearer token once.
#[derive(Debug, Serialize, ToSchema)]
pub struct IssuedCredentialHttpResponse {
    pub credential: CredentialDto,
    pub api_token: String,
}

#[derive(Debug, Deserialize, ToSchema)]
pub struct CreatePrincipalHttpRequest {
    pub external_key: String,
    pub display_name: String,
    pub principal_type: String,
    pub role_template: String,
    pub owner_principal_id: Option<Uuid>,
    pub capabilities: Option<Vec<String>>,
}

#[derive(Debug, Deserialize, ToSchema)]
pub struct UpdatePrincipalCapabilitiesHttpRequest {
    pub capabilities: Vec<String>,
}

#[derive(Debug, Deserialize, ToSchema)]
pub struct CreateCredentialHttpRequest {
    pub principal_id: Uuid,
    pub label: String,
    pub assigned_scopes: Option<Vec<String>>,
    pub expires_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Deserialize, ToSchema)]
pub struct RotateCredentialHttpRequest {
    pub new_label: Option<String>,
    pub new_expires_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Deserialize, ToSchema)]
pub struct RevokeCredentialHttpRequest {
    pub reason: String,
}

#[derive(Debug, Deserialize, ToSchema)]
pub struct CreateApprovalHttpRequest {
    pub action: String,
    pub resource_kind: String,
    pub resource_ids: Vec<String>,
    pub payload: Value,
    pub reason: String,
    pub expected_fingerprints: Option<BTreeMap<String, String>>,
    pub ttl_secs: Option<u64>,
}

#[derive(Debug, Deserialize, ToSchema)]
pub struct DecideApprovalHttpRequest {
    pub reason: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ApprovalRequestDto {
    pub id: Uuid,
    pub requesting_principal_id: Uuid,
    pub action: String,
    pub resource_kind: String,
    pub resource_ids: Vec<String>,
    pub expected_fingerprints: BTreeMap<String, String>,
    pub payload_sha256: String,
    pub reason: String,
    pub status: String,
    pub decided_by_principal_id: Option<Uuid>,
    pub decision_reason: Option<String>,
    pub decided_at: Option<DateTime<Utc>>,
    pub consumed_at: Option<DateTime<Utc>>,
    pub expires_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

impl From<ApprovalRequest> for ApprovalRequestDto {
    fn from(a: ApprovalRequest) -> Self {
        Self {
            id: a.id.0,
            requesting_principal_id: a.requesting_principal_id.0,
            action: a.action,
            resource_kind: a.resource_kind,
            resource_ids: a.resource_ids,
            expected_fingerprints: a.expected_fingerprints,
            payload_sha256: a.payload_sha256,
            reason: a.reason,
            status: a.status.as_str().to_owned(),
            decided_by_principal_id: a.decided_by_principal_id.map(|p| p.0),
            decision_reason: a.decision_reason,
            decided_at: a.decided_at,
            consumed_at: a.consumed_at,
            expires_at: a.expires_at,
            created_at: a.created_at,
        }
    }
}

#[derive(Debug, Serialize, ToSchema)]
pub struct SecurityAuditEventDto {
    pub id: Uuid,
    pub event_type: String,
    pub outcome: String,
    pub principal_id: Option<Uuid>,
    pub principal_type: Option<String>,
    pub credential_id: Option<Uuid>,
    pub action: Option<String>,
    pub resource_kind: Option<String>,
    pub resource_id: Option<String>,
    pub approval_id: Option<Uuid>,
    pub reason: Option<String>,
    pub metadata: Value,
    pub created_at: DateTime<Utc>,
}

impl From<SecurityAuditEvent> for SecurityAuditEventDto {
    fn from(e: SecurityAuditEvent) -> Self {
        Self {
            id: e.id.0,
            event_type: e.event_type,
            outcome: e.outcome.as_str().to_owned(),
            principal_id: e.principal_id.map(|p| p.0),
            principal_type: e.principal_type.map(|p| p.as_str().to_owned()),
            credential_id: e.credential_id.map(|c| c.0),
            action: e.action,
            resource_kind: e.resource_kind,
            resource_id: e.resource_id,
            approval_id: e.approval_id.map(|a| a.0),
            reason: e.reason,
            metadata: e.metadata,
            created_at: e.created_at,
        }
    }
}

#[derive(Debug, Deserialize, IntoParams)]
pub struct ListApprovalsQuery {
    pub status: Option<String>,
    pub limit: Option<u32>,
}

#[derive(Debug, Deserialize, IntoParams)]
pub struct ListAuditQuery {
    pub limit: Option<u32>,
}

fn parse_uuid_param(raw: &str, label: &str) -> Result<Uuid, ApiError> {
    Uuid::parse_str(raw.trim()).map_err(|err| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "validation_error",
            format!("invalid {label} UUID: {err}"),
        )
    })
}

fn parse_capabilities(raw: &[String]) -> Result<BTreeSet<Capability>, ApiError> {
    let mut set = BTreeSet::new();
    for item in raw {
        let cap = Capability::from_str(item).map_err(|err| {
            ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
        })?;
        set.insert(cap);
    }
    Ok(set)
}

/// Returns the caller's verified principal identity and effective scopes.
#[utoipa::path(
    get,
    path = "/api/v1/security/me",
    tag = "security",
    responses(
        (status = 200, description = "Authenticated caller identity", body = CallerIdentityHttpResponse),
        (status = 401, description = "Missing or invalid token", body = ErrorResponse)
    )
)]
pub async fn get_caller_identity(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<CallerIdentityHttpResponse>), ApiError> {
    let (caller, _sec) = require_authenticated_caller(&state, &headers).await?;
    Ok((
        StatusCode::OK,
        Json(CallerIdentityHttpResponse::from(caller)),
    ))
}

/// Lists all security principals.
#[utoipa::path(
    get,
    path = "/api/v1/security/principals",
    tag = "security",
    responses(
        (status = 200, description = "Registered security principals", body = Vec<PrincipalDto>),
        (status = 401, description = "Unauthorized", body = ErrorResponse),
        (status = 403, description = "Forbidden", body = ErrorResponse)
    )
)]
pub async fn list_principals(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<Vec<PrincipalDto>>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let principals = sec.use_case.list_principals(&caller).await?;
    Ok((
        StatusCode::OK,
        Json(principals.into_iter().map(PrincipalDto::from).collect()),
    ))
}

/// Creates a new human, agent, or service principal.
#[utoipa::path(
    post,
    path = "/api/v1/security/principals",
    tag = "security",
    request_body = CreatePrincipalHttpRequest,
    responses(
        (status = 201, description = "Principal created", body = PrincipalDto),
        (status = 401, description = "Unauthorized", body = ErrorResponse),
        (status = 403, description = "Forbidden", body = ErrorResponse),
        (status = 409, description = "Principal key conflict", body = ErrorResponse)
    )
)]
pub async fn create_principal(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<CreatePrincipalHttpRequest>,
) -> Result<(StatusCode, Json<PrincipalDto>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let principal_type = PrincipalType::from_str(&body.principal_type).map_err(|err| {
        ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
    })?;
    let role_template = RoleTemplate::from_str(&body.role_template).map_err(|err| {
        ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
    })?;
    let explicit_capabilities = body
        .capabilities
        .as_deref()
        .map(parse_capabilities)
        .transpose()?;

    let created = sec
        .use_case
        .create_principal(
            &caller,
            CreatePrincipalCommand {
                external_key: body.external_key,
                display_name: body.display_name,
                principal_type,
                role_template,
                owner_principal_id: body.owner_principal_id.map(PrincipalId),
                explicit_capabilities,
            },
        )
        .await?;
    Ok((StatusCode::CREATED, Json(PrincipalDto::from(created))))
}

/// Replaces explicit capabilities assigned to a principal (requires human approval).
#[utoipa::path(
    put,
    path = "/api/v1/security/principals/{id}/capabilities",
    tag = "security",
    params(
        ("id" = Uuid, Path, description = "Target principal UUID"),
        ("X-Approval-Id" = Option<String>, Header, description = "Approved single-use human approval UUID")
    ),
    request_body = UpdatePrincipalCapabilitiesHttpRequest,
    responses(
        (status = 200, description = "Capabilities updated", body = PrincipalDto),
        (status = 403, description = "Forbidden", body = ErrorResponse),
        (status = 428, description = "Human approval required", body = ErrorResponse)
    )
)]
pub async fn update_principal_capabilities(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<UpdatePrincipalCapabilitiesHttpRequest>,
) -> Result<(StatusCode, Json<PrincipalDto>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let target_uuid = parse_uuid_param(&raw_id, "principal_id")?;
    let approval_id = extract_approval_id(&headers)?;
    let capabilities = parse_capabilities(&body.capabilities)?;

    let updated = sec
        .use_case
        .update_principal_capabilities(&caller, PrincipalId(target_uuid), capabilities, approval_id)
        .await?;
    Ok((StatusCode::OK, Json(PrincipalDto::from(updated))))
}

/// Lists non-secret credential metadata for a principal.
#[utoipa::path(
    get,
    path = "/api/v1/security/principals/{id}/credentials",
    tag = "security",
    params(("id" = Uuid, Path, description = "Principal UUID")),
    responses(
        (status = 200, description = "Credential metadata list", body = Vec<CredentialDto>),
        (status = 403, description = "Forbidden", body = ErrorResponse)
    )
)]
pub async fn list_principal_credentials(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<Vec<CredentialDto>>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let target_uuid = parse_uuid_param(&raw_id, "principal_id")?;
    let creds = sec
        .use_case
        .list_credentials(&caller, PrincipalId(target_uuid))
        .await?;
    Ok((
        StatusCode::OK,
        Json(creds.into_iter().map(CredentialDto::from).collect()),
    ))
}

/// Creates a new API bearer token for an existing principal, returning the plaintext token once.
#[utoipa::path(
    post,
    path = "/api/v1/security/credentials",
    tag = "security",
    request_body = CreateCredentialHttpRequest,
    responses(
        (status = 201, description = "Credential minted (plaintext token shown once)", body = IssuedCredentialHttpResponse),
        (status = 403, description = "Forbidden", body = ErrorResponse),
        (status = 428, description = "Approval required for privileged credential", body = ErrorResponse)
    )
)]
pub async fn create_credential(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<CreateCredentialHttpRequest>,
) -> Result<(StatusCode, Json<IssuedCredentialHttpResponse>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let approval_id = extract_approval_id(&headers)?;
    let scopes = body
        .assigned_scopes
        .as_deref()
        .map(parse_capabilities)
        .transpose()?;

    let (cred, token) = sec
        .use_case
        .create_credential(
            &caller,
            PrincipalId(body.principal_id),
            body.label,
            scopes,
            body.expires_at,
            approval_id,
        )
        .await?;
    Ok((
        StatusCode::CREATED,
        Json(IssuedCredentialHttpResponse {
            credential: CredentialDto::from(cred),
            api_token: token.expose_once().to_owned(),
        }),
    ))
}

/// Rotates an active API credential into a fresh token while immediately retiring the old one.
#[utoipa::path(
    post,
    path = "/api/v1/security/credentials/{id}/rotate",
    tag = "security",
    params(("id" = Uuid, Path, description = "Credential UUID to rotate")),
    request_body = RotateCredentialHttpRequest,
    responses(
        (status = 200, description = "Credential rotated (new token shown once)", body = IssuedCredentialHttpResponse),
        (status = 403, description = "Forbidden", body = ErrorResponse),
        (status = 428, description = "Approval required for privileged credential", body = ErrorResponse)
    )
)]
pub async fn rotate_credential(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<RotateCredentialHttpRequest>,
) -> Result<(StatusCode, Json<IssuedCredentialHttpResponse>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let cred_uuid = parse_uuid_param(&raw_id, "credential_id")?;
    let approval_id = extract_approval_id(&headers)?;
    let (cred, token) = sec
        .use_case
        .rotate_credential(
            &caller,
            CredentialId(cred_uuid),
            body.new_label,
            body.new_expires_at,
            approval_id,
        )
        .await?;
    Ok((
        StatusCode::OK,
        Json(IssuedCredentialHttpResponse {
            credential: CredentialDto::from(cred),
            api_token: token.expose_once().to_owned(),
        }),
    ))
}

/// Revokes an API credential immediately.
#[utoipa::path(
    post,
    path = "/api/v1/security/credentials/{id}/revoke",
    tag = "security",
    params(("id" = Uuid, Path, description = "Credential UUID to revoke")),
    request_body = RevokeCredentialHttpRequest,
    responses(
        (status = 200, description = "Credential revoked", body = CredentialDto),
        (status = 403, description = "Forbidden", body = ErrorResponse),
        (status = 428, description = "Approval required for privileged credential", body = ErrorResponse)
    )
)]
pub async fn revoke_credential(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<RevokeCredentialHttpRequest>,
) -> Result<(StatusCode, Json<CredentialDto>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let cred_uuid = parse_uuid_param(&raw_id, "credential_id")?;
    let approval_id = extract_approval_id(&headers)?;
    let cred = sec
        .use_case
        .revoke_credential(&caller, CredentialId(cred_uuid), body.reason, approval_id)
        .await?;
    Ok((StatusCode::OK, Json(CredentialDto::from(cred))))
}

/// Creates a single-use human approval request bound to target resource IDs, payload hash, and fingerprints.
#[utoipa::path(
    post,
    path = "/api/v1/security/approvals",
    tag = "security",
    request_body = CreateApprovalHttpRequest,
    responses(
        (status = 201, description = "Pending human approval request created", body = ApprovalRequestDto),
        (status = 401, description = "Unauthorized", body = ErrorResponse),
        (status = 403, description = "Forbidden", body = ErrorResponse)
    )
)]
pub async fn create_approval(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<CreateApprovalHttpRequest>,
) -> Result<(StatusCode, Json<ApprovalRequestDto>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let expected_fingerprints = match body.expected_fingerprints {
        Some(provided) => provided,
        None => capture_live_fingerprints(&state, &body.resource_kind, &body.resource_ids).await?,
    };

    let created = sec
        .use_case
        .create_approval_request(
            &caller,
            CreateApprovalRequestCommand {
                action: body.action,
                resource_kind: body.resource_kind,
                resource_ids: body.resource_ids,
                expected_fingerprints,
                payload: body.payload,
                reason: body.reason,
                ttl: body.ttl_secs.filter(|s| *s > 0).map(Duration::from_secs),
            },
        )
        .await?;
    Ok((StatusCode::CREATED, Json(ApprovalRequestDto::from(created))))
}

async fn capture_live_fingerprints(
    state: &AppState,
    resource_kind: &str,
    resource_ids: &[String],
) -> Result<BTreeMap<String, String>, ApiError> {
    let mut fps = BTreeMap::new();
    match resource_kind.trim() {
        "memory" => {
            if let Some(mem_services) = &state.memory_services {
                for raw in resource_ids {
                    let id = Uuid::parse_str(raw.trim()).map_err(|err| {
                        ApiError::new(
                            StatusCode::BAD_REQUEST,
                            "validation_error",
                            format!("invalid memory resource_id '{raw}': {err}"),
                        )
                    })?;
                    let record = mem_services.get.execute(MemoryId::from_uuid(id)).await?;
                    fps.insert(raw.clone(), compute_memory_fingerprint(&record));
                }
            }
        }
        "review" => {
            if let Some(rev_services) = &state.review_services {
                for raw in resource_ids {
                    let id = Uuid::parse_str(raw.trim()).map_err(|err| {
                        ApiError::new(
                            StatusCode::BAD_REQUEST,
                            "validation_error",
                            format!("invalid review resource_id '{raw}': {err}"),
                        )
                    })?;
                    let detail = rev_services
                        .manager
                        .get_review(MemoryReviewId::from_uuid(id))
                        .await?;
                    if let (Some(tid), Some(fp)) = (
                        detail.review.target_memory_id,
                        detail.current_target_fingerprint,
                    ) {
                        fps.insert(tid.to_string(), fp);
                    }
                    if let (Some(cid), Some(fp)) = (
                        detail.review.candidate_memory_id,
                        detail.current_candidate_fingerprint,
                    ) {
                        fps.insert(cid.to_string(), fp);
                    }
                }
            }
        }
        "relationship" => {
            if let (Some(rev_services), Some(mem_services)) =
                (&state.review_services, &state.memory_services)
            {
                for raw in resource_ids {
                    let id = Uuid::parse_str(raw.trim()).map_err(|err| {
                        ApiError::new(
                            StatusCode::BAD_REQUEST,
                            "validation_error",
                            format!("invalid relationship resource_id '{raw}': {err}"),
                        )
                    })?;
                    let rel = rev_services
                        .manager
                        .get_relationship(MemoryRelationshipId::from_uuid(id))
                        .await?
                        .ok_or_else(|| {
                            ApiError::not_found(format!(
                                "memory_relationship '{raw}' was not found"
                            ))
                        })?;
                    for mem_id in [rel.canonical_memory_id, rel.duplicate_memory_id] {
                        let rec = mem_services.get.execute(mem_id).await?;
                        fps.insert(mem_id.to_string(), compute_memory_fingerprint(&rec));
                    }
                }
            }
        }
        _ => {}
    }
    Ok(fps)
}

/// Lists approval requests optionally filtered by status.
#[utoipa::path(
    get,
    path = "/api/v1/security/approvals",
    tag = "security",
    params(ListApprovalsQuery),
    responses(
        (status = 200, description = "Approval requests", body = Vec<ApprovalRequestDto>),
        (status = 403, description = "Forbidden", body = ErrorResponse)
    )
)]
pub async fn list_approvals(
    State(state): State<AppState>,
    Query(query): Query<ListApprovalsQuery>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<Vec<ApprovalRequestDto>>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let status = query
        .status
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(ApprovalStatus::from_str)
        .transpose()
        .map_err(|err| {
            ApiError::new(StatusCode::BAD_REQUEST, "validation_error", err.to_string())
        })?;
    let list = sec
        .use_case
        .list_approvals(&caller, status, query.limit.unwrap_or(50))
        .await?;
    Ok((
        StatusCode::OK,
        Json(list.into_iter().map(ApprovalRequestDto::from).collect()),
    ))
}

/// Fetches a single approval request by UUID.
#[utoipa::path(
    get,
    path = "/api/v1/security/approvals/{id}",
    tag = "security",
    params(("id" = Uuid, Path, description = "Approval request UUID")),
    responses(
        (status = 200, description = "Approval request", body = ApprovalRequestDto),
        (status = 404, description = "Not found", body = ErrorResponse)
    )
)]
pub async fn get_approval(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<ApprovalRequestDto>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let aid = parse_uuid_param(&raw_id, "approval_id")?;
    let req = sec
        .use_case
        .get_approval(&caller, ApprovalRequestId(aid))
        .await?
        .ok_or_else(|| ApiError::not_found(format!("approval '{aid}' was not found")))?;
    Ok((StatusCode::OK, Json(ApprovalRequestDto::from(req))))
}

/// Approves a pending human approval request (human principals with `approvals:manage` only).
#[utoipa::path(
    post,
    path = "/api/v1/security/approvals/{id}/approve",
    tag = "security",
    params(("id" = Uuid, Path, description = "Approval request UUID")),
    request_body = DecideApprovalHttpRequest,
    responses(
        (status = 200, description = "Approval request approved", body = ApprovalRequestDto),
        (status = 403, description = "Forbidden (agents cannot approve requests)", body = ErrorResponse),
        (status = 409, description = "Expired or already decided", body = ErrorResponse)
    )
)]
pub async fn approve_request(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<DecideApprovalHttpRequest>,
) -> Result<(StatusCode, Json<ApprovalRequestDto>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let aid = parse_uuid_param(&raw_id, "approval_id")?;
    let updated = sec
        .use_case
        .decide_approval_request(
            &caller,
            ApprovalRequestId(aid),
            true,
            body.reason.as_deref(),
        )
        .await?;
    Ok((StatusCode::OK, Json(ApprovalRequestDto::from(updated))))
}

/// Rejects a pending human approval request.
#[utoipa::path(
    post,
    path = "/api/v1/security/approvals/{id}/reject",
    tag = "security",
    params(("id" = Uuid, Path, description = "Approval request UUID")),
    request_body = DecideApprovalHttpRequest,
    responses(
        (status = 200, description = "Approval request rejected", body = ApprovalRequestDto),
        (status = 403, description = "Forbidden", body = ErrorResponse),
        (status = 409, description = "Expired or already decided", body = ErrorResponse)
    )
)]
pub async fn reject_request(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<DecideApprovalHttpRequest>,
) -> Result<(StatusCode, Json<ApprovalRequestDto>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let aid = parse_uuid_param(&raw_id, "approval_id")?;
    let updated = sec
        .use_case
        .decide_approval_request(
            &caller,
            ApprovalRequestId(aid),
            false,
            body.reason.as_deref(),
        )
        .await?;
    Ok((StatusCode::OK, Json(ApprovalRequestDto::from(updated))))
}

/// Reads recent append-only security audit events (`security:manage` required).
#[utoipa::path(
    get,
    path = "/api/v1/security/audit",
    tag = "security",
    params(ListAuditQuery),
    responses(
        (status = 200, description = "Security audit events", body = Vec<SecurityAuditEventDto>),
        (status = 403, description = "Forbidden", body = ErrorResponse)
    )
)]
pub async fn list_audit_events(
    State(state): State<AppState>,
    Query(query): Query<ListAuditQuery>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<Vec<SecurityAuditEventDto>>), ApiError> {
    let (caller, sec) = require_authenticated_caller(&state, &headers).await?;
    let events = sec
        .use_case
        .list_audit_events(&caller, query.limit.unwrap_or(50))
        .await?;
    Ok((
        StatusCode::OK,
        Json(
            events
                .into_iter()
                .map(SecurityAuditEventDto::from)
                .collect(),
        ),
    ))
}
