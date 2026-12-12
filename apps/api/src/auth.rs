use axum::http::header::AUTHORIZATION;
use axum::http::{HeaderMap, StatusCode};
use pallavi_domain::{
    ApprovalRequestId, AuthenticatedPrincipal, PolicyAction, PolicyDecision, PolicyEngine,
    ReviewActor,
};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::error::ApiError;
use crate::state::{AppState, SecurityServices};

pub const APPROVAL_ID_HEADER: &str = "x-approval-id";

/// Extracts an optional `X-Approval-Id` UUID header without trusting boolean flags in bodies.
pub fn extract_approval_id(headers: &HeaderMap) -> Result<Option<ApprovalRequestId>, ApiError> {
    let Some(raw) = headers.get(APPROVAL_ID_HEADER) else {
        return Ok(None);
    };
    let text = raw.to_str().map_err(|_| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "x-approval-id header must be valid ASCII UUID",
        )
    })?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "validation_error",
            "x-approval-id header cannot be blank",
        ));
    }
    let parsed = Uuid::parse_str(trimmed).map_err(|err| {
        ApiError::new(
            StatusCode::BAD_REQUEST,
            "validation_error",
            format!("invalid x-approval-id UUID: {err}"),
        )
    })?;
    Ok(Some(ApprovalRequestId(parsed)))
}

/// Extracts a raw bearer token from `Authorization: Bearer <token>`.
pub fn extract_bearer_token(headers: &HeaderMap) -> Result<Option<&str>, ApiError> {
    let Some(header_val) = headers.get(AUTHORIZATION) else {
        return Ok(None);
    };
    let text = header_val.to_str().map_err(|_| {
        ApiError::new(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "malformed Authorization header",
        )
    })?;
    let mut parts = text.splitn(2, ' ');
    let scheme = parts.next().unwrap_or("");
    let token = parts.next().map_or("", str::trim);
    if !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() {
        return Err(ApiError::new(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "Authorization header must use 'Bearer <token>' format",
        ));
    }
    Ok(Some(token))
}

/// Resolves caller identity when API authentication is enabled (`PALLAVI_AUTH_ENABLED=true`).
///
/// Returns `Ok(None)` ONLY when authentication is explicitly disabled in local loopback development
/// or in handler unit tests constructed without `SecurityServices`.
pub async fn resolve_caller_if_enabled(
    state: &AppState,
    headers: &HeaderMap,
) -> Result<Option<AuthenticatedPrincipal>, ApiError> {
    let Some(sec) = &state.security_services else {
        return Ok(None);
    };
    if !sec.auth_enabled {
        // Even in dev-disabled mode, validate a supplied bearer token if present so identity isn't ignored.
        if let Some(token) = extract_bearer_token(headers)? {
            let principal = sec.use_case.authenticate_token(token).await?;
            return Ok(Some(principal));
        }
        return Ok(None);
    }

    let token = extract_bearer_token(headers)?.ok_or_else(|| {
        ApiError::new(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "missing Bearer API token in Authorization header",
        )
    })?;
    let principal = sec.use_case.authenticate_token(token).await?;
    Ok(Some(principal))
}

/// Strictly requires an authenticated principal regardless of dev toggle (used on `/api/v1/security/*`).
pub async fn require_authenticated_caller<'a>(
    state: &'a AppState,
    headers: &HeaderMap,
) -> Result<(AuthenticatedPrincipal, &'a SecurityServices), ApiError> {
    let sec = state.security_services.as_ref().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "security_unavailable",
            "security governance services are not configured",
        )
    })?;
    let token = extract_bearer_token(headers)?.ok_or_else(|| {
        ApiError::new(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "missing Bearer API token in Authorization header",
        )
    })?;
    let principal = sec.use_case.authenticate_token(token).await?;
    Ok((principal, sec))
}

/// Authorizes `action` for an optional authenticated caller and resolves approval requirement outcome.
///
/// Returns `Ok(true)` if an explicit approval-gated protected execution path is required.
pub async fn enforce_policy(
    state: &AppState,
    caller: Option<&AuthenticatedPrincipal>,
    action: PolicyAction,
    approval_id: Option<ApprovalRequestId>,
    resource_kind: &str,
    resource_id: Option<&str>,
) -> Result<bool, ApiError> {
    let (Some(sec), Some(principal)) = (&state.security_services, caller) else {
        return Ok(false);
    };
    let decision = PolicyEngine::evaluate(principal, action);
    sec.use_case
        .authorize_action(principal, action, approval_id, resource_kind, resource_id)
        .await?;
    Ok(matches!(decision, PolicyDecision::RequireApproval { .. }))
}

/// Derives `ReviewActor` strictly from verified auth context (ignoring arbitrary body labels when authenticated).
pub fn resolve_review_actor(
    caller: Option<&AuthenticatedPrincipal>,
    unauthenticated_dev_label: Option<&str>,
) -> Result<ReviewActor, ApiError> {
    match caller {
        Some(principal) => Ok(ReviewActor::from_authenticated_principal(principal)?),
        None => Ok(ReviewActor::local_dev_reviewer(unauthenticated_dev_label)?),
    }
}

/// Canonical payload JSON helpers shared between approval request creation and protected execution.
pub fn approval_payload_for_id(field: &str, id: Uuid) -> Value {
    json!({ field: id.to_string() })
}

pub fn approval_payload_for_version(
    target_id: Uuid,
    content: &str,
    memory_type: Option<&str>,
) -> Value {
    json!({
        "target_memory_id": target_id.to_string(),
        "content": content,
        "memory_type": memory_type,
    })
}

pub fn approval_payload_for_review_resolve(
    review_id: Uuid,
    decision: &str,
    canonical_memory_id: Option<Uuid>,
    archive_memory_id: Option<Uuid>,
) -> Value {
    json!({
        "review_id": review_id.to_string(),
        "decision": decision,
        "canonical_memory_id": canonical_memory_id.map(|u| u.to_string()),
        "archive_memory_id": archive_memory_id.map(|u| u.to_string()),
    })
}
