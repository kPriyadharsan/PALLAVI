use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::header::{CACHE_CONTROL, HeaderName, HeaderValue};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use chrono::{DateTime, Utc};
use futures_core::Stream;
use pallavi_application::{ApplicationError, DeferredRunIdempotency, PendingRunIdempotency};
use pallavi_domain::{
    AgentMessage, AgentRun, AgentRunCheckpoint, AgentRunEvent, AgentRunId, AgentSession,
    AgentSessionId, PolicyAction,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{broadcast, mpsc};
use tokio::time::MissedTickBehavior;
use utoipa::{IntoParams, ToSchema};
use uuid::Uuid;

use crate::auth::{enforce_policy, require_authenticated_caller, resolve_caller_if_enabled};
use crate::error::{ApiError, ErrorResponse};
use crate::routes::memories::{
    acquire_idempotency_for_store, hash_request_payload, parse_uuid_param, serialize_exact_json,
};
use crate::state::{AgentServices, AppState};

const LAST_EVENT_ID_HEADER: &str = "last-event-id";

/// Operational health & non-secret LLM provider status for the M07.1 agent runtime.
#[derive(Debug, Serialize, ToSchema)]
pub struct AgentRuntimeHealthHttpResponse {
    pub runtime_enabled: bool,
    pub agent_key: String,
    pub max_concurrent_runs: usize,
    pub max_input_chars: usize,
    pub history_limit: u32,
    pub configured: bool,
    pub available: bool,
    pub status: String,
    pub provider: String,
    pub model: String,
    pub detail: String,
}

/// Request payload for `POST /api/v1/agent/sessions`.
#[derive(Debug, Default, Deserialize, Serialize, ToSchema)]
pub struct CreateAgentSessionHttpRequest {
    #[schema(example = "Architecture Discussion")]
    pub title: Option<String>,
}

/// Request payload for `POST /api/v1/agent/sessions/{session_id}/runs`.
#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct StartAgentRunHttpRequest {
    #[schema(example = "Summarize what you know about my Rust setup.")]
    pub input: String,
}

/// Optional request payload for `POST /api/v1/agent/runs/{run_id}/cancel` or `/resume`.
#[derive(Debug, Default, Deserialize, Serialize, ToSchema)]
pub struct AgentRunReasonHttpRequest {
    pub reason: Option<String>,
}

/// Serializable agent conversation session DTO.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct AgentSessionDto {
    pub id: Uuid,
    pub principal_id: Uuid,
    pub agent_definition_id: Uuid,
    pub title: Option<String>,
    pub status: String,
    pub next_message_sequence: i64,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub last_activity_at: DateTime<Utc>,
}

impl From<&AgentSession> for AgentSessionDto {
    fn from(s: &AgentSession) -> Self {
        Self {
            id: s.id.0,
            principal_id: s.principal_id.0,
            agent_definition_id: s.agent_definition_id.0,
            title: s.title.clone(),
            status: s.status.as_str().to_owned(),
            next_message_sequence: s.next_message_sequence,
            created_at: s.created_at,
            updated_at: s.updated_at,
            last_activity_at: s.last_activity_at,
        }
    }
}

/// Paginated list response for `GET /api/v1/agent/sessions`.
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct AgentSessionListHttpResponse {
    pub sessions: Vec<AgentSessionDto>,
    pub limit: u32,
    pub offset: u32,
}

/// Serializable persisted message DTO inside a session.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct AgentMessageDto {
    pub id: Uuid,
    pub session_id: Uuid,
    pub run_id: Uuid,
    pub attempt_number: i32,
    pub role: String,
    pub content: String,
    pub message_sequence: i64,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub input_tokens: Option<i32>,
    pub output_tokens: Option<i32>,
    pub finish_reason: Option<String>,
    pub created_at: DateTime<Utc>,
}

impl From<&AgentMessage> for AgentMessageDto {
    fn from(m: &AgentMessage) -> Self {
        Self {
            id: m.id.0,
            session_id: m.session_id.0,
            run_id: m.run_id.0,
            attempt_number: m.attempt_number,
            role: m.role.as_str().to_owned(),
            content: m.content.clone(),
            message_sequence: m.message_sequence,
            provider: m.provider.clone(),
            model: m.model.clone(),
            input_tokens: m.input_tokens,
            output_tokens: m.output_tokens,
            finish_reason: m.finish_reason.clone(),
            created_at: m.created_at,
        }
    }
}

/// Paginated session conversation history response.
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct AgentSessionMessagesHttpResponse {
    pub session_id: Uuid,
    pub messages: Vec<AgentMessageDto>,
    pub limit: u32,
    pub offset: u32,
}

/// Serializable durable agent execution run DTO.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct AgentRunDto {
    pub id: Uuid,
    pub session_id: Uuid,
    pub requesting_principal_id: Uuid,
    pub agent_definition_id: Uuid,
    pub status: String,
    pub provider: String,
    pub model: String,
    pub attempt_number: i32,
    pub worker_instance_id: Option<String>,
    pub next_event_sequence: i64,
    pub last_heartbeat_at: Option<DateTime<Utc>>,
    pub started_at: Option<DateTime<Utc>>,
    pub completed_at: Option<DateTime<Utc>>,
    pub failure_code: Option<String>,
    pub failure_message: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl From<&AgentRun> for AgentRunDto {
    fn from(r: &AgentRun) -> Self {
        Self {
            id: r.id.0,
            session_id: r.session_id.0,
            requesting_principal_id: r.requesting_principal_id.0,
            agent_definition_id: r.agent_definition_id.0,
            status: r.status.as_str().to_owned(),
            provider: r.provider.clone(),
            model: r.model.clone(),
            attempt_number: r.attempt_number,
            worker_instance_id: r.worker_instance_id.clone(),
            next_event_sequence: r.next_event_sequence,
            last_heartbeat_at: r.last_heartbeat_at,
            started_at: r.started_at,
            completed_at: r.completed_at,
            failure_code: r.failure_code.clone(),
            failure_message: r.failure_message.clone(),
            created_at: r.created_at,
            updated_at: r.updated_at,
        }
    }
}

/// Serializable latest execution checkpoint DTO.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct AgentRunCheckpointDto {
    pub id: Uuid,
    pub run_id: Uuid,
    pub attempt_number: i32,
    pub checkpoint_version: i32,
    pub execution_phase: String,
    pub last_event_sequence: i64,
    pub message_cursor: i64,
    pub state_snapshot: Value,
    pub created_at: DateTime<Utc>,
}

impl From<&AgentRunCheckpoint> for AgentRunCheckpointDto {
    fn from(cp: &AgentRunCheckpoint) -> Self {
        Self {
            id: cp.id.0,
            run_id: cp.run_id.0,
            attempt_number: cp.attempt_number,
            checkpoint_version: cp.checkpoint_version,
            execution_phase: cp.execution_phase.as_str().to_owned(),
            last_event_sequence: cp.last_event_sequence,
            message_cursor: cp.message_cursor,
            state_snapshot: cp.state_snapshot.clone(),
            created_at: cp.created_at,
        }
    }
}

/// Serializable SSE event payload DTO.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct AgentRunEventDto {
    pub id: Uuid,
    pub run_id: Uuid,
    pub sequence_number: i64,
    pub event_type: String,
    pub payload: Value,
    pub created_at: DateTime<Utc>,
}

impl From<&AgentRunEvent> for AgentRunEventDto {
    fn from(ev: &AgentRunEvent) -> Self {
        Self {
            id: ev.id.0,
            run_id: ev.run_id.0,
            sequence_number: ev.sequence_number,
            event_type: ev.event_type.as_str().to_owned(),
            payload: ev.payload.clone(),
            created_at: ev.created_at,
        }
    }
}

/// Response returned when queuing a new sequential run (`202 Accepted`).
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct CreateAgentRunHttpResponse {
    pub run: AgentRunDto,
    pub user_message: AgentMessageDto,
    pub stream_url: String,
}

/// Detailed run state + latest checkpoint response.
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct AgentRunDetailHttpResponse {
    pub run: AgentRunDto,
    pub latest_checkpoint: Option<AgentRunCheckpointDto>,
    pub stream_url: String,
}

/// Explicit run cancellation response.
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct CancelAgentRunHttpResponse {
    pub run: AgentRunDto,
    pub cancelled: bool,
    pub already_terminal: bool,
}

/// Run resume response (`202 Accepted`).
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct ResumeAgentRunHttpResponse {
    pub run: AgentRunDto,
    pub resumed: bool,
    pub stream_url: String,
}

#[derive(Debug, Deserialize, IntoParams)]
pub struct AgentPaginationParams {
    pub limit: Option<u32>,
    pub offset: Option<u32>,
}

#[derive(Debug, Deserialize, IntoParams)]
pub struct AgentRunEventsParams {
    pub after_sequence: Option<i64>,
}

fn require_agent_services(state: &AppState) -> Result<&AgentServices, ApiError> {
    state.agent_services.as_ref().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "agent_runtime_unavailable",
            "agent runtime services are not configured",
        )
    })
}

/// Reports non-secret Agent Runtime and hosted Gemini readiness state.
#[utoipa::path(
    get,
    path = "/api/v1/agent/health",
    tag = "agent",
    responses(
        (status = 200, description = "Agent Runtime and LLM configuration status", body = AgentRuntimeHealthHttpResponse),
        (status = 503, description = "Agent Runtime services unavailable", body = ErrorResponse)
    )
)]
pub async fn agent_health(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<AgentRuntimeHealthHttpResponse>), ApiError> {
    let services = require_agent_services(&state)?;
    let caller = resolve_caller_if_enabled(&state, &headers).await?;
    let _ = enforce_policy(
        &state,
        caller.as_ref(),
        PolicyAction::IndexingRead,
        None,
        "agent_health",
        None,
    )
    .await?;

    let settings = services.supervisor.settings();
    let provider_health = services.model_provider.health().await;

    Ok((
        StatusCode::OK,
        Json(AgentRuntimeHealthHttpResponse {
            runtime_enabled: settings.enabled,
            agent_key: settings.default_agent_key.clone(),
            max_concurrent_runs: settings.max_concurrent_runs,
            max_input_chars: settings.max_input_chars,
            history_limit: settings.history_limit,
            configured: provider_health.configured,
            available: settings.enabled && provider_health.available,
            status: if settings.enabled {
                provider_health.status
            } else {
                "runtime_disabled".to_owned()
            },
            provider: provider_health.provider,
            model: provider_health.model,
            detail: provider_health.detail,
        }),
    ))
}

/// Creates a new principal-owned independent agent conversation session.
#[utoipa::path(
    post,
    path = "/api/v1/agent/sessions",
    tag = "agent",
    request_body = CreateAgentSessionHttpRequest,
    responses(
        (status = 201, description = "Independent agent session created", body = AgentSessionDto),
        (status = 400, description = "Invalid session title", body = ErrorResponse),
        (status = 401, description = "Missing or invalid Bearer token", body = ErrorResponse),
        (status = 403, description = "Missing capability agent:session:create", body = ErrorResponse)
    )
)]
pub async fn create_agent_session(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Option<Json<CreateAgentSessionHttpRequest>>,
) -> Result<(StatusCode, Json<AgentSessionDto>), ApiError> {
    let services = require_agent_services(&state)?;
    let (caller, _) = require_authenticated_caller(&state, &headers).await?;
    let title = body.and_then(|Json(req)| req.title);
    let session = services
        .session_manager
        .create_session(&caller, title.as_deref())
        .await?;
    Ok((StatusCode::CREATED, Json(AgentSessionDto::from(&session))))
}

/// Lists sessions belonging strictly to the authenticated caller principal.
#[utoipa::path(
    get,
    path = "/api/v1/agent/sessions",
    tag = "agent",
    params(AgentPaginationParams),
    responses(
        (status = 200, description = "Principal-scoped sessions list", body = AgentSessionListHttpResponse),
        (status = 401, description = "Missing or invalid Bearer token", body = ErrorResponse),
        (status = 403, description = "Missing capability agent:session:read", body = ErrorResponse)
    )
)]
pub async fn list_agent_sessions(
    State(state): State<AppState>,
    Query(params): Query<AgentPaginationParams>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<AgentSessionListHttpResponse>), ApiError> {
    let services = require_agent_services(&state)?;
    let (caller, _) = require_authenticated_caller(&state, &headers).await?;
    let limit = params.limit.unwrap_or(50).clamp(1, 200);
    let offset = params.offset.unwrap_or(0);
    let sessions = services
        .session_manager
        .list_sessions(&caller, limit, offset)
        .await?;
    Ok((
        StatusCode::OK,
        Json(AgentSessionListHttpResponse {
            sessions: sessions.iter().map(AgentSessionDto::from).collect(),
            limit,
            offset,
        }),
    ))
}

/// Returns metadata for an authenticated caller's session.
#[utoipa::path(
    get,
    path = "/api/v1/agent/sessions/{session_id}",
    tag = "agent",
    params(("session_id" = Uuid, Path, description = "Agent session UUID")),
    responses(
        (status = 200, description = "Session metadata", body = AgentSessionDto),
        (status = 401, description = "Missing or invalid Bearer token", body = ErrorResponse),
        (status = 403, description = "Forbidden or missing capability", body = ErrorResponse),
        (status = 404, description = "Session not found", body = ErrorResponse)
    )
)]
pub async fn get_agent_session(
    State(state): State<AppState>,
    Path(raw_session_id): Path<String>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<AgentSessionDto>), ApiError> {
    let services = require_agent_services(&state)?;
    let (caller, _) = require_authenticated_caller(&state, &headers).await?;
    let session_id = AgentSessionId(parse_uuid_param(&raw_session_id)?);
    let session = services
        .session_manager
        .get_session(&caller, session_id)
        .await?;
    Ok((StatusCode::OK, Json(AgentSessionDto::from(&session))))
}

/// Lists chronological message turns strictly scoped to one owned session.
#[utoipa::path(
    get,
    path = "/api/v1/agent/sessions/{session_id}/messages",
    tag = "agent",
    params(("session_id" = Uuid, Path, description = "Agent session UUID"), AgentPaginationParams),
    responses(
        (status = 200, description = "Session message history", body = AgentSessionMessagesHttpResponse),
        (status = 401, description = "Missing or invalid Bearer token", body = ErrorResponse),
        (status = 403, description = "Forbidden or missing capability", body = ErrorResponse),
        (status = 404, description = "Session not found", body = ErrorResponse)
    )
)]
pub async fn list_agent_session_messages(
    State(state): State<AppState>,
    Path(raw_session_id): Path<String>,
    Query(params): Query<AgentPaginationParams>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<AgentSessionMessagesHttpResponse>), ApiError> {
    let services = require_agent_services(&state)?;
    let (caller, _) = require_authenticated_caller(&state, &headers).await?;
    let session_id = AgentSessionId(parse_uuid_param(&raw_session_id)?);
    let limit = params.limit.unwrap_or(100).clamp(1, 200);
    let offset = params.offset.unwrap_or(0);
    let messages = services
        .session_manager
        .list_messages(&caller, session_id, limit, offset)
        .await?;
    Ok((
        StatusCode::OK,
        Json(AgentSessionMessagesHttpResponse {
            session_id: session_id.0,
            messages: messages.iter().map(AgentMessageDto::from).collect(),
            limit,
            offset,
        }),
    ))
}

/// Persists the user turn, queues a sequential run inside the session, and starts asynchronous model streaming.
#[utoipa::path(
    post,
    path = "/api/v1/agent/sessions/{session_id}/runs",
    tag = "agent",
    params(
        ("session_id" = Uuid, Path, description = "Target agent session UUID"),
        ("Idempotency-Key" = Option<String>, Header, description = "Optional request-level idempotency key")
    ),
    request_body = StartAgentRunHttpRequest,
    responses(
        (status = 202, description = "Agent run queued and scheduled", body = CreateAgentRunHttpResponse),
        (status = 400, description = "Invalid input text", body = ErrorResponse),
        (status = 401, description = "Missing or invalid Bearer token", body = ErrorResponse),
        (status = 403, description = "Forbidden or missing capability", body = ErrorResponse),
        (status = 404, description = "Session not found", body = ErrorResponse),
        (status = 409, description = "Session already has an active run or Idempotency-Key conflict", body = ErrorResponse),
        (status = 503, description = "LLM API key not configured or runtime unavailable", body = ErrorResponse)
    )
)]
pub async fn start_agent_run(
    State(state): State<AppState>,
    Path(raw_session_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<StartAgentRunHttpRequest>,
) -> Result<Response, ApiError> {
    let services = require_agent_services(&state)?;
    let (caller, _) = require_authenticated_caller(&state, &headers).await?;
    let session_id = AgentSessionId(parse_uuid_param(&raw_session_id)?);

    let endpoint_scope = format!(
        "POST /api/v1/agent/sessions/{}/runs:{}",
        session_id.0, caller.principal_id.0
    );
    let request_hash = hash_request_payload(&(&session_id.0, &body))?;
    let lease = match acquire_idempotency_for_store(
        services.idempotency.as_ref(),
        &headers,
        &endpoint_scope,
        &request_hash,
    )
    .await?
    {
        Ok(lease) => lease,
        Err(cached_response) => return Ok(cached_response),
    };

    let format_body: DeferredRunIdempotency = Box::new(|run, user_message| {
        let dto = CreateAgentRunHttpResponse {
            stream_url: format!("/api/v1/agent/runs/{}/events", run.id.0),
            run: AgentRunDto::from(run),
            user_message: AgentMessageDto::from(user_message),
        };
        serialize_exact_json(&dto)
    });

    let pending_idem = lease.as_ref().map(|l| PendingRunIdempotency {
        lease: l.clone(),
        status_code: StatusCode::ACCEPTED.as_u16(),
        format_body,
    });

    match services
        .supervisor
        .start_run(&caller, session_id, &body.input, pending_idem)
        .await
    {
        Ok(created) => {
            let payload = CreateAgentRunHttpResponse {
                stream_url: format!("/api/v1/agent/runs/{}/events", created.run.id.0),
                run: AgentRunDto::from(&created.run),
                user_message: AgentMessageDto::from(&created.user_message),
            };
            Ok((StatusCode::ACCEPTED, Json(payload)).into_response())
        }
        Err(err) => {
            if let (Some(lease_ref), Some(idem_store)) = (&lease, &services.idempotency) {
                let _ = idem_store.fail_request(lease_ref).await;
            }
            Err(ApiError::from(err))
        }
    }
}

/// Fetches authoritative run state and latest persisted recovery checkpoint.
#[utoipa::path(
    get,
    path = "/api/v1/agent/runs/{run_id}",
    tag = "agent",
    params(("run_id" = Uuid, Path, description = "Agent run UUID")),
    responses(
        (status = 200, description = "Agent run state and latest checkpoint", body = AgentRunDetailHttpResponse),
        (status = 401, description = "Missing or invalid Bearer token", body = ErrorResponse),
        (status = 403, description = "Forbidden or missing capability", body = ErrorResponse),
        (status = 404, description = "Run not found", body = ErrorResponse)
    )
)]
pub async fn get_agent_run(
    State(state): State<AppState>,
    Path(raw_run_id): Path<String>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<AgentRunDetailHttpResponse>), ApiError> {
    let services = require_agent_services(&state)?;
    let (caller, _) = require_authenticated_caller(&state, &headers).await?;
    let run_id = AgentRunId(parse_uuid_param(&raw_run_id)?);
    let (run, checkpoint) = services
        .supervisor
        .get_run_with_checkpoint(&caller, run_id)
        .await?;
    Ok((
        StatusCode::OK,
        Json(AgentRunDetailHttpResponse {
            stream_url: format!("/api/v1/agent/runs/{}/events", run.id.0),
            run: AgentRunDto::from(&run),
            latest_checkpoint: checkpoint.as_ref().map(AgentRunCheckpointDto::from),
        }),
    ))
}

/// Streams real-time and replayed run events over Server-Sent Events (SSE) with `Last-Event-ID` support.
#[utoipa::path(
    get,
    path = "/api/v1/agent/runs/{run_id}/events",
    tag = "agent",
    params(
        ("run_id" = Uuid, Path, description = "Agent run UUID"),
        AgentRunEventsParams,
        ("Last-Event-ID" = Option<String>, Header, description = "Last delivered event sequence number for exact SSE resume")
    ),
    responses(
        (status = 200, description = "SSE event stream (text/event-stream)"),
        (status = 400, description = "Invalid sequence cursor or UUID", body = ErrorResponse),
        (status = 401, description = "Missing or invalid Bearer token", body = ErrorResponse),
        (status = 403, description = "Forbidden or missing capability", body = ErrorResponse),
        (status = 404, description = "Run not found", body = ErrorResponse)
    )
)]
pub async fn stream_agent_run_events(
    State(state): State<AppState>,
    Path(raw_run_id): Path<String>,
    Query(params): Query<AgentRunEventsParams>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let services = require_agent_services(&state)?;
    let (caller, _) = require_authenticated_caller(&state, &headers).await?;
    let run_id = AgentRunId(parse_uuid_param(&raw_run_id)?);
    let after_sequence = resolve_sse_after_sequence(&headers, params.after_sequence)?;

    let (run, replay, live_rx) = services
        .supervisor
        .subscribe_run_events(&caller, run_id, after_sequence)
        .await?;

    let (tx, rx) = mpsc::channel::<Event>(256);
    let supervisor = services.supervisor.clone();
    tokio::spawn(async move {
        pump_run_events_to_sse(supervisor, run, replay, live_rx, after_sequence, tx).await;
    });

    let sse = Sse::new(MpscSseStream { rx }).keep_alive(
        KeepAlive::new()
            .interval(services.sse_heartbeat_interval)
            .text("keepalive"),
    );

    let mut response = sse.into_response();
    response
        .headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response.headers_mut().insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    Ok(response)
}

/// Explicitly cancels a queued, running, or interrupted agent run without erasing prior session history.
#[utoipa::path(
    post,
    path = "/api/v1/agent/runs/{run_id}/cancel",
    tag = "agent",
    params(("run_id" = Uuid, Path, description = "Agent run UUID")),
    request_body = Option<AgentRunReasonHttpRequest>,
    responses(
        (status = 200, description = "Run cancelled or already terminal", body = CancelAgentRunHttpResponse),
        (status = 401, description = "Missing or invalid Bearer token", body = ErrorResponse),
        (status = 403, description = "Forbidden or missing capability agent:run:cancel", body = ErrorResponse),
        (status = 404, description = "Run not found", body = ErrorResponse)
    )
)]
pub async fn cancel_agent_run(
    State(state): State<AppState>,
    Path(raw_run_id): Path<String>,
    headers: HeaderMap,
    body: Option<Json<AgentRunReasonHttpRequest>>,
) -> Result<(StatusCode, Json<CancelAgentRunHttpResponse>), ApiError> {
    let services = require_agent_services(&state)?;
    let (caller, _) = require_authenticated_caller(&state, &headers).await?;
    let run_id = AgentRunId(parse_uuid_param(&raw_run_id)?);
    let reason = body.and_then(|Json(req)| req.reason);
    let outcome = services
        .supervisor
        .cancel_run(&caller, run_id, reason.as_deref())
        .await?;
    Ok((
        StatusCode::OK,
        Json(CancelAgentRunHttpResponse {
            cancelled: !outcome.already_terminal,
            already_terminal: outcome.already_terminal,
            run: AgentRunDto::from(&outcome.run),
        }),
    ))
}

/// Resumes an interrupted agent run safely using persisted checkpoints and duplicate-assistant protection.
#[utoipa::path(
    post,
    path = "/api/v1/agent/runs/{run_id}/resume",
    tag = "agent",
    params(("run_id" = Uuid, Path, description = "Interrupted agent run UUID")),
    request_body = Option<AgentRunReasonHttpRequest>,
    responses(
        (status = 202, description = "Interrupted run re-queued for execution", body = ResumeAgentRunHttpResponse),
        (status = 401, description = "Missing or invalid Bearer token", body = ErrorResponse),
        (status = 403, description = "Forbidden or missing capability agent:run:resume", body = ErrorResponse),
        (status = 404, description = "Run not found", body = ErrorResponse),
        (status = 409, description = "Run is not interrupted or another run is active", body = ErrorResponse),
        (status = 422, description = "Invalid run state transition", body = ErrorResponse)
    )
)]
pub async fn resume_agent_run(
    State(state): State<AppState>,
    Path(raw_run_id): Path<String>,
    headers: HeaderMap,
    body: Option<Json<AgentRunReasonHttpRequest>>,
) -> Result<(StatusCode, Json<ResumeAgentRunHttpResponse>), ApiError> {
    let services = require_agent_services(&state)?;
    let (caller, _) = require_authenticated_caller(&state, &headers).await?;
    let run_id = AgentRunId(parse_uuid_param(&raw_run_id)?);
    let reason = body.and_then(|Json(req)| req.reason);
    let outcome = services
        .supervisor
        .resume_run(&caller, run_id, reason.as_deref())
        .await?;
    Ok((
        StatusCode::ACCEPTED,
        Json(ResumeAgentRunHttpResponse {
            resumed: true,
            stream_url: format!("/api/v1/agent/runs/{}/events", outcome.run.id.0),
            run: AgentRunDto::from(&outcome.run),
        }),
    ))
}

struct MpscSseStream {
    rx: mpsc::Receiver<Event>,
}

impl Stream for MpscSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(ev)) => Poll::Ready(Some(Ok(ev))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

fn resolve_sse_after_sequence(
    headers: &HeaderMap,
    query_after: Option<i64>,
) -> Result<i64, ApiError> {
    if let Some(raw_hdr) = headers.get(LAST_EVENT_ID_HEADER) {
        let text = raw_hdr.to_str().map_err(|_| {
            ApiError::new(
                StatusCode::BAD_REQUEST,
                "validation_error",
                "Last-Event-ID header must be valid ASCII",
            )
        })?;
        let parsed = text.trim().parse::<i64>().map_err(|_| {
            ApiError::new(
                StatusCode::BAD_REQUEST,
                "validation_error",
                "Last-Event-ID header must be a non-negative integer sequence",
            )
        })?;
        if parsed < 0 {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "validation_error",
                "Last-Event-ID cannot be negative",
            ));
        }
        return Ok(parsed);
    }

    if let Some(seq) = query_after {
        if seq < 0 {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "validation_error",
                "after_sequence cannot be negative",
            ));
        }
        return Ok(seq);
    }

    Ok(0)
}

fn to_sse_event(ev: &AgentRunEvent) -> Event {
    let payload =
        serde_json::to_string(&AgentRunEventDto::from(ev)).unwrap_or_else(|_| "{}".to_owned());
    Event::default()
        .id(ev.sequence_number.to_string())
        .event(ev.event_type.as_str())
        .data(payload)
}

async fn flush_persisted_catchup(
    supervisor: &pallavi_application::AgentRuntimeSupervisor,
    run_id: AgentRunId,
    last_seq: &mut i64,
    tx: &mpsc::Sender<Event>,
) -> Result<bool, ApplicationError> {
    let missed = supervisor
        .list_run_events_after_internal(run_id, *last_seq)
        .await?;
    for ev in missed {
        if ev.sequence_number <= *last_seq {
            continue;
        }
        *last_seq = ev.sequence_number;
        let is_term = ev.event_type.is_terminal_run_event();
        if tx.send(to_sse_event(&ev)).await.is_err() {
            return Ok(true);
        }
        if is_term {
            return Ok(true);
        }
    }
    Ok(false)
}

async fn pump_run_events_to_sse(
    supervisor: std::sync::Arc<pallavi_application::AgentRuntimeSupervisor>,
    initial_run: AgentRun,
    replay: Vec<AgentRunEvent>,
    mut live_rx: broadcast::Receiver<AgentRunEvent>,
    initial_after_seq: i64,
    tx: mpsc::Sender<Event>,
) {
    let run_id = initial_run.id;
    let mut last_seq = initial_after_seq;

    for ev in replay {
        if ev.sequence_number <= last_seq {
            continue;
        }
        last_seq = ev.sequence_number;
        let is_term = ev.event_type.is_terminal_run_event();
        if tx.send(to_sse_event(&ev)).await.is_err() {
            return;
        }
        if is_term {
            return;
        }
    }

    if initial_run.status.is_terminal() {
        let _ = flush_persisted_catchup(&supervisor, run_id, &mut last_seq, &tx).await;
        return;
    }

    let mut catchup_tick = tokio::time::interval(Duration::from_secs(2));
    catchup_tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            recv = live_rx.recv() => {
                match recv {
                    Ok(ev) => {
                        if ev.sequence_number <= last_seq {
                            continue;
                        }
                        last_seq = ev.sequence_number;
                        let is_term = ev.event_type.is_terminal_run_event();
                        if tx.send(to_sse_event(&ev)).await.is_err() || is_term {
                            return;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        if flush_persisted_catchup(&supervisor, run_id, &mut last_seq, &tx)
                            .await
                            .unwrap_or(false)
                        {
                            return;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        let _ = flush_persisted_catchup(&supervisor, run_id, &mut last_seq, &tx).await;
                        return;
                    }
                }
            }
            _ = catchup_tick.tick() => {
                if flush_persisted_catchup(&supervisor, run_id, &mut last_seq, &tx)
                    .await
                    .unwrap_or(false)
                {
                    return;
                }
                if let Ok(Some(cur)) = supervisor.get_run_internal(run_id).await
                    && cur.status.is_terminal()
                {
                    let _ = flush_persisted_catchup(&supervisor, run_id, &mut last_seq, &tx).await;
                    return;
                }
            }
            () = tx.closed() => {
                // Client disconnected: keep the background run alive cleanly.
                return;
            }
        }
    }
}
