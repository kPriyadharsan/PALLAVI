use std::collections::BTreeMap;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use chrono::{DateTime, Utc};
use sallavi_application::DependencyHealthState;
use serde::Serialize;
use utoipa::ToSchema;

use crate::state::AppState;

/// Liveness probe response payload.
#[derive(Debug, Serialize, ToSchema)]
pub struct LivenessResponse {
    #[schema(example = "ok")]
    pub status: &'static str,
    #[schema(example = "sallavi-api")]
    pub service: &'static str,
    #[schema(example = "0.1.0")]
    pub version: &'static str,
    pub timestamp: DateTime<Utc>,
}

/// Health summary for a single infrastructure dependency.
#[derive(Debug, Serialize, ToSchema)]
pub struct DependencyHealthDto {
    #[schema(example = "up")]
    pub status: &'static str,
    #[schema(example = 2)]
    pub latency_ms: u64,
    #[schema(example = "connected")]
    pub detail: String,
}

/// Readiness probe response payload aggregating database and vector store health.
#[derive(Debug, Serialize, ToSchema)]
pub struct ReadinessResponse {
    #[schema(example = "ready")]
    pub status: &'static str,
    #[schema(example = "sallavi-api")]
    pub service: &'static str,
    #[schema(example = "0.1.0")]
    pub version: &'static str,
    pub timestamp: DateTime<Utc>,
    pub dependencies: BTreeMap<String, DependencyHealthDto>,
}

/// Verifies that the Rust API HTTP process is alive and responsive.
#[utoipa::path(
    get,
    path = "/api/v1/health/live",
    tag = "health",
    responses(
        (status = 200, description = "SALLAVI API is running", body = LivenessResponse)
    )
)]
pub async fn health_live(State(state): State<AppState>) -> (StatusCode, Json<LivenessResponse>) {
    let payload = LivenessResponse {
        status: "ok",
        service: state.service_name,
        version: state.service_version,
        timestamp: Utc::now(),
    };
    (StatusCode::OK, Json(payload))
}

/// Verifies live connectivity to PostgreSQL and Qdrant before accepting traffic.
#[utoipa::path(
    get,
    path = "/api/v1/health/ready",
    tag = "health",
    responses(
        (status = 200, description = "All critical dependencies are ready", body = ReadinessResponse),
        (status = 503, description = "One or more critical dependencies are unreachable", body = ReadinessResponse)
    )
)]
pub async fn health_ready(State(state): State<AppState>) -> (StatusCode, Json<ReadinessResponse>) {
    let report = state.readiness_use_case.execute().await;

    let mut dependencies = BTreeMap::new();
    for dep in report.dependencies {
        let status_label = match dep.state {
            DependencyHealthState::Up => "up",
            DependencyHealthState::Down => "down",
        };
        dependencies.insert(
            dep.name,
            DependencyHealthDto {
                status: status_label,
                latency_ms: dep.latency_ms,
                detail: dep.detail,
            },
        );
    }

    let (http_status, overall_status) = if report.ready {
        (StatusCode::OK, "ready")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "degraded")
    };

    let payload = ReadinessResponse {
        status: overall_status,
        service: state.service_name,
        version: state.service_version,
        timestamp: report.checked_at,
        dependencies,
    };

    (http_status, Json(payload))
}
