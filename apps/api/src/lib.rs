//! PALLAVI HTTP API application crate.

pub mod auth;
pub mod error;
pub mod middleware;
pub mod openapi;
pub mod routes;
pub mod state;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post, put};
use pallavi_domain::max_http_body_bytes_for_limit;
use pallavi_infrastructure::CorsConfig;
use std::time::Duration;
use utoipa::OpenApi;
use utoipa_swagger_ui::SwaggerUi;

use crate::middleware::apply_http_middleware;
use crate::openapi::ApiDoc;
use crate::routes::{health, memories, reviews, security, semantic};
use crate::state::AppState;

/// Builds the full versioned Axum router including middleware and OpenAPI/Swagger UI.
pub fn build_router(
    state: AppState,
    cors_config: &CorsConfig,
    request_timeout: Duration,
) -> Result<Router, pallavi_infrastructure::ConfigError> {
    let max_body_bytes = max_http_body_bytes_for_limit(state.max_document_bytes());

    let api_v1 = Router::new()
        .route("/health/live", get(health::health_live))
        .route("/health/ready", get(health::health_ready))
        .route("/ingestion/health", get(memories::ingestion_health))
        .route("/indexing/health", get(semantic::indexing_health))
        .route(
            "/memories",
            post(memories::create_memory).get(memories::list_memories),
        )
        .route("/memories/ingest", post(memories::ingest_memories))
        .route("/memories/search", post(semantic::search_memories))
        .route("/memories/context", post(semantic::assemble_context))
        .route("/memories/analyze", post(semantic::analyze_memory))
        .route(
            "/memories/reviews",
            post(reviews::create_memory_review).get(reviews::list_memory_reviews),
        )
        .route(
            "/memories/reviews/rescan",
            post(reviews::rescan_stale_reviews),
        )
        .route(
            "/memories/reviews/{review_id}",
            get(reviews::get_memory_review),
        )
        .route(
            "/memories/reviews/{review_id}/resolve",
            post(reviews::resolve_memory_review),
        )
        .route(
            "/memories/duplicates",
            post(reviews::create_duplicate_relationship),
        )
        .route(
            "/memories/duplicates/{relationship_id}/archive",
            post(reviews::archive_duplicate_relationship),
        )
        .route("/memories/reindex", post(semantic::reindex_memories))
        .route(
            "/memories/{id}",
            get(memories::get_memory).delete(memories::delete_memory),
        )
        .route(
            "/memories/{id}/relationships",
            get(reviews::list_memory_relationships),
        )
        .route(
            "/memories/{id}/versions",
            post(memories::create_memory_version),
        )
        .route("/memories/{id}/history", get(memories::get_memory_history))
        .route("/memories/{id}/archive", post(memories::archive_memory))
        .route("/security/me", get(security::get_caller_identity))
        .route(
            "/security/principals",
            get(security::list_principals).post(security::create_principal),
        )
        .route(
            "/security/principals/{id}/capabilities",
            put(security::update_principal_capabilities),
        )
        .route(
            "/security/principals/{id}/credentials",
            get(security::list_principal_credentials),
        )
        .route("/security/credentials", post(security::create_credential))
        .route(
            "/security/credentials/{id}/rotate",
            post(security::rotate_credential),
        )
        .route(
            "/security/credentials/{id}/revoke",
            post(security::revoke_credential),
        )
        .route(
            "/security/approvals",
            get(security::list_approvals).post(security::create_approval),
        )
        .route("/security/approvals/{id}", get(security::get_approval))
        .route(
            "/security/approvals/{id}/approve",
            post(security::approve_request),
        )
        .route(
            "/security/approvals/{id}/reject",
            post(security::reject_request),
        )
        .route("/security/audit", get(security::list_audit_events))
        .layer(DefaultBodyLimit::max(max_body_bytes));

    let router = Router::new()
        .nest("/api/v1", api_v1)
        .merge(SwaggerUi::new("/swagger-ui").url("/api/v1/openapi.json", ApiDoc::openapi()))
        .fallback(error::not_found_handler)
        .with_state(state);

    apply_http_middleware(router, cors_config, request_timeout)
}
