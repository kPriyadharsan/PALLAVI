//! SALLAVI HTTP API application crate.

pub mod error;
pub mod middleware;
pub mod openapi;
pub mod routes;
pub mod state;

use axum::Router;
use axum::routing::get;
use sallavi_infrastructure::CorsConfig;
use std::time::Duration;
use utoipa::OpenApi;
use utoipa_swagger_ui::SwaggerUi;

use crate::middleware::apply_http_middleware;
use crate::openapi::ApiDoc;
use crate::routes::health;
use crate::state::AppState;

/// Builds the full versioned Axum router including middleware and OpenAPI/Swagger UI.
pub fn build_router(
    state: AppState,
    cors_config: &CorsConfig,
    request_timeout: Duration,
) -> Result<Router, sallavi_infrastructure::ConfigError> {
    let api_v1 = Router::new()
        .route("/health/live", get(health::health_live))
        .route("/health/ready", get(health::health_ready));

    let router = Router::new()
        .nest("/api/v1", api_v1)
        .merge(SwaggerUi::new("/swagger-ui").url("/api/v1/openapi.json", ApiDoc::openapi()))
        .fallback(error::not_found_handler)
        .with_state(state);

    apply_http_middleware(router, cors_config, request_timeout)
}
