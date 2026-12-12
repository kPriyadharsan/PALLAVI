use std::time::Duration;

use axum::Router;
use axum::http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderName, HeaderValue, Method, StatusCode};
use pallavi_infrastructure::{ConfigError, CorsConfig};
use tower_http::cors::CorsLayer;
use tower_http::request_id::{MakeRequestUuid, PropagateRequestIdLayer, SetRequestIdLayer};
use tower_http::timeout::TimeoutLayer;
use tower_http::trace::TraceLayer;

const REQUEST_ID_HEADER: &str = "x-request-id";
const APPROVAL_ID_HEADER: &str = "x-approval-id";
const IDEMPOTENCY_KEY_HEADER: &str = "idempotency-key";
const LAST_EVENT_ID_HEADER: &str = "last-event-id";

/// Attaches restrictive CORS, request ID propagation, structured HTTP tracing, and request timeouts.
pub fn apply_http_middleware(
    router: Router,
    cors_config: &CorsConfig,
    request_timeout: Duration,
) -> Result<Router, ConfigError> {
    let mut allowed_origins = Vec::with_capacity(cors_config.allowed_origins.len());
    for origin in &cors_config.allowed_origins {
        let header_value =
            HeaderValue::from_str(origin).map_err(|err| ConfigError::InvalidValue {
                key: "CORS_ALLOWED_ORIGINS",
                reason: format!("invalid origin header '{origin}': {err}"),
            })?;
        allowed_origins.push(header_value);
    }

    let x_request_id = HeaderName::from_static(REQUEST_ID_HEADER);
    let x_approval_id = HeaderName::from_static(APPROVAL_ID_HEADER);
    let idempotency_key = HeaderName::from_static(IDEMPOTENCY_KEY_HEADER);
    let last_event_id = HeaderName::from_static(LAST_EVENT_ID_HEADER);

    let cors = CorsLayer::new()
        .allow_origin(allowed_origins)
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PUT,
            Method::PATCH,
            Method::DELETE,
            Method::OPTIONS,
        ])
        .allow_headers([
            AUTHORIZATION,
            CONTENT_TYPE,
            ACCEPT,
            x_request_id.clone(),
            x_approval_id,
            idempotency_key,
            last_event_id,
        ])
        .expose_headers([x_request_id.clone()]);

    Ok(router
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            request_timeout,
        ))
        .layer(cors)
        .layer(TraceLayer::new_for_http())
        .layer(PropagateRequestIdLayer::new(x_request_id.clone()))
        .layer(SetRequestIdLayer::new(x_request_id, MakeRequestUuid)))
}
