use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode, header};
use pallavi_api::build_router;
use pallavi_api::state::AppState;
use pallavi_application::{
    CheckReadinessUseCase, DependencyCheckResult, DependencyHealthState, DependencyProbe,
};
use pallavi_infrastructure::CorsConfig;
use serde_json::Value;
use tower::ServiceExt;

struct MockProbe {
    name: &'static str,
    state: DependencyHealthState,
    detail: &'static str,
}

#[async_trait]
impl DependencyProbe for MockProbe {
    fn name(&self) -> &'static str {
        self.name
    }

    async fn check_health(&self) -> DependencyCheckResult {
        DependencyCheckResult {
            name: self.name.to_owned(),
            state: self.state,
            latency_ms: 1,
            detail: self.detail.to_owned(),
        }
    }
}

fn test_cors() -> CorsConfig {
    CorsConfig {
        allowed_origins: vec!["http://localhost:3000".to_owned()],
    }
}

fn build_test_app(
    pg_state: DependencyHealthState,
    qdrant_state: DependencyHealthState,
) -> axum::Router {
    let probes: Vec<Arc<dyn DependencyProbe>> = vec![
        Arc::new(MockProbe {
            name: "postgres",
            state: pg_state,
            detail: if pg_state == DependencyHealthState::Up {
                "connected"
            } else {
                "query failed"
            },
        }),
        Arc::new(MockProbe {
            name: "qdrant",
            state: qdrant_state,
            detail: if qdrant_state == DependencyHealthState::Up {
                "connected (v1.13)"
            } else {
                "unreachable"
            },
        }),
    ];
    let state = AppState::new(Arc::new(CheckReadinessUseCase::new(probes)));
    build_router(state, &test_cors(), Duration::from_secs(5)).expect("router builds cleanly")
}

async fn response_json(response: axum::response::Response) -> Value {
    let bytes = to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    serde_json::from_slice(&bytes).expect("valid json")
}

#[tokio::test]
async fn health_live_returns_ok_and_request_id() {
    let app = build_test_app(DependencyHealthState::Down, DependencyHealthState::Down);

    let response = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/health/live")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.headers().contains_key("x-request-id"));

    let json = response_json(response).await;
    assert_eq!(json["status"], "ok");
    assert_eq!(json["service"], "pallavi-api");
}

#[tokio::test]
async fn health_ready_returns_ok_when_all_dependencies_up() {
    let app = build_test_app(DependencyHealthState::Up, DependencyHealthState::Up);

    let response = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/health/ready")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let json = response_json(response).await;
    assert_eq!(json["status"], "ready");
    assert_eq!(json["dependencies"]["postgres"]["status"], "up");
    assert_eq!(json["dependencies"]["qdrant"]["status"], "up");
}

#[tokio::test]
async fn health_ready_returns_503_when_any_dependency_down() {
    let app = build_test_app(DependencyHealthState::Up, DependencyHealthState::Down);

    let response = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/health/ready")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let json = response_json(response).await;
    assert_eq!(json["status"], "degraded");
    assert_eq!(json["dependencies"]["postgres"]["status"], "up");
    assert_eq!(json["dependencies"]["qdrant"]["status"], "down");
}

#[tokio::test]
async fn openapi_spec_and_swagger_ui_are_served() {
    let app = build_test_app(DependencyHealthState::Up, DependencyHealthState::Up);

    let spec_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/openapi.json")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(spec_res.status(), StatusCode::OK);
    let spec_json = response_json(spec_res).await;
    assert_eq!(spec_json["info"]["title"], "PALLAVI Core API");
    assert!(spec_json["paths"]["/api/v1/health/live"].is_object());
    assert!(spec_json["paths"]["/api/v1/health/ready"].is_object());

    let ui_res = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/swagger-ui/")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(ui_res.status(), StatusCode::OK);
}

#[tokio::test]
async fn restrictive_cors_only_echoes_allowed_origin() {
    let app = build_test_app(DependencyHealthState::Up, DependencyHealthState::Up);

    let allowed_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/health/live")
                .header(header::ORIGIN, "http://localhost:3000")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(
        allowed_res
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("http://localhost:3000")
    );

    let disallowed_res = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/health/live")
                .header(header::ORIGIN, "https://evil.example.com")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert!(
        disallowed_res
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );
}
