use std::sync::Arc;

use sallavi_application::CheckReadinessUseCase;

/// Shared immutable application state injected into Axum route handlers.
#[derive(Clone)]
pub struct AppState {
    pub service_name: &'static str,
    pub service_version: &'static str,
    pub readiness_use_case: Arc<CheckReadinessUseCase>,
}

impl AppState {
    pub fn new(readiness_use_case: Arc<CheckReadinessUseCase>) -> Self {
        Self {
            service_name: "sallavi-api",
            service_version: env!("CARGO_PKG_VERSION"),
            readiness_use_case,
        }
    }
}
