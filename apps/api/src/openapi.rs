use utoipa::OpenApi;

use crate::error::{ErrorDetail, ErrorResponse};
use crate::routes::health::{
    __path_health_live, __path_health_ready, DependencyHealthDto, LivenessResponse,
    ReadinessResponse,
};

/// `OpenAPI` 3.1 specification for the SALLAVI HTTP API.
#[derive(OpenApi)]
#[openapi(
    info(
        title = "SALLAVI Core API",
        version = "0.1.0",
        description = "SALLAVI Personal AI Agent infrastructure API — Milestone 01 Foundation",
        license(name = "MIT OR Apache-2.0")
    ),
    tags(
        (name = "health", description = "Liveness and dependency readiness probes")
    ),
    paths(
        health_live,
        health_ready,
    ),
    components(
        schemas(
            LivenessResponse,
            ReadinessResponse,
            DependencyHealthDto,
            ErrorResponse,
            ErrorDetail
        )
    )
)]
pub struct ApiDoc;
