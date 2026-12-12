use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use pallavi_application::ApplicationError;
use pallavi_domain::DomainError;
use serde::Serialize;
use utoipa::ToSchema;

/// Structured API error detail returned in error responses.
#[derive(Debug, Serialize, ToSchema)]
pub struct ErrorDetail {
    pub code: &'static str,
    pub message: String,
}

/// Top-level JSON error envelope returned by the PALLAVI API.
#[derive(Debug, Serialize, ToSchema)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

/// Centralized API error mapping internal failures to safe HTTP status codes and payloads.
#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
}

impl ApiError {
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found", message)
    }

    pub fn internal() -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "an unexpected internal error occurred",
        )
    }
}

impl From<DomainError> for ApiError {
    fn from(err: DomainError) -> Self {
        Self::from(ApplicationError::from(err))
    }
}

impl From<ApplicationError> for ApiError {
    fn from(err: ApplicationError) -> Self {
        match err {
            ApplicationError::Domain(domain_err) => match domain_err {
                DomainError::Validation(msg) => {
                    Self::new(StatusCode::BAD_REQUEST, "validation_error", msg)
                }
                DomainError::NotFound { entity, id } => {
                    Self::not_found(format!("{entity} '{id}' was not found"))
                }
                DomainError::Conflict(msg) => Self::new(StatusCode::CONFLICT, "conflict", msg),
                DomainError::InvalidStateTransition(msg) => {
                    Self::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_state", msg)
                }
            },
            ApplicationError::Persistence(ref msg) => {
                tracing::error!(error = %msg, "persistence error handled by API");
                Self::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "database_unavailable",
                    "authoritative memory database unavailable",
                )
            }
            ApplicationError::VectorStore(ref msg) => {
                tracing::error!(error = %msg, "vector store error handled by API");
                Self::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "vector_store_unavailable",
                    "vector database unavailable",
                )
            }
            ApplicationError::ExtractionNotConfigured(msg) => Self::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "extraction_not_configured",
                msg,
            ),
            ApplicationError::ExtractionTimeout(msg) => {
                Self::new(StatusCode::GATEWAY_TIMEOUT, "extraction_timeout", msg)
            }
            ApplicationError::InvalidExtractionResponse(ref msg) => {
                tracing::error!(error = %msg, "invalid extraction response handled by API");
                Self::new(
                    StatusCode::BAD_GATEWAY,
                    "invalid_extraction_response",
                    "extraction provider returned an invalid response",
                )
            }
            ApplicationError::UnsupportedMediaType(msg) => Self::new(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported_media_type",
                msg,
            ),
            ApplicationError::IdempotencyConflict(msg) => {
                Self::new(StatusCode::CONFLICT, "idempotency_conflict", msg)
            }
            ApplicationError::Unauthorized(msg) => {
                Self::new(StatusCode::UNAUTHORIZED, "unauthorized", msg)
            }
            ApplicationError::Forbidden(msg) => Self::new(StatusCode::FORBIDDEN, "forbidden", msg),
            ApplicationError::ApprovalRequired { action, reason } => Self::new(
                StatusCode::PRECONDITION_REQUIRED,
                "approval_required",
                format!("action '{action}' requires human approval: {reason}"),
            ),
            ApplicationError::ExternalService(ref msg) => {
                tracing::error!(error = %msg, "external service error handled by API");
                Self::new(
                    StatusCode::BAD_GATEWAY,
                    "upstream_service_error",
                    "upstream AI service request failed",
                )
            }
            ApplicationError::Configuration(ref msg) => {
                tracing::error!(error = %msg, "configuration error handled by API");
                Self::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "configuration_error",
                    msg.clone(),
                )
            }
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = Json(ErrorResponse {
            error: ErrorDetail {
                code: self.code,
                message: self.message,
            },
        });
        (self.status, body).into_response()
    }
}

/// Fallback JSON handler for unknown routes.
pub async fn not_found_handler() -> ApiError {
    ApiError::not_found("requested endpoint does not exist")
}
