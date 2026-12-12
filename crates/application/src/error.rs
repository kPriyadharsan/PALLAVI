use pallavi_domain::DomainError;
use thiserror::Error;

/// Application-layer error abstraction decoupling use cases from concrete adapters.
#[derive(Debug, Error)]
pub enum ApplicationError {
    #[error(transparent)]
    Domain(#[from] DomainError),

    #[error("persistence failure: {0}")]
    Persistence(String),

    #[error("vector store failure: {0}")]
    VectorStore(String),

    #[error("external AI service failure: {0}")]
    ExternalService(String),

    #[error("extraction service is not configured: {0}")]
    ExtractionNotConfigured(String),

    #[error("extraction request timed out: {0}")]
    ExtractionTimeout(String),

    #[error("invalid response from extraction provider: {0}")]
    InvalidExtractionResponse(String),

    #[error("unsupported media type: {0}")]
    UnsupportedMediaType(String),

    #[error("idempotency conflict: {0}")]
    IdempotencyConflict(String),

    #[error("authentication required or invalid credentials: {0}")]
    Unauthorized(String),

    #[error("authorization denied: {0}")]
    Forbidden(String),

    #[error("explicit human approval required for '{action}': {reason}")]
    ApprovalRequired { action: String, reason: String },

    #[error("configuration error: {0}")]
    Configuration(String),
}
