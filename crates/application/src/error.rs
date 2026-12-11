use sallavi_domain::DomainError;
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

    #[error("configuration error: {0}")]
    Configuration(String),
}
