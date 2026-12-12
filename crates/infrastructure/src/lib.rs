//! Infrastructure layer for PALLAVI.
//!
//! Provides concrete implementations of application ports for PostgreSQL, Qdrant,
//! environment configuration, structured tracing, and Python AI worker communication.

pub mod ai_worker;
pub mod config;
pub mod postgres;
pub mod qdrant;
pub mod telemetry;

pub use ai_worker::HttpAiWorkerClient;
pub use config::{
    AiWorkerConfig, AppConfig, AuthConfig, BootstrapMode, ConfigError, ContextConfig, CorsConfig,
    DatabaseConfig, Environment, IndexingConfig, IngestionConfig, LogFormat, QdrantConfig,
    RedactedString, RerankConfig, ServerConfig, TestDatabaseConfig, TestInfraConfig,
    configured_dev_database_name_from_env, validate_test_database_identity,
};
pub use postgres::{
    PgHealthProbe, PgIdempotencyStore, PgMemoryRepository, PgMemoryReviewStore,
    PgMemorySourceRepository, PgOutboxRepository, PgSecurityStore, PgTransactionalMemoryStore,
    connect_pool, connect_pool_lazy, run_migrations,
};
pub use qdrant::{QdrantHealthProbe, QdrantVectorStore};
pub use sqlx::PgPool;
pub use telemetry::init_tracing;
