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
    AiWorkerConfig, AppConfig, ConfigError, CorsConfig, DatabaseConfig, Environment,
    IndexingConfig, IngestionConfig, LogFormat, QdrantConfig, RedactedString, ServerConfig,
};
pub use postgres::{
    PgHealthProbe, PgIdempotencyStore, PgMemoryRepository, PgMemorySourceRepository,
    PgOutboxRepository, PgTransactionalMemoryStore, connect_pool, connect_pool_lazy,
    run_migrations,
};
pub use qdrant::{QdrantHealthProbe, QdrantVectorStore};
pub use sqlx::PgPool;
pub use telemetry::init_tracing;
