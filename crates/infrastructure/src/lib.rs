//! Infrastructure layer for PALLAVI.
//!
//! Provides concrete implementations of application ports for PostgreSQL, Qdrant,
//! environment configuration, structured tracing, and Python AI worker communication.

pub mod ai_worker;
pub mod config;
pub mod llm;
pub mod personality;
pub mod postgres;
pub mod qdrant;
pub mod telemetry;

pub use ai_worker::HttpAiWorkerClient;
pub use config::{
    AgentRuntimeConfig, AiWorkerConfig, AppConfig, AuthConfig, BootstrapMode, ConfigError,
    ContextConfig, CorsConfig, DatabaseConfig, Environment, IndexingConfig, IngestionConfig,
    LlmConfig, LogFormat, PersonalityConfig, QdrantConfig, RedactedString, RerankConfig,
    ServerConfig, TestDatabaseConfig, TestInfraConfig, configured_dev_database_name_from_env,
    validate_test_database_identity,
};
pub use llm::{GeminiModelConfig, GeminiModelProvider};
pub use personality::{
    ManifestProfileEntry, PersonalityLoadError, PersonalityManifest, load_character_profile,
    load_startup_personality_profile,
};
pub use postgres::{
    PgAgentRuntimeStore, PgHealthProbe, PgIdempotencyStore, PgMemoryRepository,
    PgMemoryReviewStore, PgMemorySourceRepository, PgOutboxRepository, PgSecurityStore,
    PgTransactionalMemoryStore, connect_pool, connect_pool_lazy, run_migrations,
};
pub use qdrant::{QdrantHealthProbe, QdrantVectorStore};
pub use sqlx::PgPool;
pub use telemetry::init_tracing;
