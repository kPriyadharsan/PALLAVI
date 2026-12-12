use std::env;
use std::fmt;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use pallavi_application::{AgentRuntimeSettings, VectorCollectionSpec, VectorDistanceMetric};
use pallavi_domain::{DEFAULT_AGENT_KEY, validate_collection_name};
use thiserror::Error;

use crate::llm::GeminiModelConfig;

/// Secret wrapper that redacts sensitive credentials in logs and `Debug` output.
#[derive(Clone, PartialEq, Eq)]
pub struct RedactedString(String);

impl RedactedString {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for RedactedString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

/// Errors raised while parsing or validating runtime configuration.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error(
        "missing required environment variable: {0} (set it in .env or run .\\scripts\\setup-dev.ps1)"
    )]
    MissingEnv(&'static str),

    #[error("invalid environment variable `{key}`: {reason}")]
    InvalidValue { key: &'static str, reason: String },
}

/// Deployment environment mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Environment {
    Development,
    Staging,
    Production,
}

impl Environment {
    fn parse(raw: &str) -> Result<Self, ConfigError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "development" | "dev" | "local" => Ok(Self::Development),
            "staging" | "stage" => Ok(Self::Staging),
            "production" | "prod" => Ok(Self::Production),
            other => Err(ConfigError::InvalidValue {
                key: "PALLAVI_ENV",
                reason: format!("unsupported value '{other}'"),
            }),
        }
    }
}

/// Structured log formatting option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogFormat {
    Pretty,
    Json,
}

impl LogFormat {
    fn parse(raw: &str) -> Result<Self, ConfigError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pretty" => Ok(Self::Pretty),
            "json" => Ok(Self::Json),
            other => Err(ConfigError::InvalidValue {
                key: "LOG_FORMAT",
                reason: format!("expected 'pretty' or 'json', got '{other}'"),
            }),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub request_timeout: Duration,
}

impl ServerConfig {
    pub fn socket_addr(&self) -> Result<SocketAddr, ConfigError> {
        format!("{}:{}", self.host, self.port)
            .parse::<SocketAddr>()
            .map_err(|err| ConfigError::InvalidValue {
                key: "API_HOST",
                reason: format!("cannot parse bind address: {err}"),
            })
    }
}

#[derive(Debug, Clone)]
pub struct CorsConfig {
    pub allowed_origins: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct DatabaseConfig {
    pub url: RedactedString,
    pub max_connections: u32,
    pub min_connections: u32,
    pub connect_timeout: Duration,
    pub run_migrations_on_startup: bool,
}

/// Isolated PostgreSQL configuration strictly for live integration tests.
///
/// Always loaded from `PALLAVI_TEST_DATABASE_URL` and never falls back to `DATABASE_URL`.
#[derive(Debug, Clone)]
pub struct TestDatabaseConfig {
    pub url: RedactedString,
    pub database_name: String,
    pub max_connections: u32,
    pub min_connections: u32,
    pub connect_timeout: Duration,
}

impl TestDatabaseConfig {
    /// Converts this validated test database config into a `DatabaseConfig` for `connect_pool`.
    #[must_use]
    pub fn to_database_config(&self) -> DatabaseConfig {
        DatabaseConfig {
            url: self.url.clone(),
            max_connections: self.max_connections,
            min_connections: self.min_connections,
            connect_timeout: self.connect_timeout,
            run_migrations_on_startup: true,
        }
    }
}

/// Isolated test infrastructure bundle using `PALLAVI_TEST_DATABASE_URL` plus Qdrant & AI worker config.
#[derive(Debug, Clone)]
pub struct TestInfraConfig {
    pub log_format: LogFormat,
    pub database: TestDatabaseConfig,
    pub qdrant: QdrantConfig,
    pub ai_worker: AiWorkerConfig,
}

#[derive(Debug, Clone)]
pub struct QdrantConfig {
    pub url: String,
    pub api_key: Option<RedactedString>,
    pub timeout: Duration,
    pub init_collection_on_startup: bool,
    pub collection_spec: VectorCollectionSpec,
}

#[derive(Debug, Clone)]
pub struct AiWorkerConfig {
    pub url: String,
    pub timeout: Duration,
    pub extraction_timeout: Duration,
    pub internal_token: Option<RedactedString>,
}

#[derive(Debug, Clone)]
pub struct IngestionConfig {
    pub max_document_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct IndexingConfig {
    pub outbox_worker_enabled: bool,
    pub outbox_poll_interval: Duration,
    pub outbox_batch_size: u32,
    pub outbox_lease_duration: Duration,
    pub rrf_k: u32,
    pub embedding_batch_size: u32,
}

#[derive(Debug, Clone)]
pub struct RerankConfig {
    pub enabled: bool,
    pub candidate_limit: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootstrapMode {
    CliOnly,
    Disabled,
}

impl BootstrapMode {
    fn parse(raw: &str) -> Result<Self, ConfigError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cli_only" | "cli" => Ok(Self::CliOnly),
            "disabled" | "off" => Ok(Self::Disabled),
            other => Err(ConfigError::InvalidValue {
                key: "PALLAVI_BOOTSTRAP_MODE",
                reason: format!("expected 'cli_only' or 'disabled', got '{other}'"),
            }),
        }
    }
}

/// Public API authentication, token expiration, and human approval policy settings.
#[derive(Debug, Clone)]
pub struct AuthConfig {
    pub enabled: bool,
    pub token_ttl: Option<Duration>,
    pub approval_ttl: Duration,
    pub bootstrap_mode: BootstrapMode,
}

#[derive(Debug, Clone)]
pub struct ContextConfig {
    pub default_max_memories: u32,
    pub default_token_budget: usize,
    pub reserved_system_tokens: usize,
    pub reserved_query_tokens: usize,
    pub target_tokenizer: Option<String>,
    pub recency_half_life_days: f64,
    pub weight_relevance: f64,
    pub weight_importance: f64,
    pub weight_recency: f64,
    pub weight_confidence: f64,
}

/// Hosted/external LLM provider configuration (secrets redacted cleanly).
#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub provider: String,
    pub gemini_api_key: Option<RedactedString>,
    pub gemini_model: String,
    pub gemini_base_url: String,
    pub gemini_timeout: Duration,
    pub gemini_temperature: Option<f32>,
    pub gemini_max_output_tokens: Option<u32>,
}

impl LlmConfig {
    /// Converts this validated config section into a [`GeminiModelConfig`].
    #[must_use]
    pub fn to_gemini_config(&self) -> GeminiModelConfig {
        GeminiModelConfig {
            base_url: self.gemini_base_url.clone(),
            api_key: self.gemini_api_key.clone(),
            model: self.gemini_model.clone(),
            timeout: self.gemini_timeout,
            temperature: self.gemini_temperature,
            max_output_tokens: self.gemini_max_output_tokens,
        }
    }
}

/// Durable Agent Runtime orchestration, limits, recovery, and streaming configuration.
#[derive(Debug, Clone)]
pub struct AgentRuntimeConfig {
    pub enabled: bool,
    pub default_agent_key: String,
    pub max_concurrent_runs: usize,
    pub max_active_runs_per_session: u32,
    pub max_input_chars: usize,
    pub history_limit: u32,
    pub run_timeout: Duration,
    pub heartbeat_interval: Duration,
    pub recovery_stale_after: Duration,
    pub sse_heartbeat_interval: Duration,
    pub delta_flush_interval: Duration,
    pub require_memory_context: bool,
    pub live_gemini_test_enabled: bool,
}

impl AgentRuntimeConfig {
    /// Projects infrastructure settings into application-layer [`AgentRuntimeSettings`].
    #[must_use]
    pub fn to_runtime_settings(&self, llm: &LlmConfig) -> AgentRuntimeSettings {
        AgentRuntimeSettings {
            enabled: self.enabled,
            default_agent_key: self.default_agent_key.clone(),
            provider_name: llm.provider.clone(),
            default_model: llm.gemini_model.clone(),
            temperature: llm.gemini_temperature,
            max_output_tokens: llm.gemini_max_output_tokens,
            request_timeout: llm.gemini_timeout,
            run_timeout: self.run_timeout,
            max_concurrent_runs: self.max_concurrent_runs,
            max_input_chars: self.max_input_chars,
            history_limit: self.history_limit,
            heartbeat_interval: self.heartbeat_interval,
            recovery_stale_after: self.recovery_stale_after,
            delta_flush_interval: self.delta_flush_interval,
            require_memory_context: self.require_memory_context,
            ..AgentRuntimeSettings::default()
        }
    }
}

/// Character personality profile loading configuration (M07.2.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersonalityConfig {
    pub enabled: bool,
    pub manifest_path: PathBuf,
    pub profile_version: String,
}

/// Validated runtime configuration loaded from `.env` and process environment variables.
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub environment: Environment,
    pub log_format: LogFormat,
    pub server: ServerConfig,
    pub cors: CorsConfig,
    pub database: DatabaseConfig,
    pub qdrant: QdrantConfig,
    pub ai_worker: AiWorkerConfig,
    pub ingestion: IngestionConfig,
    pub indexing: IndexingConfig,
    pub rerank: RerankConfig,
    pub context: ContextConfig,
    pub auth: AuthConfig,
    pub llm: LlmConfig,
    pub agent_runtime: AgentRuntimeConfig,
    pub personality: PersonalityConfig,
}

impl AppConfig {
    /// Loads configuration after optionally ingesting a local `.env` file.
    pub fn from_env() -> Result<Self, ConfigError> {
        load_dotenv_checked()?;
        Self::from_lookup(|key| env::var(key).ok())
    }

    /// Loads only LLM + live-smoke-test flags without requiring dev `DATABASE_URL`.
    pub fn llm_from_env() -> Result<(LlmConfig, bool), ConfigError> {
        load_dotenv_checked()?;
        Self::llm_from_lookup(|key| env::var(key).ok())
    }

    /// Loads only LLM + live-smoke-test flags from a custom lookup closure.
    pub fn llm_from_lookup<F>(lookup: F) -> Result<(LlmConfig, bool), ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let llm = parse_llm_config(&lookup)?;
        let live_test = parse_bool_or_default(&lookup, "PALLAVI_AGENT_LIVE_GEMINI_TEST", false)?;
        Ok((llm, live_test))
    }

    /// Loads dedicated integration-test database configuration from `.env` and process environment.
    ///
    /// Fails fast if `PALLAVI_TEST_DATABASE_URL` is missing, malformed, or points to a development/system database.
    pub fn test_database_from_env() -> Result<TestDatabaseConfig, ConfigError> {
        load_dotenv_checked()?;
        Self::test_database_from_lookup(|key| env::var(key).ok())
    }

    /// Loads dedicated integration-test database configuration from a custom lookup closure.
    pub fn test_database_from_lookup<F>(lookup: F) -> Result<TestDatabaseConfig, ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        parse_test_database_config(&lookup)
    }

    /// Loads isolated test infrastructure (`PALLAVI_TEST_DATABASE_URL` + Qdrant + AI worker) without dev `DATABASE_URL`.
    pub fn test_infra_from_env() -> Result<TestInfraConfig, ConfigError> {
        load_dotenv_checked()?;
        Self::test_infra_from_lookup(|key| env::var(key).ok())
    }

    /// Loads isolated test infrastructure from a custom lookup closure.
    pub fn test_infra_from_lookup<F>(lookup: F) -> Result<TestInfraConfig, ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let environment = match optional_with_legacy_fallback(&lookup, "PALLAVI_ENV", "SALLAVI_ENV")
        {
            Some(v) => Environment::parse(&v)?,
            None => Environment::Development,
        };
        let log_format = match lookup("LOG_FORMAT") {
            Some(v) if !v.trim().is_empty() => LogFormat::parse(&v)?,
            _ => match environment {
                Environment::Production => LogFormat::Json,
                Environment::Development | Environment::Staging => LogFormat::Pretty,
            },
        };
        let database = parse_test_database_config(&lookup)?;
        let qdrant = parse_qdrant_config(&lookup)?;
        let ai_worker = parse_ai_worker_config(&lookup)?;
        Ok(TestInfraConfig {
            log_format,
            database,
            qdrant,
            ai_worker,
        })
    }

    /// Loads configuration from a custom lookup closure (useful for deterministic unit tests).
    pub fn from_lookup<F>(lookup: F) -> Result<Self, ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let environment = match optional_with_legacy_fallback(&lookup, "PALLAVI_ENV", "SALLAVI_ENV")
        {
            Some(v) => Environment::parse(&v)?,
            None => Environment::Development,
        };

        let log_format = match lookup("LOG_FORMAT") {
            Some(v) if !v.trim().is_empty() => LogFormat::parse(&v)?,
            _ => match environment {
                Environment::Production => LogFormat::Json,
                Environment::Development | Environment::Staging => LogFormat::Pretty,
            },
        };

        let host = non_empty_or_default(&lookup, "API_HOST", "127.0.0.1");
        let port = parse_u16_or_default(&lookup, "API_PORT", 8080)?;
        let request_timeout_secs =
            parse_positive_u64_or_default(&lookup, "API_REQUEST_TIMEOUT_SECS", 30)?;

        let server = ServerConfig {
            host,
            port,
            request_timeout: Duration::from_secs(request_timeout_secs),
        };
        let _ = server.socket_addr()?;

        let cors = CorsConfig {
            allowed_origins: parse_cors_origins(&lookup)?,
        };

        let database = parse_database_config(&lookup)?;
        let qdrant = parse_qdrant_config(&lookup)?;
        let ai_worker = parse_ai_worker_config(&lookup)?;
        let ingestion = parse_ingestion_config(&lookup)?;
        let indexing = parse_indexing_config(&lookup)?;
        let rerank = parse_rerank_config(&lookup)?;
        let context = parse_context_config(&lookup)?;
        let auth = parse_auth_config(&lookup, environment, &server.host)?;
        let llm = parse_llm_config(&lookup)?;
        let agent_runtime = parse_agent_runtime_config(&lookup)?;
        let personality = parse_personality_config(&lookup)?;

        if matches!(environment, Environment::Staging | Environment::Production)
            && ai_worker.internal_token.is_none()
        {
            return Err(ConfigError::MissingEnv("AI_WORKER_INTERNAL_TOKEN"));
        }

        Ok(Self {
            environment,
            log_format,
            server,
            cors,
            database,
            qdrant,
            ai_worker,
            ingestion,
            indexing,
            rerank,
            context,
            auth,
            llm,
            agent_runtime,
            personality,
        })
    }
}

fn non_empty_or_default<F>(lookup: &F, key: &str, default: &str) -> String
where
    F: Fn(&str) -> Option<String>,
{
    match lookup(key) {
        Some(v) if !v.trim().is_empty() => v.trim().to_owned(),
        _ => default.to_owned(),
    }
}

fn optional_non_empty<F>(lookup: &F, key: &str) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    lookup(key)
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

/// Temporary migration alias: prefers `primary` (`PALLAVI_*`), falling back to `legacy` (`SALLAVI_*`).
fn optional_with_legacy_fallback<F>(lookup: &F, primary: &str, legacy: &str) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    optional_non_empty(lookup, primary).or_else(|| optional_non_empty(lookup, legacy))
}

fn parse_positive_u64_value(raw: &str, key: &'static str) -> Result<u64, ConfigError> {
    let parsed = raw
        .parse::<u64>()
        .map_err(|err| ConfigError::InvalidValue {
            key,
            reason: format!("expected positive integer: {err}"),
        })?;
    if parsed == 0 {
        return Err(ConfigError::InvalidValue {
            key,
            reason: "must be greater than 0".to_owned(),
        });
    }
    Ok(parsed)
}

fn parse_u16_or_default<F>(lookup: &F, key: &'static str, default: u16) -> Result<u16, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    match optional_non_empty(lookup, key) {
        None => Ok(default),
        Some(raw) => raw.parse::<u16>().map_err(|err| ConfigError::InvalidValue {
            key,
            reason: format!("expected valid u16 port: {err}"),
        }),
    }
}

fn parse_positive_u64_or_default<F>(
    lookup: &F,
    key: &'static str,
    default: u64,
) -> Result<u64, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    match optional_non_empty(lookup, key) {
        None => Ok(default),
        Some(raw) => parse_positive_u64_value(&raw, key),
    }
}

fn parse_positive_u64_with_legacy_or_default<F>(
    lookup: &F,
    primary: &'static str,
    legacy: &'static str,
    default: u64,
) -> Result<u64, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(raw) = optional_non_empty(lookup, primary) {
        return parse_positive_u64_value(&raw, primary);
    }
    if let Some(raw) = optional_non_empty(lookup, legacy) {
        return parse_positive_u64_value(&raw, legacy);
    }
    Ok(default)
}

fn parse_u32_or_default<F>(lookup: &F, key: &'static str, default: u32) -> Result<u32, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    match optional_non_empty(lookup, key) {
        None => Ok(default),
        Some(raw) => raw.parse::<u32>().map_err(|err| ConfigError::InvalidValue {
            key,
            reason: format!("expected integer: {err}"),
        }),
    }
}

fn parse_bool_or_default<F>(
    lookup: &F,
    key: &'static str,
    default: bool,
) -> Result<bool, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    match optional_non_empty(lookup, key) {
        None => Ok(default),
        Some(raw) => match raw.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            _ => Err(ConfigError::InvalidValue {
                key,
                reason: format!("expected boolean ('true' or 'false'), got '{raw}'"),
            }),
        },
    }
}

fn parse_cors_origins<F>(lookup: &F) -> Result<Vec<String>, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let raw = optional_non_empty(lookup, "CORS_ALLOWED_ORIGINS").unwrap_or_else(|| {
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8080,http://127.0.0.1:8080"
            .to_owned()
    });

    let origins: Vec<String> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();

    if origins.is_empty() {
        return Err(ConfigError::InvalidValue {
            key: "CORS_ALLOWED_ORIGINS",
            reason: "at least one explicit allowed origin is required".to_owned(),
        });
    }

    if origins.iter().any(|origin| origin == "*") {
        return Err(ConfigError::InvalidValue {
            key: "CORS_ALLOWED_ORIGINS",
            reason: "wildcard '*' is disallowed; configure explicit origins".to_owned(),
        });
    }

    Ok(origins)
}

fn load_dotenv_checked() -> Result<(), ConfigError> {
    if let Err(err) = dotenvy::dotenv()
        && !err.not_found()
    {
        return Err(ConfigError::InvalidValue {
            key: ".env",
            reason: "invalid .env syntax (on Windows avoid unescaped backslashes '\\' by using '/' or quotes)".to_owned(),
        });
    }
    Ok(())
}

/// Extracts the PostgreSQL database name from a `postgres://` or `postgresql://` connection string.
fn extract_database_name_from_url(url: &str, key: &'static str) -> Result<String, ConfigError> {
    let remainder = url
        .strip_prefix("postgres://")
        .or_else(|| url.strip_prefix("postgresql://"))
        .ok_or_else(|| ConfigError::InvalidValue {
            key,
            reason: "must start with 'postgres://' or 'postgresql://'".to_owned(),
        })?;

    let without_query = remainder.split(['?', '#']).next().unwrap_or(remainder);
    let (_authority, path) =
        without_query
            .split_once('/')
            .ok_or_else(|| ConfigError::InvalidValue {
                key,
                reason: "must include '/<database_name>' path segment".to_owned(),
            })?;
    let db_name = path.trim_matches('/');
    if db_name.is_empty() || db_name.contains('/') {
        return Err(ConfigError::InvalidValue {
            key,
            reason: "must target a single non-empty database name".to_owned(),
        });
    }
    Ok(db_name.to_owned())
}

/// Resolves the configured development database name without exposing credentials.
pub fn configured_dev_database_name_from_env() -> Option<String> {
    let _ = load_dotenv_checked();
    configured_dev_database_name_from_lookup(&|key| env::var(key).ok())
}

fn configured_dev_database_name_from_lookup<F>(lookup: &F) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(url) = optional_non_empty(lookup, "DATABASE_URL")
        && let Ok(name) = extract_database_name_from_url(&url, "DATABASE_URL")
    {
        return Some(name);
    }
    optional_non_empty(lookup, "POSTGRES_DB")
}

/// Ensures an integration test connection never targets a development or system database.
pub fn validate_test_database_identity(
    actual_db_name: &str,
    expected_db_name: Option<&str>,
    dev_db_name: Option<&str>,
) -> Result<(), ConfigError> {
    let trimmed = actual_db_name.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_TEST_DATABASE_URL",
            reason: "database name cannot be empty".to_owned(),
        });
    }
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "pallavi_memory" | "sallavi_memory" | "postgres" | "template0" | "template1"
    ) {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_TEST_DATABASE_URL",
            reason: format!(
                "refusing to run integration tests against reserved/dev database '{trimmed}'"
            ),
        });
    }
    if let Some(dev_name) = dev_db_name
        && lower == dev_name.trim().to_ascii_lowercase()
    {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_TEST_DATABASE_URL",
            reason: format!(
                "refusing to run integration tests against configured dev database '{trimmed}'"
            ),
        });
    }
    if !lower.contains("test") {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_TEST_DATABASE_URL",
            reason: format!(
                "test database name '{trimmed}' must explicitly contain 'test' (e.g., pallavi_memory_test)"
            ),
        });
    }
    if let Some(expected) = expected_db_name
        && lower != expected.trim().to_ascii_lowercase()
    {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_TEST_DATABASE_URL",
            reason: format!("connected database '{trimmed}' does not match expected '{expected}'"),
        });
    }
    Ok(())
}

fn parse_test_database_config<F>(lookup: &F) -> Result<TestDatabaseConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let url = optional_non_empty(lookup, "PALLAVI_TEST_DATABASE_URL")
        .ok_or(ConfigError::MissingEnv("PALLAVI_TEST_DATABASE_URL"))?;
    let db_name = extract_database_name_from_url(&url, "PALLAVI_TEST_DATABASE_URL")?;
    let dev_db = configured_dev_database_name_from_lookup(lookup);
    validate_test_database_identity(&db_name, None, dev_db.as_deref())?;

    let max_connections = parse_u32_or_default(lookup, "DATABASE_MAX_CONNECTIONS", 10)?;
    let min_connections = parse_u32_or_default(lookup, "DATABASE_MIN_CONNECTIONS", 1)?;
    if max_connections == 0 || min_connections > max_connections {
        return Err(ConfigError::InvalidValue {
            key: "DATABASE_MIN_CONNECTIONS",
            reason: "invalid database pool connection bounds".to_owned(),
        });
    }
    let connect_timeout_secs =
        parse_positive_u64_or_default(lookup, "DATABASE_CONNECT_TIMEOUT_SECS", 5)?;

    Ok(TestDatabaseConfig {
        url: RedactedString::new(url),
        database_name: db_name,
        max_connections,
        min_connections,
        connect_timeout: Duration::from_secs(connect_timeout_secs),
    })
}

fn parse_database_config<F>(lookup: &F) -> Result<DatabaseConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let url = if let Some(url) = optional_non_empty(lookup, "DATABASE_URL") {
        url
    } else {
        let user = optional_non_empty(lookup, "POSTGRES_USER")
            .ok_or(ConfigError::MissingEnv("DATABASE_URL"))?;
        let password = optional_non_empty(lookup, "POSTGRES_PASSWORD")
            .ok_or(ConfigError::MissingEnv("POSTGRES_PASSWORD"))?;
        let host = non_empty_or_default(lookup, "POSTGRES_HOST", "127.0.0.1");
        let port = parse_u16_or_default(lookup, "POSTGRES_PORT", 5432)?;
        let db = non_empty_or_default(lookup, "POSTGRES_DB", "pallavi_memory");
        format!("postgres://{user}:{password}@{host}:{port}/{db}")
    };

    if !(url.starts_with("postgres://") || url.starts_with("postgresql://")) {
        return Err(ConfigError::InvalidValue {
            key: "DATABASE_URL",
            reason: "must start with 'postgres://' or 'postgresql://'".to_owned(),
        });
    }

    let max_connections = parse_u32_or_default(lookup, "DATABASE_MAX_CONNECTIONS", 10)?;
    if max_connections == 0 {
        return Err(ConfigError::InvalidValue {
            key: "DATABASE_MAX_CONNECTIONS",
            reason: "must be at least 1".to_owned(),
        });
    }

    let min_connections = parse_u32_or_default(lookup, "DATABASE_MIN_CONNECTIONS", 1)?;
    if min_connections > max_connections {
        return Err(ConfigError::InvalidValue {
            key: "DATABASE_MIN_CONNECTIONS",
            reason: "cannot exceed DATABASE_MAX_CONNECTIONS".to_owned(),
        });
    }

    let connect_timeout_secs =
        parse_positive_u64_or_default(lookup, "DATABASE_CONNECT_TIMEOUT_SECS", 5)?;
    let run_migrations_on_startup =
        parse_bool_or_default(lookup, "RUN_MIGRATIONS_ON_STARTUP", true)?;

    Ok(DatabaseConfig {
        url: RedactedString::new(url),
        max_connections,
        min_connections,
        connect_timeout: Duration::from_secs(connect_timeout_secs),
        run_migrations_on_startup,
    })
}

fn parse_qdrant_config<F>(lookup: &F) -> Result<QdrantConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let url = non_empty_or_default(lookup, "QDRANT_URL", "http://127.0.0.1:6334");
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(ConfigError::InvalidValue {
            key: "QDRANT_URL",
            reason: "must start with 'http://' or 'https://'".to_owned(),
        });
    }

    let api_key = optional_non_empty(lookup, "QDRANT_API_KEY").map(RedactedString::new);
    let timeout_secs = parse_positive_u64_or_default(lookup, "QDRANT_TIMEOUT_SECS", 5)?;
    let init_collection_on_startup =
        parse_bool_or_default(lookup, "INIT_QDRANT_COLLECTION_ON_STARTUP", false)?;

    let collection_name =
        non_empty_or_default(lookup, "QDRANT_COLLECTION_NAME", "pallavi_memories");
    validate_collection_name(&collection_name).map_err(|err| ConfigError::InvalidValue {
        key: "QDRANT_COLLECTION_NAME",
        reason: err.to_string(),
    })?;

    let dense_vector_name = non_empty_or_default(lookup, "QDRANT_DENSE_VECTOR_NAME", "dense");
    let dense_dimension = parse_positive_u64_or_default(lookup, "QDRANT_DENSE_VECTOR_SIZE", 1024)?;
    let sparse_vector_name = non_empty_or_default(lookup, "QDRANT_SPARSE_VECTOR_NAME", "sparse");
    let on_disk_payload = parse_bool_or_default(lookup, "QDRANT_ON_DISK_PAYLOAD", true)?;
    let sparse_use_idf = parse_bool_or_default(lookup, "QDRANT_SPARSE_USE_IDF", false)?;

    let collection_spec = VectorCollectionSpec {
        collection_name,
        dense_vector_name,
        dense_dimension,
        distance: VectorDistanceMetric::Cosine,
        sparse_vector_name,
        on_disk_payload,
        sparse_use_idf,
    };
    collection_spec
        .validate()
        .map_err(|err| ConfigError::InvalidValue {
            key: "QDRANT_COLLECTION_NAME",
            reason: err.to_string(),
        })?;

    Ok(QdrantConfig {
        url,
        api_key,
        timeout: Duration::from_secs(timeout_secs),
        init_collection_on_startup,
        collection_spec,
    })
}

fn parse_ai_worker_config<F>(lookup: &F) -> Result<AiWorkerConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let url = non_empty_or_default(lookup, "AI_WORKER_URL", "http://127.0.0.1:8090");
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(ConfigError::InvalidValue {
            key: "AI_WORKER_URL",
            reason: "must start with 'http://' or 'https://'".to_owned(),
        });
    }

    let timeout_secs = parse_positive_u64_or_default(lookup, "AI_WORKER_TIMEOUT_SECS", 15)?;
    let extraction_timeout_secs = parse_positive_u64_with_legacy_or_default(
        lookup,
        "PALLAVI_EXTRACTION_TIMEOUT_SECS",
        "SALLAVI_EXTRACTION_TIMEOUT_SECS",
        35,
    )?;
    let internal_token =
        optional_non_empty(lookup, "AI_WORKER_INTERNAL_TOKEN").map(RedactedString::new);

    Ok(AiWorkerConfig {
        url,
        timeout: Duration::from_secs(timeout_secs),
        extraction_timeout: Duration::from_secs(extraction_timeout_secs.max(timeout_secs)),
        internal_token,
    })
}

fn parse_ingestion_config<F>(lookup: &F) -> Result<IngestionConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let raw_bytes =
        parse_positive_u64_or_default(lookup, "INGESTION_MAX_DOCUMENT_BYTES", 2 * 1024 * 1024)?;
    let max_document_bytes = usize::try_from(raw_bytes).map_err(|_| ConfigError::InvalidValue {
        key: "INGESTION_MAX_DOCUMENT_BYTES",
        reason: "exceeds platform usize limit".to_owned(),
    })?;

    Ok(IngestionConfig { max_document_bytes })
}

fn parse_indexing_config<F>(lookup: &F) -> Result<IndexingConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let outbox_worker_enabled =
        parse_bool_or_default(lookup, "PALLAVI_OUTBOX_WORKER_ENABLED", true)?;
    let poll_secs = parse_positive_u64_or_default(lookup, "PALLAVI_OUTBOX_POLL_INTERVAL_SECS", 2)?;
    let batch_size = parse_u32_or_default(lookup, "PALLAVI_OUTBOX_BATCH_SIZE", 25)?;
    if batch_size == 0 || batch_size > 200 {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_OUTBOX_BATCH_SIZE",
            reason: "must be between 1 and 200".to_owned(),
        });
    }
    let lease_secs = parse_positive_u64_or_default(lookup, "PALLAVI_OUTBOX_LEASE_SECS", 30)?;
    let rrf_k = parse_u32_or_default(lookup, "PALLAVI_RRF_K", 60)?;
    if rrf_k == 0 {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_RRF_K",
            reason: "must be greater than 0".to_owned(),
        });
    }
    let embedding_batch_size = parse_u32_or_default(lookup, "PALLAVI_EMBEDDING_BATCH_SIZE", 32)?;
    if embedding_batch_size == 0 || embedding_batch_size > 256 {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_EMBEDDING_BATCH_SIZE",
            reason: "must be between 1 and 256".to_owned(),
        });
    }

    Ok(IndexingConfig {
        outbox_worker_enabled,
        outbox_poll_interval: Duration::from_secs(poll_secs),
        outbox_batch_size: batch_size,
        outbox_lease_duration: Duration::from_secs(lease_secs),
        rrf_k,
        embedding_batch_size,
    })
}

fn parse_f64_or_default<F>(lookup: &F, key: &'static str, default: f64) -> Result<f64, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    match optional_non_empty(lookup, key) {
        None => Ok(default),
        Some(raw) => {
            let parsed = raw
                .parse::<f64>()
                .map_err(|err| ConfigError::InvalidValue {
                    key,
                    reason: format!("expected finite float: {err}"),
                })?;
            if !parsed.is_finite() {
                return Err(ConfigError::InvalidValue {
                    key,
                    reason: "value must be finite".to_owned(),
                });
            }
            Ok(parsed)
        }
    }
}

fn parse_rerank_config<F>(lookup: &F) -> Result<RerankConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let enabled = parse_bool_or_default(lookup, "PALLAVI_RERANKER_ENABLED", true)?;
    let candidate_limit = parse_u32_or_default(lookup, "PALLAVI_RERANKER_CANDIDATE_LIMIT", 25)?;
    if candidate_limit == 0 || candidate_limit > 100 {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_RERANKER_CANDIDATE_LIMIT",
            reason: "must be between 1 and 100".to_owned(),
        });
    }
    Ok(RerankConfig {
        enabled,
        candidate_limit,
    })
}

fn parse_context_config<F>(lookup: &F) -> Result<ContextConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let default_max_memories =
        parse_u32_or_default(lookup, "PALLAVI_CONTEXT_DEFAULT_MAX_MEMORIES", 10)?;
    if default_max_memories == 0 || default_max_memories > 100 {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_CONTEXT_DEFAULT_MAX_MEMORIES",
            reason: "must be between 1 and 100".to_owned(),
        });
    }

    let default_token_budget = usize::try_from(parse_positive_u64_or_default(
        lookup,
        "PALLAVI_CONTEXT_DEFAULT_TOKEN_BUDGET",
        2500,
    )?)
    .map_err(|_| ConfigError::InvalidValue {
        key: "PALLAVI_CONTEXT_DEFAULT_TOKEN_BUDGET",
        reason: "exceeds platform usize limit".to_owned(),
    })?;

    let reserved_system_tokens = usize::try_from(parse_u32_or_default(
        lookup,
        "PALLAVI_CONTEXT_RESERVED_SYSTEM_TOKENS",
        300,
    )?)
    .unwrap_or(300);
    let reserved_query_tokens = usize::try_from(parse_u32_or_default(
        lookup,
        "PALLAVI_CONTEXT_RESERVED_QUERY_TOKENS",
        200,
    )?)
    .unwrap_or(200);
    let target_tokenizer = optional_non_empty(lookup, "PALLAVI_CONTEXT_TARGET_TOKENIZER");

    let recency_half_life_days =
        parse_f64_or_default(lookup, "PALLAVI_CONTEXT_RECENCY_HALF_LIFE_DAYS", 30.0)?;
    if recency_half_life_days <= 0.0 {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_CONTEXT_RECENCY_HALF_LIFE_DAYS",
            reason: "must be greater than 0".to_owned(),
        });
    }

    let weight_relevance = parse_f64_or_default(lookup, "PALLAVI_CONTEXT_WEIGHT_RELEVANCE", 0.65)?;
    let weight_importance =
        parse_f64_or_default(lookup, "PALLAVI_CONTEXT_WEIGHT_IMPORTANCE", 0.15)?;
    let weight_recency = parse_f64_or_default(lookup, "PALLAVI_CONTEXT_WEIGHT_RECENCY", 0.10)?;
    let weight_confidence =
        parse_f64_or_default(lookup, "PALLAVI_CONTEXT_WEIGHT_CONFIDENCE", 0.10)?;

    for (key, val) in [
        ("PALLAVI_CONTEXT_WEIGHT_RELEVANCE", weight_relevance),
        ("PALLAVI_CONTEXT_WEIGHT_IMPORTANCE", weight_importance),
        ("PALLAVI_CONTEXT_WEIGHT_RECENCY", weight_recency),
        ("PALLAVI_CONTEXT_WEIGHT_CONFIDENCE", weight_confidence),
    ] {
        if val < 0.0 || val > 1.0 {
            return Err(ConfigError::InvalidValue {
                key,
                reason: "must be in [0.0, 1.0]".to_owned(),
            });
        }
    }
    if weight_relevance <= 0.0 {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_CONTEXT_WEIGHT_RELEVANCE",
            reason: "relevance weight must remain positive".to_owned(),
        });
    }

    Ok(ContextConfig {
        default_max_memories,
        default_token_budget,
        reserved_system_tokens,
        reserved_query_tokens,
        target_tokenizer,
        recency_half_life_days,
        weight_relevance,
        weight_importance,
        weight_recency,
        weight_confidence,
    })
}

fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim().trim_start_matches('[').trim_end_matches(']');
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

fn parse_auth_config<F>(
    lookup: &F,
    environment: Environment,
    bind_host: &str,
) -> Result<AuthConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let enabled = parse_bool_or_default(lookup, "PALLAVI_AUTH_ENABLED", true)?;
    if !enabled
        && (matches!(environment, Environment::Staging | Environment::Production)
            || !is_loopback_host(bind_host))
    {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_AUTH_ENABLED",
            reason:
                "authentication cannot be disabled outside local development on a loopback address"
                    .to_owned(),
        });
    }

    let token_ttl = match optional_non_empty(lookup, "PALLAVI_AUTH_TOKEN_TTL") {
        None => None,
        Some(raw) if raw == "0" || raw.eq_ignore_ascii_case("never") => None,
        Some(raw) => Some(Duration::from_secs(parse_positive_u64_value(
            &raw,
            "PALLAVI_AUTH_TOKEN_TTL",
        )?)),
    };

    let approval_ttl_secs = parse_positive_u64_or_default(lookup, "PALLAVI_APPROVAL_TTL", 900)?;
    let bootstrap_mode = match optional_non_empty(lookup, "PALLAVI_BOOTSTRAP_MODE") {
        Some(raw) => BootstrapMode::parse(&raw)?,
        None => match environment {
            Environment::Development => BootstrapMode::CliOnly,
            Environment::Staging | Environment::Production => BootstrapMode::Disabled,
        },
    };

    Ok(AuthConfig {
        enabled,
        token_ttl,
        approval_ttl: Duration::from_secs(approval_ttl_secs),
        bootstrap_mode,
    })
}

fn parse_llm_config<F>(lookup: &F) -> Result<LlmConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let provider = non_empty_or_default(lookup, "PALLAVI_LLM_PROVIDER", "gemini")
        .trim()
        .to_ascii_lowercase();
    if provider != "gemini" {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_LLM_PROVIDER",
            reason: format!("unsupported provider '{provider}'; M07.1 supports 'gemini'"),
        });
    }

    let gemini_api_key =
        optional_non_empty(lookup, "PALLAVI_GEMINI_API_KEY").map(RedactedString::new);
    let raw_model = non_empty_or_default(lookup, "PALLAVI_GEMINI_MODEL", "gemini-3.8-flash");
    let gemini_model = raw_model
        .trim()
        .strip_prefix("models/")
        .unwrap_or(raw_model.trim())
        .to_owned();
    if gemini_model.is_empty() {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_GEMINI_MODEL",
            reason: "must be non-empty".to_owned(),
        });
    }

    let raw_base = non_empty_or_default(
        lookup,
        "PALLAVI_GEMINI_BASE_URL",
        "https://generativelanguage.googleapis.com",
    );
    let gemini_base_url = raw_base.trim().trim_end_matches('/').to_owned();
    if !(gemini_base_url.starts_with("https://") || gemini_base_url.starts_with("http://")) {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_GEMINI_BASE_URL",
            reason: "must start with 'https://' or 'http://'".to_owned(),
        });
    }

    let timeout_secs = parse_positive_u64_or_default(lookup, "PALLAVI_GEMINI_TIMEOUT_SECS", 180)?;
    let temp = parse_f64_or_default(lookup, "PALLAVI_GEMINI_TEMPERATURE", 0.2)?;
    if !(0.0..=2.0).contains(&temp) {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_GEMINI_TEMPERATURE",
            reason: "must be between 0.0 and 2.0".to_owned(),
        });
    }
    #[allow(clippy::cast_possible_truncation)]
    let gemini_temperature = Some(temp as f32);

    let max_output_tokens = parse_u32_or_default(lookup, "PALLAVI_GEMINI_MAX_OUTPUT_TOKENS", 4096)?;
    if max_output_tokens == 0 || max_output_tokens > 65_536 {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_GEMINI_MAX_OUTPUT_TOKENS",
            reason: "must be between 1 and 65536".to_owned(),
        });
    }

    Ok(LlmConfig {
        provider,
        gemini_api_key,
        gemini_model,
        gemini_base_url,
        gemini_timeout: Duration::from_secs(timeout_secs),
        gemini_temperature,
        gemini_max_output_tokens: Some(max_output_tokens),
    })
}

fn parse_agent_runtime_config<F>(lookup: &F) -> Result<AgentRuntimeConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let enabled = parse_bool_or_default(lookup, "PALLAVI_AGENT_RUNTIME_ENABLED", true)?;
    let conc_u32 = parse_u32_or_default(lookup, "PALLAVI_AGENT_MAX_CONCURRENT_RUNS", 1)?;
    if conc_u32 == 0 || conc_u32 > 32 {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_AGENT_MAX_CONCURRENT_RUNS",
            reason: "must be between 1 and 32".to_owned(),
        });
    }
    let max_concurrent_runs = usize::try_from(conc_u32).unwrap_or(1);

    let max_active_runs_per_session =
        parse_u32_or_default(lookup, "PALLAVI_AGENT_MAX_ACTIVE_RUNS_PER_SESSION", 1)?;
    if max_active_runs_per_session != 1 {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_AGENT_MAX_ACTIVE_RUNS_PER_SESSION",
            reason: "M07.1 mandates sequential execution with max_active_runs_per_session = 1"
                .to_owned(),
        });
    }

    let max_input_chars_u32 =
        parse_u32_or_default(lookup, "PALLAVI_AGENT_MAX_INPUT_CHARS", 20_000)?;
    if max_input_chars_u32 == 0 || max_input_chars_u32 > 200_000 {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_AGENT_MAX_INPUT_CHARS",
            reason: "must be between 1 and 200000".to_owned(),
        });
    }
    let max_input_chars = usize::try_from(max_input_chars_u32).unwrap_or(20_000);

    let history_limit = parse_u32_or_default(lookup, "PALLAVI_AGENT_HISTORY_LIMIT", 30)?;
    if history_limit == 0 || history_limit > 200 {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_AGENT_HISTORY_LIMIT",
            reason: "must be between 1 and 200".to_owned(),
        });
    }

    let run_timeout_secs =
        parse_positive_u64_or_default(lookup, "PALLAVI_AGENT_RUN_TIMEOUT_SECS", 300)?;
    let heartbeat_secs = parse_positive_u64_or_default(lookup, "PALLAVI_AGENT_HEARTBEAT_SECS", 10)?;
    let stale_after_secs =
        parse_positive_u64_or_default(lookup, "PALLAVI_AGENT_RECOVERY_STALE_AFTER_SECS", 45)?;
    if stale_after_secs < heartbeat_secs {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_AGENT_RECOVERY_STALE_AFTER_SECS",
            reason: "must be greater than or equal to PALLAVI_AGENT_HEARTBEAT_SECS".to_owned(),
        });
    }
    let sse_heartbeat_secs =
        parse_positive_u64_or_default(lookup, "PALLAVI_AGENT_SSE_HEARTBEAT_SECS", 15)?;
    let delta_flush_ms =
        parse_positive_u64_or_default(lookup, "PALLAVI_AGENT_DELTA_FLUSH_MS", 100)?;
    if !(10..=5000).contains(&delta_flush_ms) {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_AGENT_DELTA_FLUSH_MS",
            reason: "must be between 10 and 5000 milliseconds".to_owned(),
        });
    }

    let require_memory_context =
        parse_bool_or_default(lookup, "PALLAVI_AGENT_REQUIRE_MEMORY_CONTEXT", false)?;
    let live_gemini_test_enabled =
        parse_bool_or_default(lookup, "PALLAVI_AGENT_LIVE_GEMINI_TEST", false)?;

    Ok(AgentRuntimeConfig {
        enabled,
        default_agent_key: DEFAULT_AGENT_KEY.to_owned(),
        max_concurrent_runs,
        max_active_runs_per_session,
        max_input_chars,
        history_limit,
        run_timeout: Duration::from_secs(run_timeout_secs),
        heartbeat_interval: Duration::from_secs(heartbeat_secs),
        recovery_stale_after: Duration::from_secs(stale_after_secs),
        sse_heartbeat_interval: Duration::from_secs(sse_heartbeat_secs),
        delta_flush_interval: Duration::from_millis(delta_flush_ms),
        require_memory_context,
        live_gemini_test_enabled,
    })
}

fn parse_personality_config<F>(lookup: &F) -> Result<PersonalityConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let enabled = parse_bool_or_default(lookup, "PALLAVI_PERSONALITY_ENABLED", false)?;
    let raw_manifest = non_empty_or_default(
        lookup,
        "PALLAVI_PERSONALITY_MANIFEST_PATH",
        "llm/personalities/manifest.json",
    );
    let profile_version =
        non_empty_or_default(lookup, "PALLAVI_PERSONALITY_PROFILE_VERSION", "1.0.0");
    let mut parts = profile_version.split('.');
    let valid_semver = match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(major), Some(minor), Some(patch), None) => [major, minor, patch]
            .into_iter()
            .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit())),
        _ => false,
    };
    if !valid_semver {
        return Err(ConfigError::InvalidValue {
            key: "PALLAVI_PERSONALITY_PROFILE_VERSION",
            reason: format!(
                "must follow major.minor.patch numeric format, got '{profile_version}'"
            ),
        });
    }

    Ok(PersonalityConfig {
        enabled,
        manifest_path: PathBuf::from(raw_manifest),
        profile_version,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn map_lookup(entries: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = entries
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |key| map.get(key).cloned()
    }

    #[test]
    fn loads_valid_config_and_redacts_secrets() {
        let cfg = AppConfig::from_lookup(map_lookup(&[
            (
                "DATABASE_URL",
                "postgres://pallavi:super_secret_pw@127.0.0.1:5432/pallavi_memory",
            ),
            ("QDRANT_API_KEY", "qdrant-secret-token"),
        ]))
        .unwrap();

        assert_eq!(cfg.qdrant.collection_spec.dense_dimension, 1024);
        assert_eq!(cfg.server.port, 8080);

        let debug_repr = format!("{cfg:?}");
        assert!(!debug_repr.contains("super_secret_pw"));
        assert!(!debug_repr.contains("qdrant-secret-token"));
        assert!(debug_repr.contains("[REDACTED]"));
    }

    #[test]
    fn rejects_wildcard_cors() {
        let err = AppConfig::from_lookup(map_lookup(&[
            (
                "DATABASE_URL",
                "postgres://pallavi:pw@127.0.0.1:5432/pallavi_memory",
            ),
            ("CORS_ALLOWED_ORIGINS", "*"),
        ]))
        .unwrap_err();

        assert!(matches!(
            err,
            ConfigError::InvalidValue {
                key: "CORS_ALLOWED_ORIGINS",
                ..
            }
        ));
    }

    #[test]
    fn requires_database_credentials_without_hardcoded_fallback() {
        let err = AppConfig::from_lookup(map_lookup(&[])).unwrap_err();
        assert!(matches!(err, ConfigError::MissingEnv("DATABASE_URL")));
    }

    #[test]
    fn fails_closed_in_production_without_internal_token() {
        let err = AppConfig::from_lookup(map_lookup(&[
            ("PALLAVI_ENV", "production"),
            (
                "DATABASE_URL",
                "postgres://pallavi:pw@127.0.0.1:5432/pallavi_memory",
            ),
        ]))
        .unwrap_err();
        assert!(matches!(
            err,
            ConfigError::MissingEnv("AI_WORKER_INTERNAL_TOKEN")
        ));

        let ok = AppConfig::from_lookup(map_lookup(&[
            ("PALLAVI_ENV", "production"),
            (
                "DATABASE_URL",
                "postgres://pallavi:pw@127.0.0.1:5432/pallavi_memory",
            ),
            ("AI_WORKER_INTERNAL_TOKEN", "prod-shared-secret-token-value"),
        ]));
        assert!(ok.is_ok());

        // Primary PALLAVI_ENV takes precedence over legacy SALLAVI_ENV alias.
        let precedence = AppConfig::from_lookup(map_lookup(&[
            ("PALLAVI_ENV", "development"),
            ("SALLAVI_ENV", "production"),
            (
                "DATABASE_URL",
                "postgres://pallavi:pw@127.0.0.1:5432/pallavi_memory",
            ),
        ]))
        .unwrap();
        assert_eq!(precedence.environment, Environment::Development);
    }

    #[test]
    fn test_database_requires_explicit_env_without_dev_fallback() {
        let err = AppConfig::test_database_from_lookup(map_lookup(&[
            (
                "DATABASE_URL",
                "postgres://pallavi:secret@127.0.0.1:5432/pallavi_memory",
            ),
            ("POSTGRES_DB", "pallavi_memory"),
        ]))
        .unwrap_err();
        assert!(matches!(
            err,
            ConfigError::MissingEnv("PALLAVI_TEST_DATABASE_URL")
        ));
    }

    #[test]
    fn test_database_rejects_dev_and_system_databases_and_redacts_secret() {
        for forbidden in [
            "postgres://pallavi:secret@127.0.0.1:5432/pallavi_memory",
            "postgres://sallavi:secret@127.0.0.1:5432/sallavi_memory",
            "postgres://pallavi:secret@127.0.0.1:5432/postgres",
            "postgres://pallavi:secret@127.0.0.1:5432/custom_dev",
            "postgres://pallavi:secret@127.0.0.1:5432/staging_db",
        ] {
            let err = AppConfig::test_database_from_lookup(map_lookup(&[
                ("POSTGRES_DB", "custom_dev"),
                ("PALLAVI_TEST_DATABASE_URL", forbidden),
            ]))
            .unwrap_err();
            assert!(matches!(
                err,
                ConfigError::InvalidValue {
                    key: "PALLAVI_TEST_DATABASE_URL",
                    ..
                }
            ));
        }

        let valid = AppConfig::test_database_from_lookup(map_lookup(&[
            ("POSTGRES_DB", "sallavi_memory"),
            (
                "PALLAVI_TEST_DATABASE_URL",
                "postgres://sallavi:super_secret_pw@127.0.0.1:5432/pallavi_memory_test?sslmode=disable",
            ),
        ]))
        .unwrap();
        assert_eq!(valid.database_name, "pallavi_memory_test");
        let debug_repr = format!("{valid:?}");
        assert!(!debug_repr.contains("super_secret_pw"));
        assert!(debug_repr.contains("[REDACTED]"));
    }

    #[test]
    fn fails_closed_when_auth_disabled_in_production_or_non_loopback() {
        let prod_err = AppConfig::from_lookup(map_lookup(&[
            ("PALLAVI_ENV", "production"),
            ("PALLAVI_AUTH_ENABLED", "false"),
            ("AI_WORKER_INTERNAL_TOKEN", "prod-shared-secret-token-value"),
            (
                "DATABASE_URL",
                "postgres://pallavi:pw@127.0.0.1:5432/pallavi_memory",
            ),
        ]))
        .unwrap_err();
        assert!(matches!(
            prod_err,
            ConfigError::InvalidValue {
                key: "PALLAVI_AUTH_ENABLED",
                ..
            }
        ));

        let non_loopback_err = AppConfig::from_lookup(map_lookup(&[
            ("PALLAVI_ENV", "development"),
            ("API_HOST", "0.0.0.0"),
            ("PALLAVI_AUTH_ENABLED", "false"),
            (
                "DATABASE_URL",
                "postgres://pallavi:pw@127.0.0.1:5432/pallavi_memory",
            ),
        ]))
        .unwrap_err();
        assert!(matches!(
            non_loopback_err,
            ConfigError::InvalidValue {
                key: "PALLAVI_AUTH_ENABLED",
                ..
            }
        ));

        let dev_loopback = AppConfig::from_lookup(map_lookup(&[
            ("PALLAVI_ENV", "development"),
            ("API_HOST", "127.0.0.1"),
            ("PALLAVI_AUTH_ENABLED", "false"),
            (
                "DATABASE_URL",
                "postgres://pallavi:pw@127.0.0.1:5432/pallavi_memory",
            ),
        ]))
        .unwrap();
        assert!(!dev_loopback.auth.enabled);
    }

    #[test]
    fn loads_agent_runtime_defaults_redacts_gemini_key_and_rejects_bad_limits() {
        let cfg = AppConfig::from_lookup(map_lookup(&[
            (
                "DATABASE_URL",
                "postgres://pallavi:pw@127.0.0.1:5432/pallavi_memory",
            ),
            ("PALLAVI_GEMINI_API_KEY", "AIzaSyVerySecretGeminiKeyValue"),
            ("PALLAVI_GEMINI_MODEL", "models/gemini-3.8-flash"),
        ]))
        .unwrap();

        assert!(cfg.agent_runtime.enabled);
        assert_eq!(cfg.agent_runtime.max_concurrent_runs, 1);
        assert_eq!(cfg.agent_runtime.max_active_runs_per_session, 1);
        assert_eq!(cfg.llm.provider, "gemini");
        assert_eq!(cfg.llm.gemini_model, "gemini-3.8-flash");

        let debug_repr = format!("{cfg:?}");
        assert!(!debug_repr.contains("AIzaSyVerySecretGeminiKeyValue"));
        assert!(debug_repr.contains("[REDACTED]"));

        let bad_active = AppConfig::from_lookup(map_lookup(&[
            (
                "DATABASE_URL",
                "postgres://pallavi:pw@127.0.0.1:5432/pallavi_memory",
            ),
            ("PALLAVI_AGENT_MAX_ACTIVE_RUNS_PER_SESSION", "2"),
        ]))
        .unwrap_err();
        assert!(matches!(
            bad_active,
            ConfigError::InvalidValue {
                key: "PALLAVI_AGENT_MAX_ACTIVE_RUNS_PER_SESSION",
                ..
            }
        ));
    }

    #[test]
    fn loads_personality_defaults_and_rejects_invalid_version() {
        let defaults = AppConfig::from_lookup(map_lookup(&[(
            "DATABASE_URL",
            "postgres://pallavi:pw@127.0.0.1:5432/pallavi_memory",
        )]))
        .unwrap();
        assert!(!defaults.personality.enabled);
        assert_eq!(
            defaults.personality.manifest_path,
            PathBuf::from("llm/personalities/manifest.json")
        );
        assert_eq!(defaults.personality.profile_version, "1.0.0");

        let bad_version = AppConfig::from_lookup(map_lookup(&[
            (
                "DATABASE_URL",
                "postgres://pallavi:pw@127.0.0.1:5432/pallavi_memory",
            ),
            ("PALLAVI_PERSONALITY_ENABLED", "true"),
            ("PALLAVI_PERSONALITY_PROFILE_VERSION", "v1"),
        ]))
        .unwrap_err();
        assert!(matches!(
            bad_version,
            ConfigError::InvalidValue {
                key: "PALLAVI_PERSONALITY_PROFILE_VERSION",
                ..
            }
        ));
    }
}
