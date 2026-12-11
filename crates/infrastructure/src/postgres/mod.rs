use std::str::FromStr;
use std::time::Instant;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sallavi_application::{
    ApplicationError, DependencyCheckResult, DependencyHealthState, DependencyProbe,
    MemoryRepository, MemorySourceRepository,
};
use sallavi_domain::{
    MemoryId, MemoryRecord, MemorySource, MemorySourceId, MemoryType, SourceKind,
};
use serde_json::Value;
use sqlx::postgres::{PgPoolOptions, PgRow};
use sqlx::{PgPool, Row};
use uuid::Uuid;

use crate::config::DatabaseConfig;

/// Establishes an eager PostgreSQL connection pool with explicit sizing and timeouts.
pub async fn connect_pool(config: &DatabaseConfig) -> Result<PgPool, ApplicationError> {
    PgPoolOptions::new()
        .max_connections(config.max_connections)
        .min_connections(config.min_connections)
        .acquire_timeout(config.connect_timeout)
        .connect(config.url.expose())
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed to connect to PostgreSQL");
            ApplicationError::Persistence("unable to connect to PostgreSQL".to_owned())
        })
}

/// Creates a lazy PostgreSQL pool so the HTTP process can boot and report `/health/ready`
/// state independently of database startup ordering.
pub fn connect_pool_lazy(config: &DatabaseConfig) -> Result<PgPool, ApplicationError> {
    PgPoolOptions::new()
        .max_connections(config.max_connections)
        .min_connections(config.min_connections)
        .acquire_timeout(config.connect_timeout)
        .connect_lazy(config.url.expose())
        .map_err(|err| {
            tracing::error!(error = %err, "invalid PostgreSQL connection options");
            ApplicationError::Configuration(
                "invalid PostgreSQL connection configuration".to_owned(),
            )
        })
}

/// Runs embedded `SQLx` schema migrations against the authoritative PostgreSQL database.
pub async fn run_migrations(pool: &PgPool) -> Result<(), ApplicationError> {
    sqlx::migrate!("../../infrastructure/postgres/migrations")
        .run(pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "PostgreSQL migration failed");
            ApplicationError::Persistence(format!("PostgreSQL migration failed: {err}"))
        })
}

/// Readiness probe verifying live PostgreSQL connectivity within a bounded timeout.
pub struct PgHealthProbe {
    pool: PgPool,
    timeout: std::time::Duration,
}

impl PgHealthProbe {
    pub fn new(pool: PgPool, timeout: std::time::Duration) -> Self {
        Self { pool, timeout }
    }
}

#[async_trait]
impl DependencyProbe for PgHealthProbe {
    fn name(&self) -> &'static str {
        "postgres"
    }

    async fn check_health(&self) -> DependencyCheckResult {
        let started = Instant::now();
        let query_future = sqlx::query_scalar::<_, i32>("SELECT 1").fetch_one(&self.pool);

        let result = tokio::time::timeout(self.timeout, query_future).await;
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

        match result {
            Ok(Ok(1)) => DependencyCheckResult {
                name: self.name().to_owned(),
                state: DependencyHealthState::Up,
                latency_ms,
                detail: "connected".to_owned(),
            },
            Ok(Ok(other)) => DependencyCheckResult {
                name: self.name().to_owned(),
                state: DependencyHealthState::Down,
                latency_ms,
                detail: format!("unexpected health query result: {other}"),
            },
            Ok(Err(err)) => {
                tracing::warn!(error = %err, "PostgreSQL readiness check failed");
                DependencyCheckResult {
                    name: self.name().to_owned(),
                    state: DependencyHealthState::Down,
                    latency_ms,
                    detail: "query failed".to_owned(),
                }
            }
            Err(_) => {
                tracing::warn!("PostgreSQL readiness check timed out");
                DependencyCheckResult {
                    name: self.name().to_owned(),
                    state: DependencyHealthState::Down,
                    latency_ms,
                    detail: "connection timed out".to_owned(),
                }
            }
        }
    }
}

/// Parameterized `SQLx` implementation of [`MemoryRepository`].
#[derive(Clone)]
pub struct PgMemoryRepository {
    pool: PgPool,
}

impl PgMemoryRepository {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

#[async_trait]
impl MemoryRepository for PgMemoryRepository {
    async fn insert(&self, memory: &MemoryRecord) -> Result<(), ApplicationError> {
        sqlx::query(
            r"
            INSERT INTO memories (
                id,
                memory_type,
                content,
                source,
                source_id,
                importance,
                confidence,
                metadata,
                created_at,
                updated_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            ",
        )
        .bind(memory.id.as_uuid())
        .bind(memory.memory_type.as_str())
        .bind(memory.content.as_str())
        .bind(&memory.source)
        .bind(memory.source_id.map(|id| id.as_uuid()))
        .bind(memory.importance.value())
        .bind(memory.confidence.value())
        .bind(&memory.metadata)
        .bind(memory.created_at)
        .bind(memory.updated_at)
        .execute(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, memory_id = %memory.id, "failed to insert memory");
            ApplicationError::Persistence("failed to persist memory record".to_owned())
        })?;

        Ok(())
    }

    async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError> {
        let row = sqlx::query(
            r"
            SELECT
                id,
                memory_type,
                content,
                source,
                source_id,
                importance,
                confidence,
                metadata,
                created_at,
                updated_at
            FROM memories
            WHERE id = $1
            ",
        )
        .bind(id.as_uuid())
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, memory_id = %id, "failed to query memory by id");
            ApplicationError::Persistence("failed to query memory record".to_owned())
        })?;

        row.map(|r| map_memory_row(&r)).transpose()
    }

    async fn list_recent(
        &self,
        memory_type: Option<MemoryType>,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
        let clamped_limit = i64::from(limit.clamp(1, 500));
        let safe_offset = i64::from(offset);

        let rows = match memory_type {
            Some(kind) => {
                sqlx::query(
                    r"
                    SELECT
                        id,
                        memory_type,
                        content,
                        source,
                        source_id,
                        importance,
                        confidence,
                        metadata,
                        created_at,
                        updated_at
                    FROM memories
                    WHERE memory_type = $1
                    ORDER BY created_at DESC
                    LIMIT $2 OFFSET $3
                    ",
                )
                .bind(kind.as_str())
                .bind(clamped_limit)
                .bind(safe_offset)
                .fetch_all(&self.pool)
                .await
            }
            None => {
                sqlx::query(
                    r"
                    SELECT
                        id,
                        memory_type,
                        content,
                        source,
                        source_id,
                        importance,
                        confidence,
                        metadata,
                        created_at,
                        updated_at
                    FROM memories
                    ORDER BY created_at DESC
                    LIMIT $1 OFFSET $2
                    ",
                )
                .bind(clamped_limit)
                .bind(safe_offset)
                .fetch_all(&self.pool)
                .await
            }
        }
        .map_err(|err| {
            tracing::error!(error = %err, "failed to list recent memories");
            ApplicationError::Persistence("failed to list memory records".to_owned())
        })?;

        rows.iter().map(map_memory_row).collect()
    }

    async fn delete(&self, id: MemoryId) -> Result<bool, ApplicationError> {
        let result = sqlx::query("DELETE FROM memories WHERE id = $1")
            .bind(id.as_uuid())
            .execute(&self.pool)
            .await
            .map_err(|err| {
                tracing::error!(error = %err, memory_id = %id, "failed to delete memory");
                ApplicationError::Persistence("failed to delete memory record".to_owned())
            })?;

        Ok(result.rows_affected() > 0)
    }
}

/// Parameterized `SQLx` implementation of [`MemorySourceRepository`].
#[derive(Clone)]
pub struct PgMemorySourceRepository {
    pool: PgPool,
}

impl PgMemorySourceRepository {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

#[async_trait]
impl MemorySourceRepository for PgMemorySourceRepository {
    async fn insert(&self, source: &MemorySource) -> Result<(), ApplicationError> {
        sqlx::query(
            r"
            INSERT INTO memory_sources (
                id,
                source_kind,
                uri,
                title,
                external_ref,
                metadata,
                created_at,
                updated_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            ",
        )
        .bind(source.id.as_uuid())
        .bind(source.kind.as_str())
        .bind(source.uri.as_deref())
        .bind(source.title.as_deref())
        .bind(source.external_ref.as_deref())
        .bind(&source.metadata)
        .bind(source.created_at)
        .bind(source.updated_at)
        .execute(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, source_id = %source.id, "failed to insert memory source");
            ApplicationError::Persistence("failed to persist memory source".to_owned())
        })?;

        Ok(())
    }

    async fn find_by_id(
        &self,
        id: MemorySourceId,
    ) -> Result<Option<MemorySource>, ApplicationError> {
        let row = sqlx::query(
            r"
            SELECT
                id,
                source_kind,
                uri,
                title,
                external_ref,
                metadata,
                created_at,
                updated_at
            FROM memory_sources
            WHERE id = $1
            ",
        )
        .bind(id.as_uuid())
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, source_id = %id, "failed to query memory source");
            ApplicationError::Persistence("failed to query memory source".to_owned())
        })?;

        row.map(|r| map_source_row(&r)).transpose()
    }
}

fn map_memory_row(row: &PgRow) -> Result<MemoryRecord, ApplicationError> {
    let id: Uuid = row
        .try_get("id")
        .map_err(|err| ApplicationError::Persistence(format!("invalid id column: {err}")))?;
    let memory_type_raw: String = row.try_get("memory_type").map_err(|err| {
        ApplicationError::Persistence(format!("invalid memory_type column: {err}"))
    })?;
    let content: String = row
        .try_get("content")
        .map_err(|err| ApplicationError::Persistence(format!("invalid content column: {err}")))?;
    let source: String = row
        .try_get("source")
        .map_err(|err| ApplicationError::Persistence(format!("invalid source column: {err}")))?;
    let source_id: Option<Uuid> = row
        .try_get("source_id")
        .map_err(|err| ApplicationError::Persistence(format!("invalid source_id column: {err}")))?;
    let importance: f32 = row.try_get("importance").map_err(|err| {
        ApplicationError::Persistence(format!("invalid importance column: {err}"))
    })?;
    let confidence: f32 = row.try_get("confidence").map_err(|err| {
        ApplicationError::Persistence(format!("invalid confidence column: {err}"))
    })?;
    let metadata: Value = row
        .try_get("metadata")
        .map_err(|err| ApplicationError::Persistence(format!("invalid metadata column: {err}")))?;
    let created_at: DateTime<Utc> = row.try_get("created_at").map_err(|err| {
        ApplicationError::Persistence(format!("invalid created_at column: {err}"))
    })?;
    let updated_at: DateTime<Utc> = row.try_get("updated_at").map_err(|err| {
        ApplicationError::Persistence(format!("invalid updated_at column: {err}"))
    })?;

    let memory_type = MemoryType::from_str(&memory_type_raw)?;

    MemoryRecord::reconstitute(
        MemoryId::from_uuid(id),
        memory_type,
        &content,
        &source,
        source_id.map(MemorySourceId::from_uuid),
        importance,
        confidence,
        metadata,
        created_at,
        updated_at,
    )
    .map_err(ApplicationError::from)
}

fn map_source_row(row: &PgRow) -> Result<MemorySource, ApplicationError> {
    let id: Uuid = row
        .try_get("id")
        .map_err(|err| ApplicationError::Persistence(format!("invalid id column: {err}")))?;
    let kind_raw: String = row.try_get("source_kind").map_err(|err| {
        ApplicationError::Persistence(format!("invalid source_kind column: {err}"))
    })?;
    let uri: Option<String> = row
        .try_get("uri")
        .map_err(|err| ApplicationError::Persistence(format!("invalid uri column: {err}")))?;
    let title: Option<String> = row
        .try_get("title")
        .map_err(|err| ApplicationError::Persistence(format!("invalid title column: {err}")))?;
    let external_ref: Option<String> = row.try_get("external_ref").map_err(|err| {
        ApplicationError::Persistence(format!("invalid external_ref column: {err}"))
    })?;
    let metadata: Value = row
        .try_get("metadata")
        .map_err(|err| ApplicationError::Persistence(format!("invalid metadata column: {err}")))?;
    let created_at: DateTime<Utc> = row.try_get("created_at").map_err(|err| {
        ApplicationError::Persistence(format!("invalid created_at column: {err}"))
    })?;
    let updated_at: DateTime<Utc> = row.try_get("updated_at").map_err(|err| {
        ApplicationError::Persistence(format!("invalid updated_at column: {err}"))
    })?;

    let kind = SourceKind::from_str(&kind_raw)?;

    MemorySource::reconstitute(
        MemorySourceId::from_uuid(id),
        kind,
        uri.as_deref(),
        title.as_deref(),
        external_ref.as_deref(),
        metadata,
        created_at,
        updated_at,
    )
    .map_err(ApplicationError::from)
}
