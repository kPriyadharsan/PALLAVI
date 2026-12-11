pub mod idempotency;
pub mod outbox;

use std::str::FromStr;
use std::time::Instant;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use pallavi_application::{
    ApplicationError, DependencyCheckResult, DependencyHealthState, DependencyProbe,
    IdempotencyCompletion, ListMemoriesQuery, MemoryPage, MemoryRepository, MemorySourceRepository,
    TransactionalMemoryStore,
};
use pallavi_domain::{
    MemoryId, MemoryRecord, MemorySource, MemorySourceId, MemoryType, OutboxEvent, SourceKind,
};
use serde_json::Value;
use sqlx::postgres::{PgPoolOptions, PgRow};
use sqlx::{PgPool, Postgres, Row, Transaction};
use uuid::Uuid;

use crate::config::DatabaseConfig;
use crate::postgres::idempotency::complete_idempotency_tx;
use crate::postgres::outbox::insert_outbox_event_tx;

pub use idempotency::PgIdempotencyStore;
pub use outbox::PgOutboxRepository;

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

async fn insert_source_tx(
    tx: &mut Transaction<'_, Postgres>,
    source: &MemorySource,
) -> Result<(), ApplicationError> {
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
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, source_id = %source.id, "failed inserting memory source");
        ApplicationError::Persistence("failed to persist memory source".to_owned())
    })?;

    Ok(())
}

async fn insert_memory_tx(
    tx: &mut Transaction<'_, Postgres>,
    memory: &MemoryRecord,
) -> Result<(), ApplicationError> {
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
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, memory_id = %memory.id, "failed inserting memory record");
        ApplicationError::Persistence("failed to persist memory record".to_owned())
    })?;

    Ok(())
}

/// Atomic PostgreSQL unit-of-work store guaranteeing source, memory, and outbox consistency.
#[derive(Clone)]
pub struct PgTransactionalMemoryStore {
    pool: PgPool,
}

impl PgTransactionalMemoryStore {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

#[async_trait]
impl TransactionalMemoryStore for PgTransactionalMemoryStore {
    async fn save_manual_memory(
        &self,
        source: Option<&MemorySource>,
        memory: &MemoryRecord,
        event: &OutboxEvent,
        idempotency: Option<&IdempotencyCompletion>,
    ) -> Result<(), ApplicationError> {
        let mut tx = self.pool.begin().await.map_err(|err| {
            tracing::error!(error = %err, "failed beginning manual memory transaction");
            ApplicationError::Persistence("failed to start database transaction".to_owned())
        })?;

        if let Some(src) = source {
            insert_source_tx(&mut tx, src).await?;
        }
        insert_memory_tx(&mut tx, memory).await?;
        insert_outbox_event_tx(&mut tx, event).await?;
        if let Some(idem) = idempotency {
            complete_idempotency_tx(&mut tx, idem).await?;
        }

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, memory_id = %memory.id, "failed committing manual memory transaction");
            ApplicationError::Persistence("failed to commit memory transaction".to_owned())
        })?;

        Ok(())
    }

    async fn save_ingested_batch(
        &self,
        source: &MemorySource,
        memories: &[MemoryRecord],
        events: &[OutboxEvent],
        idempotency: Option<&IdempotencyCompletion>,
    ) -> Result<(), ApplicationError> {
        if memories.len() != events.len() {
            return Err(ApplicationError::Configuration(
                "memories and outbox events count mismatch".to_owned(),
            ));
        }

        let mut tx = self.pool.begin().await.map_err(|err| {
            tracing::error!(error = %err, "failed beginning ingestion transaction");
            ApplicationError::Persistence("failed to start database transaction".to_owned())
        })?;

        insert_source_tx(&mut tx, source).await?;
        for memory in memories {
            insert_memory_tx(&mut tx, memory).await?;
        }
        for event in events {
            insert_outbox_event_tx(&mut tx, event).await?;
        }
        if let Some(idem) = idempotency {
            complete_idempotency_tx(&mut tx, idem).await?;
        }

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, source_id = %source.id, "failed committing ingestion transaction");
            ApplicationError::Persistence("failed to commit ingestion transaction".to_owned())
        })?;

        Ok(())
    }

    async fn delete_memory_with_event(
        &self,
        memory_id: MemoryId,
        event: &OutboxEvent,
    ) -> Result<bool, ApplicationError> {
        let mut tx = self.pool.begin().await.map_err(|err| {
            tracing::error!(error = %err, "failed beginning delete transaction");
            ApplicationError::Persistence("failed to start database transaction".to_owned())
        })?;

        let result = sqlx::query("DELETE FROM memories WHERE id = $1")
            .bind(memory_id.as_uuid())
            .execute(&mut *tx)
            .await
            .map_err(|err| {
                tracing::error!(error = %err, memory_id = %memory_id, "failed deleting memory in transaction");
                ApplicationError::Persistence("failed to delete memory record".to_owned())
            })?;

        if result.rows_affected() == 0 {
            tx.rollback().await.ok();
            return Ok(false);
        }

        insert_outbox_event_tx(&mut tx, event).await?;

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, memory_id = %memory_id, "failed committing delete transaction");
            ApplicationError::Persistence("failed to commit delete transaction".to_owned())
        })?;

        Ok(true)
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
        let mut tx = self.pool.begin().await.map_err(|err| {
            tracing::error!(error = %err, "failed beginning memory insert transaction");
            ApplicationError::Persistence("failed to start database transaction".to_owned())
        })?;
        insert_memory_tx(&mut tx, memory).await?;
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, memory_id = %memory.id, "failed committing memory insert");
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

    async fn find_by_ids(&self, ids: &[MemoryId]) -> Result<Vec<MemoryRecord>, ApplicationError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let uuids: Vec<Uuid> = ids.iter().map(MemoryId::as_uuid).collect();
        let rows = sqlx::query(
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
            WHERE id = ANY($1)
            ",
        )
        .bind(&uuids)
        .fetch_all(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, count = uuids.len(), "failed batch querying memories");
            ApplicationError::Persistence("failed to batch query memory records".to_owned())
        })?;

        rows.iter().map(map_memory_row).collect()
    }

    async fn list_recent(
        &self,
        memory_type: Option<MemoryType>,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
        let page = self
            .list_page(ListMemoriesQuery {
                memory_type,
                limit,
                offset,
            })
            .await?;
        Ok(page.items)
    }

    async fn list_page(&self, query: ListMemoriesQuery) -> Result<MemoryPage, ApplicationError> {
        let clamped_limit = query.limit.clamp(1, 100);
        let limit_i64 = i64::from(clamped_limit);
        let offset_i64 = i64::from(query.offset);

        let (total_i64, rows) = if let Some(kind) = query.memory_type {
            let total: i64 =
                sqlx::query_scalar("SELECT COUNT(*) FROM memories WHERE memory_type = $1")
                    .bind(kind.as_str())
                    .fetch_one(&self.pool)
                    .await
                    .map_err(|err| {
                        tracing::error!(error = %err, "failed counting filtered memories");
                        ApplicationError::Persistence("failed to list memory records".to_owned())
                    })?;

            let rows = sqlx::query(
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
                ORDER BY created_at DESC, id DESC
                LIMIT $2 OFFSET $3
                ",
            )
            .bind(kind.as_str())
            .bind(limit_i64)
            .bind(offset_i64)
            .fetch_all(&self.pool)
            .await
            .map_err(|err| {
                tracing::error!(error = %err, "failed listing filtered memories");
                ApplicationError::Persistence("failed to list memory records".to_owned())
            })?;

            (total, rows)
        } else {
            let total: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM memories")
                .fetch_one(&self.pool)
                .await
                .map_err(|err| {
                    tracing::error!(error = %err, "failed counting memories");
                    ApplicationError::Persistence("failed to list memory records".to_owned())
                })?;

            let rows = sqlx::query(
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
                ORDER BY created_at DESC, id DESC
                LIMIT $1 OFFSET $2
                ",
            )
            .bind(limit_i64)
            .bind(offset_i64)
            .fetch_all(&self.pool)
            .await
            .map_err(|err| {
                tracing::error!(error = %err, "failed listing memories");
                ApplicationError::Persistence("failed to list memory records".to_owned())
            })?;

            (total, rows)
        };

        let items = rows
            .iter()
            .map(map_memory_row)
            .collect::<Result<Vec<_>, _>>()?;

        Ok(MemoryPage {
            items,
            total: u64::try_from(total_i64).unwrap_or(0),
            limit: clamped_limit,
            offset: query.offset,
        })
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
        let mut tx = self.pool.begin().await.map_err(|err| {
            tracing::error!(error = %err, "failed beginning source insert transaction");
            ApplicationError::Persistence("failed to start database transaction".to_owned())
        })?;
        insert_source_tx(&mut tx, source).await?;
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, source_id = %source.id, "failed committing memory source");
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
