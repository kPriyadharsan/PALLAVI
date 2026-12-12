pub mod agent;
pub mod idempotency;
pub mod outbox;
pub mod reviews;
pub mod security;

use std::str::FromStr;
use std::time::Instant;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use pallavi_application::{
    ApplicationError, DeferredVersionIdempotency, DependencyCheckResult, DependencyHealthState,
    DependencyProbe, HistoricalSearchQuery, IdempotencyCompletion, ListMemoriesQuery,
    MemoryArchiveTransition, MemoryPage, MemoryRepository, MemorySourceRepository,
    MemoryVersionTransition, TransactionalMemoryStore,
};
use pallavi_domain::{
    DomainError, MemoryId, MemoryLifecycleStatus, MemoryRecord, MemorySource, MemorySourceId,
    MemoryType, NewVersionInput, OutboxEvent, SourceKind,
};
use serde_json::Value;
use sqlx::postgres::{PgPoolOptions, PgRow};
use sqlx::{PgPool, Postgres, Row, Transaction};
use uuid::Uuid;

use crate::config::DatabaseConfig;
use crate::postgres::idempotency::complete_idempotency_tx;
use crate::postgres::outbox::insert_outbox_event_tx;
use crate::postgres::reviews::mark_reviews_stale_for_memory_tx;

pub use agent::PgAgentRuntimeStore;
pub use idempotency::PgIdempotencyStore;
pub use outbox::PgOutboxRepository;
pub use reviews::PgMemoryReviewStore;
pub use security::PgSecurityStore;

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

pub(super) async fn insert_source_tx(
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

macro_rules! memory_select_cols {
    () => {
        "id, memory_type, content, source, source_id, importance, confidence, metadata, \
         lifecycle_status, lineage_id, version, supersedes_memory_id, superseded_by_memory_id, \
         recorded_at, valid_from, valid_until, superseded_at, archived_at, supersession_reason, \
         created_at, updated_at"
    };
}
pub(super) use memory_select_cols;

pub(super) async fn insert_memory_tx(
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
            lifecycle_status,
            lineage_id,
            version,
            supersedes_memory_id,
            superseded_by_memory_id,
            recorded_at,
            valid_from,
            valid_until,
            superseded_at,
            archived_at,
            supersession_reason,
            created_at,
            updated_at
        )
        VALUES (
            $1, $2, $3, $4, $5, $6, $7, $8,
            $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20, $21
        )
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
    .bind(memory.lifecycle_status.as_str())
    .bind(memory.lineage_id.as_uuid())
    .bind(memory.version)
    .bind(memory.supersedes_memory_id.map(|id| id.as_uuid()))
    .bind(memory.superseded_by_memory_id.map(|id| id.as_uuid()))
    .bind(memory.recorded_at)
    .bind(memory.valid_from)
    .bind(memory.valid_until)
    .bind(memory.superseded_at)
    .bind(memory.archived_at)
    .bind(memory.supersession_reason.as_deref())
    .bind(memory.created_at)
    .bind(memory.updated_at)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        if let sqlx::Error::Database(db_err) = &err
            && db_err.code().as_deref() == Some("23505")
            && matches!(
                db_err.constraint(),
                Some("idx_memories_unique_supersedes" | "idx_memories_lineage_version")
            )
        {
            return ApplicationError::from(DomainError::Conflict(
                "memory version conflict while persisting new version".to_owned(),
            ));
        }
        tracing::error!(error = %err, memory_id = %memory.id, "failed inserting memory record");
        ApplicationError::Persistence("failed to persist memory record".to_owned())
    })?;

    Ok(())
}

pub(super) async fn fetch_memory_for_update_tx(
    tx: &mut Transaction<'_, Postgres>,
    memory_id: MemoryId,
) -> Result<Option<MemoryRecord>, ApplicationError> {
    let row = sqlx::query(concat!(
        "SELECT ",
        memory_select_cols!(),
        " FROM memories WHERE id = $1 FOR UPDATE"
    ))
    .bind(memory_id.as_uuid())
    .fetch_optional(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, memory_id = %memory_id, "failed locking memory record");
        ApplicationError::Persistence("failed to lock memory record".to_owned())
    })?;
    row.as_ref().map(map_memory_row).transpose()
}

pub(super) async fn mark_memory_superseded_tx(
    tx: &mut Transaction<'_, Postgres>,
    superseded_old: &MemoryRecord,
    new_version_id: MemoryId,
) -> Result<(), ApplicationError> {
    sqlx::query(
        r"
        UPDATE memories
        SET
            lifecycle_status = 'superseded',
            superseded_at = $2,
            superseded_by_memory_id = $3,
            valid_until = $4,
            supersession_reason = $5,
            updated_at = $2
        WHERE id = $1 AND lifecycle_status = 'active'
        ",
    )
    .bind(superseded_old.id.as_uuid())
    .bind(superseded_old.superseded_at)
    .bind(new_version_id.as_uuid())
    .bind(superseded_old.valid_until)
    .bind(superseded_old.supersession_reason.as_deref())
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, memory_id = %superseded_old.id, "failed marking old version superseded");
        ApplicationError::Persistence("failed updating superseded memory".to_owned())
    })?;
    Ok(())
}

pub(super) async fn mark_memory_archived_tx(
    tx: &mut Transaction<'_, Postgres>,
    archived: &MemoryRecord,
) -> Result<(), ApplicationError> {
    sqlx::query(
        r"
        UPDATE memories
        SET
            lifecycle_status = 'archived',
            archived_at = $2,
            updated_at = $2
        WHERE id = $1
        ",
    )
    .bind(archived.id.as_uuid())
    .bind(archived.archived_at)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, memory_id = %archived.id, "failed updating archived status");
        ApplicationError::Persistence("failed archiving memory record".to_owned())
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

    async fn create_memory_version(
        &self,
        target_memory_id: MemoryId,
        new_source: Option<&MemorySource>,
        version_input: &NewVersionInput,
        idempotency: Option<DeferredVersionIdempotency>,
    ) -> Result<MemoryVersionTransition, ApplicationError> {
        let mut tx = self.pool.begin().await.map_err(|err| {
            tracing::error!(error = %err, "failed beginning version update transaction");
            ApplicationError::Persistence("failed to start database transaction".to_owned())
        })?;
        let transition = create_memory_version_tx(
            &mut tx,
            target_memory_id,
            new_source,
            version_input,
            idempotency,
        )
        .await?;
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, target_memory_id = %target_memory_id, "failed committing version transaction");
            ApplicationError::Persistence("failed committing version transaction".to_owned())
        })?;
        Ok(transition)
    }

    async fn archive_memory_with_event(
        &self,
        memory_id: MemoryId,
    ) -> Result<Option<MemoryArchiveTransition>, ApplicationError> {
        let mut tx = self.pool.begin().await.map_err(|err| {
            tracing::error!(error = %err, "failed beginning archive transaction");
            ApplicationError::Persistence("failed to start database transaction".to_owned())
        })?;
        let Some(transition) = archive_memory_with_event_tx(&mut tx, memory_id).await? else {
            tx.rollback().await.ok();
            return Ok(None);
        };
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, memory_id = %memory_id, "failed committing archive transaction");
            ApplicationError::Persistence("failed committing archive transaction".to_owned())
        })?;
        Ok(Some(transition))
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
        let deleted = delete_memory_with_event_tx(&mut tx, memory_id, event).await?;
        if !deleted {
            tx.rollback().await.ok();
            return Ok(false);
        }
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, memory_id = %memory_id, "failed committing delete transaction");
            ApplicationError::Persistence("failed to commit delete transaction".to_owned())
        })?;
        Ok(true)
    }
}

pub(super) async fn create_memory_version_tx(
    tx: &mut Transaction<'_, Postgres>,
    target_memory_id: MemoryId,
    new_source: Option<&MemorySource>,
    version_input: &NewVersionInput,
    idempotency: Option<DeferredVersionIdempotency>,
) -> Result<MemoryVersionTransition, ApplicationError> {
    let mut old_record = fetch_memory_for_update_tx(tx, target_memory_id)
        .await?
        .ok_or_else(|| {
            ApplicationError::from(DomainError::NotFound {
                entity: "memory",
                id: target_memory_id.to_string(),
            })
        })?;
    if !old_record.is_active() {
        return Err(ApplicationError::from(DomainError::Conflict(format!(
            "memory {} is in '{}' state and cannot be superseded",
            old_record.id,
            old_record.lifecycle_status.as_str()
        ))));
    }

    let new_version = old_record.supersede_with_new_version(version_input.clone())?;

    if let Some(src) = new_source {
        insert_source_tx(tx, src).await?;
    }
    insert_memory_tx(tx, &new_version).await?;
    mark_memory_superseded_tx(tx, &old_record, new_version.id).await?;

    let sup_event = OutboxEvent::memory_superseded(
        old_record.id,
        old_record.source_id,
        new_version.id,
        old_record.supersession_reason.as_deref(),
    );
    let created_event = OutboxEvent::memory_created(&new_version);
    insert_outbox_event_tx(tx, &sup_event).await?;
    insert_outbox_event_tx(tx, &created_event).await?;
    mark_reviews_stale_for_memory_tx(
        tx,
        old_record.id,
        None,
        "target memory was superseded by a newer version",
    )
    .await?;

    let transition = MemoryVersionTransition {
        superseded_memory: old_record,
        new_version,
        outbox_event_ids: vec![sup_event.id, created_event.id],
    };

    if let Some(def) = idempotency {
        let body = (def.format_body)(&transition)?;
        let completion = IdempotencyCompletion {
            lease: def.lease,
            status_code: def.status_code,
            response_body: body,
        };
        complete_idempotency_tx(tx, &completion).await?;
    }

    Ok(transition)
}

pub(super) async fn archive_memory_with_event_tx(
    tx: &mut Transaction<'_, Postgres>,
    memory_id: MemoryId,
) -> Result<Option<MemoryArchiveTransition>, ApplicationError> {
    let Some(mut record) = fetch_memory_for_update_tx(tx, memory_id).await? else {
        return Ok(None);
    };
    if record.lifecycle_status == MemoryLifecycleStatus::Archived {
        return Ok(Some(MemoryArchiveTransition {
            archived_memory: record,
            outbox_event_id: None,
            already_archived: true,
        }));
    }
    if record.lifecycle_status == MemoryLifecycleStatus::Superseded {
        return Err(ApplicationError::from(DomainError::Conflict(
            "cannot archive a superseded historical memory version".to_owned(),
        )));
    }

    record.archive()?;
    mark_memory_archived_tx(tx, &record).await?;

    let event = OutboxEvent::memory_archived(record.id, record.source_id);
    insert_outbox_event_tx(tx, &event).await?;
    mark_reviews_stale_for_memory_tx(tx, record.id, None, "underlying memory was archived").await?;

    Ok(Some(MemoryArchiveTransition {
        archived_memory: record,
        outbox_event_id: Some(event.id),
        already_archived: false,
    }))
}

pub(super) async fn delete_memory_with_event_tx(
    tx: &mut Transaction<'_, Postgres>,
    memory_id: MemoryId,
    event: &OutboxEvent,
) -> Result<bool, ApplicationError> {
    mark_reviews_stale_for_memory_tx(
        tx,
        memory_id,
        None,
        "underlying memory was explicitly deleted",
    )
    .await?;

    let result = sqlx::query("DELETE FROM memories WHERE id = $1")
        .bind(memory_id.as_uuid())
        .execute(&mut **tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, memory_id = %memory_id, "failed deleting memory in transaction");
            ApplicationError::Persistence("failed to delete memory record".to_owned())
        })?;

    if result.rows_affected() == 0 {
        return Ok(false);
    }

    insert_outbox_event_tx(tx, event).await?;
    Ok(true)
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
        let row = sqlx::query(concat!(
            "SELECT ",
            memory_select_cols!(),
            " FROM memories WHERE id = $1"
        ))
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
        let rows = sqlx::query(concat!(
            "SELECT ",
            memory_select_cols!(),
            " FROM memories WHERE id = ANY($1)"
        ))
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
                lifecycle_status: None,
                include_historical: false,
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
        let type_filter: Option<&str> = query.memory_type.map(|t| t.as_str());
        let status_filter: Option<&str> = query
            .lifecycle_status
            .map(|s| s.as_str())
            .or_else(|| (!query.include_historical).then_some("active"));

        let total_i64: i64 = sqlx::query_scalar(
            r"
            SELECT COUNT(*)
            FROM memories
            WHERE ($1::varchar IS NULL OR memory_type = $1)
              AND ($2::varchar IS NULL OR lifecycle_status = $2)
            ",
        )
        .bind(type_filter)
        .bind(status_filter)
        .fetch_one(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed counting filtered memories");
            ApplicationError::Persistence("failed to list memory records".to_owned())
        })?;

        let rows = sqlx::query(concat!(
            "SELECT ",
            memory_select_cols!(),
            " FROM memories \
             WHERE ($1::varchar IS NULL OR memory_type = $1) \
               AND ($2::varchar IS NULL OR lifecycle_status = $2) \
             ORDER BY created_at DESC, id DESC \
             LIMIT $3 OFFSET $4"
        ))
        .bind(type_filter)
        .bind(status_filter)
        .bind(limit_i64)
        .bind(offset_i64)
        .fetch_all(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed listing filtered memories");
            ApplicationError::Persistence("failed to list memory records".to_owned())
        })?;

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

    async fn find_history_by_memory_id(
        &self,
        id: MemoryId,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
        let lineage_id: Option<Uuid> = sqlx::query_scalar(
            "SELECT lineage_id FROM memories WHERE id = $1",
        )
        .bind(id.as_uuid())
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, memory_id = %id, "failed looking up memory lineage");
            ApplicationError::Persistence("failed to query memory history".to_owned())
        })?;

        let Some(lineage_uuid) = lineage_id else {
            return Ok(Vec::new());
        };

        let rows = sqlx::query(concat!(
            "SELECT ",
            memory_select_cols!(),
            " FROM memories \
             WHERE lineage_id = $1 \
             ORDER BY version ASC, recorded_at ASC, id ASC"
        ))
        .bind(lineage_uuid)
            .fetch_all(&self.pool)
            .await
            .map_err(|err| {
                tracing::error!(error = %err, lineage_id = %lineage_uuid, "failed listing memory version history");
                ApplicationError::Persistence("failed to query memory history".to_owned())
            })?;

        rows.iter().map(map_memory_row).collect()
    }

    async fn search_historical(
        &self,
        query: &HistoricalSearchQuery,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
        let tokens: Vec<String> = query
            .query
            .split_whitespace()
            .map(|t| {
                t.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_ascii_lowercase()
            })
            .filter(|t| t.len() >= 2)
            .take(8)
            .collect();
        let patterns: Vec<String> = tokens.into_iter().map(|t| format!("%{t}%")).collect();
        let type_filter = query.memory_type.map(|t| t.as_str().to_owned());
        let source_filter = query
            .source
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let limit_i64 = i64::from(query.limit.clamp(1, 50));

        let rows = sqlx::query(concat!(
            "SELECT ",
            memory_select_cols!(),
            " FROM memories \
             WHERE ($1::varchar IS NULL OR memory_type = $1) \
               AND ($2::varchar IS NULL OR source = $2) \
               AND ($3::timestamptz IS NULL OR ((valid_from IS NULL OR valid_from <= $3) AND (valid_until IS NULL OR valid_until >= $3))) \
               AND (cardinality($4::text[]) = 0 OR content ILIKE ANY($4)) \
             ORDER BY CASE lifecycle_status WHEN 'active' THEN 0 WHEN 'archived' THEN 1 ELSE 2 END, recorded_at DESC \
             LIMIT $5"
        ))
        .bind(type_filter)
            .bind(source_filter)
            .bind(query.as_of)
            .bind(&patterns)
            .bind(limit_i64)
            .fetch_all(&self.pool)
            .await
            .map_err(|err| {
                tracing::error!(error = %err, "failed executing historical PostgreSQL search");
                ApplicationError::Persistence("failed to search historical memories".to_owned())
            })?;

        let mut records: Vec<MemoryRecord> = rows
            .iter()
            .map(map_memory_row)
            .collect::<Result<Vec<_>, _>>()?;
        if !query.tags.is_empty() {
            let wanted: Vec<String> = query
                .tags
                .iter()
                .map(|t| t.trim().to_ascii_lowercase())
                .filter(|t| !t.is_empty())
                .collect();
            records.retain(|rec| {
                let tags = rec
                    .metadata
                    .get("tags")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(|s| s.trim().to_ascii_lowercase())
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                wanted.iter().all(|w| tags.contains(w))
            });
        }
        Ok(records)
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

pub(super) fn map_memory_row(row: &PgRow) -> Result<MemoryRecord, ApplicationError> {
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
    let lifecycle_raw: String = row.try_get("lifecycle_status").map_err(|err| {
        ApplicationError::Persistence(format!("invalid lifecycle_status column: {err}"))
    })?;
    let lineage_id: Uuid = row.try_get("lineage_id").map_err(|err| {
        ApplicationError::Persistence(format!("invalid lineage_id column: {err}"))
    })?;
    let version: i32 = row
        .try_get("version")
        .map_err(|err| ApplicationError::Persistence(format!("invalid version column: {err}")))?;
    let supersedes_memory_id: Option<Uuid> =
        row.try_get("supersedes_memory_id").map_err(|err| {
            ApplicationError::Persistence(format!("invalid supersedes_memory_id column: {err}"))
        })?;
    let superseded_by_memory_id: Option<Uuid> =
        row.try_get("superseded_by_memory_id").map_err(|err| {
            ApplicationError::Persistence(format!("invalid superseded_by_memory_id column: {err}"))
        })?;
    let recorded_at: DateTime<Utc> = row.try_get("recorded_at").map_err(|err| {
        ApplicationError::Persistence(format!("invalid recorded_at column: {err}"))
    })?;
    let valid_from: Option<DateTime<Utc>> = row.try_get("valid_from").map_err(|err| {
        ApplicationError::Persistence(format!("invalid valid_from column: {err}"))
    })?;
    let valid_until: Option<DateTime<Utc>> = row.try_get("valid_until").map_err(|err| {
        ApplicationError::Persistence(format!("invalid valid_until column: {err}"))
    })?;
    let superseded_at: Option<DateTime<Utc>> = row.try_get("superseded_at").map_err(|err| {
        ApplicationError::Persistence(format!("invalid superseded_at column: {err}"))
    })?;
    let archived_at: Option<DateTime<Utc>> = row.try_get("archived_at").map_err(|err| {
        ApplicationError::Persistence(format!("invalid archived_at column: {err}"))
    })?;
    let supersession_reason: Option<String> =
        row.try_get("supersession_reason").map_err(|err| {
            ApplicationError::Persistence(format!("invalid supersession_reason column: {err}"))
        })?;
    let created_at: DateTime<Utc> = row.try_get("created_at").map_err(|err| {
        ApplicationError::Persistence(format!("invalid created_at column: {err}"))
    })?;
    let updated_at: DateTime<Utc> = row.try_get("updated_at").map_err(|err| {
        ApplicationError::Persistence(format!("invalid updated_at column: {err}"))
    })?;

    let memory_type = MemoryType::from_str(&memory_type_raw)?;
    let lifecycle_status = MemoryLifecycleStatus::from_str(&lifecycle_raw)?;

    MemoryRecord::reconstitute_versioned(
        MemoryId::from_uuid(id),
        memory_type,
        &content,
        &source,
        source_id.map(MemorySourceId::from_uuid),
        importance,
        confidence,
        metadata,
        lifecycle_status,
        MemoryId::from_uuid(lineage_id),
        version,
        supersedes_memory_id.map(MemoryId::from_uuid),
        superseded_by_memory_id.map(MemoryId::from_uuid),
        recorded_at,
        valid_from,
        valid_until,
        superseded_at,
        archived_at,
        supersession_reason,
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
