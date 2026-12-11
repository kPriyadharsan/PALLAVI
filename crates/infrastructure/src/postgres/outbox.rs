use std::str::FromStr;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use pallavi_application::{ApplicationError, OutboxRecoveryReport, OutboxRepository, OutboxStats};
use pallavi_domain::{
    DomainError, OutboxAggregateType, OutboxEvent, OutboxEventId, OutboxEventType, OutboxStatus,
};
use serde_json::Value;
use sqlx::postgres::PgRow;
use sqlx::{PgPool, Postgres, Row, Transaction};
use uuid::Uuid;

/// Parameterized `SQLx` implementation of [`OutboxRepository`] with lease recovery and dead-lettering.
#[derive(Clone)]
pub struct PgOutboxRepository {
    pool: PgPool,
}

impl PgOutboxRepository {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

pub(crate) async fn insert_outbox_event_tx(
    tx: &mut Transaction<'_, Postgres>,
    event: &OutboxEvent,
) -> Result<(), ApplicationError> {
    sqlx::query(
        r"
        INSERT INTO outbox_events (
            id,
            aggregate_type,
            aggregate_id,
            event_type,
            payload,
            status,
            attempts,
            max_attempts,
            locked_by,
            locked_until,
            available_at,
            created_at,
            processed_at,
            last_error
        )
        VALUES (
            $1,
            $2,
            $3,
            $4,
            $5,
            $6,
            $7,
            $8,
            $9,
            $10,
            CASE WHEN $6 = 'pending' AND $7 = 0 THEN LEAST($11, NOW()) ELSE $11 END,
            $12,
            $13,
            $14
        )
        ",
    )
    .bind(event.id.as_uuid())
    .bind(event.aggregate_type.as_str())
    .bind(event.aggregate_id)
    .bind(event.event_type.as_str())
    .bind(&event.payload)
    .bind(event.status.as_str())
    .bind(event.attempts)
    .bind(event.max_attempts)
    .bind(event.locked_by.as_deref())
    .bind(event.locked_until)
    .bind(event.available_at)
    .bind(event.created_at)
    .bind(event.processed_at)
    .bind(event.last_error.as_deref())
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, event_id = %event.id, "failed inserting outbox event");
        ApplicationError::Persistence("failed to persist outbox event".to_owned())
    })?;

    Ok(())
}

async fn recover_expired_leases_tx(
    tx: &mut Transaction<'_, Postgres>,
) -> Result<OutboxRecoveryReport, ApplicationError> {
    let rows = sqlx::query(
        r"
        WITH expired AS (
            SELECT id
            FROM outbox_events
            WHERE status = 'processing'
              AND locked_until IS NOT NULL
              AND locked_until <= NOW()
            FOR UPDATE SKIP LOCKED
        )
        UPDATE outbox_events AS target
        SET status = CASE
                WHEN target.attempts >= target.max_attempts THEN 'dead_letter'
                ELSE 'failed'
            END,
            available_at = CASE
                WHEN target.attempts >= target.max_attempts THEN target.available_at
                ELSE NOW()
            END,
            locked_by = NULL,
            locked_until = NULL,
            last_error = COALESCE(
                NULLIF(target.last_error, ''),
                CASE
                    WHEN target.attempts >= target.max_attempts
                        THEN 'processing lease expired on final attempt'
                    ELSE 'processing lease expired; recovered for retry'
                END
            )
        FROM expired
        WHERE target.id = expired.id
        RETURNING target.status
        ",
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(error = %err, "failed recovering expired outbox leases");
        ApplicationError::Persistence("failed recovering expired outbox leases".to_owned())
    })?;

    let mut report = OutboxRecoveryReport::default();
    for row in rows {
        let status: String = row.try_get("status").map_err(|err| {
            ApplicationError::Persistence(format!("invalid recovered status: {err}"))
        })?;
        match status.as_str() {
            "dead_letter" => report.moved_to_dead_letter += 1,
            "failed" => report.recovered_for_retry += 1,
            _ => {}
        }
    }
    Ok(report)
}

#[async_trait]
impl OutboxRepository for PgOutboxRepository {
    async fn create_event(&self, event: &OutboxEvent) -> Result<(), ApplicationError> {
        let mut tx = self.pool.begin().await.map_err(|err| {
            tracing::error!(error = %err, "failed starting transaction for outbox event");
            ApplicationError::Persistence("failed starting database transaction".to_owned())
        })?;
        insert_outbox_event_tx(&mut tx, event).await?;
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing outbox event transaction");
            ApplicationError::Persistence("failed committing outbox event".to_owned())
        })?;
        Ok(())
    }

    async fn recover_expired_leases(&self) -> Result<OutboxRecoveryReport, ApplicationError> {
        let mut tx = self.pool.begin().await.map_err(|err| {
            tracing::error!(error = %err, "failed starting lease recovery transaction");
            ApplicationError::Persistence("failed starting database transaction".to_owned())
        })?;
        let report = recover_expired_leases_tx(&mut tx).await?;
        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing lease recovery transaction");
            ApplicationError::Persistence("failed committing lease recovery".to_owned())
        })?;
        Ok(report)
    }

    async fn claim_pending(
        &self,
        worker_id: &str,
        lease_duration: Duration,
        limit: u32,
    ) -> Result<Vec<OutboxEvent>, ApplicationError> {
        let trimmed_worker = worker_id.trim();
        if trimmed_worker.is_empty() || trimmed_worker.len() > 128 {
            return Err(ApplicationError::from(DomainError::Validation(
                "worker_id must be between 1 and 128 characters".to_owned(),
            )));
        }

        let clamped_limit = i64::from(limit.clamp(1, 500));
        let lease_secs = lease_duration.as_secs_f64().max(1.0);

        let mut tx = self.pool.begin().await.map_err(|err| {
            tracing::error!(error = %err, "failed starting claim transaction");
            ApplicationError::Persistence("failed starting database transaction".to_owned())
        })?;

        let _recovery = recover_expired_leases_tx(&mut tx).await?;

        let rows = sqlx::query(
            r"
            WITH claimed AS (
                SELECT id
                FROM outbox_events
                WHERE attempts < max_attempts
                  AND status IN ('pending', 'failed')
                  AND available_at <= NOW()
                ORDER BY available_at ASC, created_at ASC
                LIMIT $1
                FOR UPDATE SKIP LOCKED
            )
            UPDATE outbox_events AS target
            SET status = 'processing',
                attempts = target.attempts + 1,
                locked_by = $2,
                locked_until = NOW() + make_interval(secs => $3)
            FROM claimed
            WHERE target.id = claimed.id
            RETURNING
                target.id,
                target.aggregate_type,
                target.aggregate_id,
                target.event_type,
                target.payload,
                target.status,
                target.attempts,
                target.max_attempts,
                target.locked_by,
                target.locked_until,
                target.available_at,
                target.created_at,
                target.processed_at,
                target.last_error
            ",
        )
        .bind(clamped_limit)
        .bind(trimmed_worker)
        .bind(lease_secs)
        .fetch_all(&mut *tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, worker_id = %trimmed_worker, "failed claiming pending outbox events");
            ApplicationError::Persistence("failed claiming pending outbox events".to_owned())
        })?;

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, "failed committing claim transaction");
            ApplicationError::Persistence("failed committing outbox claim".to_owned())
        })?;

        rows.iter().map(map_outbox_row).collect()
    }

    async fn mark_processed(
        &self,
        event_id: OutboxEventId,
        worker_id: &str,
    ) -> Result<bool, ApplicationError> {
        let result = sqlx::query(
            r"
            UPDATE outbox_events
            SET status = 'processed',
                processed_at = NOW(),
                locked_by = NULL,
                locked_until = NULL,
                last_error = NULL
            WHERE id = $1
              AND status = 'processing'
              AND locked_by = $2
              AND locked_until IS NOT NULL
              AND locked_until > NOW()
            ",
        )
        .bind(event_id.as_uuid())
        .bind(worker_id.trim())
        .execute(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, event_id = %event_id, "failed marking outbox event processed");
            ApplicationError::Persistence("failed updating outbox event status".to_owned())
        })?;

        Ok(result.rows_affected() > 0)
    }

    async fn record_failure(
        &self,
        event_id: OutboxEventId,
        worker_id: &str,
        error: &str,
        retry_at: DateTime<Utc>,
    ) -> Result<OutboxStatus, ApplicationError> {
        let truncated_error: String = error.chars().take(1_024).collect();
        let row = sqlx::query(
            r"
            UPDATE outbox_events
            SET status = CASE
                    WHEN attempts >= max_attempts THEN 'dead_letter'
                    ELSE 'failed'
                END,
                available_at = $3,
                locked_by = NULL,
                locked_until = NULL,
                last_error = $4
            WHERE id = $1
              AND status = 'processing'
              AND locked_by = $2
              AND locked_until IS NOT NULL
              AND locked_until > NOW()
            RETURNING status
            ",
        )
        .bind(event_id.as_uuid())
        .bind(worker_id.trim())
        .bind(retry_at)
        .bind(truncated_error)
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, event_id = %event_id, "failed recording outbox failure");
            ApplicationError::Persistence("failed recording outbox failure".to_owned())
        })?;

        let Some(row) = row else {
            return Err(ApplicationError::from(DomainError::Conflict(format!(
                "outbox event '{event_id}' does not hold an active lease for worker '{worker_id}'"
            ))));
        };

        let status_raw: String = row.try_get("status").map_err(|err| {
            ApplicationError::Persistence(format!("invalid returned status: {err}"))
        })?;
        OutboxStatus::from_str(&status_raw).map_err(ApplicationError::from)
    }

    async fn stats(&self) -> Result<OutboxStats, ApplicationError> {
        let rows = sqlx::query(
            r"
            SELECT status, COUNT(*) AS count
            FROM outbox_events
            GROUP BY status
            ",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed reading outbox stats");
            ApplicationError::Persistence("failed reading outbox queue stats".to_owned())
        })?;

        let mut stats = OutboxStats::default();
        for row in rows {
            let event_status: String = row.try_get("status").map_err(|err| {
                ApplicationError::Persistence(format!("invalid outbox status: {err}"))
            })?;
            let count_i64: i64 = row.try_get("count").map_err(|err| {
                ApplicationError::Persistence(format!("invalid outbox count: {err}"))
            })?;
            let count = u64::try_from(count_i64.max(0)).unwrap_or(0);
            match event_status.as_str() {
                "pending" => stats.pending = count,
                "processing" => stats.processing = count,
                "processed" => stats.processed = count,
                "failed" => stats.failed = count,
                "dead_letter" => stats.dead_letter = count,
                _ => {}
            }
        }
        Ok(stats)
    }

    async fn requeue_failed_and_dead_letter(&self, limit: u32) -> Result<u64, ApplicationError> {
        let clamped_limit = i64::from(limit.clamp(1, 5_000));
        let result = sqlx::query(
            r"
            WITH targets AS (
                SELECT id
                FROM outbox_events
                WHERE status IN ('failed', 'dead_letter')
                ORDER BY created_at ASC
                LIMIT $1
                FOR UPDATE SKIP LOCKED
            )
            UPDATE outbox_events AS target
            SET status = 'pending',
                attempts = 0,
                available_at = NOW(),
                locked_by = NULL,
                locked_until = NULL,
                last_error = NULL
            FROM targets
            WHERE target.id = targets.id
            ",
        )
        .bind(clamped_limit)
        .execute(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed requeuing failed/dead-letter outbox events");
            ApplicationError::Persistence("failed requeuing outbox events".to_owned())
        })?;

        Ok(result.rows_affected())
    }
}

fn map_outbox_row(row: &PgRow) -> Result<OutboxEvent, ApplicationError> {
    let id: Uuid = row
        .try_get("id")
        .map_err(|err| ApplicationError::Persistence(format!("invalid outbox id: {err}")))?;
    let aggregate_type_raw: String = row
        .try_get("aggregate_type")
        .map_err(|err| ApplicationError::Persistence(format!("invalid aggregate_type: {err}")))?;
    let aggregate_id: Uuid = row
        .try_get("aggregate_id")
        .map_err(|err| ApplicationError::Persistence(format!("invalid aggregate_id: {err}")))?;
    let event_type_raw: String = row
        .try_get("event_type")
        .map_err(|err| ApplicationError::Persistence(format!("invalid event_type: {err}")))?;
    let payload: Value = row
        .try_get("payload")
        .map_err(|err| ApplicationError::Persistence(format!("invalid payload: {err}")))?;
    let status_raw: String = row
        .try_get("status")
        .map_err(|err| ApplicationError::Persistence(format!("invalid status: {err}")))?;
    let attempts: i32 = row
        .try_get("attempts")
        .map_err(|err| ApplicationError::Persistence(format!("invalid attempts: {err}")))?;
    let max_attempts: i32 = row
        .try_get("max_attempts")
        .map_err(|err| ApplicationError::Persistence(format!("invalid max_attempts: {err}")))?;
    let locked_by: Option<String> = row
        .try_get("locked_by")
        .map_err(|err| ApplicationError::Persistence(format!("invalid locked_by: {err}")))?;
    let locked_until: Option<DateTime<Utc>> = row
        .try_get("locked_until")
        .map_err(|err| ApplicationError::Persistence(format!("invalid locked_until: {err}")))?;
    let available_at: DateTime<Utc> = row
        .try_get("available_at")
        .map_err(|err| ApplicationError::Persistence(format!("invalid available_at: {err}")))?;
    let created_at: DateTime<Utc> = row
        .try_get("created_at")
        .map_err(|err| ApplicationError::Persistence(format!("invalid created_at: {err}")))?;
    let processed_at: Option<DateTime<Utc>> = row
        .try_get("processed_at")
        .map_err(|err| ApplicationError::Persistence(format!("invalid processed_at: {err}")))?;
    let last_error: Option<String> = row
        .try_get("last_error")
        .map_err(|err| ApplicationError::Persistence(format!("invalid last_error: {err}")))?;

    OutboxEvent::reconstitute(
        OutboxEventId::from_uuid(id),
        OutboxAggregateType::from_str(&aggregate_type_raw)?,
        aggregate_id,
        OutboxEventType::from_str(&event_type_raw)?,
        payload,
        OutboxStatus::from_str(&status_raw)?,
        attempts,
        max_attempts,
        locked_by,
        locked_until,
        available_at,
        created_at,
        processed_at,
        last_error,
    )
    .map_err(ApplicationError::from)
}
