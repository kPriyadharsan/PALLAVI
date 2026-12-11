use std::str::FromStr;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sallavi_application::{ApplicationError, OutboxRepository};
use sallavi_domain::{
    OutboxAggregateType, OutboxEvent, OutboxEventId, OutboxEventType, OutboxStatus,
};
use serde_json::Value;
use sqlx::postgres::PgRow;
use sqlx::{PgPool, Postgres, Row, Transaction};
use uuid::Uuid;

/// Parameterized `SQLx` implementation of [`OutboxRepository`].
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
            available_at,
            created_at,
            processed_at,
            last_error
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
        ",
    )
    .bind(event.id.as_uuid())
    .bind(event.aggregate_type.as_str())
    .bind(event.aggregate_id)
    .bind(event.event_type.as_str())
    .bind(&event.payload)
    .bind(event.status.as_str())
    .bind(event.attempts)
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

    async fn fetch_pending(&self, limit: u32) -> Result<Vec<OutboxEvent>, ApplicationError> {
        let clamped_limit = i64::from(limit.clamp(1, 500));

        let rows = sqlx::query(
            r"
            WITH claimed AS (
                SELECT id
                FROM outbox_events
                WHERE status IN ('pending', 'failed')
                  AND available_at <= NOW()
                ORDER BY available_at ASC, created_at ASC
                LIMIT $1
                FOR UPDATE SKIP LOCKED
            )
            UPDATE outbox_events AS target
            SET status = 'processing',
                attempts = target.attempts + 1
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
                target.available_at,
                target.created_at,
                target.processed_at,
                target.last_error
            ",
        )
        .bind(clamped_limit)
        .fetch_all(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, "failed claiming pending outbox events");
            ApplicationError::Persistence("failed fetching pending outbox events".to_owned())
        })?;

        rows.iter().map(map_outbox_row).collect()
    }

    async fn mark_processed(&self, event_id: OutboxEventId) -> Result<bool, ApplicationError> {
        let result = sqlx::query(
            r"
            UPDATE outbox_events
            SET status = 'processed',
                processed_at = NOW(),
                last_error = NULL
            WHERE id = $1
            ",
        )
        .bind(event_id.as_uuid())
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
        error: &str,
        retry_at: DateTime<Utc>,
    ) -> Result<bool, ApplicationError> {
        let truncated_error: String = error.chars().take(1_024).collect();
        let result = sqlx::query(
            r"
            UPDATE outbox_events
            SET status = 'failed',
                available_at = $2,
                last_error = $3
            WHERE id = $1
            ",
        )
        .bind(event_id.as_uuid())
        .bind(retry_at)
        .bind(truncated_error)
        .execute(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, event_id = %event_id, "failed recording outbox failure");
            ApplicationError::Persistence("failed recording outbox failure".to_owned())
        })?;

        Ok(result.rows_affected() > 0)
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
        available_at,
        created_at,
        processed_at,
        last_error,
    )
    .map_err(ApplicationError::from)
}
