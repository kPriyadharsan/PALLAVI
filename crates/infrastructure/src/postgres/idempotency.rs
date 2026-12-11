use async_trait::async_trait;
use sallavi_application::{ApplicationError, IdempotencyBeginOutcome, IdempotencyStore};
use serde_json::Value;
use sqlx::{PgPool, Row};

/// PostgreSQL-backed request idempotency store preventing duplicate ingestion under retries or concurrency.
#[derive(Clone)]
pub struct PgIdempotencyStore {
    pool: PgPool,
}

impl PgIdempotencyStore {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }

    async fn resolve_existing_entry(
        &self,
        endpoint: &str,
        key: &str,
        request_hash: &str,
    ) -> Result<IdempotencyBeginOutcome, ApplicationError> {
        let existing = sqlx::query(
            r"
            SELECT request_hash, status, response_status, response_body
            FROM ingestion_requests
            WHERE endpoint = $1 AND idempotency_key = $2
            ",
        )
        .bind(endpoint)
        .bind(key)
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, endpoint = %endpoint, "failed querying idempotency key");
            ApplicationError::Persistence("failed querying idempotency state".to_owned())
        })?;

        let Some(row) = existing else {
            return Err(ApplicationError::IdempotencyConflict(
                "concurrent idempotency state transition; retry request".to_owned(),
            ));
        };

        let existing_hash: String = row.try_get("request_hash").map_err(|err| {
            ApplicationError::Persistence(format!("invalid request_hash column: {err}"))
        })?;
        if existing_hash != request_hash {
            return Err(ApplicationError::IdempotencyConflict(
                "Idempotency-Key was already used with a different request payload".to_owned(),
            ));
        }

        let status: String = row.try_get("status").map_err(|err| {
            ApplicationError::Persistence(format!("invalid status column: {err}"))
        })?;

        match status.as_str() {
            "completed" => {
                let response_status: i32 = row.try_get("response_status").map_err(|err| {
                    ApplicationError::Persistence(format!("invalid response_status column: {err}"))
                })?;
                let response_body: Value = row.try_get("response_body").map_err(|err| {
                    ApplicationError::Persistence(format!("invalid response_body column: {err}"))
                })?;
                let status_code = u16::try_from(response_status).unwrap_or(200);
                Ok(IdempotencyBeginOutcome::Completed {
                    status_code,
                    response_body,
                })
            }
            "in_progress" => Err(ApplicationError::IdempotencyConflict(
                "request with this Idempotency-Key is currently in progress".to_owned(),
            )),
            "failed" => self.reclaim_failed_entry(endpoint, key).await,
            other => Err(ApplicationError::Persistence(format!(
                "unexpected idempotency status '{other}'"
            ))),
        }
    }

    async fn reclaim_failed_entry(
        &self,
        endpoint: &str,
        key: &str,
    ) -> Result<IdempotencyBeginOutcome, ApplicationError> {
        let reclaimed = sqlx::query(
            r"
            UPDATE ingestion_requests
            SET status = 'in_progress', updated_at = NOW()
            WHERE endpoint = $1 AND idempotency_key = $2 AND status = 'failed'
            ",
        )
        .bind(endpoint)
        .bind(key)
        .execute(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, endpoint = %endpoint, "failed reclaiming failed idempotency key");
            ApplicationError::Persistence("failed updating idempotency state".to_owned())
        })?;

        if reclaimed.rows_affected() == 1 {
            Ok(IdempotencyBeginOutcome::Acquired)
        } else {
            Err(ApplicationError::IdempotencyConflict(
                "concurrent retry already in progress for this Idempotency-Key".to_owned(),
            ))
        }
    }
}

#[async_trait]
impl IdempotencyStore for PgIdempotencyStore {
    async fn begin_request(
        &self,
        endpoint: &str,
        key: &str,
        request_hash: &str,
    ) -> Result<IdempotencyBeginOutcome, ApplicationError> {
        // Evict expired entry for this key if present before attempting atomic acquisition.
        sqlx::query(
            "DELETE FROM ingestion_requests WHERE endpoint = $1 AND idempotency_key = $2 AND expires_at <= NOW()",
        )
        .bind(endpoint)
        .bind(key)
        .execute(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, endpoint = %endpoint, "failed pruning expired idempotency record");
            ApplicationError::Persistence("failed checking idempotency state".to_owned())
        })?;

        let inserted = sqlx::query(
            r"
            INSERT INTO ingestion_requests (endpoint, idempotency_key, request_hash, status)
            VALUES ($1, $2, $3, 'in_progress')
            ON CONFLICT (endpoint, idempotency_key) DO NOTHING
            RETURNING status
            ",
        )
        .bind(endpoint)
        .bind(key)
        .bind(request_hash)
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, endpoint = %endpoint, "failed inserting idempotency key");
            ApplicationError::Persistence("failed recording idempotency key".to_owned())
        })?;

        if inserted.is_some() {
            return Ok(IdempotencyBeginOutcome::Acquired);
        }

        self.resolve_existing_entry(endpoint, key, request_hash)
            .await
    }

    async fn complete_request(
        &self,
        endpoint: &str,
        key: &str,
        status_code: u16,
        response_body: &Value,
    ) -> Result<(), ApplicationError> {
        sqlx::query(
            r"
            UPDATE ingestion_requests
            SET status = 'completed',
                response_status = $3,
                response_body = $4,
                updated_at = NOW()
            WHERE endpoint = $1 AND idempotency_key = $2
            ",
        )
        .bind(endpoint)
        .bind(key)
        .bind(i32::from(status_code))
        .bind(response_body)
        .execute(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, endpoint = %endpoint, "failed completing idempotency record");
            ApplicationError::Persistence("failed persisting idempotency outcome".to_owned())
        })?;

        Ok(())
    }

    async fn fail_request(&self, endpoint: &str, key: &str) -> Result<(), ApplicationError> {
        sqlx::query(
            r"
            UPDATE ingestion_requests
            SET status = 'failed',
                updated_at = NOW()
            WHERE endpoint = $1 AND idempotency_key = $2 AND status = 'in_progress'
            ",
        )
        .bind(endpoint)
        .bind(key)
        .execute(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, endpoint = %endpoint, "failed marking idempotency record failed");
            ApplicationError::Persistence("failed updating idempotency state".to_owned())
        })?;

        Ok(())
    }
}
