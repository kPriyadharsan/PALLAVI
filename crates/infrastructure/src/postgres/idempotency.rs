use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sallavi_application::{
    ApplicationError, IdempotencyBeginOutcome, IdempotencyCompletion, IdempotencyLease,
    IdempotencyStore,
};
use serde_json::Value;
use sqlx::{PgPool, Postgres, Row, Transaction};

/// Crash-safe, lease-fenced PostgreSQL request idempotency store.
#[derive(Clone)]
pub struct PgIdempotencyStore {
    pool: PgPool,
}

impl PgIdempotencyStore {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }

    async fn resolve_existing_locked(
        &self,
        tx: &mut Transaction<'_, Postgres>,
        endpoint: &str,
        key: &str,
        request_hash: &str,
        owner_id: &str,
        lease_secs: f64,
    ) -> Result<IdempotencyBeginOutcome, ApplicationError> {
        let existing = sqlx::query(
            r"
            SELECT request_hash, status, response_status, response_body, lease_expires_at
            FROM ingestion_requests
            WHERE endpoint = $1 AND idempotency_key = $2
            FOR UPDATE
            ",
        )
        .bind(endpoint)
        .bind(key)
        .fetch_optional(&mut **tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, endpoint = %endpoint, "failed locking idempotency record");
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
        let lease_expires_at: Option<DateTime<Utc>> =
            row.try_get("lease_expires_at").map_err(|err| {
                ApplicationError::Persistence(format!("invalid lease_expires_at column: {err}"))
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
            "in_progress" if lease_expires_at.is_some_and(|ts| ts > Utc::now()) => {
                Err(ApplicationError::IdempotencyConflict(
                    "request with this Idempotency-Key is currently in progress".to_owned(),
                ))
            }
            "in_progress" | "failed" => {
                let reclaimed = sqlx::query(
                    r"
                    UPDATE ingestion_requests
                    SET status = 'in_progress',
                        owner_id = $3,
                        fencing_token = fencing_token + 1,
                        lease_expires_at = NOW() + make_interval(secs => $4),
                        updated_at = NOW()
                    WHERE endpoint = $1 AND idempotency_key = $2
                    RETURNING fencing_token
                    ",
                )
                .bind(endpoint)
                .bind(key)
                .bind(owner_id)
                .bind(lease_secs)
                .fetch_one(&mut **tx)
                .await
                .map_err(|err| {
                    tracing::error!(error = %err, endpoint = %endpoint, "failed recovering idempotency lease");
                    ApplicationError::Persistence("failed recovering idempotency lease".to_owned())
                })?;

                let fencing_token: i64 = reclaimed.try_get("fencing_token").map_err(|err| {
                    ApplicationError::Persistence(format!("invalid fencing_token column: {err}"))
                })?;

                Ok(IdempotencyBeginOutcome::Acquired(IdempotencyLease {
                    endpoint: endpoint.to_owned(),
                    key: key.to_owned(),
                    owner_id: owner_id.to_owned(),
                    fencing_token,
                }))
            }
            other => Err(ApplicationError::Persistence(format!(
                "unexpected idempotency status '{other}'"
            ))),
        }
    }
}

/// Completes a fenced idempotency record inside the SAME database transaction as memory + outbox writes.
pub(crate) async fn complete_idempotency_tx(
    tx: &mut Transaction<'_, Postgres>,
    completion: &IdempotencyCompletion,
) -> Result<(), ApplicationError> {
    let result = sqlx::query(
        r"
        UPDATE ingestion_requests
        SET status = 'completed',
            response_status = $5,
            response_body = $6,
            owner_id = NULL,
            lease_expires_at = NULL,
            updated_at = NOW()
        WHERE endpoint = $1
          AND idempotency_key = $2
          AND status = 'in_progress'
          AND owner_id = $3
          AND fencing_token = $4
          AND lease_expires_at IS NOT NULL
          AND lease_expires_at > NOW()
        ",
    )
    .bind(&completion.lease.endpoint)
    .bind(&completion.lease.key)
    .bind(&completion.lease.owner_id)
    .bind(completion.lease.fencing_token)
    .bind(i32::from(completion.status_code))
    .bind(&completion.response_body)
    .execute(&mut **tx)
    .await
    .map_err(|err| {
        tracing::error!(
            error = %err,
            endpoint = %completion.lease.endpoint,
            "failed completing fenced idempotency record"
        );
        ApplicationError::Persistence("failed persisting idempotency outcome".to_owned())
    })?;

    if result.rows_affected() != 1 {
        return Err(ApplicationError::IdempotencyConflict(
            "idempotency lease expired or was fenced by a newer request".to_owned(),
        ));
    }

    Ok(())
}

#[async_trait]
impl IdempotencyStore for PgIdempotencyStore {
    async fn begin_request(
        &self,
        endpoint: &str,
        key: &str,
        request_hash: &str,
        owner_id: &str,
        lease_duration: Duration,
    ) -> Result<IdempotencyBeginOutcome, ApplicationError> {
        let lease_secs = lease_duration.as_secs_f64().max(1.0);
        let mut tx = self.pool.begin().await.map_err(|err| {
            tracing::error!(error = %err, endpoint = %endpoint, "failed starting idempotency tx");
            ApplicationError::Persistence("failed starting database transaction".to_owned())
        })?;

        sqlx::query(
            "DELETE FROM ingestion_requests WHERE endpoint = $1 AND idempotency_key = $2 AND expires_at <= NOW()",
        )
        .bind(endpoint)
        .bind(key)
        .execute(&mut *tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, endpoint = %endpoint, "failed pruning expired idempotency record");
            ApplicationError::Persistence("failed checking idempotency state".to_owned())
        })?;

        let inserted = sqlx::query(
            r"
            INSERT INTO ingestion_requests (
                endpoint,
                idempotency_key,
                request_hash,
                status,
                owner_id,
                fencing_token,
                lease_expires_at
            )
            VALUES ($1, $2, $3, 'in_progress', $4, 1, NOW() + make_interval(secs => $5))
            ON CONFLICT (endpoint, idempotency_key) DO NOTHING
            RETURNING fencing_token
            ",
        )
        .bind(endpoint)
        .bind(key)
        .bind(request_hash)
        .bind(owner_id)
        .bind(lease_secs)
        .fetch_optional(&mut *tx)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, endpoint = %endpoint, "failed inserting idempotency key");
            ApplicationError::Persistence("failed recording idempotency key".to_owned())
        })?;

        if let Some(row) = inserted {
            let fencing_token: i64 = row.try_get("fencing_token").map_err(|err| {
                ApplicationError::Persistence(format!("invalid fencing_token column: {err}"))
            })?;
            tx.commit().await.map_err(|err| {
                tracing::error!(error = %err, endpoint = %endpoint, "failed committing idempotency lock");
                ApplicationError::Persistence("failed committing idempotency lock".to_owned())
            })?;
            return Ok(IdempotencyBeginOutcome::Acquired(IdempotencyLease {
                endpoint: endpoint.to_owned(),
                key: key.to_owned(),
                owner_id: owner_id.to_owned(),
                fencing_token,
            }));
        }

        let outcome = self
            .resolve_existing_locked(&mut tx, endpoint, key, request_hash, owner_id, lease_secs)
            .await?;

        tx.commit().await.map_err(|err| {
            tracing::error!(error = %err, endpoint = %endpoint, "failed committing idempotency resolution");
            ApplicationError::Persistence("failed committing idempotency state".to_owned())
        })?;

        Ok(outcome)
    }

    async fn fail_request(&self, lease: &IdempotencyLease) -> Result<(), ApplicationError> {
        sqlx::query(
            r"
            UPDATE ingestion_requests
            SET status = 'failed',
                owner_id = NULL,
                lease_expires_at = NULL,
                updated_at = NOW()
            WHERE endpoint = $1
              AND idempotency_key = $2
              AND status = 'in_progress'
              AND owner_id = $3
              AND fencing_token = $4
            ",
        )
        .bind(&lease.endpoint)
        .bind(&lease.key)
        .bind(&lease.owner_id)
        .bind(lease.fencing_token)
        .execute(&self.pool)
        .await
        .map_err(|err| {
            tracing::error!(error = %err, endpoint = %lease.endpoint, "failed releasing idempotency lease");
            ApplicationError::Persistence("failed updating idempotency state".to_owned())
        })?;

        Ok(())
    }
}
