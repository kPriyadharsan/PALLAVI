use std::str::FromStr;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use pallavi_application::{
    AgentRunClaimed, AgentRuntimeRepository, ApplicationError, CancelRunOutcome,
    CompleteRunCommand, CompleteRunResult, CreateAgentSessionCommand, CreateQueuedRunCommand,
    FinalizeRunFailureCommand, FinalizeRunResult, IdempotencyCompletion, NewAgentRunCheckpoint,
    NewAgentRunEvent, PendingRunIdempotency, QueuedRunCreated, ResumeRunOutcome,
};
use pallavi_domain::{
    AgentDefinition, AgentDefinitionId, AgentMessage, AgentMessageId, AgentMessageRole, AgentRun,
    AgentRunCheckpoint, AgentRunCheckpointId, AgentRunEvent, AgentRunEventId, AgentRunEventType,
    AgentRunId, AgentRunStatus, AgentSession, AgentSessionId, AgentSessionStatus, AgentStatus,
    DomainError, ExecutionPhase, PrincipalId,
};
use serde_json::{Value, json};
use sqlx::postgres::PgRow;
use sqlx::{PgPool, Postgres, Row, Transaction};
use uuid::Uuid;

use crate::postgres::idempotency::complete_idempotency_tx;

/// PostgreSQL persistence store for independent agent sessions, sequential runs, messages, events, and checkpoints.
#[derive(Clone)]
pub struct PgAgentRuntimeStore {
    pool: PgPool,
}

impl PgAgentRuntimeStore {
    #[must_use]
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

#[async_trait]
impl AgentRuntimeRepository for PgAgentRuntimeStore {
    async fn get_agent_definition_by_key(
        &self,
        agent_key: &str,
    ) -> Result<Option<AgentDefinition>, ApplicationError> {
        let row = sqlx::query(
            r"
            SELECT id, agent_key, display_name, status, config_version, created_at, updated_at
            FROM agent_definitions
            WHERE agent_key = $1 AND status = 'active'
            ",
        )
        .bind(agent_key)
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| persist_err("query agent_definitions", &err))?;

        row.as_ref().map(row_to_definition).transpose()
    }

    async fn list_active_agents(&self) -> Result<Vec<AgentDefinition>, ApplicationError> {
        let rows = sqlx::query(
            r"
            SELECT id, agent_key, display_name, status, config_version, created_at, updated_at
            FROM agent_definitions
            WHERE status = 'active'
            ORDER BY agent_key ASC
            ",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(|err| persist_err("list active agent_definitions", &err))?;

        rows.iter().map(row_to_definition).collect()
    }

    async fn create_session(
        &self,
        cmd: CreateAgentSessionCommand,
    ) -> Result<AgentSession, ApplicationError> {
        let session_id = Uuid::new_v4();
        let row = sqlx::query(
            r"
            INSERT INTO agent_sessions (id, principal_id, agent_definition_id, title, status, next_message_sequence)
            VALUES ($1, $2, $3, $4, 'active', 1)
            RETURNING id, principal_id, agent_definition_id, title, status, next_message_sequence,
                      created_at, updated_at, last_activity_at
            ",
        )
        .bind(session_id)
        .bind(cmd.principal_id.0)
        .bind(cmd.agent_definition_id.0)
        .bind(cmd.title)
        .fetch_one(&self.pool)
        .await
        .map_err(|err| persist_err("insert agent_session", &err))?;

        row_to_session(&row)
    }

    async fn list_sessions_for_principal(
        &self,
        principal_id: PrincipalId,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<AgentSession>, ApplicationError> {
        let rows = sqlx::query(
            r"
            SELECT id, principal_id, agent_definition_id, title, status, next_message_sequence,
                   created_at, updated_at, last_activity_at
            FROM agent_sessions
            WHERE principal_id = $1
            ORDER BY last_activity_at DESC, id DESC
            LIMIT $2 OFFSET $3
            ",
        )
        .bind(principal_id.0)
        .bind(i64::from(limit))
        .bind(i64::from(offset))
        .fetch_all(&self.pool)
        .await
        .map_err(|err| persist_err("list agent_sessions", &err))?;

        rows.iter().map(row_to_session).collect()
    }

    async fn get_session(
        &self,
        session_id: AgentSessionId,
    ) -> Result<Option<AgentSession>, ApplicationError> {
        let row = sqlx::query(
            r"
            SELECT id, principal_id, agent_definition_id, title, status, next_message_sequence,
                   created_at, updated_at, last_activity_at
            FROM agent_sessions
            WHERE id = $1
            ",
        )
        .bind(session_id.0)
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| persist_err("get agent_session", &err))?;

        row.as_ref().map(row_to_session).transpose()
    }

    async fn list_session_messages(
        &self,
        session_id: AgentSessionId,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<AgentMessage>, ApplicationError> {
        let rows = sqlx::query(
            r"
            SELECT id, session_id, run_id, attempt_number, role, content, message_sequence,
                   provider, model, input_tokens, output_tokens, finish_reason, created_at
            FROM agent_messages
            WHERE session_id = $1
            ORDER BY message_sequence ASC
            LIMIT $2 OFFSET $3
            ",
        )
        .bind(session_id.0)
        .bind(i64::from(limit))
        .bind(i64::from(offset))
        .fetch_all(&self.pool)
        .await
        .map_err(|err| persist_err("list agent_messages", &err))?;

        rows.iter().map(row_to_message).collect()
    }

    async fn list_recent_session_messages(
        &self,
        session_id: AgentSessionId,
        limit: u32,
    ) -> Result<Vec<AgentMessage>, ApplicationError> {
        let rows = sqlx::query(
            r"
            SELECT id, session_id, run_id, attempt_number, role, content, message_sequence,
                   provider, model, input_tokens, output_tokens, finish_reason, created_at
            FROM (
                SELECT id, session_id, run_id, attempt_number, role, content, message_sequence,
                       provider, model, input_tokens, output_tokens, finish_reason, created_at
                FROM agent_messages
                WHERE session_id = $1
                ORDER BY message_sequence DESC
                LIMIT $2
            ) recent
            ORDER BY message_sequence ASC
            ",
        )
        .bind(session_id.0)
        .bind(i64::from(limit))
        .fetch_all(&self.pool)
        .await
        .map_err(|err| persist_err("list recent agent_messages", &err))?;

        rows.iter().map(row_to_message).collect()
    }

    async fn create_queued_run(
        &self,
        cmd: CreateQueuedRunCommand,
        idempotency: Option<PendingRunIdempotency>,
    ) -> Result<QueuedRunCreated, ApplicationError> {
        let mut tx = begin_tx(&self.pool).await?;
        let session = lock_session_for_run(&mut tx, cmd.session_id).await?;
        ensure_no_active_run_in_session(&mut tx, cmd.session_id).await?;

        let run_id = AgentRunId(Uuid::new_v4());
        let run = insert_queued_run_tx(&mut tx, run_id, &cmd).await?;
        let user_message =
            insert_user_message_tx(&mut tx, &cmd, run_id, session.next_message_sequence).await?;
        let queued_event = insert_event_tx(
            &mut tx,
            run_id,
            1,
            AgentRunEventType::RunQueued,
            json!({
                "run_id": run_id.0,
                "session_id": cmd.session_id.0,
                "user_message_id": user_message.id.0,
                "message_sequence": user_message.message_sequence,
                "attempt_number": 1,
            }),
        )
        .await?;
        let checkpoint = insert_checkpoint_tx(
            &mut tx,
            run_id,
            &NewAgentRunCheckpoint {
                attempt_number: 1,
                checkpoint_version: 1,
                execution_phase: ExecutionPhase::InputPersisted,
                message_cursor: user_message.message_sequence,
                state_snapshot: json!({
                    "user_message_id": user_message.id.0,
                    "provider": run.provider,
                    "model": run.model,
                }),
            },
            queued_event.sequence_number,
        )
        .await?;

        if let Some(pending) = idempotency {
            let response_body = (pending.format_body)(&run, &user_message)?;
            complete_idempotency_tx(
                &mut tx,
                &IdempotencyCompletion {
                    lease: pending.lease,
                    status_code: pending.status_code,
                    response_body,
                },
            )
            .await?;
        }

        commit_tx(tx).await?;
        Ok(QueuedRunCreated {
            run,
            user_message,
            queued_event,
            checkpoint,
        })
    }

    async fn claim_queued_run(
        &self,
        run_id: AgentRunId,
        worker_instance_id: &str,
    ) -> Result<Option<AgentRunClaimed>, ApplicationError> {
        let mut tx = begin_tx(&self.pool).await?;
        let Some(existing) = lock_run_tx(&mut tx, run_id).await? else {
            commit_tx(tx).await?;
            return Ok(None);
        };
        if existing.status != AgentRunStatus::Queued {
            commit_tx(tx).await?;
            return Ok(None);
        }

        let seq = existing.next_event_sequence;
        let updated_row = sqlx::query(
            r"
            UPDATE agent_runs
            SET status = 'running',
                worker_instance_id = $2,
                last_heartbeat_at = NOW(),
                started_at = COALESCE(started_at, NOW()),
                next_event_sequence = next_event_sequence + 1,
                updated_at = NOW()
            WHERE id = $1
            RETURNING id, session_id, requesting_principal_id, agent_definition_id, status,
                      provider, model, attempt_number, worker_instance_id, next_event_sequence,
                      last_heartbeat_at, started_at, completed_at, failure_code, failure_message,
                      created_at, updated_at
            ",
        )
        .bind(run_id.0)
        .bind(worker_instance_id)
        .fetch_one(&mut *tx)
        .await
        .map_err(|err| persist_err("claim queued agent_run", &err))?;

        let run = row_to_run(&updated_row)?;
        let started_event = insert_event_tx(
            &mut tx,
            run_id,
            seq,
            AgentRunEventType::RunStarted,
            json!({
                "run_id": run_id.0,
                "session_id": run.session_id.0,
                "attempt_number": run.attempt_number,
                "worker_instance_id": worker_instance_id,
            }),
        )
        .await?;

        commit_tx(tx).await?;
        Ok(Some(AgentRunClaimed { run, started_event }))
    }

    async fn append_run_events(
        &self,
        run_id: AgentRunId,
        events: &[NewAgentRunEvent],
        checkpoint: Option<&NewAgentRunCheckpoint>,
        touch_heartbeat: bool,
    ) -> Result<Vec<AgentRunEvent>, ApplicationError> {
        if events.is_empty() && checkpoint.is_none() && !touch_heartbeat {
            return Ok(Vec::new());
        }
        let mut tx = begin_tx(&self.pool).await?;
        let Some(run) = lock_run_tx(&mut tx, run_id).await? else {
            return Err(DomainError::NotFound {
                entity: "agent_run",
                id: run_id.to_string(),
            }
            .into());
        };

        let count_i64 = i64::try_from(events.len()).unwrap_or(0);
        if count_i64 > 0 || touch_heartbeat {
            sqlx::query(
                r"
                UPDATE agent_runs
                SET next_event_sequence = next_event_sequence + $2,
                    last_heartbeat_at = CASE WHEN $3 THEN NOW() ELSE last_heartbeat_at END,
                    updated_at = NOW()
                WHERE id = $1
                ",
            )
            .bind(run_id.0)
            .bind(count_i64)
            .bind(touch_heartbeat)
            .execute(&mut *tx)
            .await
            .map_err(|err| persist_err("reserve agent_run event sequence", &err))?;
        }

        let start_seq = run.next_event_sequence;
        let mut emitted = Vec::with_capacity(events.len());
        for (idx, ev) in events.iter().enumerate() {
            let seq = start_seq + i64::try_from(idx).unwrap_or(0);
            emitted.push(
                insert_event_tx(&mut tx, run_id, seq, ev.event_type, ev.payload.clone()).await?,
            );
        }

        let last_seq = emitted
            .last()
            .map_or_else(|| (start_seq - 1).max(0), |e| e.sequence_number);
        if let Some(cp) = checkpoint {
            let _ = insert_checkpoint_tx(&mut tx, run_id, cp, last_seq).await?;
        }

        commit_tx(tx).await?;
        Ok(emitted)
    }

    async fn touch_run_heartbeat(
        &self,
        run_id: AgentRunId,
        worker_instance_id: &str,
    ) -> Result<(), ApplicationError> {
        sqlx::query(
            r"
            UPDATE agent_runs
            SET last_heartbeat_at = NOW(), updated_at = NOW()
            WHERE id = $1 AND status = 'running' AND worker_instance_id = $2
            ",
        )
        .bind(run_id.0)
        .bind(worker_instance_id)
        .execute(&self.pool)
        .await
        .map_err(|err| persist_err("touch agent_run heartbeat", &err))?;

        Ok(())
    }

    async fn get_assistant_message_for_run(
        &self,
        run_id: AgentRunId,
    ) -> Result<Option<AgentMessage>, ApplicationError> {
        let row = sqlx::query(
            r"
            SELECT id, session_id, run_id, attempt_number, role, content, message_sequence,
                   provider, model, input_tokens, output_tokens, finish_reason, created_at
            FROM agent_messages
            WHERE run_id = $1 AND role = 'assistant'
            LIMIT 1
            ",
        )
        .bind(run_id.0)
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| persist_err("get assistant message for run", &err))?;

        row.as_ref().map(row_to_message).transpose()
    }

    async fn complete_run_with_assistant_message(
        &self,
        cmd: CompleteRunCommand,
    ) -> Result<CompleteRunResult, ApplicationError> {
        let mut tx = begin_tx(&self.pool).await?;
        let Some(existing_run) = lock_run_tx(&mut tx, cmd.run_id).await? else {
            return Err(DomainError::NotFound {
                entity: "agent_run",
                id: cmd.run_id.to_string(),
            }
            .into());
        };
        if existing_run.status != AgentRunStatus::Running {
            return Err(DomainError::Conflict(format!(
                "run {} is '{}' and cannot accept assistant completion",
                cmd.run_id,
                existing_run.status.as_str()
            ))
            .into());
        }

        let session = lock_session_raw(&mut tx, cmd.session_id).await?;
        let assistant_message =
            insert_assistant_message_tx(&mut tx, &cmd, session.next_message_sequence).await?;
        let base_seq = existing_run.next_event_sequence;
        let run = mark_run_completed_tx(&mut tx, cmd.run_id).await?;

        let msg_ev = insert_event_tx(
            &mut tx,
            cmd.run_id,
            base_seq,
            AgentRunEventType::MessageCompleted,
            json!({
                "run_id": cmd.run_id.0,
                "assistant_message_id": assistant_message.id.0,
                "message_sequence": assistant_message.message_sequence,
                "finish_reason": cmd.finish_reason,
                "usage": cmd.usage,
            }),
        )
        .await?;
        let done_ev = insert_event_tx(
            &mut tx,
            cmd.run_id,
            base_seq + 1,
            AgentRunEventType::RunCompleted,
            json!({
                "run_id": cmd.run_id.0,
                "session_id": cmd.session_id.0,
                "assistant_message_id": assistant_message.id.0,
            }),
        )
        .await?;
        let checkpoint = insert_checkpoint_tx(
            &mut tx,
            cmd.run_id,
            &NewAgentRunCheckpoint {
                attempt_number: cmd.attempt_number,
                checkpoint_version: 1,
                execution_phase: ExecutionPhase::RunCompleted,
                message_cursor: assistant_message.message_sequence,
                state_snapshot: json!({
                    "assistant_message_id": assistant_message.id.0,
                    "finish_reason": cmd.finish_reason,
                }),
            },
            done_ev.sequence_number,
        )
        .await?;

        commit_tx(tx).await?;
        Ok(CompleteRunResult {
            run,
            assistant_message,
            emitted_events: vec![msg_ev, done_ev],
            checkpoint,
        })
    }

    async fn finalize_run_terminal_status(
        &self,
        cmd: FinalizeRunFailureCommand,
    ) -> Result<FinalizeRunResult, ApplicationError> {
        let mut tx = begin_tx(&self.pool).await?;
        let Some(existing) = lock_run_tx(&mut tx, cmd.run_id).await? else {
            return Err(DomainError::NotFound {
                entity: "agent_run",
                id: cmd.run_id.to_string(),
            }
            .into());
        };
        if existing.status.is_terminal() {
            commit_tx(tx).await?;
            return Ok(FinalizeRunResult {
                run: existing,
                event: None,
            });
        }
        let _ = existing.status.transition_to(cmd.target_status)?;
        let seq = existing.next_event_sequence;
        let updated_row = sqlx::query(
            r"
            UPDATE agent_runs
            SET status = $2,
                failure_code = $3,
                failure_message = $4,
                completed_at = NOW(),
                next_event_sequence = next_event_sequence + 1,
                updated_at = NOW()
            WHERE id = $1
            RETURNING id, session_id, requesting_principal_id, agent_definition_id, status,
                      provider, model, attempt_number, worker_instance_id, next_event_sequence,
                      last_heartbeat_at, started_at, completed_at, failure_code, failure_message,
                      created_at, updated_at
            ",
        )
        .bind(cmd.run_id.0)
        .bind(cmd.target_status.as_str())
        .bind(cmd.failure_code)
        .bind(cmd.failure_message)
        .fetch_one(&mut *tx)
        .await
        .map_err(|err| persist_err("finalize agent_run terminal status", &err))?;

        let run = row_to_run(&updated_row)?;
        let event = insert_event_tx(&mut tx, cmd.run_id, seq, cmd.event_type, cmd.payload).await?;
        let _ = insert_checkpoint_tx(
            &mut tx,
            cmd.run_id,
            &NewAgentRunCheckpoint {
                attempt_number: run.attempt_number,
                checkpoint_version: 1,
                execution_phase: cmd.execution_phase,
                message_cursor: cmd.message_cursor,
                state_snapshot: json!({
                    "status": run.status.as_str(),
                    "failure_code": run.failure_code,
                }),
            },
            event.sequence_number,
        )
        .await?;

        commit_tx(tx).await?;
        Ok(FinalizeRunResult {
            run,
            event: Some(event),
        })
    }

    async fn request_run_cancellation(
        &self,
        run_id: AgentRunId,
        reason: Option<&str>,
    ) -> Result<CancelRunOutcome, ApplicationError> {
        let mut tx = begin_tx(&self.pool).await?;
        let Some(existing) = lock_run_tx(&mut tx, run_id).await? else {
            return Err(DomainError::NotFound {
                entity: "agent_run",
                id: run_id.to_string(),
            }
            .into());
        };
        if existing.status.is_terminal() {
            commit_tx(tx).await?;
            return Ok(CancelRunOutcome {
                run: existing,
                cancelled_event: None,
                already_terminal: true,
            });
        }
        let _ = existing.status.transition_to(AgentRunStatus::Cancelled)?;
        let seq = existing.next_event_sequence;
        let clean_reason = reason.map(str::trim).filter(|s| !s.is_empty());

        let updated_row = sqlx::query(
            r"
            UPDATE agent_runs
            SET status = 'cancelled',
                failure_code = COALESCE(failure_code, 'cancelled_by_caller'),
                failure_message = COALESCE($2, failure_message),
                completed_at = NOW(),
                next_event_sequence = next_event_sequence + 1,
                updated_at = NOW()
            WHERE id = $1
            RETURNING id, session_id, requesting_principal_id, agent_definition_id, status,
                      provider, model, attempt_number, worker_instance_id, next_event_sequence,
                      last_heartbeat_at, started_at, completed_at, failure_code, failure_message,
                      created_at, updated_at
            ",
        )
        .bind(run_id.0)
        .bind(clean_reason)
        .fetch_one(&mut *tx)
        .await
        .map_err(|err| persist_err("cancel agent_run", &err))?;

        let run = row_to_run(&updated_row)?;
        let cancelled_event = insert_event_tx(
            &mut tx,
            run_id,
            seq,
            AgentRunEventType::RunCancelled,
            json!({
                "run_id": run_id.0,
                "reason": clean_reason,
            }),
        )
        .await?;
        let msg_cursor = current_session_msg_cursor(&mut tx, run.session_id).await?;
        let _ = insert_checkpoint_tx(
            &mut tx,
            run_id,
            &NewAgentRunCheckpoint {
                attempt_number: run.attempt_number,
                checkpoint_version: 1,
                execution_phase: ExecutionPhase::RunCancelled,
                message_cursor: msg_cursor,
                state_snapshot: json!({"reason": clean_reason}),
            },
            cancelled_event.sequence_number,
        )
        .await?;

        commit_tx(tx).await?;
        Ok(CancelRunOutcome {
            run,
            cancelled_event: Some(cancelled_event),
            already_terminal: false,
        })
    }

    async fn prepare_run_resume(
        &self,
        run_id: AgentRunId,
        reason: Option<&str>,
    ) -> Result<ResumeRunOutcome, ApplicationError> {
        let mut tx = begin_tx(&self.pool).await?;
        let Some(existing) = lock_run_tx(&mut tx, run_id).await? else {
            return Err(DomainError::NotFound {
                entity: "agent_run",
                id: run_id.to_string(),
            }
            .into());
        };
        let _ = existing.status.transition_to(AgentRunStatus::Queued)?;
        let _ = lock_session_raw(&mut tx, existing.session_id).await?;
        ensure_no_other_active_run(&mut tx, existing.session_id, existing.id).await?;

        let seq = existing.next_event_sequence;
        let updated_row = sqlx::query(
            r"
            UPDATE agent_runs
            SET status = 'queued',
                attempt_number = attempt_number + 1,
                worker_instance_id = NULL,
                last_heartbeat_at = NULL,
                completed_at = NULL,
                failure_code = NULL,
                failure_message = NULL,
                next_event_sequence = next_event_sequence + 1,
                updated_at = NOW()
            WHERE id = $1
            RETURNING id, session_id, requesting_principal_id, agent_definition_id, status,
                      provider, model, attempt_number, worker_instance_id, next_event_sequence,
                      last_heartbeat_at, started_at, completed_at, failure_code, failure_message,
                      created_at, updated_at
            ",
        )
        .bind(run_id.0)
        .fetch_one(&mut *tx)
        .await
        .map_err(|err| {
            if is_unique_violation(&err) {
                ApplicationError::Domain(DomainError::Conflict(
                    "session already has another active run".to_owned(),
                ))
            } else {
                persist_err("prepare resume agent_run", &err)
            }
        })?;

        let run = row_to_run(&updated_row)?;
        let resumed_event = insert_event_tx(
            &mut tx,
            run_id,
            seq,
            AgentRunEventType::RunResumed,
            json!({
                "run_id": run_id.0,
                "attempt_number": run.attempt_number,
                "reason": reason.map(str::trim).filter(|s| !s.is_empty()),
            }),
        )
        .await?;
        let msg_cursor = current_session_msg_cursor(&mut tx, run.session_id).await?;
        let _ = insert_checkpoint_tx(
            &mut tx,
            run_id,
            &NewAgentRunCheckpoint {
                attempt_number: run.attempt_number,
                checkpoint_version: 1,
                execution_phase: ExecutionPhase::RunCreated,
                message_cursor: msg_cursor,
                state_snapshot: json!({"resumed": true, "attempt_number": run.attempt_number}),
            },
            resumed_event.sequence_number,
        )
        .await?;

        commit_tx(tx).await?;
        Ok(ResumeRunOutcome { run, resumed_event })
    }

    async fn mark_stale_running_runs_interrupted(
        &self,
        stale_before: DateTime<Utc>,
        current_worker_id: &str,
    ) -> Result<Vec<(AgentRun, AgentRunEvent)>, ApplicationError> {
        let mut tx = begin_tx(&self.pool).await?;
        let stale_rows = sqlx::query(
            r"
            SELECT id, next_event_sequence, attempt_number, session_id
            FROM agent_runs
            WHERE status = 'running'
              AND worker_instance_id IS DISTINCT FROM $2
              AND (last_heartbeat_at IS NULL OR last_heartbeat_at < $1)
            FOR UPDATE SKIP LOCKED
            ",
        )
        .bind(stale_before)
        .bind(current_worker_id)
        .fetch_all(&mut *tx)
        .await
        .map_err(|err| persist_err("query stale running agent_runs", &err))?;

        let mut results = Vec::with_capacity(stale_rows.len());
        for stale in stale_rows {
            let id: Uuid = stale
                .try_get("id")
                .map_err(|e| ApplicationError::Persistence(e.to_string()))?;
            let seq: i64 = stale
                .try_get("next_event_sequence")
                .map_err(|e| ApplicationError::Persistence(e.to_string()))?;
            let attempt_number: i32 = stale
                .try_get("attempt_number")
                .map_err(|e| ApplicationError::Persistence(e.to_string()))?;
            let session_uuid: Uuid = stale
                .try_get("session_id")
                .map_err(|e| ApplicationError::Persistence(e.to_string()))?;

            let updated_row = sqlx::query(
                r"
                UPDATE agent_runs
                SET status = 'interrupted',
                    failure_code = 'worker_heartbeat_stale',
                    failure_message = 'agent run lost worker heartbeat or API process restarted',
                    completed_at = NOW(),
                    next_event_sequence = next_event_sequence + 1,
                    updated_at = NOW()
                WHERE id = $1
                RETURNING id, session_id, requesting_principal_id, agent_definition_id, status,
                          provider, model, attempt_number, worker_instance_id, next_event_sequence,
                          last_heartbeat_at, started_at, completed_at, failure_code, failure_message,
                          created_at, updated_at
                ",
            )
            .bind(id)
            .fetch_one(&mut *tx)
            .await
            .map_err(|err| persist_err("mark stale run interrupted", &err))?;

            let run = row_to_run(&updated_row)?;
            let ev = insert_event_tx(
                &mut tx,
                run.id,
                seq,
                AgentRunEventType::RunInterrupted,
                json!({
                    "run_id": run.id.0,
                    "attempt_number": attempt_number,
                    "reason": "worker_heartbeat_stale",
                }),
            )
            .await?;
            let msg_cursor =
                current_session_msg_cursor(&mut tx, AgentSessionId(session_uuid)).await?;
            let _ = insert_checkpoint_tx(
                &mut tx,
                run.id,
                &NewAgentRunCheckpoint {
                    attempt_number,
                    checkpoint_version: 1,
                    execution_phase: ExecutionPhase::RunInterrupted,
                    message_cursor: msg_cursor,
                    state_snapshot: json!({"recovery": "startup_stale_sweep"}),
                },
                ev.sequence_number,
            )
            .await?;
            results.push((run, ev));
        }

        commit_tx(tx).await?;
        Ok(results)
    }

    async fn list_queued_run_ids(&self) -> Result<Vec<AgentRunId>, ApplicationError> {
        let rows = sqlx::query(
            r"
            SELECT id
            FROM agent_runs
            WHERE status = 'queued'
            ORDER BY created_at ASC, id ASC
            ",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(|err| persist_err("list queued agent_runs", &err))?;

        let mut ids = Vec::with_capacity(rows.len());
        for row in rows {
            let raw: Uuid = row
                .try_get("id")
                .map_err(|e| ApplicationError::Persistence(e.to_string()))?;
            ids.push(AgentRunId(raw));
        }
        Ok(ids)
    }

    async fn get_run(&self, run_id: AgentRunId) -> Result<Option<AgentRun>, ApplicationError> {
        let row = sqlx::query(
            r"
            SELECT id, session_id, requesting_principal_id, agent_definition_id, status,
                   provider, model, attempt_number, worker_instance_id, next_event_sequence,
                   last_heartbeat_at, started_at, completed_at, failure_code, failure_message,
                   created_at, updated_at
            FROM agent_runs
            WHERE id = $1
            ",
        )
        .bind(run_id.0)
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| persist_err("get agent_run", &err))?;

        row.as_ref().map(row_to_run).transpose()
    }

    async fn list_run_events_after(
        &self,
        run_id: AgentRunId,
        after_sequence: i64,
        limit: u32,
    ) -> Result<Vec<AgentRunEvent>, ApplicationError> {
        let rows = sqlx::query(
            r"
            SELECT id, run_id, sequence_number, event_type, payload, created_at
            FROM agent_run_events
            WHERE run_id = $1 AND sequence_number > $2
            ORDER BY sequence_number ASC
            LIMIT $3
            ",
        )
        .bind(run_id.0)
        .bind(after_sequence)
        .bind(i64::from(limit))
        .fetch_all(&self.pool)
        .await
        .map_err(|err| persist_err("list agent_run_events", &err))?;

        rows.iter().map(row_to_event).collect()
    }

    async fn get_latest_checkpoint(
        &self,
        run_id: AgentRunId,
    ) -> Result<Option<AgentRunCheckpoint>, ApplicationError> {
        let row = sqlx::query(
            r"
            SELECT id, run_id, attempt_number, checkpoint_version, execution_phase,
                   last_event_sequence, message_cursor, state_snapshot, created_at
            FROM agent_run_checkpoints
            WHERE run_id = $1
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            ",
        )
        .bind(run_id.0)
        .fetch_optional(&self.pool)
        .await
        .map_err(|err| persist_err("get latest agent_run_checkpoint", &err))?;

        row.as_ref().map(row_to_checkpoint).transpose()
    }
}

async fn begin_tx(pool: &PgPool) -> Result<Transaction<'_, Postgres>, ApplicationError> {
    pool.begin()
        .await
        .map_err(|err| persist_err("begin database transaction", &err))
}

async fn commit_tx(tx: Transaction<'_, Postgres>) -> Result<(), ApplicationError> {
    tx.commit()
        .await
        .map_err(|err| persist_err("commit database transaction", &err))
}

async fn lock_session_raw(
    tx: &mut Transaction<'_, Postgres>,
    session_id: AgentSessionId,
) -> Result<AgentSession, ApplicationError> {
    let row = sqlx::query(
        r"
        SELECT id, principal_id, agent_definition_id, title, status, next_message_sequence,
               created_at, updated_at, last_activity_at
        FROM agent_sessions
        WHERE id = $1
        FOR UPDATE
        ",
    )
    .bind(session_id.0)
    .fetch_optional(&mut **tx)
    .await
    .map_err(|err| persist_err("lock agent_session", &err))?;

    let Some(row) = row else {
        return Err(DomainError::NotFound {
            entity: "agent_session",
            id: session_id.to_string(),
        }
        .into());
    };
    row_to_session(&row)
}

async fn lock_session_for_run(
    tx: &mut Transaction<'_, Postgres>,
    session_id: AgentSessionId,
) -> Result<AgentSession, ApplicationError> {
    let session = lock_session_raw(tx, session_id).await?;
    session.ensure_active()?;
    Ok(session)
}

async fn ensure_no_active_run_in_session(
    tx: &mut Transaction<'_, Postgres>,
    session_id: AgentSessionId,
) -> Result<(), ApplicationError> {
    let active = sqlx::query(
        r"
        SELECT id
        FROM agent_runs
        WHERE session_id = $1 AND status IN ('queued', 'running')
        LIMIT 1
        ",
    )
    .bind(session_id.0)
    .fetch_optional(&mut **tx)
    .await
    .map_err(|err| persist_err("check active session run", &err))?;

    if active.is_some() {
        return Err(DomainError::Conflict(
            "session already has an active queued or running agent run".to_owned(),
        )
        .into());
    }
    Ok(())
}

async fn ensure_no_other_active_run(
    tx: &mut Transaction<'_, Postgres>,
    session_id: AgentSessionId,
    self_run_id: AgentRunId,
) -> Result<(), ApplicationError> {
    let active = sqlx::query(
        r"
        SELECT id
        FROM agent_runs
        WHERE session_id = $1 AND id <> $2 AND status IN ('queued', 'running')
        LIMIT 1
        ",
    )
    .bind(session_id.0)
    .bind(self_run_id.0)
    .fetch_optional(&mut **tx)
    .await
    .map_err(|err| persist_err("check other active session run", &err))?;

    if active.is_some() {
        return Err(DomainError::Conflict(
            "session already has another active queued or running run".to_owned(),
        )
        .into());
    }
    Ok(())
}

async fn lock_run_tx(
    tx: &mut Transaction<'_, Postgres>,
    run_id: AgentRunId,
) -> Result<Option<AgentRun>, ApplicationError> {
    let row = sqlx::query(
        r"
        SELECT id, session_id, requesting_principal_id, agent_definition_id, status,
               provider, model, attempt_number, worker_instance_id, next_event_sequence,
               last_heartbeat_at, started_at, completed_at, failure_code, failure_message,
               created_at, updated_at
        FROM agent_runs
        WHERE id = $1
        FOR UPDATE
        ",
    )
    .bind(run_id.0)
    .fetch_optional(&mut **tx)
    .await
    .map_err(|err| persist_err("lock agent_run", &err))?;

    row.as_ref().map(row_to_run).transpose()
}

async fn insert_queued_run_tx(
    tx: &mut Transaction<'_, Postgres>,
    run_id: AgentRunId,
    cmd: &CreateQueuedRunCommand,
) -> Result<AgentRun, ApplicationError> {
    let row = sqlx::query(
        r"
        INSERT INTO agent_runs (
            id, session_id, requesting_principal_id, agent_definition_id,
            status, provider, model, attempt_number, next_event_sequence
        )
        VALUES ($1, $2, $3, $4, 'queued', $5, $6, 1, 2)
        RETURNING id, session_id, requesting_principal_id, agent_definition_id, status,
                  provider, model, attempt_number, worker_instance_id, next_event_sequence,
                  last_heartbeat_at, started_at, completed_at, failure_code, failure_message,
                  created_at, updated_at
        ",
    )
    .bind(run_id.0)
    .bind(cmd.session_id.0)
    .bind(cmd.principal_id.0)
    .bind(cmd.agent_definition_id.0)
    .bind(&cmd.provider)
    .bind(&cmd.model)
    .fetch_one(&mut **tx)
    .await
    .map_err(|err| {
        if is_unique_violation(&err) {
            ApplicationError::Domain(DomainError::Conflict(
                "session already has an active queued or running agent run".to_owned(),
            ))
        } else {
            persist_err("insert queued agent_run", &err)
        }
    })?;

    row_to_run(&row)
}

async fn insert_user_message_tx(
    tx: &mut Transaction<'_, Postgres>,
    cmd: &CreateQueuedRunCommand,
    run_id: AgentRunId,
    message_sequence: i64,
) -> Result<AgentMessage, ApplicationError> {
    let msg_id = Uuid::new_v4();
    let row = sqlx::query(
        r"
        INSERT INTO agent_messages (
            id, session_id, run_id, attempt_number, role, content, message_sequence
        )
        VALUES ($1, $2, $3, 1, 'user', $4, $5)
        RETURNING id, session_id, run_id, attempt_number, role, content, message_sequence,
                  provider, model, input_tokens, output_tokens, finish_reason, created_at
        ",
    )
    .bind(msg_id)
    .bind(cmd.session_id.0)
    .bind(run_id.0)
    .bind(&cmd.user_content)
    .bind(message_sequence)
    .fetch_one(&mut **tx)
    .await
    .map_err(|err| persist_err("insert user agent_message", &err))?;

    bump_session_sequence_tx(tx, cmd.session_id).await?;
    row_to_message(&row)
}

async fn insert_assistant_message_tx(
    tx: &mut Transaction<'_, Postgres>,
    cmd: &CompleteRunCommand,
    message_sequence: i64,
) -> Result<AgentMessage, ApplicationError> {
    let msg_id = Uuid::new_v4();
    let row = sqlx::query(
        r"
        INSERT INTO agent_messages (
            id, session_id, run_id, attempt_number, role, content, message_sequence,
            provider, model, input_tokens, output_tokens, finish_reason
        )
        VALUES ($1, $2, $3, $4, 'assistant', $5, $6, $7, $8, $9, $10, $11)
        RETURNING id, session_id, run_id, attempt_number, role, content, message_sequence,
                  provider, model, input_tokens, output_tokens, finish_reason, created_at
        ",
    )
    .bind(msg_id)
    .bind(cmd.session_id.0)
    .bind(cmd.run_id.0)
    .bind(cmd.attempt_number)
    .bind(&cmd.assistant_content)
    .bind(message_sequence)
    .bind(&cmd.provider)
    .bind(&cmd.model)
    .bind(cmd.usage.and_then(|u| u.input_tokens))
    .bind(cmd.usage.and_then(|u| u.output_tokens))
    .bind(&cmd.finish_reason)
    .fetch_one(&mut **tx)
    .await
    .map_err(|err| {
        if is_unique_violation(&err) {
            ApplicationError::Domain(DomainError::Conflict(
                "assistant message already exists for run".to_owned(),
            ))
        } else {
            persist_err("insert assistant agent_message", &err)
        }
    })?;

    bump_session_sequence_tx(tx, cmd.session_id).await?;
    row_to_message(&row)
}

async fn bump_session_sequence_tx(
    tx: &mut Transaction<'_, Postgres>,
    session_id: AgentSessionId,
) -> Result<(), ApplicationError> {
    sqlx::query(
        r"
        UPDATE agent_sessions
        SET next_message_sequence = next_message_sequence + 1,
            last_activity_at = NOW(),
            updated_at = NOW()
        WHERE id = $1
        ",
    )
    .bind(session_id.0)
    .execute(&mut **tx)
    .await
    .map_err(|err| persist_err("advance session message sequence", &err))?;

    Ok(())
}

async fn mark_run_completed_tx(
    tx: &mut Transaction<'_, Postgres>,
    run_id: AgentRunId,
) -> Result<AgentRun, ApplicationError> {
    let row = sqlx::query(
        r"
        UPDATE agent_runs
        SET status = 'completed',
            completed_at = NOW(),
            last_heartbeat_at = NOW(),
            next_event_sequence = next_event_sequence + 2,
            updated_at = NOW()
        WHERE id = $1
        RETURNING id, session_id, requesting_principal_id, agent_definition_id, status,
                  provider, model, attempt_number, worker_instance_id, next_event_sequence,
                  last_heartbeat_at, started_at, completed_at, failure_code, failure_message,
                  created_at, updated_at
        ",
    )
    .bind(run_id.0)
    .fetch_one(&mut **tx)
    .await
    .map_err(|err| persist_err("mark agent_run completed", &err))?;

    row_to_run(&row)
}

async fn current_session_msg_cursor(
    tx: &mut Transaction<'_, Postgres>,
    session_id: AgentSessionId,
) -> Result<i64, ApplicationError> {
    let row = sqlx::query("SELECT COALESCE(MAX(message_sequence), 0) AS cursor FROM agent_messages WHERE session_id = $1")
        .bind(session_id.0)
        .fetch_one(&mut **tx)
        .await
        .map_err(|err| persist_err("query session message cursor", &err))?;
    row.try_get("cursor")
        .map_err(|e| ApplicationError::Persistence(format!("invalid message cursor: {e}")))
}

async fn insert_event_tx(
    tx: &mut Transaction<'_, Postgres>,
    run_id: AgentRunId,
    sequence_number: i64,
    event_type: AgentRunEventType,
    payload: Value,
) -> Result<AgentRunEvent, ApplicationError> {
    let ev_id = Uuid::new_v4();
    let row = sqlx::query(
        r"
        INSERT INTO agent_run_events (id, run_id, sequence_number, event_type, payload)
        VALUES ($1, $2, $3, $4, $5)
        RETURNING id, run_id, sequence_number, event_type, payload, created_at
        ",
    )
    .bind(ev_id)
    .bind(run_id.0)
    .bind(sequence_number)
    .bind(event_type.as_str())
    .bind(payload)
    .fetch_one(&mut **tx)
    .await
    .map_err(|err| persist_err("insert agent_run_event", &err))?;

    row_to_event(&row)
}

async fn insert_checkpoint_tx(
    tx: &mut Transaction<'_, Postgres>,
    run_id: AgentRunId,
    cp: &NewAgentRunCheckpoint,
    last_event_sequence: i64,
) -> Result<AgentRunCheckpoint, ApplicationError> {
    let cp_id = Uuid::new_v4();
    let row = sqlx::query(
        r"
        INSERT INTO agent_run_checkpoints (
            id, run_id, attempt_number, checkpoint_version, execution_phase,
            last_event_sequence, message_cursor, state_snapshot
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
        RETURNING id, run_id, attempt_number, checkpoint_version, execution_phase,
                  last_event_sequence, message_cursor, state_snapshot, created_at
        ",
    )
    .bind(cp_id)
    .bind(run_id.0)
    .bind(cp.attempt_number)
    .bind(cp.checkpoint_version)
    .bind(cp.execution_phase.as_str())
    .bind(last_event_sequence)
    .bind(cp.message_cursor)
    .bind(&cp.state_snapshot)
    .fetch_one(&mut **tx)
    .await
    .map_err(|err| persist_err("insert agent_run_checkpoint", &err))?;

    row_to_checkpoint(&row)
}

fn row_to_definition(row: &PgRow) -> Result<AgentDefinition, ApplicationError> {
    let raw_status: String = col(row, "status")?;
    Ok(AgentDefinition {
        id: AgentDefinitionId(col(row, "id")?),
        agent_key: col(row, "agent_key")?,
        display_name: col(row, "display_name")?,
        status: AgentStatus::from_str(&raw_status)?,
        config_version: col(row, "config_version")?,
        created_at: col(row, "created_at")?,
        updated_at: col(row, "updated_at")?,
    })
}

fn row_to_session(row: &PgRow) -> Result<AgentSession, ApplicationError> {
    let raw_status: String = col(row, "status")?;
    Ok(AgentSession {
        id: AgentSessionId(col(row, "id")?),
        principal_id: PrincipalId(col(row, "principal_id")?),
        agent_definition_id: AgentDefinitionId(col(row, "agent_definition_id")?),
        title: col(row, "title")?,
        status: AgentSessionStatus::from_str(&raw_status)?,
        next_message_sequence: col(row, "next_message_sequence")?,
        created_at: col(row, "created_at")?,
        updated_at: col(row, "updated_at")?,
        last_activity_at: col(row, "last_activity_at")?,
    })
}

fn row_to_message(row: &PgRow) -> Result<AgentMessage, ApplicationError> {
    let raw_role: String = col(row, "role")?;
    Ok(AgentMessage {
        id: AgentMessageId(col(row, "id")?),
        session_id: AgentSessionId(col(row, "session_id")?),
        run_id: AgentRunId(col(row, "run_id")?),
        attempt_number: col(row, "attempt_number")?,
        role: AgentMessageRole::from_str(&raw_role)?,
        content: col(row, "content")?,
        message_sequence: col(row, "message_sequence")?,
        provider: col(row, "provider")?,
        model: col(row, "model")?,
        input_tokens: col(row, "input_tokens")?,
        output_tokens: col(row, "output_tokens")?,
        finish_reason: col(row, "finish_reason")?,
        created_at: col(row, "created_at")?,
    })
}

fn row_to_run(row: &PgRow) -> Result<AgentRun, ApplicationError> {
    let raw_status: String = col(row, "status")?;
    Ok(AgentRun {
        id: AgentRunId(col(row, "id")?),
        session_id: AgentSessionId(col(row, "session_id")?),
        requesting_principal_id: PrincipalId(col(row, "requesting_principal_id")?),
        agent_definition_id: AgentDefinitionId(col(row, "agent_definition_id")?),
        status: AgentRunStatus::from_str(&raw_status)?,
        provider: col(row, "provider")?,
        model: col(row, "model")?,
        attempt_number: col(row, "attempt_number")?,
        worker_instance_id: col(row, "worker_instance_id")?,
        next_event_sequence: col(row, "next_event_sequence")?,
        last_heartbeat_at: col(row, "last_heartbeat_at")?,
        started_at: col(row, "started_at")?,
        completed_at: col(row, "completed_at")?,
        failure_code: col(row, "failure_code")?,
        failure_message: col(row, "failure_message")?,
        created_at: col(row, "created_at")?,
        updated_at: col(row, "updated_at")?,
    })
}

fn row_to_event(row: &PgRow) -> Result<AgentRunEvent, ApplicationError> {
    let raw_type: String = col(row, "event_type")?;
    Ok(AgentRunEvent {
        id: AgentRunEventId(col(row, "id")?),
        run_id: AgentRunId(col(row, "run_id")?),
        sequence_number: col(row, "sequence_number")?,
        event_type: AgentRunEventType::from_str(&raw_type)?,
        payload: col(row, "payload")?,
        created_at: col(row, "created_at")?,
    })
}

fn row_to_checkpoint(row: &PgRow) -> Result<AgentRunCheckpoint, ApplicationError> {
    let raw_phase: String = col(row, "execution_phase")?;
    Ok(AgentRunCheckpoint {
        id: AgentRunCheckpointId(col(row, "id")?),
        run_id: AgentRunId(col(row, "run_id")?),
        attempt_number: col(row, "attempt_number")?,
        checkpoint_version: col(row, "checkpoint_version")?,
        execution_phase: ExecutionPhase::from_str(&raw_phase)?,
        last_event_sequence: col(row, "last_event_sequence")?,
        message_cursor: col(row, "message_cursor")?,
        state_snapshot: col(row, "state_snapshot")?,
        created_at: col(row, "created_at")?,
    })
}

fn col<'r, T>(row: &'r PgRow, name: &str) -> Result<T, ApplicationError>
where
    T: sqlx::Decode<'r, Postgres> + sqlx::Type<Postgres>,
{
    row.try_get(name)
        .map_err(|err| ApplicationError::Persistence(format!("invalid column '{name}': {err}")))
}

fn persist_err(op: &str, err: &sqlx::Error) -> ApplicationError {
    tracing::error!(error = %err, operation = %op, "agent runtime PostgreSQL error");
    ApplicationError::Persistence(format!("database error during {op}"))
}

fn is_unique_violation(err: &sqlx::Error) -> bool {
    matches!(err, sqlx::Error::Database(db_err) if db_err.is_unique_violation())
}
