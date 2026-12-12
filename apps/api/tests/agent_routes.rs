use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode, header};
use chrono::{DateTime, Utc};
use pallavi_api::build_router;
use pallavi_api::state::{AgentServices, AppState, SecurityServices};
use pallavi_application::{
    AgentContextCompiler, AgentRunClaimed, AgentRuntimeRepository, AgentRuntimeSettings,
    AgentRuntimeSupervisor, AgentSessionManager, ApplicationError, ApprovalConsumptionSpec,
    BootstrapOwnerCommand, BootstrapOwnerOutcome, CancelRunOutcome, CheckReadinessUseCase,
    CompleteRunCommand, CompleteRunResult, CreateAgentSessionCommand, CreateApprovalRequestCommand,
    CreateCredentialCommand, CreatePrincipalCommand, CreateQueuedRunCommand, DependencyCheckResult,
    DependencyHealthState, DependencyProbe, FinalizeRunFailureCommand, FinalizeRunResult,
    IdempotencyBeginOutcome, IdempotencyLease, IdempotencyStore, NewAgentRunCheckpoint,
    NewAgentRunEvent, NewSecurityAuditEvent, PendingRunIdempotency, QueuedRunCreated,
    ResumeRunOutcome, RevokeCredentialCommand, RotateCredentialCommand, SecurityGovernanceUseCase,
    SecurityRepository, TokenLookupResult, UpdatePrincipalCapabilitiesCommand,
};
use pallavi_domain::{
    AgentDefinition, AgentDefinitionId, AgentMessage, AgentMessageId, AgentMessageRole, AgentRun,
    AgentRunCheckpoint, AgentRunCheckpointId, AgentRunEvent, AgentRunEventId, AgentRunEventType,
    AgentRunId, AgentRunStatus, AgentSession, AgentSessionId, AgentSessionStatus, AgentStatus,
    ApiCredential, ApprovalRequest, ApprovalRequestId, AuthenticatedPrincipal, Capability,
    CredentialId, CredentialStatus, DEFAULT_AGENT_KEY, DomainError, ExecutionPhase, GeneratedToken,
    Principal, PrincipalId, PrincipalStatus, PrincipalType, RoleTemplate, SecurityAuditEvent,
    SecurityAuditEventId, generate_api_token,
};
use pallavi_infrastructure::{CorsConfig, GeminiModelConfig, GeminiModelProvider, RedactedString};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tower::ServiceExt;
use uuid::Uuid;

struct UpProbe;

#[async_trait]
impl DependencyProbe for UpProbe {
    fn name(&self) -> &'static str {
        "postgres"
    }

    async fn check_health(&self) -> DependencyCheckResult {
        DependencyCheckResult {
            name: "postgres".to_owned(),
            state: DependencyHealthState::Up,
            latency_ms: 1,
            detail: "ok".to_owned(),
        }
    }
}

struct RouteTestStore {
    inner: Mutex<StoreState>,
}

struct StoreState {
    agent: AgentDefinition,
    sessions: HashMap<AgentSessionId, AgentSession>,
    messages: HashMap<AgentSessionId, Vec<AgentMessage>>,
    runs: HashMap<AgentRunId, AgentRun>,
    events: HashMap<AgentRunId, Vec<AgentRunEvent>>,
    checkpoints: HashMap<AgentRunId, Vec<AgentRunCheckpoint>>,
    principals: HashMap<PrincipalId, Principal>,
    credentials: HashMap<CredentialId, (ApiCredential, String)>,
    audit_events: Vec<SecurityAuditEvent>,
    idempotency: HashMap<(String, String), (String, u16, Value)>,
}

impl RouteTestStore {
    fn new() -> Self {
        let now = Utc::now();
        Self {
            inner: Mutex::new(StoreState {
                agent: AgentDefinition {
                    id: AgentDefinitionId(Uuid::new_v4()),
                    agent_key: DEFAULT_AGENT_KEY.to_owned(),
                    display_name: "PALLAVI".to_owned(),
                    status: AgentStatus::Active,
                    config_version: 1,
                    created_at: now,
                    updated_at: now,
                },
                sessions: HashMap::new(),
                messages: HashMap::new(),
                runs: HashMap::new(),
                events: HashMap::new(),
                checkpoints: HashMap::new(),
                principals: HashMap::new(),
                credentials: HashMap::new(),
                audit_events: Vec::new(),
                idempotency: HashMap::new(),
            }),
        }
    }

    fn seed_user(&self, key: &str, caps: BTreeSet<Capability>) -> (Principal, String) {
        let now = Utc::now();
        let pid = PrincipalId(Uuid::new_v4());
        let principal = Principal {
            id: pid,
            external_key: key.to_owned(),
            display_name: format!("User {key}"),
            principal_type: PrincipalType::Human,
            role_template: RoleTemplate::HumanUser,
            owner_principal_id: None,
            is_bootstrap_owner: false,
            status: PrincipalStatus::Active,
            capabilities: caps,
            created_at: now,
            updated_at: now,
        };
        let tok = generate_api_token().unwrap();
        let plaintext = tok.expose_once().to_owned();
        let cred = ApiCredential {
            id: CredentialId::new(),
            principal_id: pid,
            label: "test-token".to_owned(),
            token_prefix: tok.token_prefix,
            assigned_scopes: None,
            status: CredentialStatus::Active,
            expires_at: None,
            last_used_at: None,
            revoked_at: None,
            revoked_reason: None,
            rotated_to_credential_id: None,
            created_by_principal_id: Some(pid),
            created_at: now,
        };
        let mut st = self.inner.lock().unwrap();
        st.principals.insert(pid, principal.clone());
        st.credentials.insert(cred.id, (cred, tok.token_hash));
        (principal, plaintext)
    }

    fn push_event(
        st: &mut StoreState,
        run_id: AgentRunId,
        event_type: AgentRunEventType,
        payload: Value,
    ) -> AgentRunEvent {
        let entry = st.events.entry(run_id).or_default();
        let seq = i64::try_from(entry.len() + 1).unwrap_or(1);
        let ev = AgentRunEvent {
            id: AgentRunEventId(Uuid::new_v4()),
            run_id,
            sequence_number: seq,
            event_type,
            payload,
            created_at: Utc::now(),
        };
        entry.push(ev.clone());
        if let Some(run) = st.runs.get_mut(&run_id) {
            run.next_event_sequence = seq + 1;
        }
        ev
    }
}

#[async_trait]
impl AgentRuntimeRepository for RouteTestStore {
    async fn get_agent_definition_by_key(
        &self,
        agent_key: &str,
    ) -> Result<Option<AgentDefinition>, ApplicationError> {
        let st = self.inner.lock().unwrap();
        Ok((st.agent.agent_key == agent_key).then(|| st.agent.clone()))
    }

    async fn list_active_agents(&self) -> Result<Vec<AgentDefinition>, ApplicationError> {
        Ok(vec![self.inner.lock().unwrap().agent.clone()])
    }

    async fn create_session(
        &self,
        cmd: CreateAgentSessionCommand,
    ) -> Result<AgentSession, ApplicationError> {
        let mut st = self.inner.lock().unwrap();
        let now = Utc::now();
        let sess = AgentSession {
            id: AgentSessionId(Uuid::new_v4()),
            principal_id: cmd.principal_id,
            agent_definition_id: cmd.agent_definition_id,
            title: cmd.title,
            status: AgentSessionStatus::Active,
            next_message_sequence: 1,
            created_at: now,
            updated_at: now,
            last_activity_at: now,
        };
        st.sessions.insert(sess.id, sess.clone());
        Ok(sess)
    }

    async fn list_sessions_for_principal(
        &self,
        principal_id: PrincipalId,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<AgentSession>, ApplicationError> {
        let st = self.inner.lock().unwrap();
        let mut items: Vec<_> = st
            .sessions
            .values()
            .filter(|s| s.principal_id == principal_id)
            .cloned()
            .collect();
        items.sort_by_key(|s| std::cmp::Reverse(s.created_at));
        Ok(items
            .into_iter()
            .skip(offset as usize)
            .take(limit as usize)
            .collect())
    }

    async fn get_session(
        &self,
        session_id: AgentSessionId,
    ) -> Result<Option<AgentSession>, ApplicationError> {
        Ok(self
            .inner
            .lock()
            .unwrap()
            .sessions
            .get(&session_id)
            .cloned())
    }

    async fn list_session_messages(
        &self,
        session_id: AgentSessionId,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<AgentMessage>, ApplicationError> {
        let st = self.inner.lock().unwrap();
        Ok(st
            .messages
            .get(&session_id)
            .into_iter()
            .flatten()
            .skip(offset as usize)
            .take(limit as usize)
            .cloned()
            .collect())
    }

    async fn list_recent_session_messages(
        &self,
        session_id: AgentSessionId,
        limit: u32,
    ) -> Result<Vec<AgentMessage>, ApplicationError> {
        let st = self.inner.lock().unwrap();
        let all = st.messages.get(&session_id).cloned().unwrap_or_default();
        let start = all.len().saturating_sub(limit as usize);
        Ok(all[start..].to_vec())
    }

    async fn create_queued_run(
        &self,
        cmd: CreateQueuedRunCommand,
        idempotency: Option<PendingRunIdempotency>,
    ) -> Result<QueuedRunCreated, ApplicationError> {
        let mut st = self.inner.lock().unwrap();
        if st.runs.values().any(|r| {
            r.session_id == cmd.session_id
                && matches!(r.status, AgentRunStatus::Queued | AgentRunStatus::Running)
        }) {
            return Err(DomainError::Conflict(
                "session already has an active queued or running agent run".to_owned(),
            )
            .into());
        }
        let now = Utc::now();
        let run_id = AgentRunId(Uuid::new_v4());
        let run = AgentRun {
            id: run_id,
            session_id: cmd.session_id,
            requesting_principal_id: cmd.principal_id,
            agent_definition_id: cmd.agent_definition_id,
            status: AgentRunStatus::Queued,
            provider: cmd.provider,
            model: cmd.model,
            attempt_number: 1,
            worker_instance_id: None,
            next_event_sequence: 1,
            last_heartbeat_at: None,
            started_at: None,
            completed_at: None,
            failure_code: None,
            failure_message: None,
            created_at: now,
            updated_at: now,
        };
        st.runs.insert(run_id, run.clone());

        let msgs = st.messages.entry(cmd.session_id).or_default();
        let seq = i64::try_from(msgs.len() + 1).unwrap_or(1);
        let user_message = AgentMessage {
            id: AgentMessageId(Uuid::new_v4()),
            session_id: cmd.session_id,
            run_id,
            attempt_number: 1,
            role: AgentMessageRole::User,
            content: cmd.user_content,
            message_sequence: seq,
            provider: None,
            model: None,
            input_tokens: None,
            output_tokens: None,
            finish_reason: None,
            created_at: now,
        };
        msgs.push(user_message.clone());
        let queued_event = Self::push_event(
            &mut st,
            run_id,
            AgentRunEventType::RunQueued,
            json!({"run_id": run_id.0}),
        );
        let checkpoint = AgentRunCheckpoint {
            id: AgentRunCheckpointId(Uuid::new_v4()),
            run_id,
            attempt_number: 1,
            checkpoint_version: 1,
            execution_phase: ExecutionPhase::InputPersisted,
            last_event_sequence: queued_event.sequence_number,
            message_cursor: seq,
            state_snapshot: json!({}),
            created_at: now,
        };
        st.checkpoints
            .entry(run_id)
            .or_default()
            .push(checkpoint.clone());
        let stored_run = st.runs.get(&run_id).unwrap().clone();

        if let Some(pending) = idempotency {
            let body = (pending.format_body)(&stored_run, &user_message)?;
            if let Some(slot) = st
                .idempotency
                .get_mut(&(pending.lease.endpoint, pending.lease.key))
            {
                slot.1 = pending.status_code;
                slot.2 = body;
            }
        }
        Ok(QueuedRunCreated {
            run: stored_run,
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
        let mut st = self.inner.lock().unwrap();
        let Some(run) = st.runs.get_mut(&run_id) else {
            return Ok(None);
        };
        if run.status != AgentRunStatus::Queued {
            return Ok(None);
        }
        let now = Utc::now();
        run.status = AgentRunStatus::Running;
        run.worker_instance_id = Some(worker_instance_id.to_owned());
        run.last_heartbeat_at = Some(now);
        run.started_at = run.started_at.or(Some(now));
        let started_event = Self::push_event(
            &mut st,
            run_id,
            AgentRunEventType::RunStarted,
            json!({"run_id": run_id.0}),
        );
        let cloned = st.runs.get(&run_id).unwrap().clone();
        Ok(Some(AgentRunClaimed {
            run: cloned,
            started_event,
        }))
    }

    async fn append_run_events(
        &self,
        run_id: AgentRunId,
        events: &[NewAgentRunEvent],
        checkpoint: Option<&NewAgentRunCheckpoint>,
        _touch_heartbeat: bool,
    ) -> Result<Vec<AgentRunEvent>, ApplicationError> {
        let mut st = self.inner.lock().unwrap();
        let mut out = Vec::with_capacity(events.len());
        for ev in events {
            out.push(Self::push_event(
                &mut st,
                run_id,
                ev.event_type,
                ev.payload.clone(),
            ));
        }
        let last_seq = st
            .events
            .get(&run_id)
            .and_then(|v| v.last())
            .map_or(0, |e| e.sequence_number);
        if let Some(cp) = checkpoint {
            st.checkpoints
                .entry(run_id)
                .or_default()
                .push(AgentRunCheckpoint {
                    id: AgentRunCheckpointId(Uuid::new_v4()),
                    run_id,
                    attempt_number: cp.attempt_number,
                    checkpoint_version: cp.checkpoint_version,
                    execution_phase: cp.execution_phase,
                    last_event_sequence: last_seq,
                    message_cursor: cp.message_cursor,
                    state_snapshot: cp.state_snapshot.clone(),
                    created_at: Utc::now(),
                });
        }
        Ok(out)
    }

    async fn touch_run_heartbeat(
        &self,
        run_id: AgentRunId,
        _worker_instance_id: &str,
    ) -> Result<(), ApplicationError> {
        let mut st = self.inner.lock().unwrap();
        if let Some(r) = st.runs.get_mut(&run_id) {
            r.last_heartbeat_at = Some(Utc::now());
        }
        Ok(())
    }

    async fn get_assistant_message_for_run(
        &self,
        run_id: AgentRunId,
    ) -> Result<Option<AgentMessage>, ApplicationError> {
        let st = self.inner.lock().unwrap();
        Ok(st
            .messages
            .values()
            .flatten()
            .find(|m| m.run_id == run_id && m.role == AgentMessageRole::Assistant)
            .cloned())
    }

    async fn complete_run_with_assistant_message(
        &self,
        cmd: CompleteRunCommand,
    ) -> Result<CompleteRunResult, ApplicationError> {
        let mut st = self.inner.lock().unwrap();
        if st
            .runs
            .get(&cmd.run_id)
            .is_none_or(|r| r.status != AgentRunStatus::Running)
        {
            return Err(DomainError::Conflict("run not active for completion".to_owned()).into());
        }
        let now = Utc::now();
        let msgs = st.messages.entry(cmd.session_id).or_default();
        let seq = i64::try_from(msgs.len() + 1).unwrap_or(1);
        let assistant_message = AgentMessage {
            id: AgentMessageId(Uuid::new_v4()),
            session_id: cmd.session_id,
            run_id: cmd.run_id,
            attempt_number: cmd.attempt_number,
            role: AgentMessageRole::Assistant,
            content: cmd.assistant_content,
            message_sequence: seq,
            provider: Some(cmd.provider),
            model: Some(cmd.model),
            input_tokens: cmd.usage.and_then(|u| u.input_tokens),
            output_tokens: cmd.usage.and_then(|u| u.output_tokens),
            finish_reason: Some(cmd.finish_reason),
            created_at: now,
        };
        msgs.push(assistant_message.clone());
        {
            let run = st.runs.get_mut(&cmd.run_id).unwrap();
            run.status = AgentRunStatus::Completed;
            run.completed_at = Some(now);
            run.updated_at = now;
        }
        let e1 = Self::push_event(
            &mut st,
            cmd.run_id,
            AgentRunEventType::MessageCompleted,
            json!({"run_id": cmd.run_id.0}),
        );
        let e2 = Self::push_event(
            &mut st,
            cmd.run_id,
            AgentRunEventType::RunCompleted,
            json!({"run_id": cmd.run_id.0}),
        );
        let cp = AgentRunCheckpoint {
            id: AgentRunCheckpointId(Uuid::new_v4()),
            run_id: cmd.run_id,
            attempt_number: cmd.attempt_number,
            checkpoint_version: 1,
            execution_phase: ExecutionPhase::RunCompleted,
            last_event_sequence: e2.sequence_number,
            message_cursor: seq,
            state_snapshot: json!({}),
            created_at: now,
        };
        st.checkpoints
            .entry(cmd.run_id)
            .or_default()
            .push(cp.clone());
        let run = st.runs.get(&cmd.run_id).unwrap().clone();
        Ok(CompleteRunResult {
            run,
            assistant_message,
            emitted_events: vec![e1, e2],
            checkpoint: cp,
        })
    }

    async fn finalize_run_terminal_status(
        &self,
        cmd: FinalizeRunFailureCommand,
    ) -> Result<FinalizeRunResult, ApplicationError> {
        let mut st = self.inner.lock().unwrap();
        let now = Utc::now();
        {
            let run = st.runs.get_mut(&cmd.run_id).unwrap();
            if run.status.is_terminal() {
                return Ok(FinalizeRunResult {
                    run: run.clone(),
                    event: None,
                });
            }
            run.status = cmd.target_status;
            run.failure_code = cmd.failure_code;
            run.failure_message = cmd.failure_message;
            run.completed_at = Some(now);
            run.updated_at = now;
        }
        let ev = Self::push_event(&mut st, cmd.run_id, cmd.event_type, cmd.payload);
        let run = st.runs.get(&cmd.run_id).unwrap().clone();
        Ok(FinalizeRunResult {
            run,
            event: Some(ev),
        })
    }

    async fn request_run_cancellation(
        &self,
        run_id: AgentRunId,
        reason: Option<&str>,
    ) -> Result<CancelRunOutcome, ApplicationError> {
        let mut st = self.inner.lock().unwrap();
        let Some(existing) = st.runs.get(&run_id).cloned() else {
            return Err(DomainError::NotFound {
                entity: "agent_run",
                id: run_id.to_string(),
            }
            .into());
        };
        if existing.status.is_terminal() {
            return Ok(CancelRunOutcome {
                run: existing,
                cancelled_event: None,
                already_terminal: true,
            });
        }
        let now = Utc::now();
        {
            let run = st.runs.get_mut(&run_id).unwrap();
            run.status = AgentRunStatus::Cancelled;
            run.completed_at = Some(now);
            run.updated_at = now;
        }
        let ev = Self::push_event(
            &mut st,
            run_id,
            AgentRunEventType::RunCancelled,
            json!({"run_id": run_id.0, "reason": reason}),
        );
        let run = st.runs.get(&run_id).unwrap().clone();
        Ok(CancelRunOutcome {
            run,
            cancelled_event: Some(ev),
            already_terminal: false,
        })
    }

    async fn prepare_run_resume(
        &self,
        run_id: AgentRunId,
        reason: Option<&str>,
    ) -> Result<ResumeRunOutcome, ApplicationError> {
        let mut st = self.inner.lock().unwrap();
        let Some(existing) = st.runs.get(&run_id).cloned() else {
            return Err(DomainError::NotFound {
                entity: "agent_run",
                id: run_id.to_string(),
            }
            .into());
        };
        let _ = existing.status.transition_to(AgentRunStatus::Queued)?;
        let attempt = {
            let run = st.runs.get_mut(&run_id).unwrap();
            run.status = AgentRunStatus::Queued;
            run.attempt_number += 1;
            run.completed_at = None;
            run.attempt_number
        };
        let ev = Self::push_event(
            &mut st,
            run_id,
            AgentRunEventType::RunResumed,
            json!({"run_id": run_id.0, "attempt_number": attempt, "reason": reason}),
        );
        let run = st.runs.get(&run_id).unwrap().clone();
        Ok(ResumeRunOutcome {
            run,
            resumed_event: ev,
        })
    }

    async fn mark_stale_running_runs_interrupted(
        &self,
        _stale_before: DateTime<Utc>,
        _current_worker_id: &str,
    ) -> Result<Vec<(AgentRun, AgentRunEvent)>, ApplicationError> {
        Ok(vec![])
    }

    async fn list_queued_run_ids(&self) -> Result<Vec<AgentRunId>, ApplicationError> {
        Ok(vec![])
    }

    async fn get_run(&self, run_id: AgentRunId) -> Result<Option<AgentRun>, ApplicationError> {
        Ok(self.inner.lock().unwrap().runs.get(&run_id).cloned())
    }

    async fn list_run_events_after(
        &self,
        run_id: AgentRunId,
        after_sequence: i64,
        limit: u32,
    ) -> Result<Vec<AgentRunEvent>, ApplicationError> {
        let st = self.inner.lock().unwrap();
        Ok(st
            .events
            .get(&run_id)
            .into_iter()
            .flatten()
            .filter(|e| e.sequence_number > after_sequence)
            .take(limit as usize)
            .cloned()
            .collect())
    }

    async fn get_latest_checkpoint(
        &self,
        run_id: AgentRunId,
    ) -> Result<Option<AgentRunCheckpoint>, ApplicationError> {
        let st = self.inner.lock().unwrap();
        Ok(st.checkpoints.get(&run_id).and_then(|v| v.last()).cloned())
    }
}

#[async_trait]
impl SecurityRepository for RouteTestStore {
    async fn lookup_token_for_auth(
        &self,
        token_hash: &str,
        _now: DateTime<Utc>,
    ) -> Result<TokenLookupResult, ApplicationError> {
        let st = self.inner.lock().unwrap();
        let Some((cred, stored_hash)) = st
            .credentials
            .values()
            .find(|(_, h)| h == token_hash)
            .cloned()
        else {
            return Ok(TokenLookupResult::NotFound);
        };
        let principal = st.principals.get(&cred.principal_id).cloned().unwrap();
        Ok(TokenLookupResult::Active {
            principal: Box::new(principal),
            credential: Box::new(cred),
            token_hash: stored_hash,
        })
    }

    async fn touch_credential_last_used(
        &self,
        _credential_id: CredentialId,
        _used_at: DateTime<Utc>,
    ) -> Result<(), ApplicationError> {
        Ok(())
    }

    async fn bootstrap_owner(
        &self,
        _cmd: BootstrapOwnerCommand,
        _token: GeneratedToken,
    ) -> Result<BootstrapOwnerOutcome, ApplicationError> {
        unreachable!()
    }

    async fn create_principal(
        &self,
        _cmd: CreatePrincipalCommand,
        _capabilities: &BTreeSet<Capability>,
        _audit_actor: PrincipalId,
    ) -> Result<Principal, ApplicationError> {
        unreachable!()
    }

    async fn get_principal(&self, id: PrincipalId) -> Result<Option<Principal>, ApplicationError> {
        Ok(self.inner.lock().unwrap().principals.get(&id).cloned())
    }

    async fn list_principals(&self) -> Result<Vec<Principal>, ApplicationError> {
        Ok(self
            .inner
            .lock()
            .unwrap()
            .principals
            .values()
            .cloned()
            .collect())
    }

    async fn update_principal_capabilities(
        &self,
        _cmd: UpdatePrincipalCapabilitiesCommand,
        _approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<Principal, ApplicationError> {
        unreachable!()
    }

    async fn create_credential(
        &self,
        _cmd: CreateCredentialCommand,
        _token: GeneratedToken,
        _approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<(ApiCredential, GeneratedToken), ApplicationError> {
        unreachable!()
    }

    async fn rotate_credential(
        &self,
        _cmd: RotateCredentialCommand,
        _token: GeneratedToken,
        _approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<(ApiCredential, GeneratedToken), ApplicationError> {
        unreachable!()
    }

    async fn revoke_credential(
        &self,
        _cmd: RevokeCredentialCommand,
        _approval: Option<&ApprovalConsumptionSpec>,
    ) -> Result<ApiCredential, ApplicationError> {
        unreachable!()
    }

    async fn list_credentials(
        &self,
        _principal_id: PrincipalId,
    ) -> Result<Vec<ApiCredential>, ApplicationError> {
        Ok(vec![])
    }

    async fn get_credential(
        &self,
        _credential_id: CredentialId,
    ) -> Result<Option<ApiCredential>, ApplicationError> {
        Ok(None)
    }

    async fn create_approval_request(
        &self,
        _requesting_principal_id: PrincipalId,
        _requesting_principal_type: PrincipalType,
        _cmd: &CreateApprovalRequestCommand,
        _payload_sha256: &str,
        _expires_at: DateTime<Utc>,
    ) -> Result<ApprovalRequest, ApplicationError> {
        unreachable!()
    }

    async fn decide_approval_request(
        &self,
        _approval_id: ApprovalRequestId,
        _decider: &AuthenticatedPrincipal,
        _approve: bool,
        _decision_reason: Option<&str>,
        _now: DateTime<Utc>,
    ) -> Result<ApprovalRequest, ApplicationError> {
        unreachable!()
    }

    async fn get_approval_request(
        &self,
        _id: ApprovalRequestId,
    ) -> Result<Option<ApprovalRequest>, ApplicationError> {
        Ok(None)
    }

    async fn list_approval_requests(
        &self,
        _status: Option<pallavi_domain::ApprovalStatus>,
        _limit: u32,
    ) -> Result<Vec<ApprovalRequest>, ApplicationError> {
        Ok(vec![])
    }

    async fn append_audit_event(
        &self,
        event: NewSecurityAuditEvent,
    ) -> Result<(), ApplicationError> {
        self.inner
            .lock()
            .unwrap()
            .audit_events
            .push(SecurityAuditEvent {
                id: SecurityAuditEventId::new(),
                event_type: event.event_type,
                outcome: event.outcome,
                principal_id: event.principal_id,
                principal_type: event.principal_type,
                credential_id: event.credential_id,
                action: event.action,
                resource_kind: event.resource_kind,
                resource_id: event.resource_id,
                approval_id: event.approval_id,
                reason: event.reason,
                metadata: event.metadata,
                created_at: Utc::now(),
            });
        Ok(())
    }

    async fn list_audit_events(
        &self,
        _limit: u32,
    ) -> Result<Vec<SecurityAuditEvent>, ApplicationError> {
        Ok(self.inner.lock().unwrap().audit_events.clone())
    }
}

#[async_trait]
impl IdempotencyStore for RouteTestStore {
    async fn begin_request(
        &self,
        endpoint: &str,
        key: &str,
        request_hash: &str,
        owner_id: &str,
        _lease_duration: Duration,
    ) -> Result<IdempotencyBeginOutcome, ApplicationError> {
        let mut st = self.inner.lock().unwrap();
        let k = (endpoint.to_owned(), key.to_owned());
        if let Some((saved_hash, status_code, body)) = st.idempotency.get(&k) {
            if saved_hash != request_hash {
                return Err(ApplicationError::IdempotencyConflict(
                    "Idempotency-Key payload mismatch".to_owned(),
                ));
            }
            if *status_code > 0 {
                return Ok(IdempotencyBeginOutcome::Completed {
                    status_code: *status_code,
                    response_body: body.clone(),
                });
            }
            return Err(ApplicationError::IdempotencyConflict(
                "request in progress".to_owned(),
            ));
        }
        st.idempotency
            .insert(k, (request_hash.to_owned(), 0, json!(null)));
        Ok(IdempotencyBeginOutcome::Acquired(IdempotencyLease {
            endpoint: endpoint.to_owned(),
            key: key.to_owned(),
            owner_id: owner_id.to_owned(),
            fencing_token: 1,
        }))
    }

    async fn fail_request(&self, lease: &IdempotencyLease) -> Result<(), ApplicationError> {
        self.inner
            .lock()
            .unwrap()
            .idempotency
            .remove(&(lease.endpoint.clone(), lease.key.clone()));
        Ok(())
    }
}

fn spawn_scripted_gemini_sse(
    responses: Vec<Vec<(u64, String)>>,
) -> (String, tokio::task::JoinHandle<()>) {
    let std_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let addr = std_listener.local_addr().unwrap();
    let mut queue: VecDeque<Vec<(u64, String)>> = responses.into();
    let handle = tokio::spawn(async move {
        let listener = TcpListener::from_std(std_listener).unwrap();
        while let Some(chunks) = queue.pop_front() {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let _ = socket.read(&mut buf).await.unwrap();
            let _ = socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                )
                .await;
            for (delay_ms, payload) in chunks {
                if delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                }
                if socket.write_all(payload.as_bytes()).await.is_err() {
                    break;
                }
            }
        }
    });
    (format!("http://{addr}"), handle)
}

fn build_test_router(
    store: Arc<RouteTestStore>,
    gemini_base_url: String,
    api_key: Option<&str>,
) -> axum::Router {
    let readiness = Arc::new(CheckReadinessUseCase::new(vec![Arc::new(UpProbe)]));
    let sec_uc = Arc::new(SecurityGovernanceUseCase::new(
        store.clone(),
        None,
        None,
        Duration::from_secs(900),
    ));
    let mut cfg = GeminiModelConfig::with_defaults(
        api_key.map(RedactedString::new),
        "gemini-3.8-flash".to_owned(),
        Duration::from_secs(10),
    );
    cfg.base_url = gemini_base_url;
    let model_provider = Arc::new(GeminiModelProvider::from_config(&cfg).unwrap());
    let settings = AgentRuntimeSettings {
        delta_flush_interval: Duration::from_millis(10),
        heartbeat_interval: Duration::from_millis(50),
        run_timeout: Duration::from_secs(10),
        ..AgentRuntimeSettings::default()
    };
    let compiler = Arc::new(AgentContextCompiler::new(None, settings.clone()));
    let session_mgr = Arc::new(AgentSessionManager::new(
        store.clone(),
        Some(store.clone()),
        DEFAULT_AGENT_KEY.to_owned(),
    ));
    let supervisor = AgentRuntimeSupervisor::new(
        store.clone(),
        model_provider.clone(),
        compiler,
        Some(store.clone()),
        settings,
    );
    let state = AppState::new(readiness)
        .with_security_services(SecurityServices {
            use_case: sec_uc,
            repo: store.clone(),
            auth_enabled: true,
        })
        .with_agent_services(AgentServices {
            session_manager: session_mgr,
            supervisor,
            model_provider,
            idempotency: Some(store),
            sse_heartbeat_interval: Duration::from_secs(15),
        });
    build_router(
        state,
        &CorsConfig {
            allowed_origins: vec!["http://127.0.0.1:3000".to_owned()],
        },
        Duration::from_secs(30),
    )
    .unwrap()
}

async fn json_request(
    app: &axum::Router,
    method: Method,
    path: &str,
    token: Option<&str>,
    extra_headers: &[(&str, &str)],
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(path);
    if let Some(t) = token {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {t}"));
    }
    for (k, v) in extra_headers {
        builder = builder.header(*k, *v);
    }
    let req_body = match body {
        Some(v) => {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Body::from(v.to_string())
        }
        None => Body::empty(),
    };
    let resp = app
        .clone()
        .oneshot(builder.body(req_body).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let parsed = if bytes.is_empty() {
        json!(null)
    } else {
        serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&bytes).into_owned()}))
    };
    (status, parsed)
}

#[tokio::test]
async fn agent_routes_enforce_auth_session_isolation_and_honest_unconfigured_status() {
    let store = Arc::new(RouteTestStore::new());
    let alice_caps: BTreeSet<Capability> = RoleTemplate::HumanUser.default_capabilities();
    let limited_caps: BTreeSet<Capability> = [Capability::MemoryRead].into_iter().collect();
    let (_alice, alice_tok) = store.seed_user("alice", alice_caps.clone());
    let (_bob, bob_tok) = store.seed_user("bob", alice_caps);
    let (_limited, limited_tok) = store.seed_user("limited", limited_caps);

    let app = build_test_router(store, "http://127.0.0.1:9".to_owned(), None);

    let (st, health) = json_request(
        &app,
        Method::GET,
        "/api/v1/agent/health",
        Some(&alice_tok),
        &[],
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(health["configured"], json!(false));
    assert_eq!(health["status"], json!("unconfigured"));

    // Unauthenticated rejected 401
    let (st, _) = json_request(
        &app,
        Method::POST,
        "/api/v1/agent/sessions",
        None,
        &[],
        Some(json!({})),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    // Missing capability rejected 403
    let (st, _) = json_request(
        &app,
        Method::POST,
        "/api/v1/agent/sessions",
        Some(&limited_tok),
        &[],
        Some(json!({})),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // Alice creates session; Bob cannot inspect or run in it
    let (st, sess) = json_request(
        &app,
        Method::POST,
        "/api/v1/agent/sessions",
        Some(&alice_tok),
        &[],
        Some(json!({"title": "Private Session"})),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let sid = sess["id"].as_str().unwrap();

    let (st, bob_list) = json_request(
        &app,
        Method::GET,
        "/api/v1/agent/sessions",
        Some(&bob_tok),
        &[],
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(bob_list["sessions"].as_array().unwrap().len(), 0);

    let (st, _) = json_request(
        &app,
        Method::GET,
        &format!("/api/v1/agent/sessions/{sid}"),
        Some(&bob_tok),
        &[],
        None,
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    // Unconfigured Gemini fails clearly with 503 configuration_error without fallback
    let (st, err) = json_request(
        &app,
        Method::POST,
        &format!("/api/v1/agent/sessions/{sid}/runs"),
        Some(&alice_tok),
        &[],
        Some(json!({"input": "Hello"})),
    )
    .await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(err["error"]["code"], json!("configuration_error"));
}

async fn fetch_sse_text(
    app: &axum::Router,
    run_id: &str,
    token: &str,
    last_event_id: Option<&str>,
) -> String {
    let mut builder = Request::builder()
        .method(Method::GET)
        .uri(format!("/api/v1/agent/runs/{run_id}/events"))
        .header(header::AUTHORIZATION, format!("Bearer {token}"));
    if let Some(id) = last_event_id {
        builder = builder.header("Last-Event-ID", id);
    }
    let resp = app
        .clone()
        .oneshot(builder.body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[tokio::test]
async fn agent_sse_streams_replays_last_event_id_and_enforces_sequential_conflict() {
    let store = Arc::new(RouteTestStore::new());
    let alice_caps: BTreeSet<Capability> = RoleTemplate::HumanUser.default_capabilities();
    let (_alice, alice_tok) = store.seed_user("alice", alice_caps);

    let (gemini_url, _gemini_srv) = spawn_scripted_gemini_sse(vec![vec![
        (25, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hello \"}]}}]}\n\n".to_owned()),
        (45, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"SSE\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":6,\"candidatesTokenCount\":2,\"totalTokenCount\":8}}\n\n".to_owned()),
    ]]);
    let app = build_test_router(store, gemini_url, Some("mock-route-gemini-key"));

    let (st, sess) = json_request(
        &app,
        Method::POST,
        "/api/v1/agent/sessions",
        Some(&alice_tok),
        &[],
        Some(json!({"title": "SSE Session"})),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED);
    let sid = sess["id"].as_str().unwrap();

    let (st, run_body) = json_request(
        &app,
        Method::POST,
        &format!("/api/v1/agent/sessions/{sid}/runs"),
        Some(&alice_tok),
        &[("Idempotency-Key", "run-idem-1")],
        Some(json!({"input": "Stream test"})),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let rid = run_body["run"]["id"].as_str().unwrap().to_owned();

    let (st, replay_body) = json_request(
        &app,
        Method::POST,
        &format!("/api/v1/agent/sessions/{sid}/runs"),
        Some(&alice_tok),
        &[("Idempotency-Key", "run-idem-1")],
        Some(json!({"input": "Stream test"})),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    assert_eq!(replay_body["run"]["id"], json!(rid));

    let (st, _) = json_request(
        &app,
        Method::POST,
        &format!("/api/v1/agent/sessions/{sid}/runs"),
        Some(&alice_tok),
        &[],
        Some(json!({"input": "Blocked concurrent"})),
    )
    .await;
    assert_eq!(st, StatusCode::CONFLICT);

    let sse_text = fetch_sse_text(&app, &rid, &alice_tok, None).await;
    assert!(sse_text.contains("event: run.queued"));
    assert!(sse_text.contains("event: message.delta"));
    assert!(sse_text.contains("event: run.completed"));

    let replay_text = fetch_sse_text(&app, &rid, &alice_tok, Some("2")).await;
    assert!(!replay_text.contains("id: 1\n"));
    assert!(!replay_text.contains("id: 2\n"));
    assert!(replay_text.contains("event: run.completed"));

    let (st, msgs) = json_request(
        &app,
        Method::GET,
        &format!("/api/v1/agent/sessions/{sid}/messages"),
        Some(&alice_tok),
        &[],
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let items = msgs["messages"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["content"], json!("Stream test"));
    assert_eq!(items[1]["content"], json!("Hello SSE"));
}

async fn assert_run_reaches_status(app: &axum::Router, token: &str, run_id: &str, expected: &str) {
    for _ in 0..40 {
        let (st, val) = json_request(
            app,
            Method::GET,
            &format!("/api/v1/agent/runs/{run_id}"),
            Some(token),
            &[],
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        if val["run"]["status"] == json!(expected) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    panic!("run {run_id} did not reach status '{expected}'");
}

#[tokio::test]
async fn sse_tcp_disconnect_preserves_run_and_explicit_cancel_stops_stream() {
    let store = Arc::new(RouteTestStore::new());
    let alice_caps: BTreeSet<Capability> = RoleTemplate::HumanUser.default_capabilities();
    let (_alice, alice_tok) = store.seed_user("alice", alice_caps);

    let (gemini_url, _gemini_srv) = spawn_scripted_gemini_sse(vec![
        vec![
            (30, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"First \"}]}}]}\n\n".to_owned()),
            (80, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Done\"}]},\"finishReason\":\"STOP\"}]}\n\n".to_owned()),
        ],
        vec![
            (30, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Part 1 \"}]}}]}\n\n".to_owned()),
            (2500, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Never\"}]}}]}\n\n".to_owned()),
        ],
    ]);
    let app = build_test_router(store, gemini_url, Some("mock-tcp-key"));
    let api_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api_addr = api_listener.local_addr().unwrap();
    let app_srv = app.clone();
    let _srv = tokio::spawn(async move {
        axum::serve(api_listener, app_srv).await.unwrap();
    });

    let (_, sess) = json_request(
        &app,
        Method::POST,
        "/api/v1/agent/sessions",
        Some(&alice_tok),
        &[],
        Some(json!({})),
    )
    .await;
    let sid = sess["id"].as_str().unwrap();

    let (_, run1) = json_request(
        &app,
        Method::POST,
        &format!("/api/v1/agent/sessions/{sid}/runs"),
        Some(&alice_tok),
        &[],
        Some(json!({"input": "Disconnect test"})),
    )
    .await;
    let rid1 = run1["run"]["id"].as_str().unwrap();

    let sse_req = format!(
        "GET /api/v1/agent/runs/{rid1}/events HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {alice_tok}\r\nAccept: text/event-stream\r\n\r\n"
    );
    let mut sse_tcp = TcpStream::connect(api_addr).await.unwrap();
    sse_tcp.write_all(sse_req.as_bytes()).await.unwrap();
    let mut first_bytes = vec![0u8; 512];
    let _ = sse_tcp.read(&mut first_bytes).await.unwrap();
    drop(sse_tcp);

    assert_run_reaches_status(&app, &alice_tok, rid1, "completed").await;

    let (_, run2) = json_request(
        &app,
        Method::POST,
        &format!("/api/v1/agent/sessions/{sid}/runs"),
        Some(&alice_tok),
        &[],
        Some(json!({"input": "Cancel test"})),
    )
    .await;
    let rid2 = run2["run"]["id"].as_str().unwrap();
    tokio::time::sleep(Duration::from_millis(20)).await;

    let (st, cancel_val) = json_request(
        &app,
        Method::POST,
        &format!("/api/v1/agent/runs/{rid2}/cancel"),
        Some(&alice_tok),
        &[],
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(cancel_val["run"]["status"], json!("cancelled"));
}

#[tokio::test]
async fn startup_personality_profile_flag_and_fail_fast_preserve_m07_1_compatibility() {
    let disabled_cfg = pallavi_infrastructure::PersonalityConfig {
        enabled: false,
        manifest_path: std::path::PathBuf::from("missing/manifest.json"),
        profile_version: "1.0.0".to_owned(),
    };
    let disabled_loaded = AppState::load_startup_personality(&disabled_cfg)
        .expect("disabled feature flag must not load or fail");
    assert!(disabled_loaded.is_none());

    let enabled_cfg = pallavi_infrastructure::PersonalityConfig {
        enabled: true,
        manifest_path: std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../llm/personalities/manifest.json"),
        profile_version: "1.0.0".to_owned(),
    };
    let enabled_loaded = AppState::load_startup_personality(&enabled_cfg)
        .expect("enabled startup loading of repository profile must succeed")
        .expect("profile must be present when enabled");
    assert_eq!(enabled_loaded.profile.profile_id, "pallavi");
    assert_eq!(enabled_loaded.profile.profile_version, "1.0.0");
    assert!(!enabled_loaded.profile.identity.is_real_sai_pallavi);

    let state = AppState::new(Arc::new(CheckReadinessUseCase::new(vec![Arc::new(
        UpProbe,
    )])))
    .with_personality_profile(Some(enabled_loaded));
    let app = build_router(
        state,
        &CorsConfig {
            allowed_origins: Vec::new(),
        },
        Duration::from_secs(5),
    )
    .expect("build router");
    let (status, health) =
        json_request(&app, Method::GET, "/api/v1/health/live", None, &[], None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(health["status"], json!("ok"));

    let invalid_enabled = pallavi_infrastructure::PersonalityConfig {
        enabled: true,
        manifest_path: std::path::PathBuf::from("nonexistent/manifest.json"),
        profile_version: "1.0.0".to_owned(),
    };
    let startup_err = AppState::load_startup_personality(&invalid_enabled)
        .expect_err("enabled startup must fail fast on missing manifest");
    assert!(matches!(
        startup_err,
        pallavi_infrastructure::PersonalityLoadError::ManifestRead { .. }
    ));
}
