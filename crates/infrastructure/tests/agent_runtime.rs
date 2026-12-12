mod common;

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pallavi_application::{
    AgentContextCompiler, AgentRuntimeRepository, AgentRuntimeSettings, AgentRuntimeSupervisor,
    AgentSessionManager, BootstrapOwnerOutcome, CreatePrincipalCommand, DeferredRunIdempotency,
    IdempotencyBeginOutcome, IdempotencyStore, PendingRunIdempotency, SecurityGovernanceUseCase,
    SecurityRepository,
};
use pallavi_domain::{
    AgentMessageRole, AgentRunEventType, AgentRunId, AgentRunStatus, AuthenticatedPrincipal,
    Capability, DEFAULT_AGENT_KEY, DomainError, ExecutionPhase, PrincipalType, RoleTemplate,
    sha256_hex,
};
use pallavi_infrastructure::{
    AppConfig, GeminiModelConfig, GeminiModelProvider, PgAgentRuntimeStore, PgSecurityStore,
    RedactedString,
};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use uuid::Uuid;

use common::run_isolated_pg_test;

async fn setup_test_principals(
    ctx: &common::IsolatedTestContext,
    security: Arc<PgSecurityStore>,
) -> (AuthenticatedPrincipal, AuthenticatedPrincipal) {
    let uc = SecurityGovernanceUseCase::new(security.clone(), None, None, Duration::from_secs(900));
    let suffix = Uuid::new_v4().simple().to_string();
    let owner_auth = match uc
        .bootstrap_owner(
            &format!("agent-test-owner-{suffix}"),
            "Agent Test Owner",
            "agent-test-tok",
        )
        .await
        .expect("bootstrap owner for test")
    {
        BootstrapOwnerOutcome::Created { principal, .. } => {
            ctx.tracker.lock().await.track_principal(principal.id.0);
            AuthenticatedPrincipal {
                principal_id: principal.id,
                external_key: principal.external_key,
                display_name: principal.display_name,
                principal_type: principal.principal_type,
                role_template: principal.role_template,
                credential_id: None,
                effective_capabilities: principal.capabilities,
            }
        }
        BootstrapOwnerOutcome::AlreadyBootstrapped { principal_id, .. } => {
            let p = security.get_principal(principal_id).await.unwrap().unwrap();
            AuthenticatedPrincipal {
                principal_id: p.id,
                external_key: p.external_key,
                display_name: p.display_name,
                principal_type: p.principal_type,
                role_template: p.role_template,
                credential_id: None,
                effective_capabilities: p.capabilities,
            }
        }
    };

    let caps: BTreeSet<Capability> = RoleTemplate::HumanUser.default_capabilities();
    let alice = uc
        .create_principal(
            &owner_auth,
            CreatePrincipalCommand {
                external_key: format!("alice-{suffix}"),
                display_name: "Test Alice".to_owned(),
                principal_type: PrincipalType::Human,
                role_template: RoleTemplate::HumanUser,
                owner_principal_id: Some(owner_auth.principal_id),
                explicit_capabilities: Some(caps.iter().copied().collect()),
            },
        )
        .await
        .expect("create alice principal");
    let bob = uc
        .create_principal(
            &owner_auth,
            CreatePrincipalCommand {
                external_key: format!("bob-{suffix}"),
                display_name: "Test Bob".to_owned(),
                principal_type: PrincipalType::Human,
                role_template: RoleTemplate::HumanUser,
                owner_principal_id: Some(owner_auth.principal_id),
                explicit_capabilities: Some(caps.iter().copied().collect()),
            },
        )
        .await
        .expect("create bob principal");
    {
        let mut tr = ctx.tracker.lock().await;
        tr.track_principal(alice.id.0);
        tr.track_principal(bob.id.0);
    }

    (
        AuthenticatedPrincipal {
            principal_id: alice.id,
            external_key: alice.external_key,
            display_name: alice.display_name,
            principal_type: alice.principal_type,
            role_template: alice.role_template,
            credential_id: None,
            effective_capabilities: alice.capabilities,
        },
        AuthenticatedPrincipal {
            principal_id: bob.id,
            external_key: bob.external_key,
            display_name: bob.display_name,
            principal_type: bob.principal_type,
            role_template: bob.role_template,
            credential_id: None,
            effective_capabilities: bob.capabilities,
        },
    )
}

fn spawn_mock_gemini_server(
    chunks: Vec<(u64, String)>,
) -> (String, tokio::task::JoinHandle<usize>) {
    let std_listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mock Gemini");
    std_listener.set_nonblocking(true).expect("nonblocking");
    let addr = std_listener.local_addr().unwrap();
    let count = Arc::new(Mutex::new(0usize));
    let count_clone = count.clone();

    let handle = tokio::spawn(async move {
        let listener = TcpListener::from_std(std_listener).unwrap();
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = socket.read(&mut buf).await.unwrap();
        *count_clone.lock().unwrap() += 1;

        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        for (delay_ms, payload) in chunks {
            if delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
            }
            if socket.write_all(payload.as_bytes()).await.is_err() {
                break;
            }
        }
        *count_clone.lock().unwrap()
    });
    (format!("http://{addr}"), handle)
}

fn build_supervisor(
    pool: sqlx::PgPool,
    base_url: String,
    api_key: Option<&str>,
) -> (
    Arc<PgAgentRuntimeStore>,
    Arc<AgentSessionManager>,
    Arc<AgentRuntimeSupervisor>,
) {
    let store = Arc::new(PgAgentRuntimeStore::new(pool.clone()));
    let security = Arc::new(PgSecurityStore::new(pool));
    let mut cfg = GeminiModelConfig::with_defaults(
        api_key.map(RedactedString::new),
        "gemini-3.8-flash".to_owned(),
        Duration::from_secs(10),
    );
    cfg.base_url = base_url;
    let provider = Arc::new(GeminiModelProvider::from_config(&cfg).unwrap());
    let settings = AgentRuntimeSettings {
        delta_flush_interval: Duration::from_millis(15),
        heartbeat_interval: Duration::from_millis(50),
        run_timeout: Duration::from_secs(10),
        ..AgentRuntimeSettings::default()
    };
    let compiler = Arc::new(AgentContextCompiler::new(None, settings.clone()));
    let mgr = Arc::new(AgentSessionManager::new(
        store.clone(),
        Some(security.clone()),
        DEFAULT_AGENT_KEY.to_owned(),
    ));
    let supervisor =
        AgentRuntimeSupervisor::new(store.clone(), provider, compiler, Some(security), settings);
    (store, mgr, supervisor)
}

async fn wait_for_terminal_run(
    supervisor: &AgentRuntimeSupervisor,
    caller: &AuthenticatedPrincipal,
    run_id: AgentRunId,
) -> pallavi_domain::AgentRun {
    for _ in 0..80 {
        let (run, _) = supervisor
            .get_run_with_checkpoint(caller, run_id)
            .await
            .unwrap();
        if run.status.is_terminal() {
            return run;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("agent run {run_id} did not reach terminal status");
}

#[tokio::test]
#[ignore = "live PostgreSQL required (PALLAVI_TEST_DATABASE_URL)"]
async fn live_pg_agent_session_isolation_sequential_runs_and_idempotency() {
    run_isolated_pg_test(|ctx| async move {
        let security = Arc::new(PgSecurityStore::new(ctx.pool.clone()));
        let (alice, bob) = setup_test_principals(&ctx, security).await;

        let sse_chunks = vec![
            (
                20,
                "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hello from \"}]}}]}\n\n".to_owned(),
            ),
            (
                40,
                "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"PostgreSQL!\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":9,\"candidatesTokenCount\":3,\"totalTokenCount\":12}}\n\n".to_owned(),
            ),
        ];
        let (base_url, mock_srv) = spawn_mock_gemini_server(sse_chunks);
        let (store, mgr, supervisor) =
            build_supervisor(ctx.pool.clone(), base_url, Some("mock-pg-gemini-key"));

        let s_alice = mgr.create_session(&alice, Some("Alice DB")).await.unwrap();
        let s_bob = mgr.create_session(&bob, Some("Bob DB")).await.unwrap();
        {
            let mut tr = ctx.tracker.lock().await;
            tr.track_agent_session(s_alice.id.0);
            tr.track_agent_session(s_bob.id.0);
        }

        assert!(mgr.get_session(&bob, s_alice.id).await.is_err());

        let endpoint = format!("POST /agent/sessions/{}/runs:{}", s_alice.id.0, alice.principal_id.0);
        let idem_key = format!("agent-it-{}", Uuid::new_v4().simple());
        ctx.tracker
            .lock()
            .await
            .track_idempotency(endpoint.clone(), idem_key.clone());

        let req_hash = sha256_hex(b"hash-a");
        let IdempotencyBeginOutcome::Acquired(lease) = ctx
            .idempotency
            .begin_request(&endpoint, &idem_key, &req_hash, "owner-1", Duration::from_secs(30))
            .await
            .unwrap()
        else {
            panic!("expected fresh idempotency lease");
        };
        let format_body: DeferredRunIdempotency =
            Box::new(|run, _| Ok(json!({"run_id": run.id.0})));
        let created = supervisor
            .start_run(
                &alice,
                s_alice.id,
                "First live turn",
                Some(PendingRunIdempotency {
                    lease,
                    status_code: 202,
                    format_body,
                }),
            )
            .await
            .unwrap();

        let conflict = supervisor
            .start_run(&alice, s_alice.id, "Blocked second turn", None)
            .await;
        assert!(matches!(
            conflict,
            Err(pallavi_application::ApplicationError::Domain(
                DomainError::Conflict(_)
            ))
        ));

        let replay = ctx
            .idempotency
            .begin_request(&endpoint, &idem_key, &req_hash, "owner-2", Duration::from_secs(30))
            .await
            .unwrap();
        assert!(matches!(replay, IdempotencyBeginOutcome::Completed { status_code: 202, .. }));

        let completed_run = wait_for_terminal_run(&supervisor, &alice, created.run.id).await;
        assert_eq!(completed_run.status, AgentRunStatus::Completed);
        assert_eq!(mock_srv.await.unwrap(), 1);

        let msgs = mgr.list_messages(&alice, s_alice.id, 20, 0).await.unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, AgentMessageRole::User);
        assert_eq!(msgs[1].role, AgentMessageRole::Assistant);
        assert_eq!(msgs[1].content, "Hello from PostgreSQL!");
        assert_eq!(store.list_recent_session_messages(s_bob.id, 10).await.unwrap(), vec![]);
    })
    .await;
}

#[tokio::test]
#[ignore = "live PostgreSQL required (PALLAVI_TEST_DATABASE_URL)"]
async fn live_pg_startup_recovery_and_resume_prevents_duplicate_assistant_reply() {
    run_isolated_pg_test(|ctx| async move {
        let security = Arc::new(PgSecurityStore::new(ctx.pool.clone()));
        let (owner, _) = setup_test_principals(&ctx, security).await;

        let sse_chunks = vec![(
            10,
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Resumed cleanly\"}]},\"finishReason\":\"STOP\"}]}\n\n".to_owned(),
        )];
        let (base_url, mock_srv) = spawn_mock_gemini_server(sse_chunks);
        let (store, mgr, supervisor) =
            build_supervisor(ctx.pool.clone(), base_url, Some("mock-pg-recover-key"));
        let session = mgr.create_session(&owner, Some("Crash Recovery")).await.unwrap();
        ctx.tracker.lock().await.track_agent_session(session.id.0);

        let created = store
            .create_queued_run(
                pallavi_application::CreateQueuedRunCommand {
                    session_id: session.id,
                    principal_id: owner.principal_id,
                    agent_definition_id: session.agent_definition_id,
                    user_content: "Will survive restart?".to_owned(),
                    provider: "gemini".to_owned(),
                    model: "gemini-3.8-flash".to_owned(),
                },
                None,
            )
            .await
            .unwrap();
        let stale_run_id: AgentRunId = created.run.id;
        let _ = store.claim_queued_run(stale_run_id, "crashed-worker-pid").await.unwrap();
        sqlx::query(
            "UPDATE agent_runs SET last_heartbeat_at = NOW() - INTERVAL '120 seconds' WHERE id = $1",
        )
        .bind(stale_run_id.0)
        .execute(&ctx.pool)
        .await
        .unwrap();

        let report = supervisor.recover_on_startup().await.unwrap();
        assert!(report.marked_interrupted >= 1);

        let (interrupted_run, cp) = supervisor
            .get_run_with_checkpoint(&owner, stale_run_id)
            .await
            .unwrap();
        assert_eq!(interrupted_run.status, AgentRunStatus::Interrupted);
        assert_eq!(cp.unwrap().execution_phase, ExecutionPhase::RunInterrupted);

        let resumed = supervisor
            .resume_run(&owner, stale_run_id, Some("process restarted"))
            .await
            .unwrap();
        assert_eq!(resumed.run.attempt_number, 2);

        let mut finished = None;
        for _ in 0..80 {
            let (run, _) = supervisor
                .get_run_with_checkpoint(&owner, stale_run_id)
                .await
                .unwrap();
            if run.status.is_terminal() {
                finished = Some(run);
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(finished.unwrap().status, AgentRunStatus::Completed);
        assert_eq!(mock_srv.await.unwrap(), 1);

        let msgs = mgr.list_messages(&owner, session.id, 10, 0).await.unwrap();
        let assistant_count = msgs
            .iter()
            .filter(|m| m.role == AgentMessageRole::Assistant)
            .count();
        assert_eq!(assistant_count, 1);

        let events = supervisor
            .list_run_events_after_internal(stale_run_id, 0)
            .await
            .unwrap();
        assert!(events
            .iter()
            .any(|e| e.event_type == AgentRunEventType::RunInterrupted));
        assert!(events
            .iter()
            .any(|e| e.event_type == AgentRunEventType::RunResumed));
        assert!(events
            .iter()
            .any(|e| e.event_type == AgentRunEventType::RunCompleted));
    })
    .await;
}

#[tokio::test]
#[ignore = "live external Gemini API verification (set PALLAVI_AGENT_LIVE_GEMINI_TEST=true and PALLAVI_GEMINI_API_KEY in .env)"]
async fn live_gemini_smoke_test() {
    let (llm, live_enabled) = match AppConfig::llm_from_env() {
        Ok(v) => v,
        Err(err) => {
            eprintln!("SKIPPING live Gemini smoke test: config error: {err}");
            return;
        }
    };
    if !live_enabled || llm.gemini_api_key.is_none() {
        eprintln!(
            "SKIPPING live Gemini smoke test: set PALLAVI_AGENT_LIVE_GEMINI_TEST=true and PALLAVI_GEMINI_API_KEY in .env to run against live Google Gemini API"
        );
        return;
    }

    let provider = GeminiModelProvider::from_config(&llm.to_gemini_config())
        .expect("build live GeminiModelProvider");
    let req = pallavi_application::ModelRequest {
        system_instruction: include_str!("../../../llm/prompts/agent_runtime_v1.txt").to_owned(),
        messages: vec![pallavi_application::ModelMessage {
            role: pallavi_application::ModelMessageRole::User,
            content: "Reply with exactly: PALLAVI OK".to_owned(),
        }],
        config: pallavi_application::ModelConfiguration {
            model: llm.gemini_model,
            temperature: Some(0.0),
            max_output_tokens: Some(32),
            timeout: Duration::from_secs(30),
        },
    };
    let completion = pallavi_application::ModelProvider::generate_text(&provider, req)
        .await
        .expect("live Gemini generate_text should succeed when configured");
    assert_ne!(completion.content.trim(), "");
}
