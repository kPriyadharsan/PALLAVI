#[path = "common/mod.rs"]
mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use common::run_isolated_pg_test;
use pallavi_application::{
    BootstrapOwnerOutcome, CreateApprovalRequestCommand, CreateManualMemoryInput,
    CreateManualMemoryUseCase, CreateMemoryVersionInput, CreateMemoryVersionUseCase,
    CreatePrincipalCommand, SecurityGovernanceUseCase, SecurityRepository,
};
use pallavi_domain::{
    ApprovalStatus, Capability, MemoryLifecycleStatus, MemoryRecord, MemoryType, OutboxEvent,
    PrincipalType, RoleTemplate, SourceKind, compute_memory_fingerprint, hash_api_token,
};
use pallavi_infrastructure::{PgSecurityStore, PgTransactionalMemoryStore};
use serde_json::{Value, json};
use sqlx::Row;

#[tokio::test]
#[ignore = "requires live isolated PostgreSQL database (PALLAVI_TEST_DATABASE_URL)"]
async fn security_bootstrap_credentials_rotation_and_agent_isolation() {
    run_isolated_pg_test(run_bootstrap_and_agent_test).await;
}

async fn run_bootstrap_and_agent_test(ctx: common::IsolatedTestContext) {
    let store = Arc::new(PgSecurityStore::new(ctx.pool.clone()));
    let uc = SecurityGovernanceUseCase::new(
        store.clone(),
        Some(store),
        Some(Duration::from_secs(3600)),
        Duration::from_secs(900),
    );
    let suffix = uuid::Uuid::new_v4().simple().to_string();
    let owner_key = format!("owner-{suffix}");

    let first = uc
        .bootstrap_owner(&owner_key, "Test Owner", "bootstrap-tok")
        .await
        .unwrap();
    let (owner_principal, owner_token) = match first {
        BootstrapOwnerOutcome::Created {
            principal, token, ..
        } => {
            ctx.tracker.lock().await.track_principal(principal.id.0);
            (principal, token.expose_once().to_owned())
        }
        BootstrapOwnerOutcome::AlreadyBootstrapped { .. } => {
            panic!("pallavi_memory_test should not have leftover bootstrap owner after cleanup");
        }
    };

    let second = uc
        .bootstrap_owner(&owner_key, "Test Owner 2", "bootstrap-tok-2")
        .await
        .unwrap();
    assert!(matches!(
        second,
        BootstrapOwnerOutcome::AlreadyBootstrapped { principal_id, .. }
        if principal_id == owner_principal.id
    ));

    let raw_hash: String = sqlx::query_scalar(
        "SELECT token_hash FROM api_credentials WHERE principal_id = $1 LIMIT 1",
    )
    .bind(owner_principal.id.0)
    .fetch_one(&ctx.pool)
    .await
    .unwrap();
    assert_eq!(raw_hash, hash_api_token(&owner_token));
    assert_ne!(raw_hash, owner_token);

    let authed_owner = uc.authenticate_token(&owner_token).await.unwrap();
    assert_eq!(authed_owner.principal_id, owner_principal.id);
    assert!(authed_owner.has_capability(Capability::SecurityManage));

    verify_agent_credentials_and_boundaries(&ctx, &uc, &authed_owner, &suffix).await;
}

async fn verify_agent_credentials_and_boundaries(
    ctx: &common::IsolatedTestContext,
    uc: &SecurityGovernanceUseCase,
    authed_owner: &pallavi_domain::AuthenticatedPrincipal,
    suffix: &str,
) {
    let agent = uc
        .create_principal(
            authed_owner,
            CreatePrincipalCommand {
                external_key: format!("agent-{suffix}"),
                display_name: "Test Agent".to_owned(),
                principal_type: PrincipalType::Agent,
                role_template: RoleTemplate::Agent,
                owner_principal_id: Some(authed_owner.principal_id),
                explicit_capabilities: None,
            },
        )
        .await
        .unwrap();
    ctx.tracker.lock().await.track_principal(agent.id.0);
    assert!(!agent.capabilities.contains(&Capability::MemoryDelete));
    assert!(!agent.capabilities.contains(&Capability::ApprovalsManage));

    let (cred1, tok1) = uc
        .create_credential(
            authed_owner,
            agent.id,
            "agent-v1".to_owned(),
            None,
            None,
            None,
        )
        .await
        .unwrap();
    let t1_raw = tok1.expose_once().to_owned();
    let authed_agent = uc.authenticate_token(&t1_raw).await.unwrap();
    assert_eq!(authed_agent.principal_id, agent.id);
    assert_eq!(authed_agent.principal_type, PrincipalType::Agent);

    let (cred2, tok2) = uc
        .rotate_credential(
            authed_owner,
            cred1.id,
            Some("agent-v2".to_owned()),
            None,
            None,
        )
        .await
        .unwrap();
    let t2_raw = tok2.expose_once().to_owned();
    assert!(uc.authenticate_token(&t1_raw).await.is_err());
    assert!(uc.authenticate_token(&t2_raw).await.is_ok());

    uc.revoke_credential(authed_owner, cred2.id, "cleanup revoke".to_owned(), None)
        .await
        .unwrap();
    assert!(uc.authenticate_token(&t2_raw).await.is_err());

    let approval = uc
        .create_approval_request(
            &authed_agent,
            CreateApprovalRequestCommand {
                action: "memory.version".to_owned(),
                resource_kind: "memory".to_owned(),
                resource_ids: vec![uuid::Uuid::new_v4().to_string()],
                expected_fingerprints: BTreeMap::new(),
                payload: json!({"target_memory_id": "none"}),
                reason: "test".to_owned(),
                ttl: None,
            },
        )
        .await
        .unwrap();
    ctx.tracker.lock().await.track_approval(approval.id.0);
    assert!(
        uc.decide_approval_request(&authed_agent, approval.id, true, Some("self"))
            .await
            .is_err()
    );
}

#[tokio::test]
#[ignore = "requires live isolated PostgreSQL database (PALLAVI_TEST_DATABASE_URL)"]
async fn security_anti_toctou_single_use_approval_and_immutable_audit_log() {
    run_isolated_pg_test(run_toctou_and_audit_test).await;
}

async fn run_toctou_and_audit_test(ctx: common::IsolatedTestContext) {
    let store = Arc::new(PgSecurityStore::new(ctx.pool.clone()));
    let uc = Arc::new(SecurityGovernanceUseCase::new(
        store.clone(),
        Some(store.clone()),
        None,
        Duration::from_secs(900),
    ));
    let tx_store = Arc::new(PgTransactionalMemoryStore::new(ctx.pool.clone()));
    let create_uc = CreateManualMemoryUseCase::new(tx_store.clone());
    let version_uc = CreateMemoryVersionUseCase::new(tx_store);

    let suffix = uuid::Uuid::new_v4().simple().to_string();
    let Bootstrapped {
        owner_id,
        owner_token,
    } = setup_owner(&uc, &format!("owner-{suffix}")).await;
    ctx.tracker.lock().await.track_principal(owner_id.0);
    let caller = uc.authenticate_token(&owner_token).await.unwrap();

    let created = create_uc
        .execute(CreateManualMemoryInput {
            memory_type: MemoryType::Fact,
            content: "User deploys services with Docker Compose.".to_owned(),
            source_type: SourceKind::Manual,
            source_title: Some("ops-note".to_owned()),
            external_ref: None,
            importance: Some(0.7),
            confidence: Some(0.9),
            metadata: Value::Null,
            valid_from: None,
            valid_until: None,
        })
        .await
        .unwrap();
    ctx.tracker
        .lock()
        .await
        .track_memory(created.memory.id.as_uuid());
    ctx.tracker
        .lock()
        .await
        .track_source(created.source.id.as_uuid());

    let versioned = verify_stale_fingerprint_rejection(
        &ctx,
        &uc,
        &caller,
        &created.memory,
        created.source.id,
        &version_uc,
    )
    .await;

    verify_concurrent_single_use_and_audit(
        &ctx,
        &store,
        &uc,
        &caller,
        &versioned,
        created.source.id,
    )
    .await;
    let _unused: (BTreeSet<Capability>, MemoryLifecycleStatus) =
        (BTreeSet::new(), MemoryLifecycleStatus::Active);
}

async fn verify_stale_fingerprint_rejection(
    ctx: &common::IsolatedTestContext,
    uc: &SecurityGovernanceUseCase,
    caller: &pallavi_domain::AuthenticatedPrincipal,
    original: &MemoryRecord,
    source_id: pallavi_domain::MemorySourceId,
    version_uc: &CreateMemoryVersionUseCase,
) -> MemoryRecord {
    let mut fps = BTreeMap::new();
    fps.insert(
        original.id.to_string(),
        compute_memory_fingerprint(original),
    );
    let stale_approval = uc
        .create_approval_request(
            caller,
            CreateApprovalRequestCommand {
                action: "memory.delete".to_owned(),
                resource_kind: "memory".to_owned(),
                resource_ids: vec![original.id.to_string()],
                expected_fingerprints: fps,
                payload: json!({"memory_id": original.id.to_string()}),
                reason: "delete check".to_owned(),
                ttl: None,
            },
        )
        .await
        .unwrap();
    ctx.tracker.lock().await.track_approval(stale_approval.id.0);
    uc.decide_approval_request(caller, stale_approval.id, true, Some("approved"))
        .await
        .unwrap();

    let versioned = version_uc
        .execute(CreateMemoryVersionInput {
            target_memory_id: original.id,
            memory_type: None,
            content: "User deploys services with Podman and Docker Compose.".to_owned(),
            source_type: SourceKind::Manual,
            source_title: None,
            external_ref: None,
            importance: None,
            confidence: None,
            metadata: Value::Null,
            valid_from: None,
            valid_until: None,
            old_valid_until: None,
            supersession_reason: Some("updated runtime".to_owned()),
        })
        .await
        .unwrap();
    ctx.tracker
        .lock()
        .await
        .track_memory(versioned.new_version.id.as_uuid());
    ctx.tracker
        .lock()
        .await
        .track_source(versioned.source.id.as_uuid());

    let err = uc
        .delete_memory_protected(
            caller,
            original.id,
            stale_approval.id,
            &OutboxEvent::memory_deleted(original.id, Some(source_id)),
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("changed") || err.to_string().contains("stale"));
    versioned.new_version
}

async fn verify_concurrent_single_use_and_audit(
    ctx: &common::IsolatedTestContext,
    store: &PgSecurityStore,
    uc: &SecurityGovernanceUseCase,
    caller: &pallavi_domain::AuthenticatedPrincipal,
    target: &MemoryRecord,
    source_id: pallavi_domain::MemorySourceId,
) {
    let mut fps_v2 = BTreeMap::new();
    fps_v2.insert(target.id.to_string(), compute_memory_fingerprint(target));
    let fresh_approval = uc
        .create_approval_request(
            caller,
            CreateApprovalRequestCommand {
                action: "memory.delete".to_owned(),
                resource_kind: "memory".to_owned(),
                resource_ids: vec![target.id.to_string()],
                expected_fingerprints: fps_v2,
                payload: json!({"memory_id": target.id.to_string()}),
                reason: "delete v2".to_owned(),
                ttl: None,
            },
        )
        .await
        .unwrap();
    ctx.tracker.lock().await.track_approval(fresh_approval.id.0);
    uc.decide_approval_request(caller, fresh_approval.id, true, Some("ok"))
        .await
        .unwrap();

    let ev1 = OutboxEvent::memory_deleted(target.id, Some(source_id));
    let ev2 = OutboxEvent::memory_deleted(target.id, Some(source_id));
    let (r1, r2) = tokio::join!(
        uc.delete_memory_protected(caller, target.id, fresh_approval.id, &ev1),
        uc.delete_memory_protected(caller, target.id, fresh_approval.id, &ev2)
    );
    let successes = [r1.as_ref().ok().copied(), r2.as_ref().ok().copied()]
        .into_iter()
        .flatten()
        .filter(|&b| b)
        .count();
    assert_eq!(
        successes, 1,
        "single-use approval must allow exactly 1 delete"
    );

    let final_req = store
        .get_approval_request(fresh_approval.id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(final_req.status, ApprovalStatus::Consumed);

    let audit_id: uuid::Uuid =
        sqlx::query_scalar("SELECT id FROM security_audit_events ORDER BY created_at DESC LIMIT 1")
            .fetch_one(&ctx.pool)
            .await
            .unwrap();
    let upd_err = sqlx::query("UPDATE security_audit_events SET reason = 'tampered' WHERE id = $1")
        .bind(audit_id)
        .execute(&ctx.pool)
        .await
        .unwrap_err();
    assert!(upd_err.to_string().contains("append-only"));
    let del_err = sqlx::query("DELETE FROM security_audit_events WHERE id = $1")
        .bind(audit_id)
        .execute(&ctx.pool)
        .await
        .unwrap_err();
    assert!(del_err.to_string().contains("append-only"));

    let row = sqlx::query("SELECT event_type, outcome FROM security_audit_events WHERE id = $1")
        .bind(audit_id)
        .fetch_one(&ctx.pool)
        .await
        .unwrap();
    let _etype: String = row.try_get("event_type").unwrap();
    let _outcome: String = row.try_get("outcome").unwrap();
}

struct Bootstrapped {
    owner_id: pallavi_domain::PrincipalId,
    owner_token: String,
}

async fn setup_owner(uc: &SecurityGovernanceUseCase, key: &str) -> Bootstrapped {
    match uc.bootstrap_owner(key, "Owner", "tok").await.unwrap() {
        BootstrapOwnerOutcome::Created {
            principal, token, ..
        } => Bootstrapped {
            owner_id: principal.id,
            owner_token: token.expose_once().to_owned(),
        },
        BootstrapOwnerOutcome::AlreadyBootstrapped { .. } => {
            panic!("isolated test DB unexpectedly had bootstrap owner")
        }
    }
}
