//! Live PostgreSQL integration tests for Milestone 02.2 crash recovery,
//! transactional outbox final-attempt dead-lettering, and fenced single-transaction idempotency.
//!
//! Strictly isolated to `PALLAVI_TEST_DATABASE_URL` (never falls back to dev `DATABASE_URL`).
//! Run via:
//! `cargo test -p pallavi-infrastructure --test postgres_ingestion -- --ignored`

mod common;

use std::time::Duration;

use chrono::Utc;
use common::run_isolated_pg_test;
use pallavi_application::{
    ApplicationError, IdempotencyBeginOutcome, IdempotencyCompletion, IdempotencyStore,
    ListMemoriesQuery, MemoryRepository, OutboxRepository, TransactionalMemoryStore,
};
use pallavi_domain::{
    MemoryId, MemoryRecord, MemorySource, MemoryType, NewMemoryRecord, NewMemorySource,
    OutboxEvent, OutboxStatus, SourceKind, sha256_hex,
};
use serde_json::json;

async fn verify_created_memory_and_claim(
    ctx: &common::IsolatedTestContext,
    source: &MemorySource,
    mem: &MemoryRecord,
    created_event: &OutboxEvent,
) {
    let fetched = ctx
        .memory_repo
        .find_by_id(mem.id)
        .await
        .expect("query memory")
        .expect("memory must exist");
    assert_eq!(fetched.source_id, Some(source.id));

    let page = ctx
        .memory_repo
        .list_page(ListMemoriesQuery {
            memory_type: Some(MemoryType::Fact),
            lifecycle_status: None,
            include_historical: false,
            limit: 10,
            offset: 0,
        })
        .await
        .expect("list memories");
    assert!(page.items.iter().any(|item| item.id == mem.id));

    let claimed = ctx
        .outbox_repo
        .claim_pending("worker-it-1", Duration::from_secs(30), 500)
        .await
        .expect("claim pending");
    assert!(claimed.iter().any(|ev| ev.id == created_event.id));
    assert!(
        ctx.outbox_repo
            .mark_processed(created_event.id, "worker-it-1")
            .await
            .expect("mark processed")
    );
    // Second completion after lease release is a safe no-op returning Ok(false)
    assert!(
        !ctx.outbox_repo
            .mark_processed(created_event.id, "worker-it-1")
            .await
            .expect("duplicate mark processed")
    );
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test database (PALLAVI_TEST_DATABASE_URL)"]
async fn persists_source_memories_and_outbox_atomically_and_deletes_with_event() {
    run_isolated_pg_test(|ctx| async move {
        let source = MemorySource::new(NewMemorySource {
            kind: SourceKind::Conversation,
            uri: None,
            title: Some("Integration test source".to_owned()),
            external_ref: Some(format!("it-{}", uuid::Uuid::new_v4())),
            metadata: json!({"test": true}),
        })
        .unwrap();
        ctx.tracker.lock().await.track_source(source.id.as_uuid());

        let mem = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "Integration test memory record".to_owned(),
            source: "conversation".to_owned(),
            source_id: Some(source.id),
            importance: 0.85,
            confidence: 0.95,
            metadata: json!({"entities": ["PALLAVI"]}),
        })
        .unwrap();
        ctx.tracker.lock().await.track_memory(mem.id.as_uuid());

        let created_event = OutboxEvent::memory_created(&mem);
        ctx.tracker
            .lock()
            .await
            .track_outbox_event(created_event.id.as_uuid());

        ctx.tx_store
            .save_ingested_batch(
                &source,
                std::slice::from_ref(&mem),
                std::slice::from_ref(&created_event),
                None,
            )
            .await
            .expect("transactional batch save");

        verify_created_memory_and_claim(&ctx, &source, &mem, &created_event).await;

        let delete_event = OutboxEvent::memory_deleted(mem.id, mem.source_id);
        ctx.tracker
            .lock()
            .await
            .track_outbox_event(delete_event.id.as_uuid());

        let deleted = ctx
            .tx_store
            .delete_memory_with_event(mem.id, &delete_event)
            .await
            .expect("transactional delete");
        assert!(deleted);

        assert!(ctx.memory_repo.find_by_id(mem.id).await.unwrap().is_none());

        let delete_claimed = ctx
            .outbox_repo
            .claim_pending("worker-it-1", Duration::from_secs(30), 500)
            .await
            .expect("claim delete event");
        let claimed_del = delete_claimed
            .into_iter()
            .find(|ev| ev.id == delete_event.id)
            .expect("delete outbox event must exist");
        assert_eq!(claimed_del.status, OutboxStatus::Processing);
        assert_eq!(claimed_del.locked_by.as_deref(), Some("worker-it-1"));

        let status_after_fail = ctx
            .outbox_repo
            .record_failure(
                delete_event.id,
                "worker-it-1",
                "simulated retry test",
                Utc::now(),
            )
            .await
            .expect("record failure");
        assert_eq!(status_after_fail, OutboxStatus::Failed);
    })
    .await;
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test database (PALLAVI_TEST_DATABASE_URL)"]
async fn outbox_recovers_expired_leases_prevents_concurrent_double_claim_and_dead_letters() {
    run_isolated_pg_test(|ctx| async move {
        let dummy = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "Lease recovery test".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.5,
            confidence: 1.0,
            metadata: json!({}),
        })
        .unwrap();

        let mut event = OutboxEvent::memory_created(&dummy);
        event.max_attempts = 2;
        ctx.tracker
            .lock()
            .await
            .track_outbox_event(event.id.as_uuid());
        ctx.outbox_repo.create_event(&event).await.unwrap();

        // Concurrent claim by two workers: only one can claim it
        let (c1, c2) = tokio::join!(
            ctx.outbox_repo
                .claim_pending("worker-a", Duration::from_secs(30), 500),
            ctx.outbox_repo
                .claim_pending("worker-b", Duration::from_secs(30), 500),
        );
        let claimed_a = c1.unwrap().into_iter().any(|e| e.id == event.id);
        let claimed_b = c2.unwrap().into_iter().any(|e| e.id == event.id);
        assert!(claimed_a ^ claimed_b);

        // Expire lease in DB and verify worker-c recovers it
        sqlx::query(
            "UPDATE outbox_events SET locked_until = NOW() - INTERVAL '5 seconds' WHERE id = $1",
        )
        .bind(event.id.as_uuid())
        .execute(&ctx.pool)
        .await
        .unwrap();

        let recovered = ctx
            .outbox_repo
            .claim_pending("worker-c", Duration::from_secs(30), 500)
            .await
            .unwrap();
        let rec = recovered.into_iter().find(|e| e.id == event.id).unwrap();
        assert_eq!(rec.attempts, 2);
        assert_eq!(rec.locked_by.as_deref(), Some("worker-c"));

        // Failing at attempts == max_attempts transitions to dead_letter and clears lease
        let final_status = ctx
            .outbox_repo
            .record_failure(event.id, "worker-c", "max retries exhausted", Utc::now())
            .await
            .unwrap();
        assert_eq!(final_status, OutboxStatus::DeadLetter);

        let after_dead = ctx
            .outbox_repo
            .claim_pending("worker-d", Duration::from_secs(30), 500)
            .await
            .unwrap();
        assert!(!after_dead.iter().any(|e| e.id == event.id));
    })
    .await;
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test database (PALLAVI_TEST_DATABASE_URL)"]
async fn outbox_final_attempt_crash_moves_to_dead_letter_and_rejects_stale_worker() {
    run_isolated_pg_test(|ctx| async move {
        let dummy = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "Final attempt crash test".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.7,
            confidence: 0.9,
            metadata: json!({}),
        })
        .unwrap();

        let mut event = OutboxEvent::memory_created(&dummy);
        event.max_attempts = 1;
        ctx.tracker.lock().await.track_outbox_event(event.id.as_uuid());
        ctx.outbox_repo.create_event(&event).await.unwrap();

        let claimed = ctx
            .outbox_repo
            .claim_pending("worker-crash", Duration::from_secs(30), 500)
            .await
            .unwrap();
        let rec = claimed.into_iter().find(|e| e.id == event.id).unwrap();
        assert_eq!(rec.attempts, 1);
        assert_eq!(rec.max_attempts, 1);

        // Expire lease while on final attempt (attempts == max_attempts).
        sqlx::query(
            "UPDATE outbox_events SET locked_until = NOW() - INTERVAL '5 seconds', last_error = 'prior worker error' WHERE id = $1",
        )
        .bind(event.id.as_uuid())
        .execute(&ctx.pool)
        .await
        .unwrap();

        // Stale worker cannot complete or fail after lease expiry.
        assert!(
            !ctx.outbox_repo
                .mark_processed(event.id, "worker-crash")
                .await
                .unwrap()
        );
        assert!(matches!(
            ctx.outbox_repo
                .record_failure(event.id, "worker-crash", "late fail", Utc::now())
                .await
                .unwrap_err(),
            ApplicationError::Domain(pallavi_domain::DomainError::Conflict(_))
        ));

        let report = ctx.outbox_repo.recover_expired_leases().await.unwrap();
        assert!(report.moved_to_dead_letter >= 1);

        let (status, locked_by, locked_until, last_error): (
            String,
            Option<String>,
            Option<chrono::DateTime<Utc>>,
            Option<String>,
        ) = sqlx::query_as(
            "SELECT status, locked_by, locked_until, last_error FROM outbox_events WHERE id = $1",
        )
        .bind(event.id.as_uuid())
        .fetch_one(&ctx.pool)
        .await
        .unwrap();
        assert_eq!(status, "dead_letter");
        assert!(locked_by.is_none());
        assert!(locked_until.is_none());
        assert!(
            last_error
                .as_deref()
                .unwrap_or_default()
                .contains("prior worker error")
        );
    })
    .await;
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test database (PALLAVI_TEST_DATABASE_URL)"]
async fn idempotency_handles_concurrent_requests_in_postgres() {
    run_isolated_pg_test(|ctx| async move {
        let endpoint = "POST /api/v1/memories";
        let key_conc = format!("it-conc-{}", uuid::Uuid::new_v4());
        ctx.tracker
            .lock()
            .await
            .track_idempotency(endpoint, &key_conc);
        let hash = sha256_hex(b"concurrent-request");

        // Concurrent requests with identical key: exactly one acquires, the other gets Conflict.
        let (res_one, res_two) = tokio::join!(
            ctx.idempotency.begin_request(
                endpoint,
                &key_conc,
                &hash,
                "api-1",
                Duration::from_secs(30)
            ),
            ctx.idempotency.begin_request(
                endpoint,
                &key_conc,
                &hash,
                "api-2",
                Duration::from_secs(30)
            ),
        );
        let acquired_first = matches!(res_one, Ok(IdempotencyBeginOutcome::Acquired(_)))
            && matches!(res_two, Err(ApplicationError::IdempotencyConflict(_)));
        let acquired_second = matches!(res_two, Ok(IdempotencyBeginOutcome::Acquired(_)))
            && matches!(res_one, Err(ApplicationError::IdempotencyConflict(_)));
        assert!(acquired_first ^ acquired_second);
    })
    .await;
}

async fn assert_stale_lease_rolls_back(
    ctx: &common::IsolatedTestContext,
    stale_lease: pallavi_application::IdempotencyLease,
) {
    let stale_mem = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Fact,
        content: "Stale worker memory must roll back".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.9,
        confidence: 0.95,
        metadata: json!({}),
    })
    .unwrap();
    let stale_ev = OutboxEvent::memory_created(&stale_mem);
    {
        let mut tracker = ctx.tracker.lock().await;
        tracker.track_memory(stale_mem.id.as_uuid());
        tracker.track_outbox_event(stale_ev.id.as_uuid());
    }

    let stale_err = ctx
        .tx_store
        .save_manual_memory(
            None,
            &stale_mem,
            &stale_ev,
            Some(&IdempotencyCompletion {
                lease: stale_lease,
                status_code: 201,
                response_body: json!({"stale": true}),
            }),
        )
        .await
        .unwrap_err();
    assert!(matches!(
        stale_err,
        ApplicationError::IdempotencyConflict(_)
    ));
    assert!(
        ctx.memory_repo
            .find_by_id(stale_mem.id)
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test database (PALLAVI_TEST_DATABASE_URL)"]
async fn idempotency_recovers_abandoned_leases_fences_stale_and_commits_atomically() {
    run_isolated_pg_test(|ctx| async move {
        let endpoint = "POST /api/v1/memories";
        let hash = sha256_hex(b"concurrent-request");

        let key_fence = format!("it-fence-{}", uuid::Uuid::new_v4());
        ctx.tracker
            .lock()
            .await
            .track_idempotency(endpoint, &key_fence);

        let stale_lease = match ctx
            .idempotency
            .begin_request(
                endpoint,
                &key_fence,
                &hash,
                "worker-1",
                Duration::from_secs(30),
            )
            .await
            .unwrap()
        {
            IdempotencyBeginOutcome::Acquired(lease) => lease,
            IdempotencyBeginOutcome::Completed { .. } => panic!("expected lease"),
        };

        // Payload mismatch is rejected.
        let wrong_hash = sha256_hex(b"different-request");
        assert!(matches!(
            ctx.idempotency
                .begin_request(
                    endpoint,
                    &key_fence,
                    &wrong_hash,
                    "worker-2",
                    Duration::from_secs(30)
                )
                .await
                .unwrap_err(),
            ApplicationError::IdempotencyConflict(_)
        ));

        // Expire worker-1 lease and let worker-2 recover it.
        sqlx::query(
            "UPDATE ingestion_requests SET lease_expires_at = NOW() - INTERVAL '5 seconds' WHERE endpoint = $1 AND idempotency_key = $2",
        )
        .bind(endpoint)
        .bind(&key_fence)
        .execute(&ctx.pool)
        .await
        .unwrap();

        let fresh_lease = match ctx
            .idempotency
            .begin_request(
                endpoint,
                &key_fence,
                &hash,
                "worker-2",
                Duration::from_secs(30),
            )
            .await
            .unwrap()
        {
            IdempotencyBeginOutcome::Acquired(lease) => lease,
            IdempotencyBeginOutcome::Completed { .. } => panic!("expected takeover lease"),
        };
        assert!(fresh_lease.fencing_token > stale_lease.fencing_token);
        assert_stale_lease_rolls_back(&ctx, stale_lease).await;
    })
    .await;
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test database (PALLAVI_TEST_DATABASE_URL)"]
async fn idempotency_commits_atomically_and_replays_exact_json() {
    run_isolated_pg_test(|ctx| async move {
        let endpoint = "POST /api/v1/memories";
        let key_atomic = format!("it-atomic-{}", uuid::Uuid::new_v4());
        ctx.tracker
            .lock()
            .await
            .track_idempotency(endpoint, &key_atomic);

        let hash = sha256_hex(b"atomic-request");
        let fresh_lease = match ctx
            .idempotency
            .begin_request(
                endpoint,
                &key_atomic,
                &hash,
                "worker-1",
                Duration::from_secs(30),
            )
            .await
            .unwrap()
        {
            IdempotencyBeginOutcome::Acquired(lease) => lease,
            IdempotencyBeginOutcome::Completed { .. } => panic!("expected lease"),
        };

        // Fresh worker commits memory + outbox + exact JSON response in one transaction.
        let fresh_mem = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Preference,
            content: "Exact JSON precision memory".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.9,
            confidence: 0.95,
            metadata: json!({}),
        })
        .unwrap();
        let created_ev = OutboxEvent::memory_created(&fresh_mem);
        {
            let mut tracker = ctx.tracker.lock().await;
            tracker.track_memory(fresh_mem.id.as_uuid());
            tracker.track_outbox_event(created_ev.id.as_uuid());
        }

        let expected_json = json!({
            "memory": {
                "id": fresh_mem.id.as_uuid(),
                "importance": 0.9,
                "confidence": 0.95
            }
        });
        ctx.tx_store
            .save_manual_memory(
                None,
                &fresh_mem,
                &created_ev,
                Some(&IdempotencyCompletion {
                    lease: fresh_lease,
                    status_code: 201,
                    response_body: expected_json.clone(),
                }),
            )
            .await
            .unwrap();

        assert!(
            ctx.memory_repo
                .find_by_id(fresh_mem.id)
                .await
                .unwrap()
                .is_some()
        );
        assert_eq!(
            ctx.idempotency
                .begin_request(
                    endpoint,
                    &key_atomic,
                    &hash,
                    "worker-3",
                    Duration::from_secs(30)
                )
                .await
                .unwrap(),
            IdempotencyBeginOutcome::Completed {
                status_code: 201,
                response_body: expected_json,
            }
        );
    })
    .await;
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test database (PALLAVI_TEST_DATABASE_URL)"]
async fn rolls_back_transaction_when_duplicate_memory_id_conflicts() {
    run_isolated_pg_test(|ctx| async move {
        let endpoint = "POST /api/v1/memories/ingest";
        let key = format!("it-rollback-{}", uuid::Uuid::new_v4());
        ctx.tracker.lock().await.track_idempotency(endpoint, &key);

        let hash = sha256_hex(b"rollback-batch");
        let lease = match ctx
            .idempotency
            .begin_request(endpoint, &key, &hash, "worker-rb", Duration::from_secs(30))
            .await
            .unwrap()
        {
            IdempotencyBeginOutcome::Acquired(lease) => lease,
            IdempotencyBeginOutcome::Completed { .. } => panic!("expected acquired"),
        };

        let source = MemorySource::new(NewMemorySource {
            kind: SourceKind::Manual,
            uri: None,
            title: Some("Rollback test".to_owned()),
            external_ref: None,
            metadata: json!({}),
        })
        .unwrap();
        ctx.tracker.lock().await.track_source(source.id.as_uuid());

        let mut mem1 = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "First memory".to_owned(),
            source: "manual".to_owned(),
            source_id: Some(source.id),
            importance: 0.8,
            confidence: 0.9,
            metadata: json!({}),
        })
        .unwrap();
        let mut mem2 = mem1.clone();
        mem2.id = MemoryId::from_uuid(mem1.id.as_uuid());
        mem1.source_id = Some(source.id);

        let events = vec![
            OutboxEvent::memory_created(&mem1),
            OutboxEvent::memory_created(&mem2),
        ];

        let err = ctx
            .tx_store
            .save_ingested_batch(
                &source,
                &[mem1.clone(), mem2],
                &events,
                Some(&IdempotencyCompletion {
                    lease,
                    status_code: 201,
                    response_body: json!({"should_not_commit": true}),
                }),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, ApplicationError::Persistence(_)));
        assert!(ctx.memory_repo.find_by_id(mem1.id).await.unwrap().is_none());

        let status: String = sqlx::query_scalar(
            "SELECT status FROM ingestion_requests WHERE endpoint = $1 AND idempotency_key = $2",
        )
        .bind(endpoint)
        .bind(&key)
        .fetch_one(&ctx.pool)
        .await
        .unwrap();
        assert_eq!(status, "in_progress");
    })
    .await;
}
