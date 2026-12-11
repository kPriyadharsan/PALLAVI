//! Live PostgreSQL integration tests for Milestone 02.1 transactional ingestion, outbox leases,
//! dead-lettering, and request-level idempotency.
//!
//! Marked `#[ignore]` so unit test suites run cleanly without Docker.
//! Run when PostgreSQL is up via:
//! `cargo test -p sallavi-infrastructure --test postgres_ingestion -- --ignored`

use std::time::Duration;

use chrono::Utc;
use sallavi_application::{
    IdempotencyBeginOutcome, IdempotencyStore, ListMemoriesQuery, MemoryRepository,
    OutboxRepository, TransactionalMemoryStore,
};
use sallavi_domain::{
    MemoryId, MemoryRecord, MemorySource, MemoryType, NewMemoryRecord, NewMemorySource,
    OutboxEvent, OutboxStatus, SourceKind, sha256_hex,
};
use sallavi_infrastructure::{
    AppConfig, PgIdempotencyStore, PgMemoryRepository, PgOutboxRepository,
    PgTransactionalMemoryStore, connect_pool, run_migrations,
};
use serde_json::json;
use sqlx::PgPool;

async fn setup_pg() -> (
    PgPool,
    PgMemoryRepository,
    PgTransactionalMemoryStore,
    PgOutboxRepository,
    PgIdempotencyStore,
) {
    let config = AppConfig::from_env().expect("DATABASE_URL must be configured in .env");
    let pool = connect_pool(&config.database)
        .await
        .expect("PostgreSQL must be reachable");
    run_migrations(&pool)
        .await
        .expect("migrations must succeed");

    (
        pool.clone(),
        PgMemoryRepository::new(pool.clone()),
        PgTransactionalMemoryStore::new(pool.clone()),
        PgOutboxRepository::new(pool.clone()),
        PgIdempotencyStore::new(pool),
    )
}

#[tokio::test]
#[ignore = "requires live PostgreSQL instance"]
async fn persists_source_memories_and_outbox_atomically_and_deletes_with_event() {
    let (_pool, repo, store, outbox_repo, _idem) = setup_pg().await;

    let source = MemorySource::new(NewMemorySource {
        kind: SourceKind::Conversation,
        uri: None,
        title: Some("Integration test source".to_owned()),
        external_ref: Some("it-001".to_owned()),
        metadata: json!({"test": true}),
    })
    .unwrap();

    let mem = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Fact,
        content: "Integration test memory record".to_owned(),
        source: "conversation".to_owned(),
        source_id: Some(source.id),
        importance: 0.85,
        confidence: 0.95,
        metadata: json!({"entities": ["SALLAVI"]}),
    })
    .unwrap();

    let created_event = OutboxEvent::memory_created(&mem);

    store
        .save_ingested_batch(
            &source,
            std::slice::from_ref(&mem),
            std::slice::from_ref(&created_event),
        )
        .await
        .expect("transactional batch save");

    let fetched = repo
        .find_by_id(mem.id)
        .await
        .expect("query memory")
        .expect("memory must exist");
    assert_eq!(fetched.source_id, Some(source.id));

    let page = repo
        .list_page(ListMemoriesQuery {
            memory_type: Some(MemoryType::Fact),
            limit: 10,
            offset: 0,
        })
        .await
        .expect("list memories");
    assert!(page.items.iter().any(|item| item.id == mem.id));

    let claimed = outbox_repo
        .claim_pending("worker-it-1", Duration::from_secs(30), 50)
        .await
        .expect("claim pending");
    assert!(claimed.iter().any(|ev| ev.id == created_event.id));
    assert!(
        outbox_repo
            .mark_processed(created_event.id, "worker-it-1")
            .await
            .expect("mark processed")
    );
    // Idempotent second completion succeeds
    assert!(
        outbox_repo
            .mark_processed(created_event.id, "worker-it-1")
            .await
            .expect("idempotent mark processed")
    );

    let delete_event = OutboxEvent::memory_deleted(mem.id, mem.source_id);
    let deleted = store
        .delete_memory_with_event(mem.id, &delete_event)
        .await
        .expect("transactional delete");
    assert!(deleted);

    assert!(repo.find_by_id(mem.id).await.unwrap().is_none());

    let delete_claimed = outbox_repo
        .claim_pending("worker-it-1", Duration::from_secs(30), 50)
        .await
        .expect("claim delete event");
    let claimed_del = delete_claimed
        .into_iter()
        .find(|ev| ev.id == delete_event.id)
        .expect("delete outbox event must exist");
    assert_eq!(claimed_del.status, OutboxStatus::Processing);
    assert_eq!(claimed_del.locked_by.as_deref(), Some("worker-it-1"));

    let status_after_fail = outbox_repo
        .record_failure(
            delete_event.id,
            "worker-it-1",
            "simulated retry test",
            Utc::now(),
        )
        .await
        .expect("record failure");
    assert_eq!(status_after_fail, OutboxStatus::Failed);
}

#[tokio::test]
#[ignore = "requires live PostgreSQL instance"]
async fn outbox_recovers_expired_leases_prevents_concurrent_double_claim_and_dead_letters() {
    let (pool, _repo, _store, outbox_repo, _idem) = setup_pg().await;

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
    outbox_repo.create_event(&event).await.unwrap();

    // Concurrent claim by two workers: only one can claim it
    let (c1, c2) = tokio::join!(
        outbox_repo.claim_pending("worker-a", Duration::from_secs(30), 10),
        outbox_repo.claim_pending("worker-b", Duration::from_secs(30), 10),
    );
    let claimed_a = c1.unwrap().into_iter().any(|e| e.id == event.id);
    let claimed_b = c2.unwrap().into_iter().any(|e| e.id == event.id);
    assert!(claimed_a ^ claimed_b);

    // Expire lease in DB and verify worker-c recovers it
    sqlx::query(
        "UPDATE outbox_events SET locked_until = NOW() - INTERVAL '5 seconds' WHERE id = $1",
    )
    .bind(event.id.as_uuid())
    .execute(&pool)
    .await
    .unwrap();

    let recovered = outbox_repo
        .claim_pending("worker-c", Duration::from_secs(30), 10)
        .await
        .unwrap();
    let rec = recovered.into_iter().find(|e| e.id == event.id).unwrap();
    assert_eq!(rec.attempts, 2);
    assert_eq!(rec.locked_by.as_deref(), Some("worker-c"));

    // Failing at attempts == max_attempts transitions to dead_letter and clears lease
    let final_status = outbox_repo
        .record_failure(event.id, "worker-c", "max retries exhausted", Utc::now())
        .await
        .unwrap();
    assert_eq!(final_status, OutboxStatus::DeadLetter);

    let after_dead = outbox_repo
        .claim_pending("worker-d", Duration::from_secs(30), 10)
        .await
        .unwrap();
    assert!(!after_dead.iter().any(|e| e.id == event.id));
}

#[tokio::test]
#[ignore = "requires live PostgreSQL instance"]
async fn idempotency_store_enforces_uniqueness_and_concurrency_in_postgres() {
    let (_pool, _repo, _store, _outbox, idem) = setup_pg().await;
    let key = format!("it-idem-{}", uuid::Uuid::new_v4());
    let hash = sha256_hex(b"sample-request");

    assert_eq!(
        idem.begin_request("POST /api/v1/memories/ingest", &key, &hash)
            .await
            .unwrap(),
        IdempotencyBeginOutcome::Acquired
    );
    // Concurrent in-progress request returns conflict
    assert!(matches!(
        idem.begin_request("POST /api/v1/memories/ingest", &key, &hash)
            .await
            .unwrap_err(),
        sallavi_application::ApplicationError::IdempotencyConflict(_)
    ));

    idem.complete_request(
        "POST /api/v1/memories/ingest",
        &key,
        201,
        &json!({"ok": true}),
    )
    .await
    .unwrap();

    assert_eq!(
        idem.begin_request("POST /api/v1/memories/ingest", &key, &hash)
            .await
            .unwrap(),
        IdempotencyBeginOutcome::Completed {
            status_code: 201,
            response_body: json!({"ok": true})
        }
    );
}

#[tokio::test]
#[ignore = "requires live PostgreSQL instance"]
async fn rolls_back_transaction_when_duplicate_memory_id_conflicts() {
    let (_pool, repo, store, _outbox, _idem) = setup_pg().await;

    let source = MemorySource::new(NewMemorySource {
        kind: SourceKind::Manual,
        uri: None,
        title: Some("Rollback test".to_owned()),
        external_ref: None,
        metadata: json!({}),
    })
    .unwrap();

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

    let err = store
        .save_ingested_batch(&source, &[mem1.clone(), mem2], &events)
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        sallavi_application::ApplicationError::Persistence(_)
    ));
    assert!(repo.find_by_id(mem1.id).await.unwrap().is_none());
}
