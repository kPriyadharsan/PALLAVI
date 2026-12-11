//! Live PostgreSQL integration tests for Milestone 02 transactional ingestion & outbox.
//!
//! Marked `#[ignore]` so unit test suites run cleanly without Docker.
//! Run when PostgreSQL is up via:
//! `cargo test -p sallavi-infrastructure --test postgres_ingestion -- --ignored`

use chrono::Utc;
use sallavi_application::{
    ListMemoriesQuery, MemoryRepository, OutboxRepository, TransactionalMemoryStore,
};
use sallavi_domain::{
    MemoryId, MemoryRecord, MemorySource, MemoryType, NewMemoryRecord, NewMemorySource,
    OutboxEvent, OutboxStatus, SourceKind,
};
use sallavi_infrastructure::{
    AppConfig, PgMemoryRepository, PgOutboxRepository, PgTransactionalMemoryStore, connect_pool,
    run_migrations,
};
use serde_json::json;

async fn setup_pg() -> (
    PgMemoryRepository,
    PgTransactionalMemoryStore,
    PgOutboxRepository,
) {
    let config = AppConfig::from_env().expect("DATABASE_URL must be configured in .env");
    let pool = connect_pool(&config.database)
        .await
        .expect("PostgreSQL must be reachable");
    run_migrations(&pool)
        .await
        .expect("migrations must succeed");

    (
        PgMemoryRepository::new(pool.clone()),
        PgTransactionalMemoryStore::new(pool.clone()),
        PgOutboxRepository::new(pool),
    )
}

#[tokio::test]
#[ignore = "requires live PostgreSQL instance"]
async fn persists_source_memories_and_outbox_atomically_and_deletes_with_event() {
    let (repo, store, outbox_repo) = setup_pg().await;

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

    let pending = outbox_repo.fetch_pending(50).await.expect("fetch pending");
    assert!(pending.iter().any(|ev| ev.id == created_event.id));
    assert!(
        outbox_repo
            .mark_processed(created_event.id)
            .await
            .expect("mark processed")
    );

    let delete_event = OutboxEvent::memory_deleted(mem.id, mem.source_id);
    let deleted = store
        .delete_memory_with_event(mem.id, &delete_event)
        .await
        .expect("transactional delete");
    assert!(deleted);

    assert!(repo.find_by_id(mem.id).await.unwrap().is_none());

    let delete_pending = outbox_repo
        .fetch_pending(50)
        .await
        .expect("fetch delete event");
    let claimed = delete_pending
        .into_iter()
        .find(|ev| ev.id == delete_event.id)
        .expect("delete outbox event must exist");
    assert_eq!(claimed.status, OutboxStatus::Processing);

    outbox_repo
        .record_failure(delete_event.id, "simulated retry test", Utc::now())
        .await
        .expect("record failure");
}

#[tokio::test]
#[ignore = "requires live PostgreSQL instance"]
async fn rolls_back_transaction_when_duplicate_memory_id_conflicts() {
    let (repo, store, _) = setup_pg().await;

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
