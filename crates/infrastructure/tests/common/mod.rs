#![allow(dead_code)]
//! Shared isolated test-harness utilities for PALLAVI live PostgreSQL, Qdrant, and BGE-M3 tests.
//!
//! Guarantees:
//! - Strictly reads `PALLAVI_TEST_DATABASE_URL` and never falls back to dev `DATABASE_URL`.
//! - Validates `SELECT current_database()` identity before executing migrations or writes.
//! - Serializes outbox-sensitive integration test processes via a PostgreSQL advisory lock.
//! - Tracks test-created IDs and ephemeral Qdrant collections for deterministic cleanup even on panic.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use pallavi_infrastructure::{
    AppConfig, PgIdempotencyStore, PgMemoryRepository, PgOutboxRepository,
    PgTransactionalMemoryStore, QdrantConfig, TestInfraConfig,
    configured_dev_database_name_from_env, connect_pool, run_migrations,
    validate_test_database_identity,
};
use qdrant_client::Qdrant;
use sqlx::PgPool;
use sqlx::pool::PoolConnection;
use tokio::sync::Mutex;
use uuid::Uuid;

const TEST_ADVISORY_LOCK_KEY: i64 = 804_176_731;

#[derive(Default)]
pub struct TestFixtureTracker {
    memory_ids: Vec<Uuid>,
    source_ids: Vec<Uuid>,
    outbox_event_ids: Vec<Uuid>,
    review_ids: Vec<Uuid>,
    relationship_ids: Vec<Uuid>,
    approval_ids: Vec<Uuid>,
    principal_ids: Vec<Uuid>,
    agent_session_ids: Vec<Uuid>,
    idempotency_keys: Vec<(String, String)>,
    qdrant_collections: Vec<(QdrantConfig, String)>,
}

impl TestFixtureTracker {
    pub fn track_memory(&mut self, id: Uuid) {
        self.memory_ids.push(id);
    }

    pub fn track_source(&mut self, id: Uuid) {
        self.source_ids.push(id);
    }

    pub fn track_outbox_event(&mut self, id: Uuid) {
        self.outbox_event_ids.push(id);
    }

    pub fn track_review(&mut self, id: Uuid) {
        self.review_ids.push(id);
    }

    pub fn track_relationship(&mut self, id: Uuid) {
        self.relationship_ids.push(id);
    }

    pub fn track_approval(&mut self, id: Uuid) {
        self.approval_ids.push(id);
    }

    pub fn track_principal(&mut self, id: Uuid) {
        self.principal_ids.push(id);
    }

    pub fn track_agent_session(&mut self, id: Uuid) {
        self.agent_session_ids.push(id);
    }

    pub fn track_idempotency(&mut self, endpoint: impl Into<String>, key: impl Into<String>) {
        self.idempotency_keys.push((endpoint.into(), key.into()));
    }

    pub fn track_qdrant_collection(&mut self, qdrant: QdrantConfig, name: impl Into<String>) {
        self.qdrant_collections.push((qdrant, name.into()));
    }
}

pub struct IsolatedTestContext {
    pub pool: PgPool,
    pub memory_repo: PgMemoryRepository,
    pub tx_store: PgTransactionalMemoryStore,
    pub outbox_repo: PgOutboxRepository,
    pub idempotency: PgIdempotencyStore,
    pub tracker: Arc<Mutex<TestFixtureTracker>>,
}

async fn connect_and_verify_test_pool(
    infra: &pallavi_infrastructure::TestDatabaseConfig,
) -> (PgPool, PoolConnection<sqlx::Postgres>) {
    let pool = connect_pool(&infra.to_database_config())
        .await
        .expect("isolated PALLAVI_TEST_DATABASE_URL PostgreSQL must be reachable");

    let actual_db: String = sqlx::query_scalar("SELECT current_database()")
        .fetch_one(&pool)
        .await
        .expect("query current_database() on test pool");
    let dev_db = configured_dev_database_name_from_env();
    validate_test_database_identity(&actual_db, Some(&infra.database_name), dev_db.as_deref())
        .expect("refusing to run integration tests against non-isolated/dev database");

    let mut lock_conn = pool
        .acquire()
        .await
        .expect("acquire PostgreSQL connection for test advisory lock");
    sqlx::query("SELECT pg_advisory_lock($1)")
        .bind(TEST_ADVISORY_LOCK_KEY)
        .execute(&mut *lock_conn)
        .await
        .expect("acquire integration test advisory lock");

    run_migrations(&pool)
        .await
        .expect("SQLx migrations must succeed on dedicated test database");

    (pool, lock_conn)
}

async fn cleanup_tracked_fixtures(pool: &PgPool, tracker: &Arc<Mutex<TestFixtureTracker>>) {
    let snapshot = {
        let mut guard = tracker.lock().await;
        std::mem::take(&mut *guard)
    };

    if !snapshot.outbox_event_ids.is_empty() || !snapshot.memory_ids.is_empty() {
        let _ =
            sqlx::query("DELETE FROM outbox_events WHERE id = ANY($1) OR aggregate_id = ANY($2)")
                .bind(&snapshot.outbox_event_ids)
                .bind(&snapshot.memory_ids)
                .execute(pool)
                .await;
    }

    if !snapshot.relationship_ids.is_empty() || !snapshot.memory_ids.is_empty() {
        let _ = sqlx::query(
            "DELETE FROM memory_relationships \
             WHERE id = ANY($1) OR canonical_memory_id = ANY($2) OR duplicate_memory_id = ANY($2)",
        )
        .bind(&snapshot.relationship_ids)
        .bind(&snapshot.memory_ids)
        .execute(pool)
        .await;
    }

    if !snapshot.review_ids.is_empty() || !snapshot.memory_ids.is_empty() {
        let _ = sqlx::query(
            "DELETE FROM memory_reviews \
             WHERE id = ANY($1) OR target_memory_id = ANY($2) OR candidate_memory_id = ANY($2) OR pair_low_memory_id = ANY($2) OR pair_high_memory_id = ANY($2)",
        )
        .bind(&snapshot.review_ids)
        .bind(&snapshot.memory_ids)
        .execute(pool)
        .await;
    }

    if !snapshot.memory_ids.is_empty() {
        let _ = sqlx::query("DELETE FROM memories WHERE id = ANY($1)")
            .bind(&snapshot.memory_ids)
            .execute(pool)
            .await;
    }

    if !snapshot.source_ids.is_empty() {
        let _ = sqlx::query("DELETE FROM memory_sources WHERE id = ANY($1)")
            .bind(&snapshot.source_ids)
            .execute(pool)
            .await;
    }

    if !snapshot.approval_ids.is_empty() || !snapshot.principal_ids.is_empty() {
        let _ = sqlx::query(
            "DELETE FROM approval_requests \
             WHERE id = ANY($1) OR requesting_principal_id = ANY($2) OR decided_by_principal_id = ANY($2)",
        )
        .bind(&snapshot.approval_ids)
        .bind(&snapshot.principal_ids)
        .execute(pool)
        .await;
    }

    if !snapshot.agent_session_ids.is_empty() || !snapshot.principal_ids.is_empty() {
        let _ =
            sqlx::query("DELETE FROM agent_sessions WHERE id = ANY($1) OR principal_id = ANY($2)")
                .bind(&snapshot.agent_session_ids)
                .bind(&snapshot.principal_ids)
                .execute(pool)
                .await;
    }

    if !snapshot.principal_ids.is_empty() {
        let _ = sqlx::query("DELETE FROM api_credentials WHERE principal_id = ANY($1)")
            .bind(&snapshot.principal_ids)
            .execute(pool)
            .await;
        let _ = sqlx::query(
            "DELETE FROM principals WHERE id = ANY($1) AND owner_principal_id IS NOT NULL",
        )
        .bind(&snapshot.principal_ids)
        .execute(pool)
        .await;
        let _ = sqlx::query("DELETE FROM principals WHERE id = ANY($1)")
            .bind(&snapshot.principal_ids)
            .execute(pool)
            .await;
    }

    for (endpoint, key) in snapshot.idempotency_keys {
        let _ = sqlx::query(
            "DELETE FROM ingestion_requests WHERE endpoint = $1 AND idempotency_key = $2",
        )
        .bind(endpoint)
        .bind(key)
        .execute(pool)
        .await;
    }

    cleanup_tracked_qdrant_collections(snapshot.qdrant_collections).await;
}

async fn cleanup_tracked_qdrant_collections(collections: Vec<(QdrantConfig, String)>) {
    for (qcfg, col_name) in collections {
        // Guardrail: never delete anything other than ephemeral test collections.
        if !(col_name.starts_with("pallavi_it_") || col_name.starts_with("pallavi_real_bge_")) {
            continue;
        }
        let mut builder = Qdrant::from_url(&qcfg.url)
            .timeout(Duration::from_secs(10))
            .skip_compatibility_check();
        if let Some(api_key) = &qcfg.api_key {
            builder = builder.api_key(api_key.expose().to_owned());
        }
        if let Ok(client) = builder.build() {
            let _ = client.delete_collection(&col_name).await;
        }
    }
}

async fn release_advisory_lock(mut lock_conn: PoolConnection<sqlx::Postgres>) {
    let _ = sqlx::query("SELECT pg_advisory_unlock($1)")
        .bind(TEST_ADVISORY_LOCK_KEY)
        .execute(&mut *lock_conn)
        .await;
}

/// Runs a live PostgreSQL test against `PALLAVI_TEST_DATABASE_URL` with deterministic cleanup.
pub async fn run_isolated_pg_test<F, Fut>(body: F)
where
    F: FnOnce(IsolatedTestContext) -> Fut,
    Fut: Future<Output = ()> + Send + 'static,
{
    let test_db = AppConfig::test_database_from_env()
        .expect("PALLAVI_TEST_DATABASE_URL must be configured (run .\\scripts\\setup-test-db.ps1)");
    let (pool, lock_conn) = connect_and_verify_test_pool(&test_db).await;
    let tracker = Arc::new(Mutex::new(TestFixtureTracker::default()));

    let ctx = IsolatedTestContext {
        pool: pool.clone(),
        memory_repo: PgMemoryRepository::new(pool.clone()),
        tx_store: PgTransactionalMemoryStore::new(pool.clone()),
        outbox_repo: PgOutboxRepository::new(pool.clone()),
        idempotency: PgIdempotencyStore::new(pool.clone()),
        tracker: tracker.clone(),
    };

    let result = tokio::spawn(body(ctx)).await;
    cleanup_tracked_fixtures(&pool, &tracker).await;
    release_advisory_lock(lock_conn).await;

    if let Err(err) = result {
        if err.is_panic() {
            std::panic::resume_unwind(err.into_panic());
        }
        panic!("isolated test task failed: {err}");
    }
}

/// Runs an isolated live PostgreSQL + Qdrant / AI Worker test with deterministic cleanup.
pub async fn run_isolated_infra_test<F, Fut>(body: F)
where
    F: FnOnce(IsolatedTestContext, TestInfraConfig) -> Fut,
    Fut: Future<Output = ()> + Send + 'static,
{
    let infra = AppConfig::test_infra_from_env()
        .expect("PALLAVI_TEST_DATABASE_URL must be configured (run .\\scripts\\setup-test-db.ps1)");
    let (pool, lock_conn) = connect_and_verify_test_pool(&infra.database).await;
    let tracker = Arc::new(Mutex::new(TestFixtureTracker::default()));

    let ctx = IsolatedTestContext {
        pool: pool.clone(),
        memory_repo: PgMemoryRepository::new(pool.clone()),
        tx_store: PgTransactionalMemoryStore::new(pool.clone()),
        outbox_repo: PgOutboxRepository::new(pool.clone()),
        idempotency: PgIdempotencyStore::new(pool.clone()),
        tracker: tracker.clone(),
    };

    let result = tokio::spawn(body(ctx, infra)).await;
    cleanup_tracked_fixtures(&pool, &tracker).await;
    release_advisory_lock(lock_conn).await;

    if let Err(err) = result {
        if err.is_panic() {
            std::panic::resume_unwind(err.into_panic());
        }
        panic!("isolated infra test task failed: {err}");
    }
}
