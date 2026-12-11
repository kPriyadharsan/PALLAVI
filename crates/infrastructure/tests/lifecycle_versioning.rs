//! Live PostgreSQL + Qdrant Milestone 05.1 integration tests for memory lifecycle,
//! temporal versioning, concurrent update locking, idempotency rollback, outbox Qdrant sync,
//! archiving, explicit forgetting, and historical vs active-only retrieval.
//!
//! Strictly isolated to `PALLAVI_TEST_DATABASE_URL` and an ephemeral `pallavi_it_m05_*` Qdrant collection.
//! Marked `#[ignore]` so offline unit suites run cleanly without Docker.
//!
//! Run via:
//! `cargo test -p pallavi-infrastructure --test lifecycle_versioning -- --ignored`

mod common;

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{Duration as ChronoDuration, Utc};
use common::{IsolatedTestContext, TestFixtureTracker, run_isolated_infra_test};
use pallavi_application::{
    ApplicationError, AssembleContextInput, AssembleContextUseCase,
    ConservativeEstimatedTokenCounter, ContextAssemblyPolicy, CreateManualMemoryInput,
    CreateManualMemoryUseCase, CreateMemoryVersionInput, CreateMemoryVersionUseCase,
    DeferredVersionIdempotency, DenseSparseEmbedding, EmbeddingBatchResult, EmbeddingHealth,
    EmbeddingInput, EmbeddingProvider, GetMemoryHistoryUseCase, HistoricalSearchQuery,
    IdempotencyBeginOutcome, IdempotencyStore, ListMemoriesQuery, MemoryRepository,
    ProcessOutboxBatchUseCase, SearchMemoriesInput, SearchMemoriesUseCase, SparseVectorData,
    TransactionalMemoryStore, VectorCollectionSpec, VectorDistanceMetric, VectorStore,
};
use pallavi_domain::{
    DomainError, MemoryId, MemoryLifecycleStatus, MemoryType, NewMemoryRecord, NewVersionInput,
    OutboxEvent, SourceKind,
};
use pallavi_infrastructure::QdrantVectorStore;
use serde_json::json;
use tokio::sync::Mutex;

struct LifecycleDeterministicEmbedder;

impl LifecycleDeterministicEmbedder {
    fn encode(text: &str) -> (Vec<f32>, SparseVectorData) {
        let lower = text.to_ascii_lowercase();
        let mut dense = vec![0.0_f32; 1024];
        if lower.contains("backend") || lower.contains("prefer") || lower.contains("development") {
            dense[0] += 1.0;
        }
        if lower.contains("python") {
            dense[1] += 0.8;
        }
        if lower.contains("rust") {
            dense[2] += 0.9;
        }
        if lower.contains("go") || lower.contains("golang") {
            dense[3] += 0.7;
        }
        let norm = dense.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
        for v in &mut dense {
            *v /= norm;
        }

        let mut indices = Vec::new();
        let mut values = Vec::new();
        for (tok_id, kw) in [
            (301_u32, "backend"),
            (302, "prefer"),
            (303, "python"),
            (304, "rust"),
            (305, "development"),
        ] {
            if lower.contains(kw) {
                indices.push(tok_id);
                values.push(1.0);
            }
        }
        if indices.is_empty() {
            indices.push(999);
            values.push(0.2);
        }

        (dense, SparseVectorData { indices, values })
    }
}

#[async_trait]
impl EmbeddingProvider for LifecycleDeterministicEmbedder {
    async fn embed_batch(
        &self,
        inputs: Vec<EmbeddingInput>,
    ) -> Result<EmbeddingBatchResult, ApplicationError> {
        let embeddings = inputs
            .into_iter()
            .map(|item| {
                let (dense, sparse) = Self::encode(&item.text);
                DenseSparseEmbedding {
                    id: item.id,
                    dense,
                    sparse: Some(sparse),
                }
            })
            .collect();
        Ok(EmbeddingBatchResult {
            model: "mock-bge-m3-shape".to_owned(),
            dimension: 1024,
            embeddings,
        })
    }

    async fn health(&self) -> EmbeddingHealth {
        EmbeddingHealth {
            configured: true,
            available: true,
            status: "ready".to_owned(),
            provider: Some("mock_bge_shape".to_owned()),
            model: "mock-bge-m3-shape".to_owned(),
            device: "cpu".to_owned(),
            dimension: 1024,
            model_path: None,
            detail: "deterministic M05.1 test embedder".to_owned(),
        }
    }
}

async fn track_events_for_memory(
    pool: &sqlx::PgPool,
    tracker: &Arc<Mutex<TestFixtureTracker>>,
    memory_id: MemoryId,
) {
    let event_ids: Vec<uuid::Uuid> =
        sqlx::query_scalar("SELECT id FROM outbox_events WHERE aggregate_id = $1")
            .bind(memory_id.as_uuid())
            .fetch_all(pool)
            .await
            .unwrap();
    let mut guard = tracker.lock().await;
    guard.track_memory(memory_id.as_uuid());
    for eid in event_ids {
        guard.track_outbox_event(eid);
    }
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test DB (PALLAVI_TEST_DATABASE_URL) and Qdrant"]
#[allow(clippy::too_many_lines)]
async fn lifecycle_versioning_concurrent_updates_and_qdrant_isolation_work_end_to_end() {
    run_isolated_infra_test(|ctx: IsolatedTestContext, mut infra| async move {
        let test_collection = format!("pallavi_it_m05_{}", uuid::Uuid::new_v4().simple());
        infra.qdrant.collection_spec = VectorCollectionSpec {
            collection_name: test_collection.clone(),
            dense_vector_name: "dense".to_owned(),
            dense_dimension: 1024,
            distance: VectorDistanceMetric::Cosine,
            sparse_vector_name: "sparse".to_owned(),
            on_disk_payload: true,
            sparse_use_idf: false,
        };
        ctx.tracker
            .lock()
            .await
            .track_qdrant_collection(infra.qdrant.clone(), test_collection);

        let memory_repo = Arc::new(ctx.memory_repo.clone());
        let outbox_repo = Arc::new(ctx.outbox_repo.clone());
        let tx_store = Arc::new(ctx.tx_store.clone());
        let qdrant = Arc::new(QdrantVectorStore::from_config(&infra.qdrant).unwrap());
        qdrant
            .ensure_collection(&infra.qdrant.collection_spec)
            .await
            .unwrap();
        let embedder = Arc::new(LifecycleDeterministicEmbedder);

        // 1. Create initial memory (v1) with explicit valid_from earlier than recorded_at.
        let valid_june1 = Utc::now() - ChronoDuration::days(10);
        let creator = CreateManualMemoryUseCase::new(tx_store.clone());
        let v1_res = creator
            .execute(CreateManualMemoryInput {
                memory_type: MemoryType::Preference,
                content: "I prefer Python for backend development.".to_owned(),
                source_type: SourceKind::Manual,
                source_title: Some("June 1 backend choice".to_owned()),
                external_ref: None,
                importance: Some(0.85),
                confidence: Some(0.95),
                metadata: json!({"tags": ["backend"]}),
                valid_from: Some(valid_june1),
                valid_until: None,
            })
            .await
            .unwrap();
        {
            let mut guard = ctx.tracker.lock().await;
            guard.track_source(v1_res.source.id.as_uuid());
        }
        track_events_for_memory(&ctx.pool, &ctx.tracker, v1_res.memory.id).await;
        assert_eq!(
            v1_res.memory.lifecycle_status,
            MemoryLifecycleStatus::Active
        );
        assert_eq!(v1_res.memory.version, 1);
        assert_eq!(v1_res.memory.valid_from, Some(valid_june1));
        assert!(v1_res.memory.recorded_at > valid_june1);

        // Index v1 into Qdrant via outbox worker.
        let processor = ProcessOutboxBatchUseCase::new(
            outbox_repo.clone(),
            memory_repo.clone(),
            embedder.clone(),
            qdrant.clone(),
            infra.qdrant.collection_spec.clone(),
            "m05-worker-1",
            Duration::from_secs(30),
            20,
        );
        assert_eq!(processor.process_once().await.unwrap().indexed, 1);

        // 2. Concurrent updates to v1: exactly ONE succeeds, the racer gets Conflict (409).
        let versioner = Arc::new(CreateMemoryVersionUseCase::new(tx_store.clone()));
        let change_time = Utc::now() - ChronoDuration::days(1);
        let fut_a = versioner.execute(CreateMemoryVersionInput {
            target_memory_id: v1_res.memory.id,
            memory_type: None,
            content: "I now prefer Rust for backend development.".to_owned(),
            source_type: SourceKind::Conversation,
            source_title: Some("Backend shift".to_owned()),
            external_ref: None,
            importance: Some(0.95),
            confidence: Some(1.0),
            metadata: json!({"tags": ["backend", "rust"]}),
            valid_from: Some(change_time),
            valid_until: None,
            old_valid_until: Some(change_time),
            supersession_reason: Some("Shifted to Rust".to_owned()),
        });
        let fut_b = versioner.execute(CreateMemoryVersionInput {
            target_memory_id: v1_res.memory.id,
            memory_type: None,
            content: "I now prefer Go for backend development.".to_owned(),
            source_type: SourceKind::Conversation,
            source_title: Some("Competing update".to_owned()),
            external_ref: None,
            importance: Some(0.9),
            confidence: Some(0.9),
            metadata: json!({}),
            valid_from: None,
            valid_until: None,
            old_valid_until: None,
            supersession_reason: None,
        });
        let (res_a, res_b) = tokio::join!(fut_a, fut_b);
        let winner = match (res_a, res_b) {
            (Ok(w), Err(ApplicationError::Domain(DomainError::Conflict(_))))
            | (Err(ApplicationError::Domain(DomainError::Conflict(_))), Ok(w)) => w,
            other => {
                panic!("expected 1 winner and 1 Conflict on concurrent update, got: {other:?}")
            }
        };
        {
            let mut guard = ctx.tracker.lock().await;
            guard.track_source(winner.source.id.as_uuid());
        }
        track_events_for_memory(&ctx.pool, &ctx.tracker, v1_res.memory.id).await;
        track_events_for_memory(&ctx.pool, &ctx.tracker, winner.new_version.id).await;

        assert_eq!(winner.new_version.version, 2);
        assert_eq!(winner.new_version.lineage_id, v1_res.memory.lineage_id);
        assert_eq!(
            winner.superseded_memory.lifecycle_status,
            MemoryLifecycleStatus::Superseded
        );
        assert_eq!(winner.superseded_memory.valid_until, Some(change_time));

        // 3. Process outbox events: v1 removed from Qdrant, v2 indexed in Qdrant!
        let sync_report = processor.process_once().await.unwrap();
        assert_eq!(sync_report.deleted, 1);
        assert_eq!(sync_report.indexed, 1);

        let points = qdrant
            .list_point_ids(&infra.qdrant.collection_spec.collection_name)
            .await
            .unwrap();
        assert_eq!(points, vec![winner.new_version.id]);

        // 4. Delayed `memory.created` for superseded v1 MUST NOT resurrect v1 in Qdrant.
        let delayed_v1_create = OutboxEvent::memory_created(&v1_res.memory);
        ctx.tracker
            .lock()
            .await
            .track_outbox_event(delayed_v1_create.id.as_uuid());
        pallavi_application::OutboxRepository::create_event(
            outbox_repo.as_ref(),
            &delayed_v1_create,
        )
        .await
        .unwrap();
        let delayed_report = processor.process_once().await.unwrap();
        assert_eq!(delayed_report.skipped_deleted, 1);
        assert_eq!(delayed_report.indexed, 0);

        // 5. Default semantic search returns ONLY active v2; context excludes outdated v1.
        let search_uc = Arc::new(SearchMemoriesUseCase::new(
            embedder.clone(),
            qdrant.clone(),
            memory_repo.clone(),
            infra.qdrant.collection_spec.clone(),
            60,
        ));
        let default_search = search_uc
            .execute(SearchMemoriesInput {
                query: "backend development preference".to_owned(),
                limit: 10,
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: None,
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();
        assert_eq!(default_search.results.len(), 1);
        assert_eq!(default_search.results[0].memory.id, winner.new_version.id);

        let context_uc = AssembleContextUseCase::new(
            search_uc.clone(),
            Arc::new(ConservativeEstimatedTokenCounter),
            ContextAssemblyPolicy::default(),
            60,
        );
        let default_ctx = context_uc
            .execute(AssembleContextInput {
                query: "backend development".to_owned(),
                max_memories: Some(5),
                token_budget: Some(1500),
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: None,
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();
        assert_eq!(default_ctx.selected_memories.len(), 1);
        assert_eq!(
            default_ctx.selected_memories[0].memory.id,
            winner.new_version.id
        );

        // 6. Historical search (`include_historical: true` & point-in-time `as_of`) finds superseded v1.
        let hist_search = search_uc
            .execute(SearchMemoriesInput {
                query: "backend development Python".to_owned(),
                limit: 10,
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: None,
                include_historical: true,
                as_of: Some(valid_june1 + ChronoDuration::days(2)),
            })
            .await
            .unwrap();
        assert!(
            hist_search
                .results
                .iter()
                .any(|h| h.memory.id == v1_res.memory.id && h.historical)
        );
        assert!(
            !hist_search
                .results
                .iter()
                .any(|h| h.memory.id == winner.new_version.id)
        );

        // 7. History API query returns complete ordered chain `[v1, v2]`.
        let history_uc = GetMemoryHistoryUseCase::new(memory_repo.clone());
        let hist = history_uc.execute(winner.new_version.id).await.unwrap();
        assert_eq!(hist.versions.len(), 2);
        assert_eq!(hist.versions[0].id, v1_res.memory.id);
        assert_eq!(hist.versions[1].id, winner.new_version.id);

        // 8. Stale idempotency lease on version creation rolls back cleanly with ZERO partial persistence.
        let endpoint = format!(
            "POST /api/v1/memories/{}/versions",
            winner.new_version.id.as_uuid()
        );
        ctx.tracker
            .lock()
            .await
            .track_idempotency(&endpoint, "stale-ver-key");
        let IdempotencyBeginOutcome::Acquired(stale_lease) = ctx
            .idempotency
            .begin_request(
                &endpoint,
                "stale-ver-key",
                &"h".repeat(64),
                "w1",
                Duration::from_secs(30),
            )
            .await
            .unwrap()
        else {
            panic!("expected initial lease");
        };
        sqlx::query(
            "UPDATE ingestion_requests SET lease_expires_at = NOW() - INTERVAL '5 seconds' WHERE endpoint = $1 AND idempotency_key = $2",
        )
        .bind(&endpoint)
        .bind("stale-ver-key")
        .execute(&ctx.pool)
        .await
        .unwrap();
        let IdempotencyBeginOutcome::Acquired(_new_lease) = ctx
            .idempotency
            .begin_request(
                &endpoint,
                "stale-ver-key",
                &"h".repeat(64),
                "w2",
                Duration::from_secs(30),
            )
            .await
            .unwrap()
        else {
            panic!("expected recovery lease");
        };

        let rollback_err = tx_store
            .create_memory_version(
                winner.new_version.id,
                None,
                &NewVersionInput {
                    memory_type: None,
                    content: "Rolled back v3".to_owned(),
                    source: "manual".to_owned(),
                    source_id: None,
                    importance: None,
                    confidence: None,
                    metadata: json!({}),
                    valid_from: None,
                    valid_until: None,
                    old_valid_until: None,
                    supersession_reason: None,
                },
                Some(DeferredVersionIdempotency {
                    lease: stale_lease,
                    status_code: 201,
                    format_body: Box::new(|_| Ok(json!({"ok": true}))),
                }),
            )
            .await
            .unwrap_err();
        assert!(matches!(
            rollback_err,
            ApplicationError::IdempotencyConflict(_)
        ));
        // Winner v2 MUST remain Active!
        let still_active = memory_repo
            .find_by_id(winner.new_version.id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(still_active.lifecycle_status, MemoryLifecycleStatus::Active);

        // 9. Archive v2 -> removed from Qdrant, preserved in PostgreSQL history.
        let archive_res = tx_store
            .archive_memory_with_event(winner.new_version.id)
            .await
            .unwrap()
            .unwrap();
        track_events_for_memory(&ctx.pool, &ctx.tracker, winner.new_version.id).await;
        assert_eq!(
            archive_res.archived_memory.lifecycle_status,
            MemoryLifecycleStatus::Archived
        );
        assert_eq!(processor.process_once().await.unwrap().deleted, 1);
        assert_eq!(
            qdrant
                .list_point_ids(&infra.qdrant.collection_spec.collection_name)
                .await
                .unwrap()
                .len(),
            0
        );
        assert!(
            memory_repo
                .find_by_id(winner.new_version.id)
                .await
                .unwrap()
                .is_some()
        );

        // 10. Explicit forgetting (DELETE v1): removes v1 completely while keeping v2 FK-safe via ON DELETE SET NULL!
        let del_ev = OutboxEvent::memory_deleted(v1_res.memory.id, v1_res.memory.source_id);
        ctx.tracker
            .lock()
            .await
            .track_outbox_event(del_ev.id.as_uuid());
        assert!(
            tx_store
                .delete_memory_with_event(v1_res.memory.id, &del_ev)
                .await
                .unwrap()
        );
        assert!(
            memory_repo
                .find_by_id(v1_res.memory.id)
                .await
                .unwrap()
                .is_none()
        );
        let remaining_v2 = memory_repo
            .find_by_id(winner.new_version.id)
            .await
            .unwrap()
            .unwrap();
        assert!(remaining_v2.supersedes_memory_id.is_none());
        assert_eq!(remaining_v2.lineage_id, v1_res.memory.lineage_id);

        // Smoke-check ListMemoriesQuery active vs historical and HistoricalSearchQuery.
        let page_hist = memory_repo
            .list_page(ListMemoriesQuery {
                memory_type: None,
                lifecycle_status: None,
                include_historical: true,
                limit: 10,
                offset: 0,
            })
            .await
            .unwrap();
        assert!(
            page_hist
                .items
                .iter()
                .any(|m| m.id == winner.new_version.id)
        );
        assert!(
            memory_repo
                .search_historical(&HistoricalSearchQuery {
                    query: "Rust backend".to_owned(),
                    memory_type: None,
                    source: None,
                    tags: vec![],
                    as_of: None,
                    limit: 10,
                })
                .await
                .unwrap()
                .iter()
                .any(|m| m.id == winner.new_version.id)
        );

        let _ = (&qdrant, &embedder);
        let _ = std::marker::PhantomData::<NewMemoryRecord>;
    })
    .await;
}
