//! Isolated live PostgreSQL + ephemeral Qdrant Milestone 05.3 integration tests for
//! persistent memory reviews, append-only audit trails, duplicate relationship invariants,
//! stale fingerprint invalidation, controlled archival, concurrency, and idempotency.
//!
//! Strictly isolated to `PALLAVI_TEST_DATABASE_URL` and ephemeral `pallavi_it_m053_*` Qdrant collections.
//! Marked `#[ignore]` so offline unit suites run cleanly without Docker.
//!
//! Run via:
//! `cargo test -p pallavi-infrastructure --test review_consolidation -- --ignored`

mod common;

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use common::{IsolatedTestContext, TestFixtureTracker, run_isolated_infra_test};
use pallavi_application::{
    AnalyzeMemoryUseCase, ApplicationError, ArchiveDuplicateRelationshipCommand,
    CreateDuplicateRelationshipCommand, CreateManualMemoryInput, CreateManualMemoryUseCase,
    CreateMemoryReviewDisposition, CreateReviewForPairInput, DeferredReviewIdempotency,
    DenseSparseEmbedding, EmbeddingBatchResult, EmbeddingHealth, EmbeddingInput, EmbeddingProvider,
    IdempotencyBeginOutcome, IdempotencyStore, ListReviewsQuery, MemoryRepository,
    ProcessOutboxBatchUseCase, RescanReviewsInput, RescanReviewsUseCase,
    ResolveMemoryReviewCommand, ReviewManagementUseCase, ReviewVersionResolutionSpec,
    SearchMemoriesUseCase, SparseVectorData, VectorCollectionSpec, VectorDistanceMetric,
    VectorStore,
};
use pallavi_domain::{
    MemoryId, MemoryLifecycleStatus, MemoryRecord, MemoryRelationshipId, MemoryReviewDecision,
    MemoryReviewId, MemoryReviewStatus, MemoryType, ReviewActor, ReviewAuditEventKind, SourceKind,
    sha256_hex,
};
use pallavi_infrastructure::{PgMemoryReviewStore, QdrantVectorStore};
use serde_json::json;
use tokio::sync::Mutex;

struct M053DeterministicEmbedder;

impl M053DeterministicEmbedder {
    fn encode(text: &str) -> (Vec<f32>, SparseVectorData) {
        let lower = text.to_ascii_lowercase();
        let mut dense = vec![0.0_f32; 1024];
        for (idx, kw) in [
            "prefer", "rust", "python", "berlin", "tokyo", "city", "backend",
        ]
        .iter()
        .enumerate()
        {
            if lower.contains(kw) {
                dense[idx] = 1.0;
            }
        }
        let norm = dense.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
        for v in &mut dense {
            *v /= norm;
        }
        (
            dense,
            SparseVectorData {
                indices: vec![801, 802],
                values: vec![1.0, 0.5],
            },
        )
    }
}

#[async_trait]
impl EmbeddingProvider for M053DeterministicEmbedder {
    async fn embed_batch(
        &self,
        inputs: Vec<EmbeddingInput>,
    ) -> Result<EmbeddingBatchResult, ApplicationError> {
        let embeddings = inputs
            .into_iter()
            .map(|i| {
                let (dense, sparse) = Self::encode(&i.text);
                DenseSparseEmbedding {
                    id: i.id,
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
            provider: Some("mock".to_owned()),
            model: "mock-bge-m3-shape".to_owned(),
            device: "cpu".to_owned(),
            dimension: 1024,
            model_path: None,
            detail: "deterministic M05.3 embedder".to_owned(),
        }
    }
}

fn collection_spec(name: String) -> VectorCollectionSpec {
    VectorCollectionSpec {
        collection_name: name,
        dense_vector_name: "dense".to_owned(),
        dense_dimension: 1024,
        distance: VectorDistanceMetric::Cosine,
        sparse_vector_name: "sparse".to_owned(),
        on_disk_payload: true,
        sparse_use_idf: false,
    }
}

async fn track_memory_events(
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

async fn create_mem(
    creator: &CreateManualMemoryUseCase,
    ctx: &IsolatedTestContext,
    content: &str,
    memory_type: MemoryType,
) -> MemoryRecord {
    let res = creator
        .execute(CreateManualMemoryInput {
            memory_type,
            content: content.to_owned(),
            source_type: SourceKind::Manual,
            source_title: Some("M05.3 test".to_owned()),
            external_ref: None,
            importance: Some(0.85),
            confidence: Some(0.95),
            metadata: json!({"tags": ["m053_test"]}),
            valid_from: None,
            valid_until: None,
        })
        .await
        .unwrap();
    {
        let mut guard = ctx.tracker.lock().await;
        guard.track_source(res.source.id.as_uuid());
    }
    track_memory_events(&ctx.pool, &ctx.tracker, res.memory.id).await;
    res.memory
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test DB (PALLAVI_TEST_DATABASE_URL) and Qdrant"]
async fn review_dedup_cycle_dismissal_and_explicit_archival_in_postgres_and_qdrant() {
    run_isolated_infra_test(|ctx: IsolatedTestContext, mut infra| async move {
        let test_collection = format!("pallavi_it_m053_{}", uuid::Uuid::new_v4().simple());
        infra.qdrant.collection_spec = collection_spec(test_collection.clone());
        ctx.tracker
            .lock()
            .await
            .track_qdrant_collection(infra.qdrant.clone(), test_collection);

        let memory_repo = Arc::new(ctx.memory_repo.clone());
        let outbox_repo = Arc::new(ctx.outbox_repo.clone());
        let tx_store = Arc::new(ctx.tx_store.clone());
        let review_store = Arc::new(PgMemoryReviewStore::new(ctx.pool.clone()));
        let qdrant = Arc::new(QdrantVectorStore::from_config(&infra.qdrant).unwrap());
        qdrant
            .ensure_collection(&infra.qdrant.collection_spec)
            .await
            .unwrap();

        let creator = CreateManualMemoryUseCase::new(tx_store);
        let manager = ReviewManagementUseCase::new(memory_repo.clone(), review_store);
        let embedder = Arc::new(M053DeterministicEmbedder);
        let actor = ReviewActor::local_dev_reviewer(Some("m053-reviewer")).unwrap();

        let m_canon = create_mem(&creator, &ctx, "User lives in Berlin.", MemoryType::Fact).await;
        let m_dup = create_mem(&creator, &ctx, "  user lives in berlin ", MemoryType::Fact).await;
        let m_third = create_mem(&creator, &ctx, "User lives in Berlin!", MemoryType::Fact).await;
        let m_solo = create_mem(
            &creator,
            &ctx,
            "I prefer dark roast coffee.",
            MemoryType::Preference,
        )
        .await;

        let processor = ProcessOutboxBatchUseCase::new(
            outbox_repo,
            memory_repo,
            embedder,
            qdrant.clone(),
            infra.qdrant.collection_spec.clone(),
            "m053-worker",
            Duration::from_secs(30),
            50,
        );
        processor.process_once().await.unwrap();

        let (review_id, relationship_id) = verify_confirm_dedup_and_cycles(
            &ctx, &manager, &m_canon, &m_dup, &m_third, &m_solo, &actor,
        )
        .await;
        verify_explicit_archive_vector_removal_and_dismissal(
            &ctx,
            &manager,
            &processor,
            &qdrant,
            &infra.qdrant.collection_spec.collection_name,
            review_id,
            relationship_id,
            &m_canon,
            &m_dup,
            &m_solo,
            actor,
        )
        .await;
    })
    .await;
}

async fn verify_confirm_dedup_and_cycles(
    ctx: &IsolatedTestContext,
    manager: &ReviewManagementUseCase,
    m_canon: &MemoryRecord,
    m_dup: &MemoryRecord,
    m_third: &MemoryRecord,
    m_solo: &MemoryRecord,
    actor: &ReviewActor,
) -> (MemoryReviewId, MemoryRelationshipId) {
    let r1 = manager
        .create_for_pair(CreateReviewForPairInput {
            target_memory_id: m_canon.id,
            candidate_memory_id: m_dup.id,
            actor: actor.clone(),
            force_reopen: false,
        })
        .await
        .unwrap();
    assert_eq!(r1.disposition, CreateMemoryReviewDisposition::Created);
    ctx.tracker
        .lock()
        .await
        .track_review(r1.review.id.as_uuid());

    let r1_flipped = manager
        .create_for_pair(CreateReviewForPairInput {
            target_memory_id: m_dup.id,
            candidate_memory_id: m_canon.id,
            actor: actor.clone(),
            force_reopen: false,
        })
        .await
        .unwrap();
    assert_eq!(
        r1_flipped.disposition,
        CreateMemoryReviewDisposition::ExistingPending
    );
    assert_eq!(r1_flipped.review.id, r1.review.id);

    assert!(
        manager
            .resolve_review(
                ResolveMemoryReviewCommand {
                    review_id: r1.review.id,
                    decision: MemoryReviewDecision::ConfirmedDuplicate,
                    actor: actor.clone(),
                    reason: None,
                    expected_version: None,
                    canonical_memory_id: Some(m_solo.id),
                    archive_memory_id: None,
                    version_update: None,
                },
                None,
            )
            .await
            .is_err()
    );

    let confirmed = manager
        .resolve_review(
            ResolveMemoryReviewCommand {
                review_id: r1.review.id,
                decision: MemoryReviewDecision::ConfirmedDuplicate,
                actor: actor.clone(),
                reason: Some("Same location fact".to_owned()),
                expected_version: Some(1),
                canonical_memory_id: Some(m_canon.id),
                archive_memory_id: None,
                version_update: None,
            },
            None,
        )
        .await
        .unwrap();
    assert_eq!(confirmed.review.status, MemoryReviewStatus::Resolved);
    let rel = confirmed
        .relationship
        .expect("duplicate relationship created");
    ctx.tracker
        .lock()
        .await
        .track_relationship(rel.id.as_uuid());
    assert_eq!(
        ctx.memory_repo
            .find_by_id(m_dup.id)
            .await
            .unwrap()
            .unwrap()
            .lifecycle_status,
        MemoryLifecycleStatus::Active
    );

    verify_duplicate_cycle_rejections(ctx, manager, m_canon, m_dup, m_third, actor).await;

    (r1.review.id, rel.id)
}

async fn verify_duplicate_cycle_rejections(
    ctx: &IsolatedTestContext,
    manager: &ReviewManagementUseCase,
    m_canon: &MemoryRecord,
    m_dup: &MemoryRecord,
    m_third: &MemoryRecord,
    actor: &ReviewActor,
) {
    for (canon, dup) in [(m_canon.id, m_canon.id), (m_dup.id, m_canon.id)] {
        assert!(
            manager
                .create_duplicate_relationship(
                    CreateDuplicateRelationshipCommand {
                        canonical_memory_id: canon,
                        duplicate_memory_id: dup,
                        source_review_id: None,
                        explanation: None,
                        actor: actor.clone(),
                    },
                    None,
                )
                .await
                .is_err()
        );
    }

    let extra_rel = manager
        .create_duplicate_relationship(
            CreateDuplicateRelationshipCommand {
                canonical_memory_id: m_canon.id,
                duplicate_memory_id: m_third.id,
                source_review_id: None,
                explanation: None,
                actor: actor.clone(),
            },
            None,
        )
        .await
        .unwrap();
    ctx.tracker
        .lock()
        .await
        .track_relationship(extra_rel.id.as_uuid());
    assert!(
        manager
            .create_duplicate_relationship(
                CreateDuplicateRelationshipCommand {
                    canonical_memory_id: m_third.id,
                    duplicate_memory_id: m_canon.id,
                    source_review_id: None,
                    explanation: None,
                    actor: actor.clone(),
                },
                None,
            )
            .await
            .is_err()
    );
}

#[allow(clippy::too_many_arguments)]
async fn verify_explicit_archive_vector_removal_and_dismissal(
    ctx: &IsolatedTestContext,
    manager: &ReviewManagementUseCase,
    processor: &ProcessOutboxBatchUseCase,
    qdrant: &QdrantVectorStore,
    collection_name: &str,
    review_id: MemoryReviewId,
    relationship_id: MemoryRelationshipId,
    m_canon: &MemoryRecord,
    m_dup: &MemoryRecord,
    m_solo: &MemoryRecord,
    actor: ReviewActor,
) {
    assert!(
        manager
            .resolve_review(
                ResolveMemoryReviewCommand {
                    review_id,
                    decision: MemoryReviewDecision::ArchiveRedundantMemory,
                    actor: actor.clone(),
                    reason: None,
                    expected_version: None,
                    canonical_memory_id: None,
                    archive_memory_id: Some(m_canon.id),
                    version_update: None,
                },
                None,
            )
            .await
            .is_err()
    );

    let archived = manager
        .archive_duplicate_relationship(
            ArchiveDuplicateRelationshipCommand {
                relationship_id,
                actor: actor.clone(),
                reason: Some("Keep m_canon active and archive m_dup".to_owned()),
            },
            None,
        )
        .await
        .unwrap();
    track_memory_events(&ctx.pool, &ctx.tracker, m_dup.id).await;
    assert_eq!(
        archived.archived_memory.lifecycle_status,
        MemoryLifecycleStatus::Archived
    );
    assert_eq!(
        archived.canonical_memory.lifecycle_status,
        MemoryLifecycleStatus::Active
    );

    processor.process_once().await.unwrap();
    let (vec_query, _) = M053DeterministicEmbedder::encode("User lives in Berlin.");
    let hits = qdrant
        .search_dense(collection_name, vec_query, 10, None, None)
        .await
        .unwrap();
    assert!(hits.iter().all(|h| h.memory_id != m_dup.id));

    let detail = manager.get_review(review_id).await.unwrap();
    let kinds: Vec<ReviewAuditEventKind> = detail
        .decision_history
        .iter()
        .map(|e| e.event_kind)
        .collect();
    assert_eq!(
        kinds,
        vec![
            ReviewAuditEventKind::Created,
            ReviewAuditEventKind::Resolved,
            ReviewAuditEventKind::Archived,
        ]
    );

    verify_dismissal_suppression(ctx, manager, m_canon.id, m_solo.id, actor).await;
}

async fn verify_dismissal_suppression(
    ctx: &IsolatedTestContext,
    manager: &ReviewManagementUseCase,
    target_id: MemoryId,
    candidate_id: MemoryId,
    actor: ReviewActor,
) {
    let r_dismiss = manager
        .create_for_pair(CreateReviewForPairInput {
            target_memory_id: target_id,
            candidate_memory_id: candidate_id,
            actor: actor.clone(),
            force_reopen: false,
        })
        .await
        .unwrap();
    ctx.tracker
        .lock()
        .await
        .track_review(r_dismiss.review.id.as_uuid());
    manager
        .resolve_review(
            ResolveMemoryReviewCommand {
                review_id: r_dismiss.review.id,
                decision: MemoryReviewDecision::Dismissed,
                actor: actor.clone(),
                reason: Some("Unrelated beverage preference".to_owned()),
                expected_version: None,
                canonical_memory_id: None,
                archive_memory_id: None,
                version_update: None,
            },
            None,
        )
        .await
        .unwrap();
    let suppressed = manager
        .create_for_pair(CreateReviewForPairInput {
            target_memory_id: target_id,
            candidate_memory_id: candidate_id,
            actor,
            force_reopen: false,
        })
        .await
        .unwrap();
    assert_eq!(
        suppressed.disposition,
        CreateMemoryReviewDisposition::SuppressedByDismissal
    );
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test DB (PALLAVI_TEST_DATABASE_URL) and Qdrant"]
async fn temporal_change_versioning_stale_invalidation_and_rescan_in_postgres() {
    run_isolated_infra_test(|ctx: IsolatedTestContext, mut infra| async move {
        let test_collection = format!("pallavi_it_m053_rescan_{}", uuid::Uuid::new_v4().simple());
        infra.qdrant.collection_spec = collection_spec(test_collection.clone());
        ctx.tracker
            .lock()
            .await
            .track_qdrant_collection(infra.qdrant.clone(), test_collection);

        let memory_repo = Arc::new(ctx.memory_repo.clone());
        let outbox_repo = Arc::new(ctx.outbox_repo.clone());
        let tx_store = Arc::new(ctx.tx_store.clone());
        let review_store = Arc::new(PgMemoryReviewStore::new(ctx.pool.clone()));
        let qdrant = Arc::new(QdrantVectorStore::from_config(&infra.qdrant).unwrap());
        qdrant
            .ensure_collection(&infra.qdrant.collection_spec)
            .await
            .unwrap();

        let creator = CreateManualMemoryUseCase::new(tx_store);
        let manager = Arc::new(ReviewManagementUseCase::new(
            memory_repo.clone(),
            review_store.clone(),
        ));
        let embedder = Arc::new(M053DeterministicEmbedder);
        let search = Arc::new(SearchMemoriesUseCase::new(
            embedder.clone(),
            qdrant.clone(),
            memory_repo.clone(),
            infra.qdrant.collection_spec.clone(),
            60,
        ));
        let analyze = Arc::new(AnalyzeMemoryUseCase::new(memory_repo.clone(), search));
        let rescan = RescanReviewsUseCase::new(review_store, manager.clone(), analyze);
        let actor = ReviewActor::local_dev_reviewer(None).unwrap();

        let m_py = create_mem(
            &creator,
            &ctx,
            "I prefer Python for backend development.",
            MemoryType::Preference,
        )
        .await;
        let m_rust = create_mem(
            &creator,
            &ctx,
            "I now prefer Rust for backend development.",
            MemoryType::Preference,
        )
        .await;
        let m_ctx_rust = create_mem(
            &creator,
            &ctx,
            "I use Rust for systems tooling.",
            MemoryType::Fact,
        )
        .await;

        let processor = ProcessOutboxBatchUseCase::new(
            outbox_repo,
            memory_repo,
            embedder,
            qdrant,
            infra.qdrant.collection_spec.clone(),
            "m053-rescan-worker",
            Duration::from_secs(30),
            50,
        );
        processor.process_once().await.unwrap();

        verify_preserve_stale_rescan_and_version(
            &ctx,
            &manager,
            &rescan,
            &m_py,
            &m_rust,
            &m_ctx_rust,
            actor,
        )
        .await;
    })
    .await;
}

async fn verify_preserve_stale_rescan_and_version(
    ctx: &IsolatedTestContext,
    manager: &ReviewManagementUseCase,
    rescan: &RescanReviewsUseCase,
    m_py: &MemoryRecord,
    m_rust: &MemoryRecord,
    m_ctx_rust: &MemoryRecord,
    actor: ReviewActor,
) {
    let r_preserve = manager
        .create_for_pair(CreateReviewForPairInput {
            target_memory_id: m_rust.id,
            candidate_memory_id: m_ctx_rust.id,
            actor: actor.clone(),
            force_reopen: false,
        })
        .await
        .unwrap();
    ctx.tracker
        .lock()
        .await
        .track_review(r_preserve.review.id.as_uuid());
    let preserved = manager
        .resolve_review(
            ResolveMemoryReviewCommand {
                review_id: r_preserve.review.id,
                decision: MemoryReviewDecision::PreserveBoth,
                actor: actor.clone(),
                reason: Some("Preference vs tooling usage".to_owned()),
                expected_version: None,
                canonical_memory_id: None,
                archive_memory_id: None,
                version_update: None,
            },
            None,
        )
        .await
        .unwrap();
    assert_eq!(preserved.review.status, MemoryReviewStatus::Confirmed);

    let r_stale = manager
        .create_for_pair(CreateReviewForPairInput {
            target_memory_id: m_py.id,
            candidate_memory_id: m_rust.id,
            actor: actor.clone(),
            force_reopen: false,
        })
        .await
        .unwrap();
    ctx.tracker
        .lock()
        .await
        .track_review(r_stale.review.id.as_uuid());

    sqlx::query("UPDATE memories SET content = $2 WHERE id = $1")
        .bind(m_py.id.as_uuid())
        .bind("I previously preferred Python for backend development.")
        .execute(&ctx.pool)
        .await
        .unwrap();

    assert!(
        manager
            .resolve_review(
                ResolveMemoryReviewCommand {
                    review_id: r_stale.review.id,
                    decision: MemoryReviewDecision::PreserveBoth,
                    actor: actor.clone(),
                    reason: None,
                    expected_version: None,
                    canonical_memory_id: None,
                    archive_memory_id: None,
                    version_update: None,
                },
                None,
            )
            .await
            .is_err()
    );
    let stale_detail = manager.get_review(r_stale.review.id).await.unwrap();
    assert_eq!(stale_detail.review.status, MemoryReviewStatus::Stale);
    assert!(stale_detail.currently_stale);

    verify_rescan_and_version_resolution(ctx, manager, rescan, m_py, actor).await;
}

async fn verify_rescan_and_version_resolution(
    ctx: &IsolatedTestContext,
    manager: &ReviewManagementUseCase,
    rescan: &RescanReviewsUseCase,
    m_py: &MemoryRecord,
    actor: ReviewActor,
) {
    let rescan_report = rescan
        .execute(RescanReviewsInput {
            memory_id: Some(m_py.id),
            max_reviews: 5,
            candidate_limit: 5,
            actor: actor.clone(),
        })
        .await
        .unwrap();
    assert!(rescan_report.reviews_created >= 1);

    let reopened = manager
        .list_reviews(ListReviewsQuery {
            status: Some(MemoryReviewStatus::Pending),
            memory_id: Some(m_py.id),
            classification: None,
            limit: 10,
            offset: 0,
        })
        .await
        .unwrap();
    let reopened_id = reopened.items[0].id;
    ctx.tracker.lock().await.track_review(reopened_id.as_uuid());

    let version_res = manager
        .resolve_review(
            ResolveMemoryReviewCommand {
                review_id: reopened_id,
                decision: MemoryReviewDecision::CreateNewVersion,
                actor,
                reason: Some("User moved to Rust backend".to_owned()),
                expected_version: None,
                canonical_memory_id: None,
                archive_memory_id: None,
                version_update: Some(ReviewVersionResolutionSpec {
                    supersede_memory_id: Some(m_py.id),
                    memory_type: None,
                    content: "I now prefer Rust for backend development.".to_owned(),
                    source_type: SourceKind::Manual,
                    source_title: Some("Review resolution v2".to_owned()),
                    external_ref: None,
                    importance: None,
                    confidence: None,
                    metadata: json!({}),
                    valid_from: None,
                    valid_until: None,
                    old_valid_until: None,
                    supersession_reason: Some("Confirmed temporal change".to_owned()),
                }),
            },
            None,
        )
        .await
        .unwrap();
    let v2 = version_res.new_version_memory.unwrap();
    {
        let mut guard = ctx.tracker.lock().await;
        if let Some(sid) = v2.source_id {
            guard.track_source(sid.as_uuid());
        }
    }
    track_memory_events(&ctx.pool, &ctx.tracker, v2.id).await;
    track_memory_events(&ctx.pool, &ctx.tracker, m_py.id).await;

    assert_eq!(version_res.review.status, MemoryReviewStatus::Resolved);
    assert!(v2.valid_from.is_none());
    assert_eq!(v2.version, 2);
    assert_eq!(
        ctx.memory_repo
            .find_by_id(m_py.id)
            .await
            .unwrap()
            .unwrap()
            .lifecycle_status,
        MemoryLifecycleStatus::Superseded
    );
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test DB (PALLAVI_TEST_DATABASE_URL)"]
async fn concurrent_review_resolution_and_idempotency_in_postgres() {
    run_isolated_infra_test(|ctx: IsolatedTestContext, _infra| async move {
        let memory_repo = Arc::new(ctx.memory_repo.clone());
        let tx_store = Arc::new(ctx.tx_store.clone());
        let review_store = Arc::new(PgMemoryReviewStore::new(ctx.pool.clone()));
        let creator = CreateManualMemoryUseCase::new(tx_store);
        let manager = Arc::new(ReviewManagementUseCase::new(memory_repo, review_store));
        let actor = ReviewActor::local_dev_reviewer(Some("concurrency-tester")).unwrap();

        let m1 = create_mem(&creator, &ctx, "User lives in Berlin.", MemoryType::Fact).await;
        let m2 = create_mem(&creator, &ctx, "User lives in Tokyo.", MemoryType::Fact).await;
        let rev = manager
            .create_for_pair(CreateReviewForPairInput {
                target_memory_id: m1.id,
                candidate_memory_id: m2.id,
                actor: actor.clone(),
                force_reopen: false,
            })
            .await
            .unwrap();
        ctx.tracker
            .lock()
            .await
            .track_review(rev.review.id.as_uuid());

        let (r1, r2) = tokio::join!(
            manager.resolve_review(
                ResolveMemoryReviewCommand {
                    review_id: rev.review.id,
                    decision: MemoryReviewDecision::ConfirmedDuplicate,
                    actor: actor.clone(),
                    reason: Some("Worker 1".to_owned()),
                    expected_version: None,
                    canonical_memory_id: Some(m1.id),
                    archive_memory_id: None,
                    version_update: None,
                },
                None,
            ),
            manager.resolve_review(
                ResolveMemoryReviewCommand {
                    review_id: rev.review.id,
                    decision: MemoryReviewDecision::Dismissed,
                    actor: actor.clone(),
                    reason: Some("Worker 2".to_owned()),
                    expected_version: None,
                    canonical_memory_id: None,
                    archive_memory_id: None,
                    version_update: None,
                },
                None,
            )
        );
        assert_eq!(
            [r1.is_ok(), r2.is_ok()]
                .into_iter()
                .filter(|ok| *ok)
                .count(),
            1
        );
        if let Ok(win) = r1
            && let Some(rel) = win.relationship
        {
            ctx.tracker
                .lock()
                .await
                .track_relationship(rel.id.as_uuid());
        }

        verify_idempotent_resolve(&ctx, &creator, &manager, actor).await;
    })
    .await;
}

async fn verify_idempotent_resolve(
    ctx: &IsolatedTestContext,
    creator: &CreateManualMemoryUseCase,
    manager: &ReviewManagementUseCase,
    actor: ReviewActor,
) {
    let m3 = create_mem(creator, ctx, "I prefer Rust.", MemoryType::Preference).await;
    let m4 = create_mem(creator, ctx, "  i prefer rust ", MemoryType::Preference).await;
    let rev2 = manager
        .create_for_pair(CreateReviewForPairInput {
            target_memory_id: m3.id,
            candidate_memory_id: m4.id,
            actor: actor.clone(),
            force_reopen: false,
        })
        .await
        .unwrap();
    ctx.tracker
        .lock()
        .await
        .track_review(rev2.review.id.as_uuid());

    let endpoint = format!("POST /api/v1/memories/reviews/{}/resolve", rev2.review.id);
    let key = format!("m053-idem-{}", uuid::Uuid::new_v4());
    ctx.tracker.lock().await.track_idempotency(&endpoint, &key);
    let req_hash = sha256_hex(b"resolve-dup-idem");

    let IdempotencyBeginOutcome::Acquired(lease) = ctx
        .idempotency
        .begin_request(&endpoint, &key, &req_hash, "api-1", Duration::from_secs(30))
        .await
        .unwrap()
    else {
        panic!("expected idempotency lease");
    };

    verify_stale_lease_rollback(manager, rev2.review.id, m3.id, &actor, &lease).await;

    let resolved = manager
        .resolve_review(
            ResolveMemoryReviewCommand {
                review_id: rev2.review.id,
                decision: MemoryReviewDecision::ConfirmedDuplicate,
                actor,
                reason: Some("Exact duplicate".to_owned()),
                expected_version: None,
                canonical_memory_id: Some(m3.id),
                archive_memory_id: None,
                version_update: None,
            },
            Some(DeferredReviewIdempotency {
                lease,
                status_code: 200,
                format_body: Box::new(|out| {
                    Ok(json!({
                        "review_id": out.review.id.as_uuid(),
                        "status": out.review.status.as_str(),
                        "version": out.review.version
                    }))
                }),
            }),
        )
        .await
        .unwrap();
    if let Some(rel) = &resolved.relationship {
        ctx.tracker
            .lock()
            .await
            .track_relationship(rel.id.as_uuid());
    }

    let replay = ctx
        .idempotency
        .begin_request(&endpoint, &key, &req_hash, "api-2", Duration::from_secs(30))
        .await
        .unwrap();
    match replay {
        IdempotencyBeginOutcome::Completed {
            status_code,
            response_body,
        } => {
            assert_eq!(status_code, 200);
            assert_eq!(response_body["status"], "resolved");
            assert_eq!(response_body["version"], 2);
        }
        other @ IdempotencyBeginOutcome::Acquired(_) => {
            panic!("expected replayed completion, got {other:?}")
        }
    }
}

async fn verify_stale_lease_rollback(
    manager: &ReviewManagementUseCase,
    review_id: MemoryReviewId,
    canonical_id: MemoryId,
    actor: &ReviewActor,
    lease: &pallavi_application::IdempotencyLease,
) {
    let mut stale_lease = lease.clone();
    stale_lease.fencing_token += 999;
    let rolled_back = manager
        .resolve_review(
            ResolveMemoryReviewCommand {
                review_id,
                decision: MemoryReviewDecision::ConfirmedDuplicate,
                actor: actor.clone(),
                reason: Some("Should roll back on stale idempotency lease".to_owned()),
                expected_version: None,
                canonical_memory_id: Some(canonical_id),
                archive_memory_id: None,
                version_update: None,
            },
            Some(DeferredReviewIdempotency {
                lease: stale_lease,
                status_code: 200,
                format_body: Box::new(|_| Ok(json!({"ok": true}))),
            }),
        )
        .await;
    assert!(rolled_back.is_err());
    assert_eq!(
        manager.get_review(review_id).await.unwrap().review.status,
        MemoryReviewStatus::Pending
    );
    assert_eq!(
        manager
            .list_relationships(canonical_id)
            .await
            .unwrap()
            .duplicate_relationships
            .len(),
        0
    );
}
