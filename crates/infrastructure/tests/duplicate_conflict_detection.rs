//! Isolated PostgreSQL + Qdrant Milestone 05.2 integration tests for non-destructive
//! duplicate detection, potential-conflict analysis, temporal awareness, and honest fallbacks.
//!
//! Strictly isolated to `PALLAVI_TEST_DATABASE_URL` and ephemeral Qdrant collections.
//!
//! Run offline-DB/Qdrant suite:
//! `cargo test -p pallavi-infrastructure --test duplicate_conflict_detection isolated_duplicate_and_conflict_detection_across_postgres_and_qdrant -- --ignored`
//!
//! Run real BGE-M3 + optional single-residency reranker end-to-end test:
//! `cargo test -p pallavi-infrastructure --test duplicate_conflict_detection real_bge_m3_duplicate_and_conflict_analysis_end_to_end -- --ignored --nocapture`

mod common;

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{Duration as ChronoDuration, Utc};
use common::{IsolatedTestContext, TestFixtureTracker, run_isolated_infra_test};
use pallavi_application::{
    AnalyzeMemoryInput, AnalyzeMemoryUseCase, ApplicationError, CreateManualMemoryInput,
    CreateManualMemoryUseCase, CreateMemoryVersionInput, CreateMemoryVersionUseCase,
    DeleteMemoryUseCase, DenseSparseEmbedding, EmbeddingBatchResult, EmbeddingHealth,
    EmbeddingInput, EmbeddingProvider, MemoryRepository, ProcessOutboxBatchUseCase,
    RerankCandidate, RerankProvider, RerankResult, SearchMemoriesUseCase, SparseVectorData,
    VectorCollectionSpec, VectorDistanceMetric, VectorStore,
};
use pallavi_domain::{
    MemoryComparisonClassification, MemoryId, MemoryLifecycleStatus, MemoryType,
    RecommendedReviewAction, SourceKind, TemporalRelationship,
};
use pallavi_infrastructure::{HttpAiWorkerClient, QdrantVectorStore};
use serde_json::json;
use tokio::sync::Mutex;

struct M052DeterministicEmbedder;

impl M052DeterministicEmbedder {
    fn encode(text: &str) -> (Vec<f32>, SparseVectorData) {
        let lower = text.to_ascii_lowercase();
        let mut dense = vec![0.0_f32; 1024];
        for (idx, kw) in [
            "prefer",
            "rust",
            "python",
            "backend",
            "machine",
            "live",
            "berlin",
            "tokyo",
            "docker",
            "postgresql",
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

        let mut indices = Vec::new();
        let mut values = Vec::new();
        for (idx, kw) in [
            (701_u32, "prefer"),
            (702, "rust"),
            (703, "python"),
            (704, "backend"),
            (705, "live"),
            (706, "berlin"),
            (707, "tokyo"),
            (708, "use"),
        ] {
            if lower.contains(kw) {
                indices.push(idx);
                values.push(1.0);
            }
        }
        if indices.is_empty() {
            indices.push(799);
            values.push(0.2);
        }
        (dense, SparseVectorData { indices, values })
    }
}

#[async_trait]
impl EmbeddingProvider for M052DeterministicEmbedder {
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
            detail: "deterministic M05.2 test embedder".to_owned(),
        }
    }
}

struct UnavailableReranker;

#[async_trait]
impl RerankProvider for UnavailableReranker {
    async fn rerank(
        &self,
        _query: &str,
        _candidates: Vec<RerankCandidate>,
        _top_n: usize,
    ) -> Result<Vec<RerankResult>, ApplicationError> {
        Err(ApplicationError::ExternalService(
            "reranker intentionally unavailable in fallback check".to_owned(),
        ))
    }
}

async fn track_memory_and_events(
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

async fn create_manual(
    uc: &CreateManualMemoryUseCase,
    ctx: &IsolatedTestContext,
    content: &str,
    memory_type: MemoryType,
) -> MemoryId {
    let created = uc
        .execute(CreateManualMemoryInput {
            memory_type,
            content: content.to_owned(),
            source_type: SourceKind::Manual,
            source_title: Some("M05.2 test".to_owned()),
            external_ref: None,
            importance: Some(0.85),
            confidence: Some(0.95),
            metadata: json!({"tags": ["m052_test"]}),
            valid_from: None,
            valid_until: None,
        })
        .await
        .unwrap();
    {
        let mut guard = ctx.tracker.lock().await;
        guard.track_source(created.source.id.as_uuid());
    }
    track_memory_and_events(&ctx.pool, &ctx.tracker, created.memory.id).await;
    created.memory.id
}

async fn init_collection_and_track(
    ctx: &IsolatedTestContext,
    qdrant_cfg: &mut pallavi_infrastructure::QdrantConfig,
    qdrant: &QdrantVectorStore,
    prefix: &str,
) {
    let test_collection = format!("{prefix}_{}", uuid::Uuid::new_v4().simple());
    qdrant_cfg.collection_spec = collection_spec(test_collection.clone());
    ctx.tracker
        .lock()
        .await
        .track_qdrant_collection(qdrant_cfg.clone(), test_collection);
    qdrant
        .ensure_collection(&qdrant_cfg.collection_spec)
        .await
        .unwrap();
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test DB (PALLAVI_TEST_DATABASE_URL) and Qdrant"]
async fn isolated_duplicate_and_conflict_detection_across_postgres_and_qdrant() {
    run_isolated_infra_test(|ctx: IsolatedTestContext, mut infra| async move {
        let qdrant = Arc::new(QdrantVectorStore::from_config(&infra.qdrant).unwrap());
        init_collection_and_track(&ctx, &mut infra.qdrant, &qdrant, "pallavi_it_m052").await;

        let memory_repo = Arc::new(ctx.memory_repo.clone());
        let outbox_repo = Arc::new(ctx.outbox_repo.clone());
        let tx_store = Arc::new(ctx.tx_store.clone());
        let embedder = Arc::new(M052DeterministicEmbedder);

        let seeded = seed_isolated_m052_fixtures(&ctx, &memory_repo, &tx_store).await;
        let processor = ProcessOutboxBatchUseCase::new(
            outbox_repo,
            memory_repo.clone(),
            embedder.clone(),
            qdrant.clone(),
            infra.qdrant.collection_spec.clone(),
            "m052-isolated-worker",
            Duration::from_secs(30),
            50,
        );
        processor.process_once().await.unwrap();

        let search_uc = Arc::new(
            SearchMemoriesUseCase::new(
                embedder,
                qdrant,
                memory_repo.clone(),
                infra.qdrant.collection_spec.clone(),
                60,
            )
            .with_reranker(Arc::new(UnavailableReranker), true, 10),
        );
        let analyze_uc = AnalyzeMemoryUseCase::new(memory_repo.clone(), search_uc);
        verify_isolated_m052_assertions(&analyze_uc, &memory_repo, seeded).await;
    })
    .await;
}

struct SeededM052Ids {
    v1_id: MemoryId,
    v2_id: MemoryId,
    dup_id: MemoryId,
    city_a: MemoryId,
    city_b: MemoryId,
    deleted_id: MemoryId,
}

async fn seed_isolated_m052_fixtures(
    ctx: &IsolatedTestContext,
    memory_repo: &Arc<pallavi_infrastructure::PgMemoryRepository>,
    tx_store: &Arc<pallavi_infrastructure::PgTransactionalMemoryStore>,
) -> SeededM052Ids {
    let create_uc = CreateManualMemoryUseCase::new(tx_store.clone());
    let version_uc = CreateMemoryVersionUseCase::new(tx_store.clone());
    let delete_uc = DeleteMemoryUseCase::new(memory_repo.clone(), tx_store.clone());

    let v1_id = create_manual(
        &create_uc,
        ctx,
        "I prefer Python for backend development.",
        MemoryType::Preference,
    )
    .await;
    let v2_res = version_uc
        .execute(CreateMemoryVersionInput {
            target_memory_id: v1_id,
            memory_type: None,
            content: "I now prefer Rust for backend development.".to_owned(),
            source_type: SourceKind::Manual,
            source_title: Some("M05.2 version".to_owned()),
            external_ref: None,
            importance: None,
            confidence: None,
            metadata: json!({"tags": ["m052_test"]}),
            valid_from: Some(Utc::now() - ChronoDuration::days(1)),
            valid_until: None,
            old_valid_until: Some(Utc::now() - ChronoDuration::days(1)),
            supersession_reason: Some("switched backend preference".to_owned()),
        })
        .await
        .unwrap();
    {
        let mut guard = ctx.tracker.lock().await;
        guard.track_source(v2_res.source.id.as_uuid());
    }
    track_memory_and_events(&ctx.pool, &ctx.tracker, v1_id).await;
    track_memory_and_events(&ctx.pool, &ctx.tracker, v2_res.new_version.id).await;

    let dup_id = create_manual(
        &create_uc,
        ctx,
        "  i now prefer   rust for backend development ",
        MemoryType::Preference,
    )
    .await;
    let city_a = create_manual(&create_uc, ctx, "User lives in Berlin.", MemoryType::Fact).await;
    let city_b = create_manual(
        &create_uc,
        ctx,
        "User currently lives in Tokyo.",
        MemoryType::Fact,
    )
    .await;
    let deleted_id =
        create_manual(&create_uc, ctx, "User lives in Berlin.", MemoryType::Fact).await;
    let _deleted_event_id = delete_uc.execute(deleted_id).await.unwrap();
    track_memory_and_events(&ctx.pool, &ctx.tracker, deleted_id).await;

    SeededM052Ids {
        v1_id,
        v2_id: v2_res.new_version.id,
        dup_id,
        city_a,
        city_b,
        deleted_id,
    }
}

async fn verify_isolated_m052_assertions(
    analyze_uc: &AnalyzeMemoryUseCase,
    memory_repo: &Arc<pallavi_infrastructure::PgMemoryRepository>,
    seeded: SeededM052Ids,
) {
    let v2_analysis = analyze_uc
        .execute(AnalyzeMemoryInput {
            memory_id: seeded.v2_id,
            candidate_limit: 10,
            include_historical: true,
            enable_reranking: true,
        })
        .await
        .unwrap();
    assert_eq!(v2_analysis.ranking_source, "hybrid_rrf_fallback");
    assert!(v2_analysis.fallback_reason.is_some());
    assert!(v2_analysis.analysis.iter().all(|item| {
        item.candidate_memory_id != seeded.v2_id && item.candidate_memory_id != seeded.deleted_id
    }));
    let dup_item = v2_analysis
        .analysis
        .iter()
        .find(|a| a.candidate_memory_id == seeded.dup_id)
        .expect("normalized duplicate returned");
    assert_eq!(
        dup_item.classification,
        MemoryComparisonClassification::ExactDuplicate
    );
    let lineage_item = v2_analysis
        .analysis
        .iter()
        .find(|a| a.candidate_memory_id == seeded.v1_id)
        .expect("superseded lineage v1 returned when include_historical=true");
    assert_eq!(
        lineage_item.temporal_relationship,
        TemporalRelationship::LineageSuperseded
    );
    assert_eq!(
        lineage_item.classification,
        MemoryComparisonClassification::HistoricalChange
    );

    let city_analysis = analyze_uc
        .execute(AnalyzeMemoryInput {
            memory_id: seeded.city_b,
            candidate_limit: 2,
            include_historical: false,
            enable_reranking: false,
        })
        .await
        .unwrap();
    assert!(city_analysis.analysis.len() <= 2);
    let conflict_item = city_analysis
        .analysis
        .iter()
        .find(|a| a.candidate_memory_id == seeded.city_a)
        .expect("conflicting city memory returned");
    assert_eq!(
        conflict_item.classification,
        MemoryComparisonClassification::PotentialConflict
    );
    assert_eq!(
        conflict_item.temporal_relationship,
        TemporalRelationship::Unknown
    );
    assert_eq!(
        conflict_item.recommended_action,
        RecommendedReviewAction::Review
    );

    for id in [seeded.city_a, seeded.city_b, seeded.v2_id] {
        assert_eq!(
            memory_repo
                .find_by_id(id)
                .await
                .unwrap()
                .unwrap()
                .lifecycle_status,
            MemoryLifecycleStatus::Active
        );
    }
}

#[tokio::test]
#[ignore = "requires PALLAVI_TEST_DATABASE_URL, Qdrant, installed BAAI/bge-m3 weights, and running AI worker"]
async fn real_bge_m3_duplicate_and_conflict_analysis_end_to_end() {
    run_isolated_infra_test(|ctx: IsolatedTestContext, mut infra| async move {
        let qdrant = Arc::new(QdrantVectorStore::from_config(&infra.qdrant).unwrap());
        init_collection_and_track(&ctx, &mut infra.qdrant, &qdrant, "pallavi_real_m052").await;

        let worker = Arc::new(HttpAiWorkerClient::from_config(&infra.ai_worker).unwrap());
        let emb_health = EmbeddingProvider::health(worker.as_ref()).await;
        assert!(
            emb_health.available,
            "BGE-M3 embedding worker must be ready: {}",
            emb_health.detail
        );

        let memory_repo = Arc::new(ctx.memory_repo.clone());
        let outbox_repo = Arc::new(ctx.outbox_repo.clone());
        let tx_store = Arc::new(ctx.tx_store.clone());

        let create_uc = CreateManualMemoryUseCase::new(tx_store);
        let id_berlin =
            create_manual(&create_uc, &ctx, "User lives in Berlin.", MemoryType::Fact).await;
        let id_dup = create_manual(
            &create_uc,
            &ctx,
            "  user lives in berlin ",
            MemoryType::Fact,
        )
        .await;
        let id_tokyo = create_manual(
            &create_uc,
            &ctx,
            "User currently lives in Tokyo.",
            MemoryType::Fact,
        )
        .await;
        let id_rust = create_manual(
            &create_uc,
            &ctx,
            "I use Rust for backend development.",
            MemoryType::Fact,
        )
        .await;
        let id_python = create_manual(
            &create_uc,
            &ctx,
            "I use Python for machine learning.",
            MemoryType::Fact,
        )
        .await;
        let _id_unrelated = create_manual(
            &create_uc,
            &ctx,
            "Bananas are a convenient source of potassium.",
            MemoryType::Fact,
        )
        .await;

        let processor = ProcessOutboxBatchUseCase::new(
            outbox_repo,
            memory_repo.clone(),
            worker.clone(),
            qdrant.clone(),
            infra.qdrant.collection_spec.clone(),
            "real-bge-m3-m052-test",
            Duration::from_secs(120),
            20,
        );
        assert_eq!(processor.process_once().await.unwrap().indexed, 6);

        let search_uc = Arc::new(
            SearchMemoriesUseCase::new(
                worker.clone(),
                qdrant,
                memory_repo.clone(),
                infra.qdrant.collection_spec.clone(),
                60,
            )
            .with_reranker(worker.clone(), false, 10),
        );
        let analyze_uc = AnalyzeMemoryUseCase::new(memory_repo, search_uc);
        verify_real_bge_m3_analysis(
            &analyze_uc,
            worker.as_ref(),
            id_berlin,
            id_dup,
            id_tokyo,
            id_rust,
            id_python,
        )
        .await;
    })
    .await;
}

async fn verify_real_bge_m3_analysis(
    analyze_uc: &AnalyzeMemoryUseCase,
    worker: &HttpAiWorkerClient,
    id_berlin: MemoryId,
    id_dup: MemoryId,
    id_tokyo: MemoryId,
    id_rust: MemoryId,
    id_python: MemoryId,
) {
    let city_res = analyze_uc
        .execute(AnalyzeMemoryInput {
            memory_id: id_berlin,
            candidate_limit: 5,
            include_historical: false,
            enable_reranking: false,
        })
        .await
        .unwrap();
    println!(
        "REAL_M052_CITY_RRF latency_ms={} method={} ranking={} summary={:?}",
        city_res.latency_ms, city_res.retrieval_method, city_res.ranking_source, city_res.summary
    );
    let dup_item = city_res
        .analysis
        .iter()
        .find(|a| a.candidate_memory_id == id_dup)
        .expect("real BGE-M3 retrieves normalized duplicate");
    assert_eq!(
        dup_item.classification,
        MemoryComparisonClassification::ExactDuplicate
    );
    let conflict_item = city_res
        .analysis
        .iter()
        .find(|a| a.candidate_memory_id == id_tokyo)
        .expect("real BGE-M3 retrieves conflicting city");
    assert_eq!(
        conflict_item.classification,
        MemoryComparisonClassification::PotentialConflict
    );

    let tech_res = analyze_uc
        .execute(AnalyzeMemoryInput {
            memory_id: id_rust,
            candidate_limit: 5,
            include_historical: false,
            enable_reranking: false,
        })
        .await
        .unwrap();
    println!(
        "REAL_M052_TECH_RRF latency_ms={} method={} ranking={}",
        tech_res.latency_ms, tech_res.retrieval_method, tech_res.ranking_source
    );
    let py_item = tech_res
        .analysis
        .iter()
        .find(|a| a.candidate_memory_id == id_python)
        .expect("real BGE-M3 retrieves related Python ML memory");
    assert_eq!(
        py_item.classification,
        MemoryComparisonClassification::RelatedInformation
    );

    let rerank_health = RerankProvider::health(worker).await;
    if rerank_health.configured && rerank_health.available {
        let reranked = analyze_uc
            .execute(AnalyzeMemoryInput {
                memory_id: id_berlin,
                candidate_limit: 4,
                include_historical: false,
                enable_reranking: true,
            })
            .await
            .unwrap();
        println!(
            "REAL_M052_RERANKED latency_ms={} ranking={} model={:?}",
            reranked.latency_ms, reranked.ranking_source, reranked.rerank_model
        );
        assert_eq!(reranked.ranking_source, "cross_encoder_reranked");
    }
}
