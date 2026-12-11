//! Live PostgreSQL + Qdrant semantic indexing, hybrid RRF search, reindex,
//! and deletion integration tests for Milestone 03.
//!
//! Marked `#[ignore]` so offline unit suites run cleanly without Docker.
//! Run against live Docker PostgreSQL + Qdrant via:
//! `cargo test -p pallavi-infrastructure --test qdrant_semantic -- --ignored`

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use pallavi_application::{
    ApplicationError, DenseSparseEmbedding, EmbeddingBatchResult, EmbeddingHealth, EmbeddingInput,
    EmbeddingProvider, OutboxRepository, ProcessOutboxBatchUseCase, ReindexMemoriesUseCase,
    ReindexMode, SearchMemoriesInput, SearchMemoriesUseCase, SparseVectorData,
    TransactionalMemoryStore, VectorCollectionSpec, VectorDistanceMetric, VectorStore,
};
use pallavi_domain::{
    MemoryId, MemoryRecord, MemoryType, NewMemoryRecord, OutboxEvent, OutboxStatus,
};
use pallavi_infrastructure::{
    AppConfig, PgMemoryRepository, PgOutboxRepository, PgTransactionalMemoryStore,
    QdrantVectorStore, connect_pool, run_migrations,
};
use serde_json::json;

/// Deterministic 1024-dim dense + sparse embedding provider for verifying real
/// PostgreSQL + Qdrant roundtrips when `BAAI/bge-m3` weights are not installed.
struct DeterministicBgeShapeEmbedder;

impl DeterministicBgeShapeEmbedder {
    fn encode(text: &str) -> (Vec<f32>, SparseVectorData) {
        let lower = text.to_ascii_lowercase();
        let mut dense = vec![0.0_f32; 1024];
        // Semantic topic buckets so paraphrased queries ("rust vector memory" vs "qdrant storage") match.
        if lower.contains("rust") || lower.contains("systems") || lower.contains("axum") {
            dense[0] += 1.0;
        }
        if lower.contains("qdrant") || lower.contains("vector") || lower.contains("semantic") {
            dense[1] += 1.0;
        }
        if lower.contains("postgres")
            || lower.contains("database")
            || lower.contains("authoritative")
        {
            dense[2] += 1.0;
        }
        if lower.contains("cooking") || lower.contains("recipe") {
            dense[3] += 1.0;
        }
        let norm = dense.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
        for v in &mut dense {
            *v /= norm;
        }

        let mut indices = Vec::new();
        let mut values = Vec::new();
        for (tok_id, kw) in [
            (101_u32, "rust"),
            (102, "qdrant"),
            (103, "postgres"),
            (104, "vector"),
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
impl EmbeddingProvider for DeterministicBgeShapeEmbedder {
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
            detail: "deterministic 1024-dim test embedder".to_owned(),
        }
    }
}

#[tokio::test]
#[ignore = "requires live PostgreSQL and Qdrant instances"]
async fn outbox_indexes_searches_deduplicates_reindexes_and_deletes_across_postgres_and_qdrant() {
    let mut config = AppConfig::from_env().expect("DATABASE_URL / POSTGRES_* must be set in .env");
    pallavi_infrastructure::init_tracing(config.log_format);
    let test_collection = format!("pallavi_it_{}", uuid::Uuid::new_v4().simple());
    config.qdrant.collection_spec = VectorCollectionSpec {
        collection_name: test_collection.clone(),
        dense_vector_name: "dense".to_owned(),
        dense_dimension: 1024,
        distance: VectorDistanceMetric::Cosine,
        sparse_vector_name: "sparse".to_owned(),
        on_disk_payload: true,
        sparse_use_idf: false,
    };

    let pool = connect_pool(&config.database)
        .await
        .expect("Postgres reachable");
    run_migrations(&pool).await.expect("migrations succeed");

    let memory_repo = Arc::new(PgMemoryRepository::new(pool.clone()));
    let outbox_repo = Arc::new(PgOutboxRepository::new(pool.clone()));
    let tx_store = Arc::new(PgTransactionalMemoryStore::new(pool));
    let qdrant = Arc::new(QdrantVectorStore::from_config(&config.qdrant).expect("Qdrant client"));
    let embedder = Arc::new(DeterministicBgeShapeEmbedder);

    let mem = create_and_index_sample_memory(
        &tx_store,
        &outbox_repo,
        &memory_repo,
        &qdrant,
        &embedder,
        &config.qdrant.collection_spec,
    )
    .await;

    let search = SearchMemoriesUseCase::new(
        embedder.clone(),
        qdrant.clone(),
        memory_repo.clone(),
        config.qdrant.collection_spec.clone(),
        60,
    );
    let hit1 = search
        .execute(SearchMemoriesInput {
            query: "vector database storage".to_owned(),
            limit: 5,
            memory_type: Some(MemoryType::Fact),
            source: Some("manual".to_owned()),
            tags: vec!["qdrant".to_owned()],
        })
        .await
        .unwrap();
    assert!(hit1.results.iter().any(|r| r.memory.id == mem.id));

    let hit2 = search
        .execute(SearchMemoriesInput {
            query: "authoritative systems database".to_owned(),
            limit: 5,
            memory_type: None,
            source: None,
            tags: vec![],
        })
        .await
        .unwrap();
    assert!(hit2.results.iter().any(|r| r.memory.id == mem.id));

    delete_and_verify_excluded(
        &tx_store,
        &outbox_repo,
        &memory_repo,
        &qdrant,
        &embedder,
        &config.qdrant.collection_spec,
        &search,
        &mem,
    )
    .await;

    let reindex = ReindexMemoriesUseCase::new(
        memory_repo,
        outbox_repo,
        embedder,
        qdrant,
        config.qdrant.collection_spec,
        50,
    );
    let reindex_report = reindex
        .execute(ReindexMode::MissingOnly, false)
        .await
        .unwrap();
    assert_eq!(reindex_report.failed, 0);
}

#[allow(clippy::too_many_arguments)]
async fn delete_and_verify_excluded(
    tx_store: &Arc<PgTransactionalMemoryStore>,
    outbox_repo: &Arc<PgOutboxRepository>,
    memory_repo: &Arc<PgMemoryRepository>,
    qdrant: &Arc<QdrantVectorStore>,
    embedder: &Arc<DeterministicBgeShapeEmbedder>,
    spec: &VectorCollectionSpec,
    search: &SearchMemoriesUseCase,
    mem: &MemoryRecord,
) {
    let del_ev = OutboxEvent::memory_deleted(mem.id, mem.source_id);
    assert!(
        tx_store
            .delete_memory_with_event(mem.id, &del_ev)
            .await
            .unwrap()
    );
    let processor = ProcessOutboxBatchUseCase::new(
        outbox_repo.clone(),
        memory_repo.clone(),
        embedder.clone(),
        qdrant.clone(),
        spec.clone(),
        "it-qdrant-del-worker",
        Duration::from_secs(30),
        100,
    );
    let del_report = processor.process_once().await.unwrap();
    assert!(del_report.deleted >= 1);

    let after_del = search
        .execute(SearchMemoriesInput {
            query: "vector database storage".to_owned(),
            limit: 10,
            memory_type: None,
            source: None,
            tags: vec![],
        })
        .await
        .unwrap();
    assert!(!after_del.results.iter().any(|r| r.memory.id == mem.id));
}

async fn create_and_index_sample_memory(
    tx_store: &Arc<PgTransactionalMemoryStore>,
    outbox_repo: &Arc<PgOutboxRepository>,
    memory_repo: &Arc<PgMemoryRepository>,
    qdrant: &Arc<QdrantVectorStore>,
    embedder: &Arc<DeterministicBgeShapeEmbedder>,
    spec: &VectorCollectionSpec,
) -> MemoryRecord {
    let mem = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Fact,
        content: "PALLAVI stores vectors in Qdrant and authoritative memories in Postgres."
            .to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.95,
        confidence: 1.0,
        metadata: json!({"tags": ["rust", "qdrant"]}),
    })
    .unwrap();
    let created_ev = OutboxEvent::memory_created(&mem);
    tx_store
        .save_manual_memory(None, &mem, &created_ev, None)
        .await
        .unwrap();

    let processor = ProcessOutboxBatchUseCase::new(
        outbox_repo.clone(),
        memory_repo.clone(),
        embedder.clone(),
        qdrant.clone(),
        spec.clone(),
        "it-qdrant-worker",
        Duration::from_secs(30),
        200,
    );
    let report = processor.process_once().await.unwrap();
    assert!(report.indexed >= 1, "unexpected outbox report: {report:?}");

    let status = qdrant
        .collection_status(&spec.collection_name)
        .await
        .unwrap();
    assert!(status.exists);
    let count_after_first = status.points_count.unwrap_or(0);
    assert!(count_after_first >= 1);

    // Reprocessing duplicate creation event must be idempotent (no duplicate point).
    outbox_repo
        .create_event(&OutboxEvent::memory_created(&mem))
        .await
        .unwrap();
    let dup_report = processor.process_once().await.unwrap();
    assert!(dup_report.indexed >= 1);
    let count_after_dup = qdrant
        .collection_status(&spec.collection_name)
        .await
        .unwrap()
        .points_count
        .unwrap_or(0);
    assert_eq!(count_after_dup, count_after_first);
    mem
}

#[test]
fn dummy_compile_check_outbox_status_used() {
    let _ = (OutboxStatus::Pending, MemoryId::new());
}
