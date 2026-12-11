//! End-to-end semantic search test using real `BAAI/bge-m3` weights via the Python AI worker.
//!
//! Run explicitly after installing `apps/ai-worker[embeddings]` and setting
//! `PALLAVI_EMBEDDING_PROVIDER=bge_m3`:
//! `cargo test -p pallavi-infrastructure --test real_bge_m3 -- --ignored`

use std::sync::Arc;
use std::time::Duration;

use pallavi_application::{
    EmbeddingProvider, ProcessOutboxBatchUseCase, SearchMemoriesInput, SearchMemoriesUseCase,
    TransactionalMemoryStore, VectorCollectionSpec, VectorDistanceMetric,
};
use pallavi_domain::{MemoryRecord, MemoryType, NewMemoryRecord, OutboxEvent};
use pallavi_infrastructure::{
    AppConfig, HttpAiWorkerClient, PgMemoryRepository, PgOutboxRepository,
    PgTransactionalMemoryStore, QdrantVectorStore, connect_pool, run_migrations,
};
use serde_json::json;

#[tokio::test]
#[ignore = "requires installed BAAI/bge-m3 weights and running AI worker"]
async fn real_bge_m3_semantic_search_end_to_end() {
    let mut config = AppConfig::from_env().expect("env config required");
    config.qdrant.collection_spec = VectorCollectionSpec {
        collection_name: format!("pallavi_real_bge_{}", uuid::Uuid::new_v4().simple()),
        dense_vector_name: "dense".to_owned(),
        dense_dimension: 1024,
        distance: VectorDistanceMetric::Cosine,
        sparse_vector_name: "sparse".to_owned(),
        on_disk_payload: true,
        sparse_use_idf: false,
    };

    let worker = Arc::new(HttpAiWorkerClient::from_config(&config.ai_worker).unwrap());
    let emb_health = EmbeddingProvider::health(worker.as_ref()).await;
    assert!(
        emb_health.available,
        "BGE-M3 embedding worker must be configured and available: {}",
        emb_health.detail
    );

    let pool = connect_pool(&config.database).await.unwrap();
    run_migrations(&pool).await.unwrap();
    let memory_repo = Arc::new(PgMemoryRepository::new(pool.clone()));
    let outbox_repo = Arc::new(PgOutboxRepository::new(pool.clone()));
    let tx_store = Arc::new(PgTransactionalMemoryStore::new(pool));
    let qdrant = Arc::new(QdrantVectorStore::from_config(&config.qdrant).unwrap());

    let mem = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Preference,
        content: "I drink pour-over Ethiopian coffee every morning before coding.".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.9,
        confidence: 1.0,
        metadata: json!({"tags": ["coffee", "routine"]}),
    })
    .unwrap();
    tx_store
        .save_manual_memory(None, &mem, &OutboxEvent::memory_created(&mem), None)
        .await
        .unwrap();

    let processor = ProcessOutboxBatchUseCase::new(
        outbox_repo,
        memory_repo.clone(),
        worker.clone(),
        qdrant.clone(),
        config.qdrant.collection_spec.clone(),
        "real-bge-m3-test",
        Duration::from_secs(60),
        10,
    );
    let report = processor.process_once().await.unwrap();
    assert!(report.indexed >= 1);

    let search = SearchMemoriesUseCase::new(
        worker,
        qdrant,
        memory_repo,
        config.qdrant.collection_spec,
        60,
    );
    let res = search
        .execute(SearchMemoriesInput {
            query: "What morning beverage do I enjoy before programming?".to_owned(),
            limit: 5,
            memory_type: None,
            source: None,
            tags: vec![],
        })
        .await
        .unwrap();
    assert!(res.results.iter().any(|h| h.memory.id == mem.id));

    let del_ev = OutboxEvent::memory_deleted(mem.id, mem.source_id);
    let _ = tx_store.delete_memory_with_event(mem.id, &del_ev).await;
}
