//! End-to-end semantic search test using real `BAAI/bge-m3` weights via the Python AI worker.
//!
//! Strictly isolated to `PALLAVI_TEST_DATABASE_URL` and an ephemeral `pallavi_real_bge_*` Qdrant
//! collection, reusing the local cached `BAAI/bge-m3` weights in the AI worker.
//!
//! Run explicitly after setting `PALLAVI_TEST_DATABASE_URL` and starting the AI worker:
//! `cargo test -p pallavi-infrastructure --test real_bge_m3 -- --ignored`

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{IsolatedTestContext, run_isolated_infra_test};
use pallavi_application::{
    EmbeddingProvider, ProcessOutboxBatchUseCase, SearchMemoriesInput, SearchMemoriesUseCase,
    TransactionalMemoryStore, VectorCollectionSpec, VectorDistanceMetric,
};
use pallavi_domain::{MemoryRecord, MemoryType, NewMemoryRecord, OutboxEvent};
use pallavi_infrastructure::{HttpAiWorkerClient, QdrantVectorStore};
use serde_json::json;

#[tokio::test]
#[ignore = "requires dedicated PALLAVI_TEST_DATABASE_URL, installed BAAI/bge-m3 weights, and running AI worker"]
async fn real_bge_m3_semantic_search_end_to_end() {
    run_isolated_infra_test(|ctx: IsolatedTestContext, mut infra| async move {
        let test_collection = format!("pallavi_real_bge_{}", uuid::Uuid::new_v4().simple());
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

        let worker = Arc::new(HttpAiWorkerClient::from_config(&infra.ai_worker).unwrap());
        let emb_health = EmbeddingProvider::health(worker.as_ref()).await;
        assert!(
            emb_health.available,
            "BGE-M3 embedding worker must be configured and available: {}",
            emb_health.detail
        );

        let memory_repo = Arc::new(ctx.memory_repo);
        let outbox_repo = Arc::new(ctx.outbox_repo);
        let tx_store = Arc::new(ctx.tx_store);
        let qdrant = Arc::new(QdrantVectorStore::from_config(&infra.qdrant).unwrap());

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
        let created_ev = OutboxEvent::memory_created(&mem);
        {
            let mut guard = ctx.tracker.lock().await;
            guard.track_memory(mem.id.as_uuid());
            guard.track_outbox_event(created_ev.id.as_uuid());
        }

        tx_store
            .save_manual_memory(None, &mem, &created_ev, None)
            .await
            .unwrap();

        let processor = ProcessOutboxBatchUseCase::new(
            outbox_repo.clone(),
            memory_repo.clone(),
            worker.clone(),
            qdrant.clone(),
            infra.qdrant.collection_spec.clone(),
            "real-bge-m3-test",
            Duration::from_secs(60),
            10,
        );
        let report = processor.process_once().await.unwrap();
        assert!(report.indexed >= 1);

        let search = SearchMemoriesUseCase::new(
            worker.clone(),
            qdrant.clone(),
            memory_repo.clone(),
            infra.qdrant.collection_spec.clone(),
            60,
        );
        let res = search
            .execute(SearchMemoriesInput {
                query: "What morning beverage do I enjoy before programming?".to_owned(),
                limit: 5,
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: None,
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();
        assert!(res.results.iter().any(|h| h.memory.id == mem.id));

        let del_ev = OutboxEvent::memory_deleted(mem.id, mem.source_id);
        ctx.tracker
            .lock()
            .await
            .track_outbox_event(del_ev.id.as_uuid());
        assert!(
            tx_store
                .delete_memory_with_event(mem.id, &del_ev)
                .await
                .unwrap()
        );

        let del_report = processor.process_once().await.unwrap();
        assert!(del_report.deleted >= 1);
    })
    .await;
}
