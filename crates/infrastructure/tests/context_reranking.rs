//! Live PostgreSQL + Qdrant Milestone 04 integration tests for cross-encoder reranking,
//! automatic RRF fallback, relevance-gated priority scoring, and token-budget context assembly.
//!
//! Strictly isolated to `PALLAVI_TEST_DATABASE_URL` and an ephemeral `pallavi_it_*` Qdrant collection.
//! Marked `#[ignore]` so offline unit suites run cleanly without Docker or large model weights.
//!
//! Run Docker DB + Qdrant isolated test:
//! `cargo test -p pallavi-infrastructure --test context_reranking isolated_context_reranking_and_rrf_fallback -- --ignored`
//!
//! Run optional real `BAAI/bge-reranker-v2-m3` end-to-end test (requires downloaded model + running worker):
//! `cargo test -p pallavi-infrastructure --test context_reranking real_bge_reranker_end_to_end -- --ignored`

mod common;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use common::{IsolatedTestContext, TestFixtureTracker, run_isolated_infra_test};
use pallavi_application::{
    ApplicationError, AssembleContextInput, AssembleContextUseCase,
    ConservativeEstimatedTokenCounter, ContextAssemblyPolicy, DenseSparseEmbedding,
    EmbeddingBatchResult, EmbeddingHealth, EmbeddingInput, EmbeddingProvider, MemoryRepository,
    ProcessOutboxBatchUseCase, RerankCandidate, RerankHealth, RerankOutput, RerankProvider,
    RerankResult, SearchMemoriesInput, SearchMemoriesUseCase, SparseVectorData,
    TransactionalMemoryStore, VectorCollectionSpec, VectorDistanceMetric, VectorStore,
};
use pallavi_domain::{MemoryRecord, MemoryType, NewMemoryRecord, OutboxEvent};
use pallavi_infrastructure::{HttpAiWorkerClient, QdrantVectorStore};
use serde_json::json;
use tokio::sync::Mutex;

struct M04DeterministicEmbedder;

impl M04DeterministicEmbedder {
    fn encode(text: &str) -> (Vec<f32>, SparseVectorData) {
        let lower = text.to_ascii_lowercase();
        let mut dense = vec![0.0_f32; 1024];
        if lower.contains("rust") || lower.contains("systems") {
            dense[0] += 1.0;
        }
        if lower.contains("postgres")
            || lower.contains("database")
            || lower.contains("authoritative")
        {
            dense[1] += 1.0;
        }
        if lower.contains("rerank") || lower.contains("context") || lower.contains("token") {
            dense[2] += 1.0;
        }
        if lower.contains("garden") || lower.contains("tomato") {
            dense[3] += 1.0;
        }
        let norm = dense.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
        for v in &mut dense {
            *v /= norm;
        }

        let mut indices = Vec::new();
        let mut values = Vec::new();
        for (tok_id, kw) in [
            (201_u32, "rust"),
            (202, "postgres"),
            (203, "rerank"),
            (204, "context"),
            (205, "tomato"),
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
impl EmbeddingProvider for M04DeterministicEmbedder {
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
            detail: "deterministic 1024-dim M04 test embedder".to_owned(),
        }
    }
}

struct MockReranker {
    scores: HashMap<String, f32>,
    fail_message: Option<String>,
}

#[async_trait]
impl RerankProvider for MockReranker {
    async fn rerank(
        &self,
        query: &str,
        candidates: Vec<RerankCandidate>,
        top_n: usize,
    ) -> Result<Vec<RerankResult>, ApplicationError> {
        Ok(self
            .rerank_with_metadata(query, candidates, top_n)
            .await?
            .results)
    }

    async fn rerank_with_metadata(
        &self,
        _query: &str,
        candidates: Vec<RerankCandidate>,
        top_n: usize,
    ) -> Result<RerankOutput, ApplicationError> {
        if let Some(msg) = &self.fail_message {
            return Err(ApplicationError::ExternalService(msg.clone()));
        }
        let mut results: Vec<RerankResult> = candidates
            .into_iter()
            .map(|c| RerankResult {
                score: *self.scores.get(&c.id).unwrap_or(&0.1),
                id: c.id,
            })
            .collect();
        results.sort_by(|a, b| b.score.total_cmp(&a.score));
        results.truncate(top_n);
        Ok(RerankOutput {
            model: "BAAI/bge-reranker-v2-m3".to_owned(),
            model_revision: Some("m04-test-rev".to_owned()),
            results,
            metadata: json!({"device": "cpu"}),
        })
    }

    async fn health(&self) -> RerankHealth {
        RerankHealth {
            configured: self.fail_message.is_none(),
            available: self.fail_message.is_none(),
            status: if self.fail_message.is_none() {
                "ready".to_owned()
            } else {
                "unconfigured".to_owned()
            },
            provider: Some("bge_reranker".to_owned()),
            model: "BAAI/bge-reranker-v2-m3".to_owned(),
            model_revision: Some("m04-test-rev".to_owned()),
            device: "cpu".to_owned(),
            model_path: None,
            residency_policy: "single".to_owned(),
            detail: "mock M04 reranker".to_owned(),
        }
    }
}

async fn save_and_track(
    tx_store: &impl TransactionalMemoryStore,
    tracker: &Arc<Mutex<TestFixtureTracker>>,
    memory: &MemoryRecord,
) {
    let event = OutboxEvent::memory_created(memory);
    {
        let mut guard = tracker.lock().await;
        guard.track_memory(memory.id.as_uuid());
        guard.track_outbox_event(event.id.as_uuid());
    }
    tx_store
        .save_manual_memory(None, memory, &event, None)
        .await
        .expect("persist isolated M04 test memory");
}

async fn assert_rrf_fallback_when_reranker_fails(
    embedder: Arc<dyn EmbeddingProvider>,
    qdrant: Arc<dyn VectorStore>,
    memory_repo: Arc<dyn MemoryRepository>,
    collection_spec: VectorCollectionSpec,
) {
    let search_fallback =
        SearchMemoriesUseCase::new(embedder, qdrant, memory_repo, collection_spec, 60)
            .with_reranker(
                Arc::new(MockReranker {
                    scores: HashMap::new(),
                    fail_message: Some("reranker model not downloaded".to_owned()),
                }),
                true,
                25,
            );
    let fb_res = search_fallback
        .execute(SearchMemoriesInput {
            query: "rerank context in Postgres".to_owned(),
            limit: 5,
            memory_type: None,
            source: None,
            tags: vec![],
            enable_reranking: Some(true),
            include_historical: false,
            as_of: None,
        })
        .await
        .unwrap();
    assert_eq!(fb_res.ranking_source, "hybrid_rrf_fallback");
    assert!(
        fb_res
            .fallback_reason
            .as_deref()
            .unwrap_or_default()
            .contains("not downloaded")
    );
}

#[tokio::test]
#[ignore = "requires dedicated live PostgreSQL test DB (PALLAVI_TEST_DATABASE_URL) and Qdrant"]
#[allow(clippy::too_many_lines)]
async fn isolated_context_reranking_and_rrf_fallback() {
    run_isolated_infra_test(|ctx: IsolatedTestContext, mut infra| async move {
        let test_collection = format!("pallavi_it_m04_{}", uuid::Uuid::new_v4().simple());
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

        let memory_repo = Arc::new(ctx.memory_repo);
        let outbox_repo = Arc::new(ctx.outbox_repo);
        let tx_store = Arc::new(ctx.tx_store);
        let qdrant = Arc::new(QdrantVectorStore::from_config(&infra.qdrant).unwrap());
        qdrant
            .ensure_collection(&infra.qdrant.collection_spec)
            .await
            .unwrap();
        let embedder = Arc::new(M04DeterministicEmbedder);

        let m_primary = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "Cross-encoder reranking scores query and context pairs inside PALLAVI."
                .to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.9,
            confidence: 0.95,
            metadata: json!({"tags": ["rerank", "context"]}),
        })
        .unwrap();
        let m_secondary = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "Rust and PostgreSQL manage systems memory durability.".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.8,
            confidence: 0.9,
            metadata: json!({"tags": ["rust", "postgres"]}),
        })
        .unwrap();
        let m_deleted = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "Deleted context entry that must stay excluded.".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.95,
            confidence: 1.0,
            metadata: json!({"tags": ["context"]}),
        })
        .unwrap();

        for mem in [&m_primary, &m_secondary, &m_deleted] {
            save_and_track(tx_store.as_ref(), &ctx.tracker, mem).await;
        }

        let processor = ProcessOutboxBatchUseCase::new(
            outbox_repo.clone(),
            memory_repo.clone(),
            embedder.clone(),
            qdrant.clone(),
            infra.qdrant.collection_spec.clone(),
            "m04-isolated-worker",
            Duration::from_secs(30),
            20,
        );
        let idx_report = processor.process_once().await.unwrap();
        assert_eq!(idx_report.indexed, 3);

        // Delete m_deleted transactionally and flush its Qdrant delete.
        let del_ev = OutboxEvent::memory_deleted(m_deleted.id, None);
        ctx.tracker
            .lock()
            .await
            .track_outbox_event(del_ev.id.as_uuid());
        assert!(
            tx_store
                .delete_memory_with_event(m_deleted.id, &del_ev)
                .await
                .unwrap()
        );
        processor.process_once().await.unwrap();

        let mut scores = HashMap::new();
        scores.insert(m_primary.id.as_uuid().to_string(), 0.96);
        scores.insert(m_secondary.id.as_uuid().to_string(), 0.35);

        let search_reranked = Arc::new(
            SearchMemoriesUseCase::new(
                embedder.clone(),
                qdrant.clone(),
                memory_repo.clone(),
                infra.qdrant.collection_spec.clone(),
                60,
            )
            .with_reranker(
                Arc::new(MockReranker {
                    scores,
                    fail_message: None,
                }),
                true,
                25,
            ),
        );

        let context_uc = AssembleContextUseCase::new(
            search_reranked.clone(),
            Arc::new(ConservativeEstimatedTokenCounter),
            ContextAssemblyPolicy::default(),
            60,
        );
        let ctx_res = context_uc
            .execute(AssembleContextInput {
                query: "How does PALLAVI rerank context pairs in Rust and Postgres?".to_owned(),
                max_memories: Some(5),
                token_budget: Some(1000),
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: Some(true),
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();

        assert_eq!(ctx_res.ranking_source, "cross_encoder_reranked");
        assert!(ctx_res.token_count <= ctx_res.available_memory_budget);
        assert_eq!(ctx_res.selected_memories[0].memory.id, m_primary.id);
        assert!(
            !ctx_res
                .selected_memories
                .iter()
                .any(|m| m.memory.id == m_deleted.id)
        );
        // Verify original PostgreSQL content remained unmodified.
        let canonical = memory_repo.find_by_id(m_primary.id).await.unwrap().unwrap();
        assert_eq!(canonical.content.as_str(), m_primary.content.as_str());

        assert_rrf_fallback_when_reranker_fails(
            embedder,
            qdrant,
            memory_repo,
            infra.qdrant.collection_spec,
        )
        .await;
    })
    .await;
}

#[tokio::test]
#[ignore = "requires PALLAVI_TEST_DATABASE_URL, installed BAAI/bge-m3 and BAAI/bge-reranker-v2-m3 weights, and running AI worker"]
async fn real_bge_reranker_end_to_end() {
    run_isolated_infra_test(|ctx: IsolatedTestContext, mut infra| async move {
        let test_collection = format!("pallavi_real_rerank_{}", uuid::Uuid::new_v4().simple());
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
        let rerank_health = RerankProvider::health(worker.as_ref()).await;
        assert!(
            rerank_health.available,
            "BGE reranker must be configured and available: {}",
            rerank_health.detail
        );

        let memory_repo = Arc::new(ctx.memory_repo);
        let outbox_repo = Arc::new(ctx.outbox_repo);
        let tx_store = Arc::new(ctx.tx_store);
        let qdrant = Arc::new(QdrantVectorStore::from_config(&infra.qdrant).unwrap());

        let m_relevant = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "PALLAVI uses FlagReranker with BAAI/bge-reranker-v2-m3 after hybrid RRF."
                .to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.9,
            confidence: 1.0,
            metadata: json!({"tags": ["reranking"]}),
        })
        .unwrap();
        let m_offtopic = MemoryRecord::new(NewMemoryRecord {
            memory_type: MemoryType::Fact,
            content: "Plant cherry tomatoes in sunny raised garden beds in spring.".to_owned(),
            source: "manual".to_owned(),
            source_id: None,
            importance: 0.8,
            confidence: 1.0,
            metadata: json!({"tags": ["garden"]}),
        })
        .unwrap();

        for mem in [&m_relevant, &m_offtopic] {
            save_and_track(tx_store.as_ref(), &ctx.tracker, mem).await;
        }

        let processor = ProcessOutboxBatchUseCase::new(
            outbox_repo,
            memory_repo.clone(),
            worker.clone(),
            qdrant.clone(),
            infra.qdrant.collection_spec.clone(),
            "real-reranker-test",
            Duration::from_secs(90),
            10,
        );
        processor.process_once().await.unwrap();

        let search = Arc::new(
            SearchMemoriesUseCase::new(
                worker.clone(),
                qdrant,
                memory_repo,
                infra.qdrant.collection_spec,
                60,
            )
            .with_reranker(worker, true, 10),
        );
        let context_uc = AssembleContextUseCase::new(
            search,
            Arc::new(ConservativeEstimatedTokenCounter),
            ContextAssemblyPolicy::default(),
            60,
        );
        let res = context_uc
            .execute(AssembleContextInput {
                query: "Which cross-encoder model does PALLAVI use after RRF?".to_owned(),
                max_memories: Some(2),
                token_budget: Some(1200),
                memory_type: None,
                source: None,
                tags: vec![],
                enable_reranking: Some(true),
                include_historical: false,
                as_of: None,
            })
            .await
            .unwrap();
        assert_eq!(res.ranking_source, "cross_encoder_reranked");
        assert_eq!(res.selected_memories[0].memory.id, m_relevant.id);
    })
    .await;
}
