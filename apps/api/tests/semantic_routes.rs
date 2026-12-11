use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode};
use pallavi_api::build_router;
use pallavi_api::state::{AppState, MemoryServices, SemanticServices};
use pallavi_application::{
    AnalyzeMemoryUseCase, ApplicationError, ArchiveMemoryUseCase, AssembleContextUseCase,
    CheckReadinessUseCase, ConservativeEstimatedTokenCounter, ContextAssemblyPolicy,
    CreateManualMemoryUseCase, CreateMemoryVersionUseCase, DeleteMemoryUseCase,
    DenseSparseEmbedding, DependencyCheckResult, DependencyHealthState, DependencyProbe,
    EmbeddingBatchResult, EmbeddingHealth, EmbeddingInput, EmbeddingProvider, ExtractionHealth,
    ExtractionProvider, ExtractionRequest, ExtractionResponse, GetIndexingHealthUseCase,
    GetIngestionHealthUseCase, GetMemoryHistoryUseCase, GetMemoryUseCase, HistoricalSearchQuery,
    IdempotencyCompletion, IngestMemoryUseCase, ListMemoriesQuery, ListMemoriesUseCase, MemoryPage,
    MemoryRepository, OutboxRepository, OutboxStats, ReindexMemoriesUseCase, RerankCandidate,
    RerankHealth, RerankOutput, RerankProvider, RerankResult, SearchMemoriesUseCase,
    SparseVectorData, TransactionalMemoryStore, VectorCollectionSpec, VectorCollectionStatus,
    VectorDistanceMetric, VectorFilter, VectorSearchHit, VectorSearchQuery, VectorStore,
    VectorUpsertPoint,
};
use pallavi_domain::{
    DEFAULT_MAX_DOCUMENT_BYTES, MemoryId, MemoryRecord, MemoryType, NewMemoryRecord, OutboxEvent,
    OutboxEventId, OutboxStatus,
};
use pallavi_infrastructure::CorsConfig;
use serde_json::{Value, json};
use tower::ServiceExt;

struct UpProbe(&'static str);

#[async_trait]
impl DependencyProbe for UpProbe {
    fn name(&self) -> &'static str {
        self.0
    }

    async fn check_health(&self) -> DependencyCheckResult {
        DependencyCheckResult {
            name: self.0.to_owned(),
            state: DependencyHealthState::Up,
            latency_ms: 1,
            detail: "connected".to_owned(),
        }
    }
}

struct StubExtractor;

#[async_trait]
impl ExtractionProvider for StubExtractor {
    async fn extract(
        &self,
        _request: ExtractionRequest,
    ) -> Result<ExtractionResponse, ApplicationError> {
        Err(ApplicationError::ExtractionNotConfigured(
            "not configured".to_owned(),
        ))
    }

    async fn health(&self) -> ExtractionHealth {
        ExtractionHealth {
            configured: false,
            available: false,
            status: "unconfigured".to_owned(),
            provider: None,
            model: None,
            prompt_version: Some("v2".to_owned()),
            detail: "not configured".to_owned(),
        }
    }
}

#[derive(Default)]
struct InMemorySemanticStore {
    memories: Mutex<HashMap<MemoryId, MemoryRecord>>,
    outbox: Mutex<Vec<OutboxEvent>>,
    points: Mutex<HashMap<MemoryId, VectorUpsertPoint>>,
    embedding_available: Mutex<bool>,
    rerank_should_fail: Mutex<bool>,
}

#[async_trait]
impl MemoryRepository for InMemorySemanticStore {
    async fn insert(&self, memory: &MemoryRecord) -> Result<(), ApplicationError> {
        self.memories
            .lock()
            .unwrap()
            .insert(memory.id, memory.clone());
        Ok(())
    }

    async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError> {
        Ok(self.memories.lock().unwrap().get(&id).cloned())
    }

    async fn list_recent(
        &self,
        _memory_type: Option<MemoryType>,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
        Ok(self
            .memories
            .lock()
            .unwrap()
            .values()
            .skip(offset as usize)
            .take(limit as usize)
            .cloned()
            .collect())
    }

    async fn list_page(&self, query: ListMemoriesQuery) -> Result<MemoryPage, ApplicationError> {
        let items: Vec<MemoryRecord> = self
            .memories
            .lock()
            .unwrap()
            .values()
            .filter(|m| query.memory_type.is_none_or(|t| m.memory_type == t))
            .skip(query.offset as usize)
            .take(query.limit as usize)
            .cloned()
            .collect();
        Ok(MemoryPage {
            total: items.len() as u64,
            items,
            limit: query.limit,
            offset: query.offset,
        })
    }

    async fn find_history_by_memory_id(
        &self,
        id: MemoryId,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
        let guard = self.memories.lock().unwrap();
        let Some(target) = guard.get(&id) else {
            return Ok(Vec::new());
        };
        let lineage = target.lineage_id;
        let mut chain: Vec<MemoryRecord> = guard
            .values()
            .filter(|m| m.lineage_id == lineage)
            .cloned()
            .collect();
        chain.sort_by_key(|m| m.version);
        Ok(chain)
    }

    async fn search_historical(
        &self,
        query: &HistoricalSearchQuery,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
        Ok(self
            .memories
            .lock()
            .unwrap()
            .values()
            .filter(|m| !m.is_active())
            .take(query.limit as usize)
            .cloned()
            .collect())
    }

    async fn delete(&self, id: MemoryId) -> Result<bool, ApplicationError> {
        Ok(self.memories.lock().unwrap().remove(&id).is_some())
    }
}

#[async_trait]
impl TransactionalMemoryStore for InMemorySemanticStore {
    async fn save_manual_memory(
        &self,
        _source: Option<&pallavi_domain::MemorySource>,
        memory: &MemoryRecord,
        event: &OutboxEvent,
        _idempotency: Option<&IdempotencyCompletion>,
    ) -> Result<(), ApplicationError> {
        self.memories
            .lock()
            .unwrap()
            .insert(memory.id, memory.clone());
        self.outbox.lock().unwrap().push(event.clone());
        Ok(())
    }

    async fn save_ingested_batch(
        &self,
        _source: &pallavi_domain::MemorySource,
        memories: &[MemoryRecord],
        events: &[OutboxEvent],
        _idempotency: Option<&IdempotencyCompletion>,
    ) -> Result<(), ApplicationError> {
        let mut guard = self.memories.lock().unwrap();
        for mem in memories {
            guard.insert(mem.id, mem.clone());
        }
        self.outbox.lock().unwrap().extend(events.iter().cloned());
        Ok(())
    }

    async fn delete_memory_with_event(
        &self,
        memory_id: MemoryId,
        event: &OutboxEvent,
    ) -> Result<bool, ApplicationError> {
        let deleted = self.memories.lock().unwrap().remove(&memory_id).is_some();
        if deleted {
            self.outbox.lock().unwrap().push(event.clone());
        }
        Ok(deleted)
    }
}

#[async_trait]
impl OutboxRepository for InMemorySemanticStore {
    async fn create_event(&self, event: &OutboxEvent) -> Result<(), ApplicationError> {
        self.outbox.lock().unwrap().push(event.clone());
        Ok(())
    }

    async fn recover_expired_leases(
        &self,
    ) -> Result<pallavi_application::OutboxRecoveryReport, ApplicationError> {
        Ok(pallavi_application::OutboxRecoveryReport::default())
    }

    async fn claim_pending(
        &self,
        _worker_id: &str,
        _lease_duration: Duration,
        _limit: u32,
    ) -> Result<Vec<OutboxEvent>, ApplicationError> {
        Ok(Vec::new())
    }

    async fn mark_processed(
        &self,
        _event_id: OutboxEventId,
        _worker_id: &str,
    ) -> Result<bool, ApplicationError> {
        Ok(true)
    }

    async fn record_failure(
        &self,
        _event_id: OutboxEventId,
        _worker_id: &str,
        _error: &str,
        _retry_at: chrono::DateTime<chrono::Utc>,
    ) -> Result<OutboxStatus, ApplicationError> {
        Ok(OutboxStatus::Failed)
    }

    async fn stats(&self) -> Result<OutboxStats, ApplicationError> {
        Ok(OutboxStats {
            pending: self.outbox.lock().unwrap().len() as u64,
            ..Default::default()
        })
    }
}

#[async_trait]
impl EmbeddingProvider for InMemorySemanticStore {
    async fn embed_batch(
        &self,
        inputs: Vec<EmbeddingInput>,
    ) -> Result<EmbeddingBatchResult, ApplicationError> {
        if !*self.embedding_available.lock().unwrap() {
            return Err(ApplicationError::ExternalService(
                "embedding model not configured".to_owned(),
            ));
        }
        Ok(EmbeddingBatchResult {
            model: "BAAI/bge-m3".to_owned(),
            dimension: 4,
            embeddings: inputs
                .into_iter()
                .map(|item| DenseSparseEmbedding {
                    id: item.id,
                    dense: vec![0.5, 0.5, 0.5, 0.5],
                    sparse: Some(SparseVectorData {
                        indices: vec![10],
                        values: vec![1.0],
                    }),
                })
                .collect(),
        })
    }

    async fn health(&self) -> EmbeddingHealth {
        let available = *self.embedding_available.lock().unwrap();
        EmbeddingHealth {
            configured: available,
            available,
            status: if available {
                "ready".to_owned()
            } else {
                "unconfigured".to_owned()
            },
            provider: available.then(|| "mock".to_owned()),
            model: "BAAI/bge-m3".to_owned(),
            device: "cpu".to_owned(),
            dimension: 4,
            model_path: None,
            detail: "stub".to_owned(),
        }
    }
}

#[async_trait]
impl VectorStore for InMemorySemanticStore {
    async fn ensure_collection(
        &self,
        _spec: &VectorCollectionSpec,
    ) -> Result<bool, ApplicationError> {
        Ok(false)
    }

    async fn upsert_points(
        &self,
        _collection_name: &str,
        points: Vec<VectorUpsertPoint>,
    ) -> Result<(), ApplicationError> {
        let mut guard = self.points.lock().unwrap();
        for p in points {
            guard.insert(p.memory_id, p);
        }
        Ok(())
    }

    async fn search(
        &self,
        _query: VectorSearchQuery,
    ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
        Ok(Vec::new())
    }

    async fn search_dense(
        &self,
        _collection_name: &str,
        _dense_vector: Vec<f32>,
        _limit: u64,
        filter: Option<&VectorFilter>,
        _score_threshold: Option<f32>,
    ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
        Ok(self
            .points
            .lock()
            .unwrap()
            .values()
            .filter(|p| {
                filter.is_none_or(|f| {
                    f.memory_type.is_none_or(|mt| {
                        p.payload
                            .get("memory_type")
                            .and_then(Value::as_str)
                            .is_some_and(|v| v == mt.as_str())
                    })
                })
            })
            .map(|p| VectorSearchHit {
                memory_id: p.memory_id,
                score: 0.9,
            })
            .collect())
    }

    async fn search_sparse(
        &self,
        _collection_name: &str,
        _sparse_vector: SparseVectorData,
        _limit: u64,
        _filter: Option<&VectorFilter>,
        _score_threshold: Option<f32>,
    ) -> Result<Vec<VectorSearchHit>, ApplicationError> {
        Ok(self
            .points
            .lock()
            .unwrap()
            .keys()
            .map(|id| VectorSearchHit {
                memory_id: *id,
                score: 1.5,
            })
            .collect())
    }

    async fn collection_status(
        &self,
        collection_name: &str,
    ) -> Result<VectorCollectionStatus, ApplicationError> {
        Ok(VectorCollectionStatus {
            collection_name: collection_name.to_owned(),
            exists: true,
            points_count: Some(self.points.lock().unwrap().len() as u64),
            detail: "collection ready".to_owned(),
        })
    }

    async fn list_point_ids(
        &self,
        _collection_name: &str,
    ) -> Result<Vec<MemoryId>, ApplicationError> {
        Ok(self.points.lock().unwrap().keys().copied().collect())
    }

    async fn delete_by_memory_id(
        &self,
        _collection_name: &str,
        memory_id: MemoryId,
    ) -> Result<(), ApplicationError> {
        self.points.lock().unwrap().remove(&memory_id);
        Ok(())
    }
}

fn build_semantic_app(embedding_available: bool) -> (axum::Router, Arc<InMemorySemanticStore>) {
    let store = Arc::new(InMemorySemanticStore {
        embedding_available: Mutex::new(embedding_available),
        ..Default::default()
    });
    let extractor = Arc::new(StubExtractor);
    let spec = VectorCollectionSpec {
        collection_name: "pallavi_memories".to_owned(),
        dense_vector_name: "dense".to_owned(),
        dense_dimension: 4,
        distance: VectorDistanceMetric::Cosine,
        sparse_vector_name: "sparse".to_owned(),
        on_disk_payload: true,
        sparse_use_idf: false,
    };

    let readiness = Arc::new(CheckReadinessUseCase::new(vec![
        Arc::new(UpProbe("postgres")),
        Arc::new(UpProbe("qdrant")),
    ]));
    let memory_services = MemoryServices {
        create_manual: Arc::new(CreateManualMemoryUseCase::new(store.clone())),
        create_version: Arc::new(CreateMemoryVersionUseCase::new(store.clone())),
        ingest: Arc::new(IngestMemoryUseCase::new(
            extractor.clone(),
            store.clone(),
            DEFAULT_MAX_DOCUMENT_BYTES,
        )),
        get: Arc::new(GetMemoryUseCase::new(store.clone())),
        get_history: Arc::new(GetMemoryHistoryUseCase::new(store.clone())),
        list: Arc::new(ListMemoriesUseCase::new(store.clone())),
        archive: Arc::new(ArchiveMemoryUseCase::new(store.clone())),
        delete: Arc::new(DeleteMemoryUseCase::new(store.clone(), store.clone())),
        ingestion_health: Arc::new(GetIngestionHealthUseCase::new(extractor)),
        idempotency: None,
        max_document_bytes: DEFAULT_MAX_DOCUMENT_BYTES,
    };
    let search_uc = Arc::new(
        SearchMemoriesUseCase::new(
            store.clone(),
            store.clone(),
            store.clone(),
            spec.clone(),
            60,
        )
        .with_reranker(store.clone(), true, 25),
    );
    let context_uc = Arc::new(AssembleContextUseCase::new(
        search_uc.clone(),
        Arc::new(ConservativeEstimatedTokenCounter),
        ContextAssemblyPolicy::default(),
        60,
    ));
    let semantic_services = SemanticServices {
        search: search_uc.clone(),
        context: context_uc,
        analyze: Arc::new(AnalyzeMemoryUseCase::new(store.clone(), search_uc)),
        reindex: Arc::new(ReindexMemoriesUseCase::new(
            store.clone(),
            store.clone(),
            store.clone(),
            store.clone(),
            spec.clone(),
            50,
        )),
        indexing_health: Arc::new(
            GetIndexingHealthUseCase::new(
                store.clone(),
                store.clone(),
                store.clone(),
                spec.collection_name,
            )
            .with_reranker(store.clone()),
        ),
    };

    let state = AppState::with_memory_services(readiness, memory_services)
        .with_semantic_services(semantic_services);
    let cors = CorsConfig {
        allowed_origins: vec!["http://localhost:3000".to_owned()],
    };
    let router = build_router(state, &cors, Duration::from_secs(5)).expect("router builds");
    (router, store)
}

async fn json_body(response: axum::response::Response) -> Value {
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn reindex_search_and_indexing_health_routes_work_end_to_end() {
    let (app, store) = build_semantic_app(true);

    let mem = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Preference,
        content: "User prefers Rust and Qdrant for PALLAVI.".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.9,
        confidence: 1.0,
        metadata: json!({"tags": ["rust"]}),
    })
    .unwrap();
    store.insert(&mem).await.unwrap();

    // Reindex missing memories
    let reindex_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/memories/reindex")
                .header("content-type", "application/json")
                .body(Body::from(json!({"mode": "missing_only"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(reindex_res.status(), StatusCode::OK);
    let reindex_json = json_body(reindex_res).await;
    assert_eq!(reindex_json["indexed"], 1);

    // Search retrieves canonical record from PostgreSQL
    let search_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/memories/search")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"query": "rust vector memory", "memory_type": "preference", "limit": 5})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(search_res.status(), StatusCode::OK);
    let search_json = json_body(search_res).await;
    assert_eq!(search_json["retrieval_method"], "hybrid_rrf");
    assert_eq!(search_json["ranking_source"], "cross_encoder_reranked");
    assert_eq!(search_json["results"].as_array().unwrap().len(), 1);
    assert_eq!(
        search_json["results"][0]["memory"]["id"],
        mem.id.as_uuid().to_string()
    );

    // Indexing health and OpenAPI include semantic & context routes
    let health_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/indexing/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_res.status(), StatusCode::OK);
    let health_json = json_body(health_res).await;
    assert_eq!(health_json["operational"], true);
    assert_eq!(health_json["status"], "operational");
    assert_eq!(health_json["context_assembly_operational"], true);
    assert_eq!(health_json["reranker"]["status"], "ready");

    let spec_res = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/openapi.json")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let spec_json = json_body(spec_res).await;
    assert!(spec_json["paths"]["/api/v1/memories/search"].is_object());
    assert!(spec_json["paths"]["/api/v1/memories/context"].is_object());
    assert!(spec_json["paths"]["/api/v1/memories/reindex"].is_object());
    assert!(spec_json["paths"]["/api/v1/indexing/health"].is_object());
}

#[tokio::test]
async fn context_assembly_route_selects_within_budget_and_preserves_provenance() {
    let (app, store) = build_semantic_app(true);

    let mem = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Preference,
        content: "User prefers Rust and Qdrant for PALLAVI.".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.9,
        confidence: 1.0,
        metadata: json!({"tags": ["rust"]}),
    })
    .unwrap();
    store.insert(&mem).await.unwrap();

    let reindex_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/memories/reindex")
                .header("content-type", "application/json")
                .body(Body::from(json!({"mode": "missing_only"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(reindex_res.status(), StatusCode::OK);

    let ctx_res = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/memories/context")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "query": "rust vector memory",
                        "max_memories": 5,
                        "token_budget": 1200,
                        "enable_reranking": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ctx_res.status(), StatusCode::OK);
    let ctx_json = json_body(ctx_res).await;
    assert_eq!(ctx_json["token_count_method"], "estimated");
    assert_eq!(ctx_json["ranking_source"], "cross_encoder_reranked");
    assert!(
        ctx_json["token_count"].as_u64().unwrap()
            <= ctx_json["available_memory_budget"].as_u64().unwrap()
    );
    assert_eq!(
        ctx_json["selected_memory_ids"][0],
        mem.id.as_uuid().to_string()
    );
    assert!(
        ctx_json["assembled_context"]
            .as_str()
            .unwrap()
            .contains("Rust and Qdrant")
    );
}

#[async_trait]
impl RerankProvider for InMemorySemanticStore {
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
        if *self.rerank_should_fail.lock().unwrap() {
            return Err(ApplicationError::ExternalService(
                "reranker model unavailable".to_owned(),
            ));
        }
        let mut results: Vec<RerankResult> = candidates
            .into_iter()
            .enumerate()
            .map(|(idx, c)| RerankResult {
                id: c.id,
                #[allow(clippy::cast_precision_loss)]
                score: 0.95 - (idx as f32 * 0.05),
            })
            .collect();
        results.truncate(top_n);
        Ok(RerankOutput {
            model: "BAAI/bge-reranker-v2-m3".to_owned(),
            model_revision: Some("stub-rev".to_owned()),
            results,
            metadata: json!({"device": "cpu"}),
        })
    }

    async fn health(&self) -> RerankHealth {
        let ready =
            *self.embedding_available.lock().unwrap() && !*self.rerank_should_fail.lock().unwrap();
        if ready {
            RerankHealth {
                configured: true,
                available: true,
                status: "ready".to_owned(),
                provider: Some("bge_reranker".to_owned()),
                model: "BAAI/bge-reranker-v2-m3".to_owned(),
                model_revision: Some("stub-rev".to_owned()),
                device: "cpu".to_owned(),
                model_path: None,
                residency_policy: "single".to_owned(),
                detail: "reranker model loaded".to_owned(),
            }
        } else {
            RerankHealth {
                configured: false,
                available: false,
                status: "unconfigured".to_owned(),
                provider: None,
                model: "BAAI/bge-reranker-v2-m3".to_owned(),
                model_revision: None,
                device: "cpu".to_owned(),
                model_path: None,
                residency_policy: "single".to_owned(),
                detail: "reranker not configured".to_owned(),
            }
        }
    }
}

#[tokio::test]
async fn context_assembly_falls_back_to_rrf_when_reranker_fails() {
    let (app, store) = build_semantic_app(true);
    *store.rerank_should_fail.lock().unwrap() = true;

    let mem = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Fact,
        content: "PostgreSQL remains the authoritative memory database in PALLAVI.".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.85,
        confidence: 1.0,
        metadata: json!({"tags": ["postgres"]}),
    })
    .unwrap();
    store.insert(&mem).await.unwrap();

    let reindex_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/memories/reindex")
                .header("content-type", "application/json")
                .body(Body::from(json!({"mode": "missing_only"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(reindex_res.status(), StatusCode::OK);

    let ctx_res = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/memories/context")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "query": "rust memory database",
                        "max_memories": 5,
                        "token_budget": 1000,
                        "enable_reranking": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ctx_res.status(), StatusCode::OK);
    let ctx_json = json_body(ctx_res).await;
    assert_eq!(ctx_json["ranking_source"], "hybrid_rrf_fallback");
    assert!(
        ctx_json["fallback_reason"]
            .as_str()
            .unwrap_or_default()
            .contains("unavailable")
    );
    assert_eq!(
        ctx_json["selected_memory_ids"][0],
        mem.id.as_uuid().to_string()
    );
}

#[tokio::test]
async fn indexing_health_reports_unconfigured_embeddings_honestly() {
    let (app, _) = build_semantic_app(false);
    let health_res = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/indexing/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_res.status(), StatusCode::OK);
    let health_json = json_body(health_res).await;
    assert_eq!(health_json["operational"], false);
    assert_eq!(health_json["status"], "unconfigured");
    assert_eq!(health_json["embeddings"]["status"], "unconfigured");
}

#[tokio::test]
async fn analyze_memory_route_detects_duplicates_conflicts_and_preserves_records() {
    let (app, store) = build_semantic_app(true);

    let m_target = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Fact,
        content: "User currently lives in Berlin.".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.9,
        confidence: 1.0,
        metadata: json!({"tags": ["location"]}),
    })
    .unwrap();
    let m_dup = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Fact,
        content: "  user currently lives in berlin ".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.7,
        confidence: 0.9,
        metadata: json!({}),
    })
    .unwrap();
    let m_conflict = MemoryRecord::new(NewMemoryRecord {
        memory_type: MemoryType::Fact,
        content: "User lives in Tokyo.".to_owned(),
        source: "manual".to_owned(),
        source_id: None,
        importance: 0.8,
        confidence: 0.9,
        metadata: json!({}),
    })
    .unwrap();
    store.insert(&m_target).await.unwrap();
    store.insert(&m_dup).await.unwrap();
    store.insert(&m_conflict).await.unwrap();

    // Index all 3 records into vector store
    let reindex_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/memories/reindex")
                .header("content-type", "application/json")
                .body(Body::from(json!({"mode": "missing_only"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(reindex_res.status(), StatusCode::OK);

    let analyze_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/memories/analyze")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "memory_id": m_target.id.as_uuid(),
                        "candidate_limit": 10,
                        "include_historical": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(analyze_res.status(), StatusCode::OK);
    let body = json_body(analyze_res).await;
    assert_eq!(body["review_only"], true);
    assert_eq!(body["summary"]["exact_duplicates"], 1);
    assert_eq!(body["summary"]["potential_conflicts"], 1);
    assert_eq!(body["total_candidates_evaluated"], 2);
    // Target and candidate memories must remain untouched and active.
    assert_eq!(store.memories.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn analyze_memory_route_handles_not_found_and_openapi() {
    let (app, _) = build_semantic_app(true);

    // Non-existent memory ID returns 404 cleanly.
    let missing_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/memories/analyze")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({ "memory_id": uuid::Uuid::new_v4() }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_res.status(), StatusCode::NOT_FOUND);

    // OpenAPI spec advertises the analyze endpoint.
    let spec_res = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/openapi.json")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(spec_res.status(), StatusCode::OK);
    let spec_json = json_body(spec_res).await;
    assert!(spec_json["paths"]["/api/v1/memories/analyze"]["post"].is_object());
}
