use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode};
use sallavi_api::build_router;
use sallavi_api::state::{AppState, MemoryServices};
use sallavi_application::{
    ApplicationError, CheckReadinessUseCase, CreateManualMemoryUseCase, DeleteMemoryUseCase,
    DependencyCheckResult, DependencyHealthState, DependencyProbe, ExtractionCandidateDto,
    ExtractionHealth, ExtractionProvider, ExtractionRequest, ExtractionResponse,
    GetIngestionHealthUseCase, GetMemoryUseCase, IngestMemoryUseCase, ListMemoriesQuery,
    ListMemoriesUseCase, MemoryPage, MemoryRepository, TransactionalMemoryStore,
};
use sallavi_domain::{
    DEFAULT_MAX_DOCUMENT_BYTES, MemoryId, MemoryRecord, MemorySource, MemorySourceId, MemoryType,
    OutboxEvent, OutboxEventType,
};
use sallavi_infrastructure::CorsConfig;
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

#[derive(Default)]
struct InMemoryMemoryStore {
    sources: Mutex<HashMap<MemorySourceId, MemorySource>>,
    records: Mutex<HashMap<MemoryId, MemoryRecord>>,
    outbox: Mutex<Vec<OutboxEvent>>,
}

#[async_trait]
impl MemoryRepository for InMemoryMemoryStore {
    async fn insert(&self, memory: &MemoryRecord) -> Result<(), ApplicationError> {
        self.records
            .lock()
            .unwrap()
            .insert(memory.id, memory.clone());
        Ok(())
    }

    async fn find_by_id(&self, id: MemoryId) -> Result<Option<MemoryRecord>, ApplicationError> {
        Ok(self.records.lock().unwrap().get(&id).cloned())
    }

    async fn list_recent(
        &self,
        memory_type: Option<MemoryType>,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<MemoryRecord>, ApplicationError> {
        Ok(self
            .list_page(ListMemoriesQuery {
                memory_type,
                limit,
                offset,
            })
            .await?
            .items)
    }

    async fn list_page(&self, query: ListMemoriesQuery) -> Result<MemoryPage, ApplicationError> {
        let guard = self.records.lock().unwrap();
        let mut items: Vec<MemoryRecord> = guard
            .values()
            .filter(|m| query.memory_type.is_none_or(|t| m.memory_type == t))
            .cloned()
            .collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.created_at));
        let total = items.len() as u64;
        let paged = items
            .into_iter()
            .skip(query.offset as usize)
            .take(query.limit as usize)
            .collect();
        Ok(MemoryPage {
            items: paged,
            total,
            limit: query.limit,
            offset: query.offset,
        })
    }

    async fn delete(&self, id: MemoryId) -> Result<bool, ApplicationError> {
        Ok(self.records.lock().unwrap().remove(&id).is_some())
    }
}

#[async_trait]
impl TransactionalMemoryStore for InMemoryMemoryStore {
    async fn save_manual_memory(
        &self,
        source: Option<&MemorySource>,
        memory: &MemoryRecord,
        event: &OutboxEvent,
    ) -> Result<(), ApplicationError> {
        if let Some(src) = source {
            self.sources.lock().unwrap().insert(src.id, src.clone());
        }
        self.records
            .lock()
            .unwrap()
            .insert(memory.id, memory.clone());
        self.outbox.lock().unwrap().push(event.clone());
        Ok(())
    }

    async fn save_ingested_batch(
        &self,
        source: &MemorySource,
        memories: &[MemoryRecord],
        events: &[OutboxEvent],
    ) -> Result<(), ApplicationError> {
        self.sources
            .lock()
            .unwrap()
            .insert(source.id, source.clone());
        let mut records = self.records.lock().unwrap();
        for mem in memories {
            records.insert(mem.id, mem.clone());
        }
        self.outbox.lock().unwrap().extend(events.iter().cloned());
        Ok(())
    }

    async fn delete_memory_with_event(
        &self,
        memory_id: MemoryId,
        event: &OutboxEvent,
    ) -> Result<bool, ApplicationError> {
        let deleted = self.records.lock().unwrap().remove(&memory_id).is_some();
        if deleted {
            self.outbox.lock().unwrap().push(event.clone());
        }
        Ok(deleted)
    }
}

enum ExtractorBehavior {
    Deterministic,
    Unconfigured,
    Timeout,
    InvalidUpstream,
}

struct MockExtractor(ExtractorBehavior);

#[async_trait]
impl ExtractionProvider for MockExtractor {
    async fn extract(
        &self,
        _request: ExtractionRequest,
    ) -> Result<ExtractionResponse, ApplicationError> {
        match self.0 {
            ExtractorBehavior::Deterministic => Ok(ExtractionResponse {
                provider: "mock".to_owned(),
                model: "mock-v1".to_owned(),
                prompt_version: "v1".to_owned(),
                extracted_text_hash: None,
                candidates: vec![
                    ExtractionCandidateDto {
                        content: "User is learning Rust for SALLAVI.".to_owned(),
                        memory_type: "preference".to_owned(),
                        importance: 0.9,
                        confidence: 0.95,
                        entities: vec!["Rust".to_owned(), "SALLAVI".to_owned()],
                        tags: vec!["programming".to_owned(), "project".to_owned()],
                    },
                    ExtractionCandidateDto {
                        content: "User is learning   Rust for SALLAVI.".to_owned(),
                        memory_type: "preference".to_owned(),
                        importance: 0.7,
                        confidence: 0.8,
                        entities: vec![],
                        tags: vec![],
                    },
                    ExtractionCandidateDto {
                        content: "SALLAVI uses PostgreSQL for authoritative persistence."
                            .to_owned(),
                        memory_type: "fact".to_owned(),
                        importance: 0.92,
                        confidence: 0.98,
                        entities: vec!["PostgreSQL".to_owned()],
                        tags: vec!["database".to_owned()],
                    },
                ],
            }),
            ExtractorBehavior::Unconfigured => Err(ApplicationError::ExtractionNotConfigured(
                "extraction provider is not configured".to_owned(),
            )),
            ExtractorBehavior::Timeout => Err(ApplicationError::ExtractionTimeout(
                "extraction timed out".to_owned(),
            )),
            ExtractorBehavior::InvalidUpstream => Err(ApplicationError::InvalidExtractionResponse(
                "malformed JSON".to_owned(),
            )),
        }
    }

    async fn health(&self) -> ExtractionHealth {
        match self.0 {
            ExtractorBehavior::Deterministic => ExtractionHealth {
                configured: true,
                available: true,
                provider: Some("mock".to_owned()),
                model: Some("mock-v1".to_owned()),
                prompt_version: Some("v1".to_owned()),
                detail: "ready".to_owned(),
            },
            _ => ExtractionHealth {
                configured: false,
                available: false,
                provider: None,
                model: None,
                prompt_version: Some("v1".to_owned()),
                detail: "not configured".to_owned(),
            },
        }
    }
}

fn build_app(behavior: ExtractorBehavior) -> (axum::Router, Arc<InMemoryMemoryStore>) {
    let store = Arc::new(InMemoryMemoryStore::default());
    let extractor: Arc<dyn ExtractionProvider> = Arc::new(MockExtractor(behavior));

    let readiness = Arc::new(CheckReadinessUseCase::new(vec![
        Arc::new(UpProbe("postgres")),
        Arc::new(UpProbe("qdrant")),
    ]));
    let memory_services = MemoryServices {
        create_manual: Arc::new(CreateManualMemoryUseCase::new(store.clone())),
        ingest: Arc::new(IngestMemoryUseCase::new(
            extractor.clone(),
            store.clone(),
            DEFAULT_MAX_DOCUMENT_BYTES,
        )),
        get: Arc::new(GetMemoryUseCase::new(store.clone())),
        list: Arc::new(ListMemoriesUseCase::new(store.clone())),
        delete: Arc::new(DeleteMemoryUseCase::new(store.clone(), store.clone())),
        ingestion_health: Arc::new(GetIngestionHealthUseCase::new(extractor)),
    };

    let state = AppState::with_memory_services(readiness, memory_services);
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

fn json_request(method: Method, uri: &str, payload: &Value) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap()
}

#[tokio::test]
async fn manual_create_get_list_and_delete_workflow() {
    let (app, store) = build_app(ExtractorBehavior::Unconfigured);

    // 1. Create manual memory even when AI extraction is unconfigured
    let create_res = app
        .clone()
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories",
            &json!({
                "memory_type": "preference",
                "content": "User prefers Rust for SALLAVI core services.",
                "source_type": "manual",
                "source_title": "Core preference",
                "importance": 0.9,
                "confidence": 1.0
            }),
        ))
        .await
        .unwrap();
    assert_eq!(create_res.status(), StatusCode::CREATED);
    let created = json_body(create_res).await;
    let memory_id = created["memory"]["id"].as_str().unwrap().to_owned();
    assert_eq!(created["memory"]["memory_type"], "preference");

    // 2. Retrieve memory by ID
    let get_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/api/v1/memories/{memory_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(get_res.status(), StatusCode::OK);
    let fetched = json_body(get_res).await;
    assert_eq!(fetched["id"], memory_id);

    // 3. List filtered memories
    let list_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/memories?memory_type=preference&limit=10&offset=0")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(list_res.status(), StatusCode::OK);
    let listed = json_body(list_res).await;
    assert_eq!(listed["total"], 1);
    assert_eq!(listed["items"][0]["id"], memory_id);

    // 4. Delete memory and verify deletion outbox event
    let del_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri(format!("/api/v1/memories/{memory_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_res.status(), StatusCode::OK);
    let del_json = json_body(del_res).await;
    assert_eq!(del_json["deleted"], true);

    {
        let outbox = store.outbox.lock().unwrap();
        assert_eq!(outbox.len(), 2);
        assert_eq!(outbox[0].event_type, OutboxEventType::MemoryCreated);
        assert_eq!(outbox[1].event_type, OutboxEventType::MemoryDeleted);
    }

    // 5. Subsequent GET returns 404
    let missing_res = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri(format!("/api/v1/memories/{memory_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_res.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn ingest_memories_extracts_deduplicates_and_persists_with_source() {
    let (app, store) = build_app(ExtractorBehavior::Deterministic);

    let res = app
        .clone()
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({
                "content": "I am learning Rust and want to use it in SALLAVI.",
                "source_type": "manual",
                "source_title": "Rust learning goals"
            }),
        ))
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::CREATED);
    let body = json_body(res).await;
    assert_eq!(body["duplicates_removed"], 1);
    assert_eq!(body["memories"].as_array().unwrap().len(), 2);
    assert_eq!(body["outbox_event_ids"].as_array().unwrap().len(), 2);
    assert_eq!(body["extraction_provider"], "mock");
    assert_eq!(body["prompt_version"], "v1");

    let source_id = body["source_id"].as_str().unwrap();
    for mem in body["memories"].as_array().unwrap() {
        assert_eq!(mem["source_id"], source_id);
    }
    assert_eq!(store.sources.lock().unwrap().len(), 1);
    assert_eq!(store.records.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn ingest_markdown_document_and_reject_path_traversal() {
    let (app, _store) = build_app(ExtractorBehavior::Deterministic);

    let ok_res = app
        .clone()
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({
                "document": {
                    "filename": "notes.md",
                    "content_type": "text/markdown",
                    "content_text": "# Goals\nSALLAVI uses Rust."
                }
            }),
        ))
        .await
        .unwrap();
    assert_eq!(ok_res.status(), StatusCode::CREATED);

    let bad_path = app
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({
                "document": {
                    "filename": "../../etc/passwd.txt",
                    "content_type": "text/plain",
                    "content_text": "bad"
                }
            }),
        ))
        .await
        .unwrap();
    assert_eq!(bad_path.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn ingestion_errors_map_cleanly_without_partial_persistence() {
    let (unconfigured_app, unconfigured_store) = build_app(ExtractorBehavior::Unconfigured);
    let res_503 = unconfigured_app
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({ "content": "Hello", "source_type": "manual" }),
        ))
        .await
        .unwrap();
    assert_eq!(res_503.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(unconfigured_store.records.lock().unwrap().is_empty());

    let (timeout_app, timeout_store) = build_app(ExtractorBehavior::Timeout);
    let res_504 = timeout_app
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({ "content": "Hello", "source_type": "manual" }),
        ))
        .await
        .unwrap();
    assert_eq!(res_504.status(), StatusCode::GATEWAY_TIMEOUT);
    assert!(timeout_store.records.lock().unwrap().is_empty());

    let (bad_json_app, bad_json_store) = build_app(ExtractorBehavior::InvalidUpstream);
    let res_502 = bad_json_app
        .oneshot(json_request(
            Method::POST,
            "/api/v1/memories/ingest",
            &json!({ "content": "Hello", "source_type": "manual" }),
        ))
        .await
        .unwrap();
    assert_eq!(res_502.status(), StatusCode::BAD_GATEWAY);
    assert!(bad_json_store.records.lock().unwrap().is_empty());
}

#[tokio::test]
async fn ingestion_health_and_openapi_include_milestone_02_routes() {
    let (app, _) = build_app(ExtractorBehavior::Deterministic);

    let health_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/v1/ingestion/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_res.status(), StatusCode::OK);
    let health = json_body(health_res).await;
    assert_eq!(health["configured"], true);
    assert_eq!(health["available"], true);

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
    let spec = json_body(spec_res).await;
    assert!(spec["paths"]["/api/v1/memories"].is_object());
    assert!(spec["paths"]["/api/v1/memories/ingest"].is_object());
    assert!(spec["paths"]["/api/v1/memories/{id}"].is_object());
    assert!(spec["paths"]["/api/v1/ingestion/health"].is_object());
}
